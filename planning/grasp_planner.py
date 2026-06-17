import numpy as np
import torch
import sys
import os
from abc import ABC, abstractmethod

# ── 模型可用性全局检测 ─────────────────────────────────────────
# 在模块加载时检测 GraspGen 是否可导入 (避免每帧重复检测)
_GRASPGEN_IMPORT_OK = False
_GRASPGEN_IMPORT_ERROR = None
try:
    from grasp_gen.models.generator import GraspGenGenerator  # noqa: F401
    from omegaconf import OmegaConf  # noqa: F401
    _GRASPGEN_IMPORT_OK = True
except ImportError as e:
    _GRASPGEN_IMPORT_ERROR = str(e)

def is_graspgen_available() -> bool:
    """检测 GraspGen 模型是否可导入 (不含模型加载验证)."""
    return _GRASPGEN_IMPORT_OK

def get_graspgen_import_error() -> str | None:
    """返回 GraspGen 导入失败的原因 (如果失败)."""
    return _GRASPGEN_IMPORT_ERROR


def _normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """将热力图归一化到 [0, 1] 范围，处理 NaN/Inf。"""
    heatmap = np.asarray(heatmap, dtype=np.float64).reshape(-1)
    finite = np.isfinite(heatmap)
    if not finite.all():
        heatmap = np.where(finite, heatmap, np.nanmin(heatmap[finite]) if finite.any() else 0.0)
    heatmap = heatmap - float(heatmap.min())
    max_value = float(heatmap.max())
    if max_value > 0:
        heatmap = heatmap / max_value
    return heatmap


def heatmap_guided_point_cloud(
    point_cloud, heatmap, mode="none", strength=0.85, gamma=1.0,
    top_ratio=0.35, seed=0, sample_num=None,
):
    pc = np.asarray(point_cloud, dtype=np.float32)
    scores = _normalize_heatmap(heatmap)
    if len(scores) != len(pc):
        raise ValueError(f"heatmap length {len(scores)} != pc length {len(pc)}")
    mode = (mode or "none").lower()
    if mode == "none":
        return pc, np.arange(len(pc)), scores
    rng = np.random.default_rng(seed)
    sample_num = int(sample_num or len(pc))
    sample_num = max(1, sample_num)
    if mode == "topk":
        top_ratio = float(np.clip(top_ratio, 1.0 / len(pc), 1.0))
        k = max(1, int(round(len(pc) * top_ratio)))
        candidates = np.argsort(-scores)[:k]
        indices = rng.choice(candidates, size=sample_num, replace=True)
    elif mode == "weighted":
        weights = np.power(np.clip(scores, 0.0, 1.0) + 1e-6, max(float(gamma), 0.01))
        if float(weights.sum()) <= 0:
            weights = np.ones_like(weights)
        heatmap_prob = weights / float(weights.sum())
        uniform_prob = np.full(len(pc), 1.0 / len(pc), dtype=np.float64)
        strength = float(np.clip(strength, 0.0, 1.0))
        prob = (1.0 - strength) * uniform_prob + strength * heatmap_prob
        prob = prob / float(prob.sum())
        indices = rng.choice(len(pc), size=sample_num, replace=True, p=prob)
    else:
        raise ValueError(f"unknown heatmap guidance mode: {mode}")
    return pc[indices], indices.astype(np.int64), scores[indices]


def _find_graspgen_dir():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    root_parents = [
        os.path.abspath(os.path.join(root, '..', '..')),
        os.path.abspath(os.path.join(root, '..')),
    ]
    candidates = [os.environ.get('GRASPGEN_DIR')]
    for rp in root_parents:
        candidates.append(os.path.join(rp, 'GraspGen'))
    candidates.append(os.path.join(root, 'pretrained', 'GraspGen-main'))
    for candidate in candidates:
        if not candidate or not os.path.isdir(candidate):
            continue
        if os.path.isdir(os.path.join(candidate, 'assets')):
            return candidate
    for candidate in candidates:
        if candidate and os.path.isdir(candidate):
            return candidate
    return None


_GRASPGEN_DIR = _find_graspgen_dir()
if _GRASPGEN_DIR:
    sys.path.insert(0, _GRASPGEN_DIR)


class GraspPlanner(ABC):
    @abstractmethod
    def plan(self, point_cloud, affordance_heatmap=None):
        pass


class GraspGenPlanner(GraspPlanner):
    """GraspGen 抓取规划器。

    v4 (2026-06-15): 根本性坐标系修复。
    - GraspGen 训练集 cam_coord=false → 期望物体在原点。
    - 我们将点云中心化后喂入，输出即物体中心偏移量。
    - world_grasp() 将此偏移量加到世界物体位置上。
    
    v7 (2026-06-15): score softmax归一化 + is_mock标志。
    """

    def __init__(self, model_path, device='cuda',
                 heatmap_mode=None, heatmap_strength=None,
                 heatmap_gamma=None, heatmap_top_ratio=None, heatmap_seed=None):
        self.device = device
        self.model = None
        self.client = None
        self.model_path = model_path
        self.server_host = os.environ.get("GRASPGEN_SERVER_HOST")
        self.server_port = int(os.environ.get("GRASPGEN_SERVER_PORT", "5556"))
        self.heatmap_mode = heatmap_mode or os.environ.get("GRASPGEN_HEATMAP_MODE", "none")
        self.heatmap_strength = (
            heatmap_strength if heatmap_strength is not None
            else float(os.environ.get("GRASPGEN_HEATMAP_STRENGTH", "0.85"))
        )
        self.heatmap_gamma = (
            heatmap_gamma if heatmap_gamma is not None
            else float(os.environ.get("GRASPGEN_HEATMAP_GAMMA", "1.0"))
        )
        self.heatmap_top_ratio = (
            heatmap_top_ratio if heatmap_top_ratio is not None
            else float(os.environ.get("GRASPGEN_HEATMAP_TOP_RATIO", "0.35"))
        )
        self.heatmap_seed = (
            heatmap_seed if heatmap_seed is not None
            else int(os.environ.get("GRASPGEN_HEATMAP_SEED", "0"))
        )
        self._load_graspgen(model_path)
        self._print_status()

        # ── P0-F1: 强制真实推理模式 ──────────────────────────────
        # 若环境变量 GRASPGEN_REQUIRE_REAL=1 且模型加载失败, 立即退出
        # 防止静默回退到 mock (score=0.85) 导致评估指标不可信
        _require_real = os.environ.get("GRASPGEN_REQUIRE_REAL", "0").strip()
        if _require_real in ("1", "true", "yes") and not self.model_available:
            raise RuntimeError(
                "[GraspGen] GRASPGEN_REQUIRE_REAL=1 但模型加载失败! "
                "请检查: 1) pointnet2_ops 是否安装 2) GraspGen 权重是否存在 "
                f"3) 模型路径: {model_path}"
            )

    @property
    def model_available(self) -> bool:
        """返回模型是否可用于真实推理 (非 mock)."""
        return self.model is not None or self.client is not None

    def _print_status(self):
        if self.client is not None:
            print(f"[GraspGen] STATUS: ZMQ (host={self.server_host})")
        elif self.model is not None:
            print(f"[GraspGen] STATUS: local (device={self.device})")
        else:
            print(f"[GraspGen] STATUS: ⚠️  MOCK — 所有 score=0.0 为占位值 (非真实推理)，评估指标不可信!")
            print(f"[GraspGen] 提示: 设置 GRASPGEN_REQUIRE_REAL=1 可强制要求真实推理 (否则硬阻塞退出)")

    def _load_graspgen(self, model_path):
        if self.server_host:
            try:
                from grasp_gen.serving.zmq_client import GraspGenClient
                self.client = GraspGenClient(host=self.server_host, port=self.server_port,
                                              timeout_ms=int(os.environ.get("GRASPGEN_TIMEOUT_MS", "120000")))
                print(f"GraspGen ZMQ: {self.client.get_metadata()}")
                return
            except Exception as e:
                print(f"GraspGen ZMQ 失败: {e}")
                if os.environ.get("GRASPGEN_REQUIRE_REAL", "0") == "1":
                    raise
                self.client = None
        try:
            from grasp_gen.models.generator import GraspGenGenerator
            from omegaconf import OmegaConf
            config_path = None
            if model_path and os.path.isfile(model_path):
                basename_no_ext = os.path.splitext(os.path.basename(model_path))[0]
                for suf in ["_gen", "_dis"]:
                    if basename_no_ext.endswith(suf):
                        basename_no_ext = basename_no_ext[:-len(suf)]
                        break
                candidate_yml = os.path.join(os.path.dirname(model_path), f"{basename_no_ext}.yml")
                if os.path.isfile(candidate_yml):
                    config_path = candidate_yml
            if not config_path:
                config_dir = os.path.join(_GRASPGEN_DIR, 'config', 'grippers')
                config_name = "franka_panda"
                if model_path:
                    basename = os.path.basename(model_path)
                    for prefix in ["graspgen_", ""]:
                        if basename.startswith(prefix):
                            core = basename[len(prefix):]
                            for suffix in ["_gen.pth", "_dis.pth", ".pth"]:
                                if core.endswith(suffix):
                                    core = core[:-len(suffix)]
                                    break
                            if core:
                                candidate = os.path.join(config_dir, f"{core}.yaml")
                                if os.path.isfile(candidate):
                                    config_name = core
                                    break
                config_path = os.path.join(config_dir, f"{config_name}.yaml")
            if not config_path or not os.path.exists(config_path):
                raise FileNotFoundError(f"GraspGen 配置不存在: {config_path}")
            cfg = OmegaConf.load(config_path)
            model_cfg = cfg.diffusion if hasattr(cfg, 'diffusion') else cfg
            if model_path and os.path.isfile(model_path):
                self.model = GraspGenGenerator.from_config(model_cfg)
                checkpoint = torch.load(model_path, map_location=self.device)
                if isinstance(checkpoint, dict) and 'model' in checkpoint and not any(
                    k.startswith('obs_encoder.') for k in checkpoint.keys()):
                    checkpoint = checkpoint['model']
                self.model.load_state_dict(checkpoint, strict=False)
                self.model.to(self.device)
                self.model.eval()
                print(f"GraspGen 加载: {model_path} (config: {os.path.basename(config_path)})")
            else:
                print(f"GraspGen 权重缺失 ({model_path})，随机初始化")
                self.model = GraspGenGenerator.from_config(model_cfg).to(self.device)
                self.model.eval()
        except Exception as e:
            print(f"GraspGen 加载失败: {e}，→ MOCK")
            import traceback
            traceback.print_exc()
            self.model = None

    # ── 核心: plan() ──────────────────────────────────────────────
    def plan(self, point_cloud, affordance_heatmap=None):
        """生成抓取位姿。

        v4 修复: GraspGen 训练数据 cam_coord=false → 期望物体在原点。
        我们将点云中心化后喂入，输出位姿即为物体中心偏移量。
        world_grasp() 会将此偏移量加到世界物体位置上。

        Returns:
            dict: position (物体中心偏移), orientation (quat [x,y,z,w]),
                  score, pc_centroid (世界坐标物体中心), source, is_mock,
                  model_available (True=真实推理, False=mock回退)
        """
        pc = np.asarray(point_cloud, dtype=np.float32)
        if len(pc) == 0:
            return self._mock_plan(pc, affordance_heatmap)
        pc_centroid = pc.mean(axis=0)

        # 热力图引导的点云重采样 (在中心化之前)
        if (affordance_heatmap is not None and isinstance(affordance_heatmap, np.ndarray)
                and self.heatmap_mode != "none"):
            pc, _guided_idx, _guided_scores = heatmap_guided_point_cloud(
                pc, affordance_heatmap,
                mode=self.heatmap_mode, strength=self.heatmap_strength,
                gamma=self.heatmap_gamma, top_ratio=self.heatmap_top_ratio,
                seed=self.heatmap_seed, sample_num=min(2048, len(pc)),
            )

        # v4: 中心化点云 → GraspGen 期望物体在原点
        pc_centered = pc - pc_centroid

        if self.client is not None:
            result = self._plan_with_server(pc_centered)
        elif self.model is not None:
            result = self._plan_with_local_model(pc_centered)
        else:
            print("  [GraspGen] WARNING: no model, using mock")
            result = self._mock_plan(pc, affordance_heatmap)

        # v4: GraspGen 输出是物体中心偏移量 (在原坐标系中的相对位置)
        # 保存 pc_centroid 供 world_grasp() 使用来映射到世界坐标
        result['pc_centroid'] = pc_centroid
        result['model_available'] = self.model_available
        return result

    # ── 本地模型推理 ──────────────────────────────────────────────
    def _plan_with_local_model(self, point_cloud):
        """使用 GraspGen 推理。输入应是已中心化的点云 (物体在原点)。

        v7: likelihood softmax归一化到[0,1]，添加is_mock标志。
        """
        pc = np.asarray(point_cloud, dtype=np.float32)
        try:
            points_tensor = torch.from_numpy(pc).float().unsqueeze(0).to(self.device)
            data = {'points': points_tensor, 'xyz': points_tensor}
            with torch.no_grad():
                outputs, _, _ = self.model.infer(data, return_metrics=False)

            # 诊断输出
            if isinstance(outputs, dict):
                for k, v in outputs.items():
                    if isinstance(v, torch.Tensor):
                        print(f"  [GraspGen] '{k}': shape={v.shape}")
                    elif isinstance(v, (list, tuple)):
                        print(f"  [GraspGen] '{k}': len={len(v)}")

            grasps = outputs.get('grasps_pred', None)
            if grasps is None:
                print("  [GraspGen] WARNING: no 'grasps_pred'")
                return self._mock_plan(pc, None)

            if isinstance(grasps, torch.Tensor):
                grasps = grasps.cpu().numpy()

            # 去除 batch 维度: (1, N, 4, 4) → (N, 4, 4)
            if grasps.ndim == 4 and grasps.shape[0] == 1:
                grasps = grasps[0]
            elif grasps.ndim == 4:
                grasps = grasps.reshape(-1, 4, 4)

            n_grasps = grasps.shape[0]
            print(f"  [GraspGen] {n_grasps} grasps, shape={grasps.shape}")

            # 选取最佳抓取: 使用 likelihood 评分 (v7: softmax归一化到 [0,1])
            if 'likelihood' in outputs:
                scores = outputs['likelihood']
                if isinstance(scores, torch.Tensor):
                    scores = scores.cpu().numpy()
                scores = np.asarray(scores).flatten()
                # v7: softmax 归一化使 score 在 [0,1] 范围内可比较
                scores_clipped = np.clip(scores[:n_grasps], -50, 50)  # 防溢出
                scores_norm = np.exp(scores_clipped - scores_clipped.max())
                scores_norm = scores_norm / scores_norm.sum()
                print(f"  [GraspGen] likelihood raw: [{scores.min():.1f}, {scores.max():.1f}] -> norm: [{scores_norm.min():.4f}, {scores_norm.max():.4f}]")
                best_idx = int(np.argmax(scores_norm))
                score = float(scores_norm[best_idx])
                is_mock = False
            else:
                best_idx = 0
                score = 1.0
                is_mock = True
                print(f"  [GraspGen] no likelihood, using first grasp (MOCK)")

            best_grasp = grasps[best_idx]  # (4,4) 矩阵
            position = best_grasp[:3, 3].astype(np.float64)

            from scipy.spatial.transform import Rotation
            orientation = Rotation.from_matrix(best_grasp[:3, :3]).as_quat().astype(np.float64)

            print(f"  [GraspGen] pos={position}, score={score:.3f}")

            return {
                'position': position,
                'orientation': orientation,
                'score': float(score),
                'source': 'graspgen_local',
                'is_mock': is_mock,
            }
        except Exception as e:
            print(f"GraspGen 推理失败: {e}，→ MOCK")
            if os.environ.get("GRASPGEN_REQUIRE_REAL", "0") == "1":
                raise
            return self._mock_plan(pc, None)

    def _plan_with_server(self, point_cloud):
        try:
            pc = np.asarray(point_cloud, dtype=np.float32)
            grasps, confidences = self.client.infer(
                pc,
                num_grasps=int(os.environ.get("GRASPGEN_NUM_GRASPS", "200")),
                topk_num_grasps=int(os.environ.get("GRASPGEN_TOPK", "50")),
                min_grasps=int(os.environ.get("GRASPGEN_MIN_GRASPS", "10")),
                max_tries=int(os.environ.get("GRASPGEN_MAX_TRIES", "6")),
            )
            grasps = np.asarray(grasps, dtype=np.float32)
            confidences = np.asarray(confidences, dtype=np.float32).reshape(-1)
            if grasps.size == 0:
                raise RuntimeError("GraspGen server returned no grasps")
            best_idx = int(np.argmax(confidences))
            best_grasp = grasps[best_idx]
            position = best_grasp[:3, 3].astype(np.float64) if best_grasp.shape == (4, 4) else best_grasp[:3].astype(np.float64)
            from scipy.spatial.transform import Rotation
            orientation = Rotation.from_matrix(best_grasp[:3, :3]).as_quat().astype(np.float64) if best_grasp.shape == (4, 4) else np.array([0, 0, 0, 1], dtype=np.float64)
            score = float(confidences[best_idx])
            return {'position': position, 'orientation': orientation, 'score': score, 'source': 'graspgen_zmq', 'is_mock': False}
        except Exception as e:
            print(f"GraspGen ZMQ 失败: {e}")
            if os.environ.get("GRASPGEN_REQUIRE_REAL", "0") == "1":
                raise
            return self._mock_plan(point_cloud, None)

    def _mock_plan(self, point_cloud, affordance_heatmap=None):
        """MOCK 抓取位姿生成 — 仅用于模型加载失败时的回退.

        ⚠️⚠️⚠️ 学术诚信警告 ⚠️⚠️⚠️
        此路径返回的 score=0.85 是硬编码占位值，不具有任何学术意义。
        使用此路径的评估指标 (成功率、score分布、消融对比) 均不可信。
        请勿将 mock 模式下的数据用于论文/报告中的定量分析。

        在评估报告中使用 model_available 字段区分真实推理与 mock 回退。
        """
        import warnings
        warnings.warn(
            "[GraspGen] ⚠️  MOCK MODE: score=0.0 为占位值 (非真实推理)，"
            "此结果不可用于学术报告的定量分析!",
            UserWarning, stacklevel=2,
        )
        print("  [GraspGen] ⚠️  MOCK MODE: score=0.0 为占位值 (非真实推理)，评估指标不可信!")
        print("  [GraspGen] ⚠️  请检查: 1) pointnet2_ops 是否安装 2) GraspGen 权重是否存在")
        pc = np.asarray(point_cloud, dtype=np.float32) if isinstance(point_cloud, np.ndarray) and len(point_cloud) > 0 else None
        if pc is not None and len(pc) > 0:
            if affordance_heatmap is not None and isinstance(affordance_heatmap, np.ndarray) and len(affordance_heatmap) > 0:
                best_idx = np.argmax(affordance_heatmap)
                position = pc[min(best_idx, len(pc)-1)].copy()
            else:
                position = pc.mean(axis=0)
        else:
            position = np.array([0.0, 0.0, 0.15], dtype=np.float64)
        orientation = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        return {
            'position': position.astype(np.float64),
            'orientation': orientation,
            'score': 0.0,  # P2-1: 改为0.0，使mock结果更醒目（原0.85有误导性）
            'source': 'mock',
            'is_mock': True,
            'model_available': False,
        }


class ContactGraspNetPlanner(GraspPlanner):
    """ContactGraspNet 规划器 — 当前为 mock 实现, 无真实模型推理.

    ⚠️ 学术诚信警告: 此规划器的所有输出均为硬编码值.
    请勿在学术报告中使用此规划器的 score 作为定量指标.
    """

    def __init__(self, model_path, device='cuda'):
        self.device = device
        self.model = None

    @property
    def model_available(self) -> bool:
        """ContactGraspNet 当前无真实模型可用."""
        return False

    def plan(self, point_cloud, affordance_heatmap=None):
        pc = np.asarray(point_cloud, dtype=np.float32)
        pc_centroid = pc.mean(axis=0) if len(pc) > 0 else np.array([0.5, 0, 0.65])
        if affordance_heatmap is not None and isinstance(affordance_heatmap, np.ndarray):
            pc, _, _ = heatmap_guided_point_cloud(pc, affordance_heatmap, mode="weighted", strength=0.85)
        centroid = pc.mean(axis=0) if len(pc) > 0 else pc_centroid
        position = centroid.copy()
        position[2] += 0.02
        return {
            'position': position.astype(np.float64),
            'orientation': np.array([0, 0, 0, 1]),
            'score': 0.80,
            'pc_centroid': pc_centroid,
            'source': 'contact_graspnet_mock',
            'is_mock': True,
            'model_available': False,
        }


def create_grasp_planner(planner_type='graspgen', **kwargs):
    if planner_type.lower() == 'graspgen':
        return GraspGenPlanner(**kwargs)
    elif planner_type.lower() == 'contact_graspnet':
        return ContactGraspNetPlanner(**kwargs)
    raise ValueError(f"未知规划器: {planner_type}")


if __name__ == '__main__':
    planner = create_grasp_planner('graspgen', model_path='models/graspgen.pth')
    fake_pc = np.random.rand(2048, 3).astype(np.float32)
    fake_heatmap = np.random.rand(2048).astype(np.float32)
    grasp = planner.plan(fake_pc, fake_heatmap)
    print(f"抓取: pos={grasp['position']}, score={grasp['score']:.3f}")
