import torch
import numpy as np
import sys
import os
import json
import gc
from abc import ABC, abstractmethod
from PIL import Image
from torchvision import transforms

try:
    from .internvl_prompt_generator import InternVLPromptGenerator, GreatPrompt
except ImportError:
    from internvl_prompt_generator import InternVLPromptGenerator, GreatPrompt

# 将 GREAT 代码路径加入 sys.path（使用绝对路径，防止相对路径导致查找失败）
_HERE = os.path.dirname(os.path.abspath(__file__))
_GREAT_MODEL_DIR = os.path.normpath(os.path.join(_HERE, '..', '..', 'GREAT_code-main', 'model'))
_GREAT_ROOT = os.path.dirname(_GREAT_MODEL_DIR)
_GREAT_DIR = _GREAT_MODEL_DIR  # 兼容旧变量名
if os.path.isdir(_GREAT_MODEL_DIR):
    if _GREAT_ROOT not in sys.path:
        sys.path.insert(0, _GREAT_ROOT)
    _GREAT_AVAILABLE = True
    print(f"[OK] GREAT 代码路径: {_GREAT_ROOT}")
else:
    _GREAT_AVAILABLE = False
    print(f"[WARN] GREAT 代码目录不存在: {_GREAT_MODEL_DIR}")
    alt_roots = [
        os.path.join(os.path.dirname(_HERE), 'GREAT_code-main', 'model'),
        os.path.join(_HERE, '..', 'GREAT_code-main', 'model'),
        os.path.join('/', 'root', 'multimodal_grasp', 'rgbd_affordance_grasp_code_only', 'GREAT_code-main', 'model'),
    ]
    for alt in alt_roots:
        alt = os.path.normpath(alt)
        if os.path.isdir(alt):
            alt_root = os.path.dirname(alt)
            if alt_root not in sys.path:
                sys.path.insert(0, alt_root)
            _GREAT_AVAILABLE = True
            _GREAT_DIR = alt
            _GREAT_ROOT = alt_root
            print(f"[OK] GREAT 代码路径 (备选): {alt_root}")
            break
    if not _GREAT_AVAILABLE:
        print("[WARN] 所有路径尝试失败，将使用启发式可供性预测")

# ── GREAT 模型可用性全局检测 ────────────────────────────────────
# 在模块加载时检测 GREAT 是否可导入 (避免每帧重复检测)
_GREAT_IMPORT_OK = False
_GREAT_IMPORT_ERROR = None
try:
    from model.GREAT_CMAFM_V1_reshape import get_GREAT  # noqa: F401
    _GREAT_IMPORT_OK = True
except ImportError as e:
    _GREAT_IMPORT_ERROR = str(e)

def is_great_available() -> bool:
    """检测 GREAT 模型代码是否可导入 (不含权重加载验证)."""
    return _GREAT_IMPORT_OK

def get_great_import_error() -> str | None:
    """返回 GREAT 导入失败的原因 (如果失败)."""
    return _GREAT_IMPORT_ERROR

class AffordancePredictor(ABC):
    """可供性预测器抽象基类"""
    @abstractmethod
    def predict(self, rgb_img, point_cloud, instruction_text):
        """
        预测点云上的可供性热力图。
        Args:
            rgb_img: RGB 图像 (H, W, 3) numpy 或 PIL Image
            point_cloud: (N, 3) 点云坐标
            instruction_text: 自然语言指令
        Returns:
            heatmap: (N,) 每个点的可供性概率
        """
        pass

class GreatPredictor(AffordancePredictor):
    """GREAT 模型预测器（真实模型集成）

    v3 (2026-06-15):
      - InternVL 模型缓存: 避免每帧重载 (~9s/帧)
      - 模板提示词区分 "graspable part" vs "functional part"
      - last_prompt_record 暴露 InternVL 输出供可视化使用
    """
    def __init__(
        self,
        model_path,
        device='cuda',
        prompt_source=None,
        prompt_model_path=None,
        prompt_output_path=None,
        prompt_strict=None,
        prompt_device=None,
    ):
        self.device = device
        self.model = None
        self.model_path = model_path
        self._great_load_attempted = False
        # v2: 默认使用 "auto" (优先 InternVL，失败回退 template)
        self.prompt_source = (prompt_source or os.environ.get("GREAT_PROMPT_SOURCE") or "auto").lower()
        self.prompt_model_path = prompt_model_path or os.environ.get("INTERNVL_MODEL_DIR")
        self.prompt_device = prompt_device or device  # 多GPU: InternVL可单独指定GPU
        self.prompt_output_path = prompt_output_path
        self.prompt_strict = (
            bool(int(os.environ.get("GREAT_PROMPT_STRICT", "0")))
            if prompt_strict is None
            else bool(prompt_strict)
        )
        self._prompt_generator = None
        self._prompt_generator_loaded = False  # 追踪 InternVL 加载状态
        self._internvl_cache_enabled = (
            os.environ.get("INTERNVL_CACHE_MODEL", "1").strip().lower() not in {"0", "false", "no"}
        )

        # 存储最后一次生成的 prompt 记录, 供外部获取保存为 internvl_text.json
        self.last_prompt_record: dict | None = None

        # 追踪模型可用状态
        self._model_available: bool | None = None  # None=尚未检测
        self._model_load_error: str | None = None

        # InternVL is large. When it is explicitly requested, generate text first,
        # unload it, and only then load GREAT to keep 16 GB GPUs usable.
        # v3: When cache is enabled, InternVL stays loaded; GREAT loaded on first predict().
        if self.prompt_source in ("internvl", "auto"):
            if self._internvl_cache_enabled:
                self._ensure_internvl_loaded()
                print(f"[InternVL] 模型已缓存 (避免每帧重载)")
            # Defer GREAT loading until first predict() call
        else:
            self._load_great(model_path)
        
        # 图像预处理（与 GREAT 训练保持一致）
        self.img_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def get_last_prompt_record(self) -> dict | None:
        """返回最后一次生成的 prompt 记录 (用于保存为 internvl_text.json)."""
        return self.last_prompt_record

    @property
    def model_available(self) -> bool:
        """返回 GREAT 模型是否可用于真实推理 (非几何启发式回退)."""
        if self._model_available is None and self.model is None and not self._great_load_attempted:
            # 尚未尝试加载 — 尝试一次
            self._load_great(self.model_path)
        return self.model is not None

    def unload_all(self):
        """释放所有模型显存 (pipeline 结束后调用)."""
        if self._prompt_generator is not None:
            self._prompt_generator.unload()
            self._prompt_generator = None
            self._prompt_generator_loaded = False
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _ensure_internvl_loaded(self):
        """确保 InternVL 模型已加载 (缓存模式)."""
        if self._prompt_generator_loaded:
            return
        if self._prompt_generator is None:
            self._prompt_generator = InternVLPromptGenerator(
                model_path=self.prompt_model_path,
                device=self.device,
            )
        self._prompt_generator.load()
        self._prompt_generator_loaded = True

    def _maybe_unload_internvl_for_great(self):
        """如果 GPU 显存不足, 卸载 InternVL 为 GREAT 腾空间."""
        if not self._internvl_cache_enabled:
            if self._prompt_generator is not None:
                self._prompt_generator.unload()
                self._prompt_generator = None
                self._prompt_generator_loaded = False
    
    def _load_great(self, model_path):
        """加载 GREAT 模型及其预训练权重"""
        self._great_load_attempted = True
        # InternVL and GREAT may not both fit in GPU. Unload InternVL first.
        self._maybe_unload_internvl_for_great()
        try:
            from model.GREAT_CMAFM_V1_reshape import get_GREAT
            self.model = get_GREAT(pre_train=False).to(self.device)
            self.model.eval()
            
            if model_path and os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location=self.device)
                state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
                state_dict = {
                    k[len("module."):] if k.startswith("module.") else k: v
                    for k, v in state_dict.items()
                }
                load_result = self.model.load_state_dict(state_dict, strict=False)
                model_keys = self.model.state_dict()
                matched = sum(
                    1
                    for k, v in state_dict.items()
                    if k in model_keys and tuple(v.shape) == tuple(model_keys[k].shape)
                )
                print(
                    f"GREAT 模型权重加载成功: {model_path} "
                    f"(matched={matched}, missing={len(load_result.missing_keys)}, "
                    f"unexpected={len(load_result.unexpected_keys)})"
                )
                if matched == 0:
                    raise RuntimeError("GREAT checkpoint did not match any model parameter keys")
            else:
                print(f"警告: GREAT 权重文件不存在 ({model_path})，使用随机初始化权重")
        except Exception as e:
            print(f"加载 GREAT 模型失败: {e}，回退到模拟模型")
            self.model = None

        # ── P0-F2: 强制真实推理模式 ──────────────────────────────
        # 若环境变量 GREAT_REQUIRE_REAL=1 且模型加载失败, 立即退出
        _require_real = os.environ.get("GREAT_REQUIRE_REAL", "0").strip()
        if _require_real in ("1", "true", "yes") and self.model is None:
            raise RuntimeError(
                "[GREAT] GREAT_REQUIRE_REAL=1 但模型加载失败! "
                f"请检查: 1) GREAT.pt 权重文件是否存在: {model_path} "
                "2) 模型架构是否匹配"
            )

    def _build_template_great_text_inputs(self, instruction_text, object_name=None):
        """Build text inputs that match GREAT's original shape contract.

        GREAT Text_Encoder splits text_human on commas and img_text_fusion has
        Linear(3, 24), so text_human must contain exactly three comma-separated
        phrases. text_object remains a single object-knowledge sentence.

        v3: Focus on GRASPABLE contact parts (not functional working parts).
        For grasping tasks, the graspable region is where a hand physically grips,
        NOT the functional working end (blade/bit/nozzle).
        """
        obj = (object_name or "object").strip() or "object"
        instruction = (instruction_text or "interact with the object").replace(",", " ").strip()
        # v3: Use "graspable contact part" instead of "functional part"
        phrases = [
            f"a person wants to {instruction}",
            f"the {obj} affords grasping by hand at a graspable contact region",
            f"the graspable region of the {obj} is the part designed for hand contact",
        ]
        text_human = [", ".join(phrases)]
        text_object = [f"the graspable contact part of {obj} that supports hand grasping and holding"]
        if text_human[0].count(",") != 2:
            raise ValueError(f"text_human must split into exactly 3 phrases: {text_human[0]!r}")
        return text_human, text_object

    def _save_prompt_record(self, record: dict):
        """保存 prompt 记录到文件 (如果指定了输出路径)."""
        # Always store last record for external retrieval
        self.last_prompt_record = record

        if not self.prompt_output_path:
            return
        os.makedirs(os.path.dirname(self.prompt_output_path), exist_ok=True)
        with open(self.prompt_output_path, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)

    def _build_great_text_inputs(self, rgb_img, instruction_text, object_name=None):
        """Generate GREAT text inputs from the configured prompt source.

        v3: InternVL model is cached between frames (INTERNVL_CACHE_MODEL=1 by default).
        """
        if self.prompt_source in ("internvl", "auto"):
            try:
                if self._internvl_cache_enabled:
                    self._ensure_internvl_loaded()
                elif self._prompt_generator is None:
                    self._prompt_generator = InternVLPromptGenerator(
                        model_path=self.prompt_model_path,
                        device=self.prompt_device,
                    )
                prompt = self._prompt_generator.generate(rgb_img, instruction_text, object_name or "object")

                # Build a viz-compatible record with model info
                record = prompt.to_json()
                # Add model metadata that viz_results.py expects
                model_name = os.path.basename(self.prompt_model_path) if self.prompt_model_path else "InternVL3_5-8B"
                record["model"] = model_name
                record["prompt_source"] = prompt.source

                self._save_prompt_record(record)

                # In non-cache mode, unload after each frame
                if not self._internvl_cache_enabled:
                    self._prompt_generator.unload()
                    self._prompt_generator = None

                print(f"GREAT prompt source: {prompt.source}")
                print(f"GREAT text_human: {prompt.text_human[0]}")
                print(f"GREAT text_object: {prompt.text_object[0]}")
                if prompt.graspable_parts:
                    print(f"GREAT graspable_parts: {prompt.graspable_parts}")
                return prompt.text_human, prompt.text_object
            except Exception as e:
                if self._prompt_generator is not None and not self._internvl_cache_enabled:
                    self._prompt_generator.unload()
                    self._prompt_generator = None
                print(f"InternVL prompt generation failed: {e}")
                if self.prompt_source == "internvl" and self.prompt_strict:
                    raise

        text_human, text_object = self._build_template_great_text_inputs(instruction_text, object_name)
        template_record = {
            "text_human": text_human,
            "text_object": text_object,
            "source": "template",
            "model_path": "",
            "raw_response": "",
            "object_contact_parts": [],
            "graspable_parts": [],
            "model": "template (no VLM)",
            "prompt_source": "template",
        }
        self._save_prompt_record(template_record)
        print("GREAT prompt source: template")
        print(f"GREAT text_human: {text_human[0]}")
        print(f"GREAT text_object: {text_object[0]}")
        return text_human, text_object
    
    def predict(self, rgb_img, point_cloud, instruction_text, object_name=None):
        """
        预测点云可供性热力图。
        Args:
            rgb_img: RGB 图像 (H, W, 3) numpy
            point_cloud: (N, 3) 点云坐标
            instruction_text: 自然语言指令（如 "pick up the cup"）
            object_name: 可选，物体名称（用于生成物体知识文本）
        Returns:
            heatmap: (N,) 每个点的可供性概率
        """
        try:
            # 先生成文本知识。若使用 InternVL，会在 GREAT 加载前完成并释放显存。
            text_human, text_object = self._build_great_text_inputs(
                rgb_img, instruction_text, object_name
            )

            if self.model is None and not self._great_load_attempted:
                self._load_great(self.model_path)
            if self.model is None:
                return self._mock_predict(point_cloud)

            # 预处理图像
            if isinstance(rgb_img, np.ndarray):
                rgb_img = Image.fromarray(rgb_img.astype(np.uint8))
            img_tensor = self.img_transform(rgb_img).unsqueeze(0).to(self.device)
            
            # 预处理点云（归一化）
            if isinstance(point_cloud, np.ndarray):
                pc = point_cloud.copy()
                # 去中心化 + 归一化（与 GREAT 训练一致）
                centroid = pc.mean(axis=0)
                pc = pc - centroid
                max_dist = np.sqrt((pc ** 2).sum(axis=1)).max()
                if max_dist > 0:
                    pc = pc / max_dist
                pc_tensor = torch.from_numpy(pc).float().T.unsqueeze(0).to(self.device)  # [B,3,N]
            
            # 模型推理
            with torch.no_grad():
                heatmap = self.model(img_tensor, pc_tensor, text_human, text_object)
            
            heatmap = heatmap.squeeze().float().cpu().numpy()
            return heatmap
            
        except Exception as e:
            print(f"GREAT 推理失败: {e}，回退到模拟输出")
            return self._mock_predict(point_cloud)
    
    def _mock_predict(self, point_cloud):
        """基于点云几何的启发式可供性预测（确定性，无随机噪声）。

        ⚠️ 学术诚信警告: 此函数为纯几何启发式，非 GREAT 深度学习推理。
        使用此函数的消融实验 'A组' 数据不能代表 'GREAT 模型性能'，
        仅代表几何启发式基线的性能。

        P1-M1: 使用统一的 heuristic_heatmap 模块 (method="simple" 保持向后兼容).
        """
        from data_utils.heuristic_heatmap import compute_heuristic_heatmap
        if isinstance(point_cloud, np.ndarray):
            pc = point_cloud.copy()
        else:
            N = 2048
            pc = np.random.randn(N, 3).astype(np.float32) * 0.1
            pc[:, 2] += 0.3
        N = len(pc)
        if N == 0:
            return np.array([], dtype=np.float32)
        # 使用 unified 模块 (method="simple" 保持与旧版 _mock_predict 兼容)
        hm = compute_heuristic_heatmap(pc, method="simple")
        # 归一化为概率分布 (保持旧版接口)
        s = hm.sum()
        if s > 1e-9:
            hm = hm / s
        return hm.astype(np.float32)

# 工厂函数
def create_affordance_predictor(model_type='great', **kwargs):
    """创建可供性预测器"""
    if model_type.lower() == 'great':
        return GreatPredictor(**kwargs)
    else:
        raise ValueError(f"未知模型类型: {model_type}")

# 示例用法
if __name__ == '__main__':
    predictor = create_affordance_predictor('great', model_path='models/great.pth')
    fake_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    fake_pc = np.random.rand(2048, 3).astype(np.float32)
    heatmap = predictor.predict(fake_img, fake_pc, "pick up the cup", "cup")
    print(f"热力图形状: {heatmap.shape}, 范围: [{heatmap.min():.3f}, {heatmap.max():.3f}]")
