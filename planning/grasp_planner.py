import numpy as np
import torch
import sys
import os
from abc import ABC, abstractmethod

def _find_graspgen_dir():
    """Find GraspGen without depending on a non-ASCII path on Linux bundles."""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    candidates = [
        os.environ.get('GRASPGEN_DIR'),
        os.path.join(root, 'pretrained', 'GraspGen-main'),
        os.path.join(root, '各预训练模型', 'GraspGen-main'),
    ]
    for candidate in candidates:
        if candidate and os.path.isdir(candidate):
            return candidate
    return None


_GRASPGEN_DIR = _find_graspgen_dir()
if _GRASPGEN_DIR:
    sys.path.insert(0, _GRASPGEN_DIR)

class GraspPlanner(ABC):
    """抓取规划器抽象基类"""
    @abstractmethod
    def plan(self, point_cloud, affordance_heatmap=None):
        """
        根据点云和可供性热力图生成抓取位姿。
        Args:
            point_cloud: (N, 3) 点云坐标
            affordance_heatmap: (N,) 可选，每个点的可供性概率
        Returns:
            grasp_pose: dict, 包含 'position' (3,), 'orientation' (4, quat), 'score' (float)
        """
        pass

class GraspGenPlanner(GraspPlanner):
    """GraspGen（扩散模型）规划器"""
    def __init__(self, model_path, device='cuda'):
        self.device = device
        self.model = None
        self.client = None
        self.model_path = model_path
        self.server_host = os.environ.get("GRASPGEN_SERVER_HOST")
        self.server_port = int(os.environ.get("GRASPGEN_SERVER_PORT", "5556"))
        self._load_graspgen(model_path)
    
    def _load_graspgen(self, model_path):
        """加载 GraspGen 模型"""
        if self.server_host:
            try:
                from grasp_gen.serving.zmq_client import GraspGenClient
                self.client = GraspGenClient(
                    host=self.server_host,
                    port=self.server_port,
                    timeout_ms=int(os.environ.get("GRASPGEN_TIMEOUT_MS", "120000")),
                )
                metadata = self.client.get_metadata()
                print(f"GraspGen ZMQ server 已连接: {metadata}")
                return
            except Exception as e:
                print(f"连接 GraspGen ZMQ server 失败: {e}")
                if os.environ.get("GRASPGEN_REQUIRE_REAL", "0") == "1":
                    raise
                self.client = None

        try:
            from grasp_gen.models.generator import GraspGenGenerator
            from omegaconf import OmegaConf
            import yaml
            
            # 查找默认配置文件
            config_dir = os.path.join(_GRASPGEN_DIR, 'config', 'grippers')
            config_path = os.path.join(config_dir, 'franka_panda.yaml')
            
            if os.path.exists(config_path):
                cfg = OmegaConf.load(config_path)
                if model_path and os.path.exists(model_path):
                    self.model = GraspGenGenerator.from_config(cfg)
                    checkpoint = torch.load(model_path, map_location=self.device)
                    self.model.load_state_dict(checkpoint, strict=False)
                    self.model.to(self.device)
                    self.model.eval()
                    print(f"GraspGen 模型加载成功: {model_path}")
                else:
                    print(f"GraspGen 权重文件不存在 ({model_path})，使用随机初始化")
                    self.model = GraspGenGenerator.from_config(cfg).to(self.device)
                    self.model.eval()
            else:
                raise FileNotFoundError(f"配置文件不存在: {config_path}")
        except Exception as e:
            print(f"加载 GraspGen 失败: {e}，回退到模拟模式")
            self.model = None
    
    def plan(self, point_cloud, affordance_heatmap=None):
        """
        生成抓取位姿。支持热力图引导的加权采样。
        """
        if self.client is not None:
            return self._plan_with_server(point_cloud, affordance_heatmap)

        if self.model is None:
            return self._mock_plan(point_cloud, affordance_heatmap)
        
        try:
            # 加权采样（根据热力图）
            if affordance_heatmap is not None and isinstance(affordance_heatmap, np.ndarray):
                pc_sampled = self._weighted_sampling(point_cloud, affordance_heatmap)
            else:
                pc_sampled = point_cloud
            
            # 转换为 tensor
            if isinstance(pc_sampled, np.ndarray):
                points_tensor = torch.from_numpy(pc_sampled).float().unsqueeze(0).to(self.device)
            
            # GraspGen 期望的输入格式
            data = {
                'points': points_tensor,
                'xyz': points_tensor,
            }
            
            with torch.no_grad():
                outputs, _, _ = self.model.infer(data, return_metrics=False)
            
            grasps = outputs.get('grasps_pred', None)
            if grasps is None:
                return self._mock_plan(point_cloud, affordance_heatmap)
            
            # grasps_pred 是 4x4 变换矩阵列表，需要提取位置和姿态
            if isinstance(grasps, torch.Tensor):
                grasps = grasps.cpu().numpy()
            
            # 取第一个抓取（最高置信度）
            best_grasp = grasps[0] if len(grasps.shape) > 2 else grasps
            
            # 从 4x4 齐次变换矩阵提取位置和四元数
            position = best_grasp[:3, 3] if best_grasp.shape == (4, 4) else best_grasp[:3]
            
            # 从旋转矩阵计算四元数（简化：使用单位四元数）
            from scipy.spatial.transform import Rotation
            if best_grasp.shape == (4, 4):
                rot = Rotation.from_matrix(best_grasp[:3, :3])
                orientation = rot.as_quat()  # [x, y, z, w]
            else:
                orientation = np.array([0, 0, 0, 1])
            
            score = float(outputs.get('confidence', [[1.0]])[0][0]) if 'confidence' in outputs else 1.0
            
            return {
                'position': position.astype(np.float64),
                'orientation': orientation.astype(np.float64),
                'score': float(score)
            }
            
        except Exception as e:
            print(f"GraspGen 推理失败: {e}，回退到模拟输出")
            if os.environ.get("GRASPGEN_REQUIRE_REAL", "0") == "1":
                raise
            return self._mock_plan(point_cloud, affordance_heatmap)

    def _plan_with_server(self, point_cloud, affordance_heatmap=None):
        """Generate grasps through the standalone GraspGen ZMQ server."""
        try:
            pc = np.asarray(point_cloud, dtype=np.float32)
            if os.environ.get("GRASPGEN_WEIGHTED_SAMPLE", "0") == "1" and isinstance(affordance_heatmap, np.ndarray):
                pc = self._weighted_sampling(pc, affordance_heatmap, sample_num=min(2048, len(pc))).astype(np.float32)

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

            best_idx = int(np.argmax(confidences)) if len(confidences) else 0
            best_grasp = grasps[best_idx]
            position = best_grasp[:3, 3] if best_grasp.shape == (4, 4) else best_grasp[:3]
            from scipy.spatial.transform import Rotation
            if best_grasp.shape == (4, 4):
                orientation = Rotation.from_matrix(best_grasp[:3, :3]).as_quat()
            else:
                orientation = np.array([0, 0, 0, 1], dtype=np.float64)
            score = float(confidences[best_idx]) if len(confidences) else 1.0

            out_dir = os.environ.get("OUTPUT_DIR")
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
                np.save(os.path.join(out_dir, "graspgen_grasps.npy"), grasps)
                np.save(os.path.join(out_dir, "graspgen_confidences.npy"), confidences)

            return {
                'position': position.astype(np.float64),
                'orientation': orientation.astype(np.float64),
                'score': score,
                'source': 'graspgen_zmq',
            }
        except Exception as e:
            print(f"GraspGen ZMQ 推理失败: {e}")
            if os.environ.get("GRASPGEN_REQUIRE_REAL", "0") == "1":
                raise
            return self._mock_plan(point_cloud, affordance_heatmap)
    
    def _mock_plan(self, point_cloud, affordance_heatmap=None):
        """模拟抓取规划：在点云中心上方生成抓取位姿"""
        if isinstance(point_cloud, np.ndarray):
            centroid = point_cloud.mean(axis=0)
        else:
            centroid = np.array([0.5, 0, 0.65])
        
        if affordance_heatmap is not None and isinstance(point_cloud, np.ndarray):
            # 根据热力图找到最佳抓取点
            best_idx = np.argmax(affordance_heatmap)
            grasp_point = point_cloud[best_idx]
        else:
            grasp_point = centroid
        
        position = grasp_point.copy()
        position[2] += 0.02  # 略高于物体
        orientation = np.array([0, 0, 0, 1])  # 四元数 (x, y, z, w)
        score = 0.85
        
        return {
            'position': position,
            'orientation': orientation,
            'score': score,
            'source': 'mock',
        }
    
    def _weighted_sampling(self, point_cloud, heatmap, sample_num=1024):
        """根据热力图加权采样点云"""
        heatmap = np.maximum(heatmap, 1e-6)
        prob = heatmap / heatmap.sum()
        sample_num = min(sample_num, len(point_cloud))
        idx = np.random.choice(len(point_cloud), size=sample_num, p=prob, replace=True)
        return point_cloud[idx]

class ContactGraspNetPlanner(GraspPlanner):
    """Contact‑GraspNet 规划器（备选）"""
    def __init__(self, model_path, device='cuda'):
        self.device = device
        self.model = None
        self._load_contact_graspnet(model_path)
    
    def _load_contact_graspnet(self, model_path):
        print(f"Contact‑GraspNet 权重路径: {model_path}（尚未集成）")
        self.model = None
    
    def plan(self, point_cloud, affordance_heatmap=None):
        if affordance_heatmap is not None and isinstance(point_cloud, np.ndarray):
            point_cloud = self._weighted_sampling(point_cloud, affordance_heatmap)
        
        if isinstance(point_cloud, np.ndarray):
            centroid = point_cloud.mean(axis=0)
        else:
            centroid = np.array([0.5, 0, 0.65])
        
        position = centroid.copy()
        position[2] += 0.02
        orientation = np.array([0, 0, 0, 1])
        
        return {
            'position': position,
            'orientation': orientation,
            'score': 0.80
        }
    
    def _weighted_sampling(self, point_cloud, heatmap, sample_num=1024):
        heatmap = np.maximum(heatmap, 1e-6)
        prob = heatmap / heatmap.sum()
        sample_num = min(sample_num, len(point_cloud))
        idx = np.random.choice(len(point_cloud), size=sample_num, p=prob, replace=True)
        return point_cloud[idx]

# 工厂函数
def create_grasp_planner(planner_type='graspgen', **kwargs):
    """创建抓取规划器"""
    if planner_type.lower() == 'graspgen':
        return GraspGenPlanner(**kwargs)
    elif planner_type.lower() == 'contact_graspnet':
        return ContactGraspNetPlanner(**kwargs)
    else:
        raise ValueError(f"未知规划器类型: {planner_type}")

# 示例用法
if __name__ == '__main__':
    planner = create_grasp_planner('graspgen', model_path='models/graspgen.pth')
    fake_pc = np.random.rand(2048, 3).astype(np.float32)
    fake_heatmap = np.random.rand(2048).astype(np.float32)
    grasp = planner.plan(fake_pc, fake_heatmap)
    print(f"抓取位姿: 位置 {grasp['position']}, 分数 {grasp['score']:.3f}")
