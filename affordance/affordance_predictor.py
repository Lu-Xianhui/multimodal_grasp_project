import torch
import numpy as np
import sys
import os
import json
from abc import ABC, abstractmethod
from PIL import Image
from torchvision import transforms

try:
    from .internvl_prompt_generator import InternVLPromptGenerator
except ImportError:
    from internvl_prompt_generator import InternVLPromptGenerator

# 将 GREAT 代码路径加入 sys.path
_GREAT_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'GREAT_code', 'model')
if os.path.isdir(_GREAT_DIR):
    sys.path.insert(0, os.path.dirname(_GREAT_DIR))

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
    """GREAT 模型预测器（真实模型集成）"""
    def __init__(
        self,
        model_path,
        device='cuda',
        prompt_source=None,
        prompt_model_path=None,
        prompt_output_path=None,
        prompt_strict=None,
    ):
        self.device = device
        self.model = None
        self.model_path = model_path
        self._great_load_attempted = False
        self.prompt_source = (prompt_source or os.environ.get("GREAT_PROMPT_SOURCE") or "template").lower()
        self.prompt_model_path = prompt_model_path or os.environ.get("INTERNVL_MODEL_DIR")
        self.prompt_output_path = prompt_output_path
        self.prompt_strict = (
            bool(int(os.environ.get("GREAT_PROMPT_STRICT", "0")))
            if prompt_strict is None
            else bool(prompt_strict)
        )
        self._prompt_generator = None

        # InternVL is large. When it is explicitly requested, generate text first,
        # unload it, and only then load GREAT to keep 16 GB GPUs usable.
        if self.prompt_source != "internvl":
            self._load_great(model_path)
        
        # 图像预处理（与 GREAT 训练保持一致）
        self.img_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    
    def _load_great(self, model_path):
        """加载 GREAT 模型及其预训练权重"""
        self._great_load_attempted = True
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

    def _build_template_great_text_inputs(self, instruction_text, object_name=None):
        """Build text inputs that match GREAT's original shape contract.

        GREAT Text_Encoder splits text_human on commas and img_text_fusion has
        Linear(3, 24), so text_human must contain exactly three comma-separated
        phrases. text_object remains a single object-knowledge sentence.
        """
        obj = (object_name or "object").strip() or "object"
        instruction = (instruction_text or "interact with the object").replace(",", " ").strip()
        phrases = [
            f"a person wants to {instruction}",
            f"the {obj} affords this interaction",
            f"the graspable region of the {obj} is the functional part",
        ]
        text_human = [", ".join(phrases)]
        text_object = [f"the part of {obj} that can be grasped and interacted with"]
        if text_human[0].count(",") != 2:
            raise ValueError(f"text_human must split into exactly 3 phrases: {text_human[0]!r}")
        return text_human, text_object

    def _save_prompt_record(self, record):
        if not self.prompt_output_path:
            return
        os.makedirs(os.path.dirname(self.prompt_output_path), exist_ok=True)
        with open(self.prompt_output_path, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)

    def _build_great_text_inputs(self, rgb_img, instruction_text, object_name=None):
        """Generate GREAT text inputs from the configured prompt source."""
        if self.prompt_source in ("internvl", "auto"):
            try:
                if self._prompt_generator is None:
                    self._prompt_generator = InternVLPromptGenerator(
                        model_path=self.prompt_model_path,
                        device=self.device,
                    )
                prompt = self._prompt_generator.generate(rgb_img, instruction_text, object_name or "object")
                self._save_prompt_record(prompt.to_json())
                self._prompt_generator.unload()
                self._prompt_generator = None
                print(f"GREAT prompt source: {prompt.source}")
                print(f"GREAT text_human: {prompt.text_human[0]}")
                print(f"GREAT text_object: {prompt.text_object[0]}")
                return prompt.text_human, prompt.text_object
            except Exception as e:
                if self._prompt_generator is not None:
                    self._prompt_generator.unload()
                    self._prompt_generator = None
                print(f"InternVL prompt generation failed: {e}")
                if self.prompt_source == "internvl" and self.prompt_strict:
                    raise

        text_human, text_object = self._build_template_great_text_inputs(instruction_text, object_name)
        self._save_prompt_record({
            "text_human": text_human,
            "text_object": text_object,
            "source": "template",
            "model_path": "",
            "raw_response": "",
        })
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
        """模拟预测（用于测试）"""
        N = len(point_cloud) if isinstance(point_cloud, np.ndarray) else 2048
        heatmap = np.random.rand(N).astype(np.float32)
        heatmap = heatmap / heatmap.sum()  # 归一化
        return heatmap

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
