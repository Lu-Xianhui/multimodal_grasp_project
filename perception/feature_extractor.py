import torch
import numpy as np
from PIL import Image
import torchvision.transforms as T

class DINOv3Extractor:
    """DINOv3 视觉特征提取器"""
    def __init__(self, model_name='dinov3_vitl14', device='cuda'):
        """
        加载 DINOv3 模型。
        Args:
            model_name: 'dinov3_vitb14', 'dinov3_vitl14', 'dinov3_vitg14' 等
            device: 'cuda' 或 'cpu'
        """
        self.device = device
        self.model = self._load_dinov3(model_name)
        self.transform = self._get_transform()
    
    def _load_dinov3(self, model_name):
        """通过 torch.hub 加载 DINOv3 模型"""
        try:
            model = torch.hub.load('facebookresearch/dinov3', model_name)
            model.to(self.device)
            model.eval()
            print(f"DINOv3 模型 {model_name} 加载成功")
            return model
        except Exception as e:
            print(f"加载 DINOv3 失败: {e}，使用模拟模型")
            class MockDINOv3(torch.nn.Module):
                def forward(self, x):
                    B, C, H, W = x.shape
                    return torch.rand(B, 1024).to(x.device), torch.rand(B, 256, H//14, W//14).to(x.device)
            return MockDINOv3().to(self.device)
    
    def _get_transform(self):
        """DINOv3 的预处理转换"""
        return T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    
    def extract_global_feature(self, rgb_img):
        """
        提取全局图像特征（CLS token）。
        Args:
            rgb_img: PIL Image 或 numpy 数组 (H, W, 3)
        Returns:
            global_feat: (D,) 或 (B, D) 特征向量
        """
        if isinstance(rgb_img, np.ndarray):
            rgb_img = Image.fromarray(rgb_img.astype(np.uint8))
        input_tensor = self.transform(rgb_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(input_tensor)
            # DINOv3 返回字典或元组，这里假设返回两个值：全局特征和 patch 特征
            if isinstance(outputs, dict):
                global_feat = outputs['x_norm_clstoken']
            elif isinstance(outputs, tuple):
                global_feat = outputs[0]
            else:
                global_feat = outputs
        return global_feat.squeeze().cpu().numpy()
    
    def extract_patch_features(self, rgb_img):
        """
        提取密集 patch 特征（可用于对应像素级任务）。
        Args:
            rgb_img: PIL Image 或 numpy 数组 (H, W, 3)
        Returns:
            patch_feat: (H//14, W//14, D) 特征图
        """
        if isinstance(rgb_img, np.ndarray):
            rgb_img = Image.fromarray(rgb_img.astype(np.uint8))
        input_tensor = self.transform(rgb_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(input_tensor)
            if isinstance(outputs, dict):
                patch_feat = outputs['x_norm_patchtokens']
            elif isinstance(outputs, tuple):
                patch_feat = outputs[1]  # 假设第二个是 patch 特征
            else:
                patch_feat = outputs
        # 调整形状为 (H_patch, W_patch, D)
        B, N, D = patch_feat.shape
        H_patch = int(N ** 0.5)  # 假设为方形网格
        W_patch = H_patch
        patch_feat = patch_feat.reshape(B, H_patch, W_patch, D).squeeze().cpu().numpy()
        return patch_feat

# 示例用法
if __name__ == '__main__':
    extractor = DINOv3Extractor('dinov3_vitb14', device='cpu')
    fake_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    global_feat = extractor.extract_global_feature(fake_img)
    print(f"全局特征维度: {global_feat.shape}")
    patch_feat = extractor.extract_patch_features(fake_img)
    print(f"Patch 特征形状: {patch_feat.shape}")