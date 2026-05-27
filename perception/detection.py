import cv2
import torch
from ultralytics import YOLO
import numpy as np

class ObjectDetector:
    """物体检测器，支持 YOLO26（或 YOLOv8）"""
    def __init__(self, model_name='yolo26m.pt', device='cuda'):
        """
        初始化检测器。
        Args:
            model_name: 模型权重文件名或路径
            device: 'cuda' 或 'cpu'
        """
        import os
        self.device = device
        # 优先使用本地 models/ 目录下的权重
        local_path = os.path.join('multimodal_grasping', 'models', model_name)
        if os.path.exists(local_path):
            model_name = local_path
        elif os.path.exists(os.path.join('models', model_name)):
            model_name = os.path.join('models', model_name)
        self.model = YOLO(model_name)
        self.model.to(device)
        print(f"加载检测模型: {model_name}")
    
    def load_image(self, image_path):
        """加载 RGB 图像"""
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    
    def detect(self, rgb_img, conf_threshold=0.5):
        """
        执行物体检测，返回边界框列表。
        Returns:
            bboxes: list of dict, 每个 dict 包含 'bbox' (xyxy), 'conf', 'cls', 'cls_name'
        """
        results = self.model(rgb_img, conf=conf_threshold, device=self.device)
        bboxes = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                xyxy = box.xyxy.cpu().numpy()[0].astype(int)
                conf = box.conf.cpu().numpy()[0]
                cls = int(box.cls.cpu().numpy()[0])
                cls_name = self.model.names[cls] if hasattr(self.model, 'names') else str(cls)
                bboxes.append({
                    'bbox': xyxy,
                    'conf': conf,
                    'cls': cls,
                    'cls_name': cls_name
                })
        return bboxes
    
    def draw_bboxes(self, rgb_img, bboxes):
        """在图像上绘制边界框（用于可视化）"""
        img = rgb_img.copy()
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox['bbox']
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{bbox['cls_name']} {bbox['conf']:.2f}"
            cv2.putText(img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
        return img

# 示例用法
if __name__ == '__main__':
    detector = ObjectDetector('yolo26s.pt', device='cpu')
    fake_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    bboxes = detector.detect(fake_img)
    print(f"检测到 {len(bboxes)} 个物体")
    for bbox in bboxes:
        print(f"  {bbox['cls_name']}: {bbox['bbox']}")