# P0-B: detection.py v3 — YOLO原始COCO名直传，下游由YCBClassMatcher统一映射
import cv2
import torch
from ultralytics import YOLO
import numpy as np

# ── P0-B: COCO_TO_YCB_HINT 已完全移除 ───────────────────────
# YOLO 原始 COCO 类别名直接传递给统一的 YCBClassMatcher 处理。
# 所有中间名映射已统一归入 ycb_class_matcher.UNIFIED_COCO_TO_YCB。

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
        # 优先使用本地 models/ 目录下的权重 (使用绝对路径防止 cwd 依赖)
        _here = os.path.dirname(os.path.abspath(__file__))
        _parent = os.path.dirname(_here)
        candidates = [
            os.path.join(_parent, 'models', model_name),
            os.path.join(_here, 'models', model_name),
            os.path.join(os.getcwd(), 'models', model_name),
            os.path.join(os.getcwd(), 'multimodal_grasping', 'models', model_name),
        ]
        resolved = None
        for c in candidates:
            if os.path.isfile(c):
                resolved = c
                break
        if resolved is not None:
            model_name = resolved
        self.model = YOLO(model_name)
        self.model.to(device)
        print(f"加载检测模型: {model_name}")
        # 缓存模型类别名
        self.class_names = self.model.names if hasattr(self.model, 'names') else {}
    
    def load_image(self, image_path):
        """加载 RGB 图像"""
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    
    def detect(self, rgb_img, conf_threshold=0.25):
        """
        执行物体检测，返回边界框列表。

        YOLO 原始 COCO 类别名直接传递给统一的 YCBClassMatcher 处理，
        不做任何中间名转换。

        Args:
            rgb_img: RGB 图像 (H, W, 3)
            conf_threshold: 置信度阈值（默认 0.25，比原 0.5 更低以提高召回）

        Returns:
            bboxes: list of dict, 每个 dict 包含 'bbox' (xyxy), 'conf', 'cls',
                    'cls_name', 'raw_coco_name', 'source'
        """
        results = self.model(rgb_img, conf=conf_threshold, device=self.device)
        bboxes = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                xyxy = box.xyxy.cpu().numpy()[0].astype(int)
                conf = float(box.conf.cpu().numpy()[0])
                cls = int(box.cls.cpu().numpy()[0])
                raw_name = self.class_names.get(cls, str(cls))
                cls_name = raw_name  # YOLO原始COCO名, 下游由YCBClassMatcher映射
                bboxes.append({
                    'bbox': xyxy,
                    'conf': conf,
                    'cls': cls,
                    'cls_name': cls_name,
                    'raw_coco_name': raw_name,
                    'source': 'yolo',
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
