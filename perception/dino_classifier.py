#!/usr/bin/env python3
"""
DINOv3 YCB 物体分类器 — 弥补 YOLO 对非COCO类别的检测盲区

原理:
  DINOv3 是自监督视觉特征提取器，能将语义相似的物体映射到相近的特征向量。
  YOLO 在 COCO 上训练，无法识别 large_clamp、foam_brick 等 YCB 特有类别。
  本模块利用 DINOv3 的强泛化特征，对 YOLO 检测到的 bbox 区域做"二次分类"：

  1. 从 YCB Video GT 标注帧为每类物体提取 DINOv3 特征 → 构建原型库 (gallery)
  2. 对 YOLO 检测到的未知/低置信度 bbox crop → 提取 DINOv3 特征
  3. 与原型库做余弦相似度匹配 → 输出最可能的 YCB 类别

与 InternVL 方案对比:
  - InternVL 8B: 需要 ~16GB 显存, ~9s/帧, 能力强但太重
  - DINOv3 ViT-B: 需要 ~0.5GB 显存, ~0.05s/帧, 对"长什么样的物体"敏感
  - DINOv3 不能替代 InternVL 的语义理解, 但非常适合"这个 crop 是哪种 YCB 物体"的分类

用法:
  # 1. 构建原型库 (只需运行一次, 需要网络下载 DINOv3 预训练权重 ~180MB)
  python perception/dino_classifier.py --build_gallery \
      --data_dir /root/multimodal_grasp/data/ycb_video \
      --gallery_path models/ycb_dino_gallery.npz

  # 2. 测试分类准确率
  python perception/dino_classifier.py --test \
      --gallery_path models/ycb_dino_gallery.npz \
      --data_dir /root/multimodal_grasp/data/ycb_video

集成到主管道 (在 run_ycb_video_pipeline.py 中):
  from perception.dino_classifier import DINOYCBClassifier
  dino_clf = DINOYCBClassifier(gallery_path='models/ycb_dino_gallery.npz')
  ...
  # 当 YOLO cls_name 无法映射时:
  result = dino_clf.classify_with_confidence(crop)
  if result['is_reliable']:
      ycb_model = result['cls_name']
"""

import os, sys, json, argparse, glob
from collections import defaultdict
import numpy as np
import cv2
import torch
import torchvision.transforms as T
from PIL import Image

# YCB Video 21 类
YCBV_CLASSES = {
    1: "002_master_chef_can", 2: "003_cracker_box", 3: "004_sugar_box",
    4: "005_tomato_soup_can", 5: "006_mustard_bottle", 6: "007_tuna_fish_can",
    7: "008_pudding_box", 8: "009_gelatin_box", 9: "010_potted_meat_can",
    10: "011_banana", 11: "019_pitcher_base", 12: "021_bleach_cleanser",
    13: "024_bowl", 14: "025_mug", 15: "035_power_drill",
    16: "036_wood_block", 17: "037_scissors", 18: "040_large_marker",
    19: "051_large_clamp", 20: "052_extra_large_clamp", 21: "061_foam_brick",
}

# DINOv3 预训练模型在 torch.hub 缓存中的路径
import torch as _torch
_DINOV3_REPO = os.path.join(_torch.hub.get_dir(), "facebookresearch_dinov3_main")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# 本地预训练权重路径 (DINOv3 ViT-S/16, 83MB)
_LOCAL_WEIGHTS = os.path.join(os.path.dirname(__file__), '..', 'models',
                               'dinov3_vits16_pretrain_lvd1689m-08c60483.pth')


class DINOYCBClassifier:
    """基于 DINOv3 特征匹配的 YCB 物体分类器.

    自包含实现 — 不依赖 feature_extractor.py, 直接通过 torch.hub 接口加载 DINOv3.
    """

    def __init__(self, gallery_path=None, model_name='dinov3_vits16', device='cuda'):
        self.device = device
        self.model_name = model_name
        self.model = None
        self.transform = None
        self.prototypes = {}        # {cls_id: np.ndarray (D,)} 每类平均特征
        self.gallery_features = {}  # {cls_id: np.ndarray (N, D)} 全部样本特征
        self.feature_dim = None

        if gallery_path and os.path.exists(gallery_path):
            self.load_gallery(gallery_path)

    # ── 加载 DINOv3 ─────────────────────────────────────────────
    def _ensure_model(self):
        if self.model is not None:
            return

        print(f"[DINO] 加载 {self.model_name}...")
        if not os.path.isdir(_DINOV3_REPO):
            hub_dir = _torch.hub.get_dir()
            raise FileNotFoundError(
                f"DINOv3 仓库未缓存! 请先运行: "
                f"cd {hub_dir} && git clone https://github.com/facebookresearch/dinov3"
            )

        if _DINOV3_REPO not in sys.path:
            sys.path.insert(0, _DINOV3_REPO)

        import hubconf

        # 优先使用本地预训练权重
        if os.path.exists(_LOCAL_WEIGHTS):
            print(f"[DINO] 使用本地权重: {_LOCAL_WEIGHTS}")
            model_fn = getattr(hubconf, self.model_name, None)
            if model_fn is None:
                raise ValueError(f"hubconf 中找不到 {self.model_name}, 可用: dinov3_vits16, dinov3_vitb16, ...")
            self.model = model_fn(pretrained=False)
            state_dict = torch.load(_LOCAL_WEIGHTS, map_location='cpu')
            self.model.load_state_dict(state_dict, strict=True)
        elif self.model_name in ('dinov3_vitb16', 'dinov3_vits16'):
            print(f"[DINO] 本地权重不存在, 尝试在线下载...")
            model_fn = getattr(hubconf, self.model_name)
            self.model = model_fn(pretrained=True)
        else:
            model_fn = getattr(hubconf, self.model_name)
            self.model = model_fn(pretrained=True)

        self.model.to(self.device)
        self.model.eval()

        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        # 测特征维度
        dummy = torch.randn(1, 3, 224, 224).to(self.device)
        with torch.no_grad():
            out = self.model(dummy)
        if isinstance(out, torch.Tensor):
            self.feature_dim = out.shape[-1]
        elif isinstance(out, dict):
            self.feature_dim = out.get('x_norm_clstoken', out[list(out.keys())[0]]).shape[-1]
        print(f"[DINO] 加载完成, 特征维度: {self.feature_dim}")

    # ── 特征提取 ────────────────────────────────────────────────
    def _extract_feature(self, rgb_crop):
        """提取单个 RGB crop 的全局特征向量 (CLS token, L2归一化).

        Args:
            rgb_crop: (H, W, 3) uint8 numpy array

        Returns:
            np.ndarray (D,) float32, L2-normalized
        """
        self._ensure_model()

        if isinstance(rgb_crop, np.ndarray):
            img = Image.fromarray(rgb_crop.astype(np.uint8))
        else:
            img = rgb_crop

        tensor = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(tensor)

        if isinstance(out, torch.Tensor):
            feat = out.squeeze(0)  # (D,)
        elif isinstance(out, dict):
            feat = out.get('x_norm_clstoken', out[list(out.keys())[0]]).squeeze(0)
        else:
            feat = out[0].squeeze(0)

        feat = feat.cpu().float().numpy()
        feat = feat / (np.linalg.norm(feat) + 1e-9)  # L2 归一化
        return feat.astype(np.float32)

    # ── 从 YCB Video 构建原型库 ───────────────────────────────
    def build_gallery(self, data_dir, max_per_class=20, save_path=None):
        self._ensure_model()

        from data_utils.ycb_gt_loader import YCBGTLoader
        gt_loader = YCBGTLoader()

        frames = _collect_gt_frames(data_dir)
        class_features = defaultdict(list)
        class_counts = defaultdict(int)

        for fi, frame in enumerate(frames):
            if all(class_counts[cid] >= max_per_class for cid in YCBV_CLASSES):
                break
            try:
                gt_data = gt_loader.load_frame(frame["prefix"])
                rgb = cv2.cvtColor(cv2.imread(frame["rgb_path"]), cv2.COLOR_BGR2RGB)
                for bbox_info in gt_data.get("bboxes", []):
                    cls_id = bbox_info.get("cls_id", 0)
                    if cls_id not in YCBV_CLASSES or class_counts[cls_id] >= max_per_class:
                        continue
                    x1, y1, x2, y2 = [int(v) for v in bbox_info["bbox"]]
                    if x2 <= x1 or y2 <= y1:
                        continue
                    crop = rgb[y1:y2, x1:x2, :]
                    if crop.size == 0:
                        continue
                    feat = self._extract_feature(crop)
                    class_features[cls_id].append(feat)
                    class_counts[cls_id] += 1
                if (fi + 1) % 20 == 0:
                    print(f"  [DINO gallery] {fi+1}/{len(frames)} 帧, "
                          f"各类样本: {dict(class_counts)}")
            except Exception as e:
                continue

        self.prototypes = {}
        self.gallery_features = {}
        for cls_id in YCBV_CLASSES:
            feats = class_features.get(cls_id, [])
            if feats:
                stacked = np.stack(feats, axis=0)
                self.gallery_features[cls_id] = stacked
                self.prototypes[cls_id] = stacked.mean(axis=0)
            else:
                print(f"  ⚠️ 类别 {cls_id} ({YCBV_CLASSES[cls_id]}) 无样本!")

        print(f"\n[DINO gallery] 构建完成: {len(self.prototypes)}/{len(YCBV_CLASSES)} 类")
        for cls_id in sorted(self.prototypes.keys()):
            n = len(self.gallery_features[cls_id])
            print(f"  class {cls_id:2d} {YCBV_CLASSES[cls_id]:30s} → {n} samples")

        if save_path:
            self.save_gallery(save_path)
        return self.prototypes

    # ── 持久化 ──────────────────────────────────────────────────
    def save_gallery(self, path):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        save_dict = {
            "model_name": self.model_name,
            "feature_dim": self.feature_dim,
            "class_ids": sorted(self.prototypes.keys()),
            "class_names": {int(c): YCBV_CLASSES.get(int(c), "") for c in self.prototypes},
        }
        for cls_id, proto in self.prototypes.items():
            save_dict[f"proto_{cls_id}"] = proto.astype(np.float32)
            save_dict[f"gallery_{cls_id}"] = self.gallery_features.get(
                cls_id, proto[None]).astype(np.float32)
        np.savez_compressed(path, **save_dict)
        print(f"[DINO gallery] 已保存到 {path}")

    def load_gallery(self, path):
        data = np.load(path, allow_pickle=True)
        self.model_name = str(data.get("model_name", "dinov3_vitb16"))
        self.feature_dim = int(data.get("feature_dim", 768))
        self.prototypes = {}
        self.gallery_features = {}
        for cls_id in data.get("class_ids", []):
            cls_id = int(cls_id)
            if f"proto_{cls_id}" in data:
                self.prototypes[cls_id] = data[f"proto_{cls_id}"]
            if f"gallery_{cls_id}" in data:
                self.gallery_features[cls_id] = data[f"gallery_{cls_id}"]
        print(f"[DINO gallery] 已加载 {len(self.prototypes)} 类原型 (dim={self.feature_dim})")

    # ── 核心: 分类 ──────────────────────────────────────────────
    def classify(self, rgb_crop, top_k=3):
        self._ensure_model()
        if not self.prototypes:
            return [{"cls_id": 0, "cls_name": "unknown", "similarity": 0.0,
                     "note": "gallery not loaded"}]

        query_feat = self._extract_feature(rgb_crop)
        results = []
        for cls_id, proto in self.prototypes.items():
            proto_norm = proto / (np.linalg.norm(proto) + 1e-9)
            sim = float(np.dot(query_feat, proto_norm))
            # 综合: 原型相似度 + gallery 样本 top-3 平均相似度
            if cls_id in self.gallery_features:
                gallery = self.gallery_features[cls_id]
                gallery_norm = gallery / (np.linalg.norm(gallery, axis=1, keepdims=True) + 1e-9)
                sims = np.dot(gallery_norm, query_feat)
                top_n = min(3, len(sims))
                top_sims = np.sort(sims)[-top_n:]
                sim = 0.4 * sim + 0.6 * float(top_sims.mean())
            results.append({
                "cls_id": int(cls_id),
                "cls_name": YCBV_CLASSES.get(int(cls_id), f"cls_{cls_id}"),
                "similarity": round(sim, 4),
            })
        results.sort(key=lambda x: -x["similarity"])
        return results[:top_k]

    def classify_with_confidence(self, rgb_crop, threshold=0.3):
        candidates = self.classify(rgb_crop, top_k=1)
        if not candidates:
            return {"cls_name": "unknown", "cls_id": 0, "confidence": 0.0,
                    "is_reliable": False}
        best = candidates[0]
        return {
            "cls_name": best["cls_name"],
            "cls_id": best["cls_id"],
            "confidence": best["similarity"],
            "is_reliable": best["similarity"] >= threshold,
        }

    def is_loaded(self):
        return len(self.prototypes) > 0


# ── 辅助函数 ────────────────────────────────────────────────────
def _collect_gt_frames(data_dir, max_frames=500, per_scene=5):
    frames = []
    for seq_dir in sorted(os.listdir(data_dir)):
        seq_path = os.path.join(data_dir, seq_dir)
        if not os.path.isdir(seq_path):
            continue
        color_files = sorted(glob.glob(os.path.join(seq_path, "*-color.jpg")))
        if not color_files:
            color_files = sorted(glob.glob(os.path.join(seq_path, "*-color.png")))
        n_in_seq = 0
        for rgb_path in color_files:
            basename = os.path.basename(rgb_path).replace("-color.jpg", "").replace("-color.png", "")
            prefix = os.path.join(seq_path, basename)
            has_label = os.path.isfile(f"{prefix}-label.png")
            has_box = os.path.isfile(f"{prefix}-box.txt")
            if not (has_label or has_box):
                continue
            frames.append({"rgb_path": rgb_path, "prefix": prefix,
                           "sequence": seq_dir})
            n_in_seq += 1
            if n_in_seq >= per_scene:
                break
        if len(frames) >= max_frames:
            break
    return frames


# ── 命令行 ──────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="DINOv3 YCB 物体分类器")
    p.add_argument("--build_gallery", action="store_true")
    p.add_argument("--test", action="store_true")
    p.add_argument("--data_dir", default="/root/multimodal_grasp/data/ycb_video")
    p.add_argument("--gallery_path", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max_per_class", type=int, default=20)
    p.add_argument("--test_frames", type=int, default=50)
    args = p.parse_args()

    if args.gallery_path is None:
        args.gallery_path = os.path.join(
            os.path.dirname(__file__), '..', 'models', 'ycb_dino_gallery.npz')

    classifier = DINOYCBClassifier(gallery_path=args.gallery_path,
                                    model_name='dinov3_vits16', device=args.device)

    if args.build_gallery:
        classifier.build_gallery(args.data_dir, max_per_class=args.max_per_class,
                                  save_path=args.gallery_path)

    if args.test:
        if not classifier.is_loaded():
            print("❌ 原型库未加载! 请先运行 --build_gallery")
            sys.exit(1)

        from data_utils.ycb_gt_loader import YCBGTLoader
        gt_loader = YCBGTLoader()
        frames = _collect_gt_frames(args.data_dir, max_frames=args.test_frames)

        correct = 0; total = 0
        per_class_correct = defaultdict(int)
        per_class_total = defaultdict(int)

        for fi, frame in enumerate(frames[:args.test_frames]):
            try:
                gt_data = gt_loader.load_frame(frame["prefix"])
                rgb = cv2.cvtColor(cv2.imread(frame["rgb_path"]), cv2.COLOR_BGR2RGB)
                for bbox_info in gt_data.get("bboxes", []):
                    gt_cls_id = bbox_info.get("cls_id", 0)
                    if gt_cls_id not in YCBV_CLASSES:
                        continue
                    x1, y1, x2, y2 = [int(v) for v in bbox_info["bbox"]]
                    if x2 <= x1 or y2 <= y1:
                        continue
                    crop = rgb[y1:y2, x1:x2, :]
                    if crop.size == 0:
                        continue
                    result = classifier.classify_with_confidence(crop)
                    total += 1
                    per_class_total[gt_cls_id] += 1
                    if result["cls_id"] == gt_cls_id:
                        correct += 1
                        per_class_correct[gt_cls_id] += 1
            except Exception as e:
                continue

        acc = correct / max(total, 1)
        print(f"\n{'='*50}")
        print(f"DINOv3 YCB 分类测试")
        print(f"{'='*50}")
        print(f"总样本: {total}, 正确: {correct}, 准确率: {acc:.2%}")
        print(f"\n逐类准确率:")
        for cls_id in sorted(per_class_total.keys()):
            c = per_class_correct.get(cls_id, 0)
            t = per_class_total[cls_id]
            name = YCBV_CLASSES.get(cls_id, f"cls_{cls_id}")
            bar = "█" * int(20 * c / max(t, 1))
            print(f"  {cls_id:2d} {name:30s} {c:2d}/{t:2d} ({c/max(t,1):.0%}) {bar}")


if __name__ == "__main__":
    main()
