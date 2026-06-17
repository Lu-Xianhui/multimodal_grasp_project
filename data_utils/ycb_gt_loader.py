#!/usr/bin/env python3
"""
YCB-Video Ground Truth 数据加载器 v1

读取 YCB-Video 数据集中的真实标注:
  - label.png: 语义分割标签 (每像素 class_id ∈ {0..21})
  - box.txt:   2D 包围盒 (每行: class_id x1 y1 x2 y2)
  - meta.mat:  元数据 (相机内参、6D位姿、物体类别列表)

用法:
    from data_utils.ycb_gt_loader import YCBGTLoader

    loader = YCBGTLoader()
    gt_data = loader.load_frame("data/ycb_video/0001/000042")

    # GT 分割 mask (per-class)
    for cls_id, mask in gt_data["masks"].items():
        print(f"  Class {cls_id} ({YCBV_CLASSES[cls_id]}): {mask.sum()} px")

    # GT 包围盒
    for bbox in gt_data["bboxes"]:
        print(f"  BBox: class={bbox['cls_id']}, xyxy={bbox['bbox']}")

    # GT 位姿 (相机坐标系下的 6D 位姿)
    for pose in gt_data["poses"]:
        print(f"  Pose: class={pose['cls_id']}, R={pose['R'].shape}, t={pose['t']}")
"""

import os, json
import numpy as np
import cv2

# YCB-Video class ID → object name (1-indexed, 0 = background)
YCBV_CLASSES = {
    1: "002_master_chef_can", 2: "003_cracker_box", 3: "004_sugar_box",
    4: "005_tomato_soup_can", 5: "006_mustard_bottle", 6: "007_tuna_fish_can",
    7: "008_pudding_box", 8: "009_gelatin_box", 9: "010_potted_meat_can",
    10: "011_banana", 11: "019_pitcher_base", 12: "021_bleach_cleanser",
    13: "024_bowl", 14: "025_mug", 15: "035_power_drill",
    16: "036_wood_block", 17: "037_scissors", 18: "040_large_marker",
    19: "051_large_clamp", 20: "052_extra_large_clamp", 21: "061_foam_brick",
}

# Friendly display names
YCBV_CLASS_NAMES = {
    1: "master_chef_can", 2: "cracker_box", 3: "sugar_box",
    4: "tomato_soup_can", 5: "mustard_bottle", 6: "tuna_fish_can",
    7: "pudding_box", 8: "gelatin_box", 9: "potted_meat_can",
    10: "banana", 11: "pitcher_base", 12: "bleach_cleanser",
    13: "bowl", 14: "mug", 15: "power_drill",
    16: "wood_block", 17: "scissors", 18: "large_marker",
    19: "large_clamp", 20: "extra_large_clamp", 21: "foam_brick",
}

# COCO-style color palette for visualization
CLASS_COLORS = {
    1: (255, 0, 0), 2: (0, 255, 0), 3: (0, 0, 255),
    4: (255, 255, 0), 5: (255, 0, 255), 6: (0, 255, 255),
    7: (128, 0, 0), 8: (0, 128, 0), 9: (0, 0, 128),
    10: (128, 128, 0), 11: (128, 0, 128), 12: (0, 128, 128),
    13: (255, 128, 0), 14: (255, 0, 128), 15: (128, 255, 0),
    16: (0, 255, 128), 17: (128, 0, 255), 18: (255, 128, 128),
    19: (128, 255, 128), 20: (128, 128, 255), 21: (192, 192, 192),
}


class YCBGTLoader:
    """YCB-Video Ground Truth 数据加载器."""

    def __init__(self, ycbv_classes: dict = None):
        self.classes = ycbv_classes or YCBV_CLASSES
        self.class_names = YCBV_CLASS_NAMES
        self.colors = CLASS_COLORS
        self._all_class_ids = sorted(self.classes.keys())

    # ── 公共 API ──────────────────────────────────────────────────

    def load_frame(self, frame_prefix: str) -> dict:
        """加载单帧的全部 GT 标注。

        Args:
            frame_prefix: 文件路径前缀 (不含扩展名), 如 "data/ycb_video/0001/000042"

        Returns:
            dict with keys:
                - "masks": dict[int, np.ndarray]  per-class binary mask {cls_id: (H,W) uint8}
                - "bboxes": list[dict]              GT 2D bboxes
                - "poses": list[dict]               GT 6D poses (if meta.mat available)
                - "camK": np.ndarray or None        camera intrinsic (3x3)
                - "depth_factor": float             depth scale factor
                - "class_ids_present": list[int]    which classes appear in this frame
                - "label_map": np.ndarray or None   raw label image (H,W) int
                - "rgb_path": str or None
                - "depth_path": str or None
        """
        result = {
            "masks": {},
            "bboxes": [],
            "poses": [],
            "camK": None,
            "depth_factor": 10000.0,
            "class_ids_present": [],
            "label_map": None,
            "rgb_path": None,
            "depth_path": None,
        }

        # 1. 读取语义分割标签
        label_path = f"{frame_prefix}-label.png"
        if os.path.isfile(label_path):
            label_map = cv2.imread(label_path, cv2.IMREAD_UNCHANGED)
            if label_map is not None:
                result["label_map"] = label_map
                present_ids = np.unique(label_map)
                for cls_id in present_ids:
                    cls_id = int(cls_id)
                    if cls_id == 0:
                        continue
                    mask = (label_map == cls_id).astype(np.uint8)
                    result["masks"][cls_id] = mask
                    if cls_id not in result["class_ids_present"]:
                        result["class_ids_present"].append(cls_id)

        # 2. 读取 2D 包围盒
        box_path = f"{frame_prefix}-box.txt"
        if os.path.isfile(box_path):
            result["bboxes"] = self._read_box_txt(box_path)

        # 3. 读取元数据 (.mat)
        meta_path = f"{frame_prefix}-meta.mat"
        if os.path.isfile(meta_path):
            meta = self._read_meta_mat(meta_path)
            result["camK"] = meta.get("camK")
            result["depth_factor"] = meta.get("depth_factor", 10000.0)
            result["poses"] = meta.get("poses", [])
            # 从 meta 获取 class_ids (比 label 更准, 因为 label 可能有标注错误)
            meta_ids = meta.get("class_ids", [])
            for cid in meta_ids:
                if cid not in result["class_ids_present"]:
                    result["class_ids_present"].append(cid)

        # 4. 自动检测 RGB/Depth 路径
        for ext in ["-color.jpg", "-color.png"]:
            p = f"{frame_prefix}{ext}"
            if os.path.isfile(p):
                result["rgb_path"] = p
                break
        for ext in ["-depth.png"]:
            p = f"{frame_prefix}{ext}"
            if os.path.isfile(p):
                result["depth_path"] = p
                break

        result["class_ids_present"] = sorted(set(result["class_ids_present"]))
        return result

    def get_gt_mask(self, frame_prefix: str, cls_id: int) -> np.ndarray | None:
        """获取指定 class_id 的 GT 分割 mask."""
        label_path = f"{frame_prefix}-label.png"
        if not os.path.isfile(label_path):
            return None
        label_map = cv2.imread(label_path, cv2.IMREAD_UNCHANGED)
        if label_map is None:
            return None
        return (label_map == cls_id).astype(np.uint8)

    def get_gt_bboxes(self, frame_prefix: str) -> list[dict]:
        """获取所有 GT 2D 包围盒."""
        box_path = f"{frame_prefix}-box.txt"
        if not os.path.isfile(box_path):
            return []
        return self._read_box_txt(box_path)

    def get_camera_intrinsic(self, frame_prefix: str) -> np.ndarray:
        """获取相机内参矩阵."""
        meta_path = f"{frame_prefix}-meta.mat"
        if not os.path.isfile(meta_path):
            return np.array([[525, 0, 319.5], [0, 525, 239.5], [0, 0, 1]], dtype=np.float32)
        meta = self._read_meta_mat(meta_path)
        K = meta.get("camK")
        if K is not None:
            return K
        return np.array([[525, 0, 319.5], [0, 525, 239.5], [0, 0, 1]], dtype=np.float32)

    # ── 对比工具 ──────────────────────────────────────────────────

    def compute_seg_iou(self, pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
        """计算分割 IoU (Intersection over Union)."""
        pred_bin = (pred_mask > 0).astype(np.uint8)
        gt_bin = (gt_mask > 0).astype(np.uint8)
        intersection = (pred_bin & gt_bin).sum()
        union = (pred_bin | gt_bin).sum()
        if union == 0:
            return 1.0  # 两者都为空 → 完美匹配
        return float(intersection) / float(union)

    def compute_det_iou(self, bbox_a: list, bbox_b: list) -> float:
        """计算检测框 IoU (两个 xyxy 格式)."""
        x1 = max(bbox_a[0], bbox_b[0])
        y1 = max(bbox_a[1], bbox_b[1])
        x2 = min(bbox_a[2], bbox_b[2])
        y2 = min(bbox_a[3], bbox_b[3])
        if x2 <= x1 or y2 <= y1:
            return 0.0
        inter = (x2 - x1) * (y2 - y1)
        area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
        area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
        return float(inter) / float(area_a + area_b - inter + 1e-9)

    def match_detections_to_gt(self, det_bboxes: list[dict], gt_bboxes: list[dict],
                               iou_thresh: float = 0.5) -> list[dict]:
        """将检测结果匹配到 GT 标注，返回带匹配信息的列表。

        Returns:
            list[dict]: 每个检测框, 附加 gt_match (匹配的GT) 和 iou 字段
        """
        matched = []
        gt_used = set()

        for det in det_bboxes:
            best_iou = 0.0
            best_gt = None
            best_gt_idx = -1
            for j, gt in enumerate(gt_bboxes):
                if j in gt_used:
                    continue
                iou = self.compute_det_iou(det["bbox"], gt["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt = gt
                    best_gt_idx = j
            det_copy = dict(det)
            det_copy["gt_iou"] = best_iou
            det_copy["gt_match"] = best_gt
            det_copy["is_tp"] = best_iou >= iou_thresh
            if best_gt_idx >= 0 and best_iou >= iou_thresh:
                gt_used.add(best_gt_idx)
            matched.append(det_copy)

        # 记录未匹配的 GT (false negatives)
        fn_gt = [gt for j, gt in enumerate(gt_bboxes) if j not in gt_used]

        return matched, fn_gt

    def build_comparison_report(self, frame_prefix: str,
                                 pred_masks: list[np.ndarray],
                                 pred_bboxes: list[dict],
                                 mask_labels: list[dict] = None) -> dict:
        """生成单帧的 GT vs Prediction 对比报告。

        Returns:
            dict with:
                - seg_ious: dict[cls_id, iou]
                - det_ious: dict[cls_id, iou]
                - matched_dets: list
                - unmatched_gt: list
                - summary: dict with mIoU, mAP-style metrics
        """
        gt_data = self.load_frame(frame_prefix)
        report = {
            "frame": os.path.basename(frame_prefix),
            "class_ids_gt": gt_data["class_ids_present"],
            "seg_ious": {},
            "det_ious": {},
            "matched_dets": [],
            "unmatched_gt": [],
            "summary": {},
        }

        # 分割 IoU
        all_seg_ious = []
        for cls_id in gt_data["class_ids_present"]:
            if cls_id not in gt_data["masks"]:
                continue
            gt_mask = gt_data["masks"][cls_id]
            # 找对应的 pred mask (通过 cls_name 映射)
            pred_mask = self._find_pred_mask_for_class(
                cls_id, pred_masks, mask_labels or [], gt_data
            )
            if pred_mask is not None:
                iou = self.compute_seg_iou(pred_mask, gt_mask)
                report["seg_ious"][str(cls_id)] = iou
                all_seg_ious.append(iou)

        if all_seg_ious:
            report["summary"]["seg_mIoU"] = float(np.mean(all_seg_ious))

        # 检测 IoU
        matched_dets, fn_gt = self.match_detections_to_gt(
            pred_bboxes, gt_data["bboxes"]
        )
        report["matched_dets"] = matched_dets
        report["unmatched_gt"] = fn_gt

        tp = sum(1 for d in matched_dets if d.get("is_tp"))
        report["summary"]["det_precision"] = tp / max(len(matched_dets), 1)
        report["summary"]["det_recall"] = tp / max(len(gt_data["bboxes"]), 1)
        report["summary"]["n_pred"] = len(pred_bboxes)
        report["summary"]["n_gt"] = len(gt_data["bboxes"])
        report["summary"]["n_tp"] = tp
        report["summary"]["n_fn"] = len(fn_gt)

        return report

    def _find_pred_mask_for_class(self, cls_id: int, pred_masks: list,
                                   mask_labels: list, gt_data: dict) -> np.ndarray | None:
        """根据 GT class_id 查找对应的预测 mask."""
        gt_name = self.classes.get(cls_id, "").replace("_", " ")
        gt_short = self.class_names.get(cls_id, "")

        for i, mask in enumerate(pred_masks):
            if mask is None or mask.max() == 0:
                continue
            label_info = mask_labels[i] if i < len(mask_labels) else {}
            cls_name = label_info.get("cls_name", "")
            # 匹配: YOLO 可能输出 "cracker_box" 或 "box"
            if gt_short in cls_name or cls_name in gt_short:
                return mask
            # 也尝试用 COCO 映射反向匹配
            if gt_short in ["cracker_box", "sugar_box", "gelatin_box", "pudding_box"] and "box" in cls_name:
                return mask
            if gt_short in ["mustard_bottle", "bleach_cleanser"] and "bottle" in cls_name:
                return mask
            if gt_short == "mug" and ("cup" in cls_name or "mug" in cls_name):
                return mask
        # 回退: 返回第一个有效 mask
        for mask in pred_masks:
            if mask is not None and mask.max() > 0:
                return mask
        return None

    # ── 可视化工具 ──────────────────────────────────────────────────

    def draw_gt_seg_overlay(self, rgb_bgr: np.ndarray, frame_prefix: str = None,
                            label_map: np.ndarray = None, alpha: float = 0.5) -> np.ndarray:
        """在 RGB 图像上叠加 GT 分割彩色 overlay."""
        if label_map is None and frame_prefix is not None:
            label_path = f"{frame_prefix}-label.png"
            if os.path.isfile(label_path):
                label_map = cv2.imread(label_path, cv2.IMREAD_UNCHANGED)
        if label_map is None:
            return rgb_bgr.copy()

        overlay = rgb_bgr.copy().astype(np.float32)
        present_ids = np.unique(label_map)
        for cls_id in present_ids:
            cls_id = int(cls_id)
            if cls_id == 0:
                continue
            color = self.colors.get(cls_id, (128, 128, 128))
            mask_bool = (label_map == cls_id)
            overlay[mask_bool] = overlay[mask_bool] * (1 - alpha) + np.array(color, dtype=np.float32) * alpha
            # 画轮廓
            mask_uint8 = mask_bool.astype(np.uint8)
            contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, color, 2)
        return np.clip(overlay, 0, 255).astype(np.uint8)

    def draw_gt_bboxes(self, rgb_bgr: np.ndarray, bboxes: list[dict] = None,
                       frame_prefix: str = None) -> np.ndarray:
        """在 RGB 图像上绘制 GT 包围盒 (红色)."""
        out = rgb_bgr.copy()
        if bboxes is None and frame_prefix is not None:
            bboxes = self.get_gt_bboxes(frame_prefix)
        if not bboxes:
            return out
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox["bbox"]
            cls_id = bbox.get("cls_id", 0)
            cls_name = self.class_names.get(cls_id, f"cls_{cls_id}")
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(out, f"GT:{cls_name}", (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        return out

    # ── 内部实现 ──────────────────────────────────────────────────

    def _read_box_txt(self, box_path: str) -> list[dict]:
        """解析 box.txt 文件。

        格式: 每行 "object_name x1 y1 x2 y2"
        例如: "002_master_chef_can 193.69 228.74 311.61 418.57"
        """
        bboxes = []
        # 建立 name -> cls_id 反向映射
        name_to_id = {}
        for cid, cname in self.classes.items():
            name_to_id[cname] = cid
            # 同时支持短名
            short = cname.replace("_", " ")
            name_to_id[short] = cid

        with open(box_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                # 第一列: 物体名称 (如 "002_master_chef_can")
                obj_name = parts[0]
                cls_id = name_to_id.get(obj_name, 0)
                # 如果名字不匹配, 尝试从数字前缀提取
                if cls_id == 0:
                    try:
                        cls_id = int(obj_name.split('_')[0])
                    except (ValueError, IndexError):
                        pass
                x1, y1, x2, y2 = [int(round(float(v))) for v in parts[1:5]]
                bboxes.append({
                    "cls_id": cls_id,
                    "cls_name": self.classes.get(cls_id, obj_name),
                    "bbox": [x1, y1, x2, y2],
                    "source": "gt",
                })
        return bboxes

    def _read_meta_mat(self, meta_path: str) -> dict:
        """解析 meta.mat 文件。

        YCB-Video meta.mat 实际格式 (实测):
          - intrinsic_matrix: (3,3) 相机内参 (fx≈1067, 不是525!)
          - factor_depth: 深度缩放因子 (通常 10000)
          - poses: (3, 4, N) 物体在相机坐标系下的位姿 [R|t]
          - cls_indexes: (N, 1) 物体类别 ID (uint8)
          - rotation_translation_matrix: (3,4) 单独RT矩阵
          - center: (N, 2) 物体投影中心
        """
        try:
            import scipy.io as sio
            meta = sio.loadmat(meta_path)
        except Exception:
            return {}

        result = {}

        # 相机内参: meta.mat 中使用 intrinsic_matrix
        if 'intrinsic_matrix' in meta:
            K_raw = np.array(meta['intrinsic_matrix'], dtype=np.float64)
            result["camK"] = np.array(K_raw, dtype=np.float32)
        elif 'K' in meta:
            result["camK"] = np.array(meta['K'], dtype=np.float32)

        # 深度因子
        result["depth_factor"] = float(np.array(meta.get('factor_depth', [[10000]])).flat[0])

        # 物体位姿: poses (3, 4, N) → 每个物体的 [R(3,3) | t(3,1)]
        poses_raw = meta.get('poses')
        cls_indexes_raw = meta.get('cls_indexes')

        result["poses"] = []
        result["class_ids"] = []

        if poses_raw is not None and cls_indexes_raw is not None:
            poses_raw = np.array(poses_raw, dtype=np.float64)
            cls_indexes_raw = np.array(cls_indexes_raw, dtype=np.uint8).flatten()

            # poses 形状: (3, 4, N) — 最后一维是物体数
            if poses_raw.ndim == 3:
                n_objs = poses_raw.shape[2]
            elif poses_raw.ndim == 2:
                # 单物体情况: (3, 4) → reshape 为 (3,4,1)
                poses_raw = poses_raw.reshape(3, 4, 1)
                n_objs = 1
            else:
                n_objs = 0

            for i in range(n_objs):
                pose_mat = poses_raw[:, :, i]  # (3, 4) — 行=坐标轴, 列=[R_col0, R_col1, R_col2, t]
                R = pose_mat[:, :3].copy()   # (3,3)
                t = pose_mat[:, 3].copy()     # (3,)
                cls_id = int(cls_indexes_raw[i]) if i < len(cls_indexes_raw) else 0
                result["poses"].append({
                    "cls_id": cls_id,
                    "cls_name": self.classes.get(cls_id, f"cls_{cls_id}"),
                    "R": R.astype(np.float32),
                    "t": t.astype(np.float32),
                })
                if cls_id > 0 and cls_id not in result["class_ids"]:
                    result["class_ids"].append(cls_id)

        # 如果 poses 不可用，尝试 rotation_translation_matrix (单个物体的情况)
        if not result["poses"] and 'rotation_translation_matrix' in meta:
            rt = np.array(meta['rotation_translation_matrix'], dtype=np.float64)
            if rt.shape == (3, 4):
                if cls_indexes_raw is not None and len(cls_indexes_raw) > 0:
                    cls_id = int(cls_indexes_raw[0])
                else:
                    cls_id = 0
                result["poses"].append({
                    "cls_id": cls_id,
                    "cls_name": self.classes.get(cls_id, f"cls_{cls_id}"),
                    "R": rt[:, :3].astype(np.float32),
                    "t": rt[:, 3].astype(np.float32),
                })
                if cls_id > 0 and cls_id not in result["class_ids"]:
                    result["class_ids"].append(cls_id)

        return result

    def get_object_mesh_points(self, cls_id: int, models_dir: str = None) -> np.ndarray | None:
        """获取 YCB 物体的 3D mesh 点云 (从 .xyz 或者 .obj 采样).

        Args:
            cls_id: YCB class ID (1-21)
            models_dir: YCB_Video/models/ 目录路径（会自动探测）

        Returns:
            (N, 3) float32 点云, 在物体自身坐标系中
        """
        if models_dir is None:
            # 自动探测
            candidates = [
                os.path.join(os.path.dirname(__file__), '..', '..', '..', 'YCB_Video', 'models'),
                os.path.join(os.path.dirname(__file__), '..', '..', 'YCB_Video', 'models'),
            ]
            try:
                from data_utils.path_resolver import resolve
                candidates.append(resolve.ycb_models_dir())
            except Exception:
                pass
            for c in candidates:
                if os.path.isdir(c):
                    models_dir = c
                    break
        if models_dir is None:
            return None

        obj_name = self.classes.get(cls_id)
        if obj_name is None:
            return None

        # 优先使用 .xyz 文件 (已经采样好的点)
        xyz_path = os.path.join(models_dir, obj_name, "points.xyz")
        if os.path.isfile(xyz_path):
            pts = np.loadtxt(xyz_path, dtype=np.float32)
            if pts.ndim == 2 and pts.shape[1] >= 3:
                return pts[:, :3]

        # 回退: 从 .obj 采样点
        obj_path = os.path.join(models_dir, obj_name, "textured_simple.obj")
        if not os.path.isfile(obj_path):
            obj_path = os.path.join(models_dir, obj_name, "textured.obj")
        if os.path.isfile(obj_path):
            return self._sample_obj_points(obj_path, num_points=2048)

        return None

    def _sample_obj_points(self, obj_path: str, num_points: int = 2048) -> np.ndarray | None:
        """从 .obj 文件均匀采样点."""
        try:
            import open3d as o3d
            mesh = o3d.io.read_triangle_mesh(obj_path)
            if len(mesh.vertices) == 0:
                return None
            pcd = mesh.sample_points_uniformly(number_of_points=num_points)
            return np.asarray(pcd.points, dtype=np.float32)
        except Exception:
            pass
        # 纯 Python 回退: 简单读取顶点
        vertices = []
        with open(obj_path, 'r') as f:
            for line in f:
                if line.startswith('v '):
                    parts = line.strip().split()
                    vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
        if not vertices:
            return None
        verts = np.array(vertices, dtype=np.float32)
        if len(verts) <= num_points:
            return verts
        idx = np.random.choice(len(verts), num_points, replace=False)
        return verts[idx]


# ── 命令行测试 ──────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    loader = YCBGTLoader()
    # 测试: 查找 data/ycb_video 下的任意帧
    data_dir = "/root/multimodal_grasp/data/ycb_video"
    if os.path.isdir(data_dir):
        # 查找第一个有 label.png 的帧
        for seq in sorted(os.listdir(data_dir)):
            seq_dir = os.path.join(data_dir, seq)
            if not os.path.isdir(seq_dir):
                continue
            for fname in sorted(os.listdir(seq_dir)):
                if fname.endswith("-label.png"):
                    prefix = os.path.join(seq_dir, fname.replace("-label.png", ""))
                    gt = loader.load_frame(prefix)
                    print(f"帧: {prefix}")
                    print(f"  class_ids: {gt['class_ids_present']}")
                    print(f"  masks: {list(gt['masks'].keys())}")
                    for cls_id, mask in gt["masks"].items():
                        print(f"    class {cls_id} ({loader.classes[cls_id]}): {mask.sum()} px")
                    print(f"  bboxes: {len(gt['bboxes'])}")
                    for b in gt["bboxes"]:
                        print(f"    {b['cls_name']}: {b['bbox']}")
                    print(f"  poses: {len(gt['poses'])}")
                    for p in gt["poses"]:
                        print(f"    {p['cls_name']}: t={p['t'].round(3)}")
                    if gt["camK"] is not None:
                        print(f"  camK:\n{gt['camK']}")
                    print()
                    sys.exit(0)
    print("未找到 YCB-Video 数据.")
