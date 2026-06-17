#!/usr/bin/env python3
"""
管道输出 GT 对比可视化 & 好结果筛选器 (v1)
==========================================

自动扫描管道输出目录中的所有帧，对每帧：
  1. 加载 YOLO bbox / SAM mask / GT label
  2. 计算 bbox IoU (YOLO vs GT) 和 mask IoU (SAM vs GT)
  3. 生成对比图:
     - YOLO bbox vs GT bbox 叠加图 (标注 IoU)
     - SAM mask vs GT mask 双色叠加图 (标注 IoU)
  4. 按 IoU 排序，将好结果 (IoU > 阈值) 挑出到 good_results/
  5. 生成汇总 JSON (per-frame IoU, 全局统计)

用法:
  python viz_pipeline_integration.py \
      --input_dir /root/multimodal_grasp/results/ycb_video \
      --output_dir /root/multimodal_grasp/results/ycb_video/gt_comparison \
      --min_iou 0.3

输出结构:
  {output_dir}/
    ├── good_results/           ← IoU > min_iou 的好结果
    │   ├── scene_001_0001/
    │   │   ├── bbox_comparison.png
    │   │   ├── mask_comparison.png
    │   │   └── summary.json
    │   └── ...
    ├── all_results/            ← 全部结果 (含低 IoU)
    │   └── ...
    ├── ranking.json            ← 按 IoU 排序的排名
    └── summary.json            ← 全局统计
"""

import argparse, json, os, sys, glob
import numpy as np, cv2
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_utils.ycb_gt_loader import YCBGTLoader, YCBV_CLASSES
from viz_results import _draw_bbox, _draw_legend, _resize_panel, _add_title
from viz_gt_comparison import _draw_bbox_dual, _draw_seg_dual, _compute_iou, _compute_bbox_iou

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    def tqdm(iterable, **kw):
        return iterable

PANEL_SIZE = 480

# ── 颜色 ────────────────────────────────────────────────────────
COLOR_GT   = (0, 0, 255)    # 红色: GT
COLOR_YOLO = (200, 100, 0)   # 蓝色: YOLO
COLOR_SAM  = (180, 105, 255) # 粉色: SAM
COLOR_OVERLAP = (255, 0, 255) # 紫色: 重叠

# ── 帧发现 ──────────────────────────────────────────────────────
def discover_frame_dirs(input_dir: str) -> list[dict]:
    """扫描 input_dir 下所有包含 rgb.png 的子目录."""
    frames = []
    input_path = Path(input_dir)
    if not input_path.is_dir():
        print(f"❌ 输入目录不存在: {input_dir}")
        return frames

    for subdir in sorted(input_path.iterdir()):
        if not subdir.is_dir():
            continue
        rgb_path = subdir / "rgb.png"
        if not rgb_path.exists():
            continue
        frames.append({
            "name": subdir.name,
            "path": str(subdir),
            "rgb": str(rgb_path),
        })
    return frames


def load_frame_data(frame_dir: str, gt_loader: YCBGTLoader):
    """加载一帧的所有相关数据.

    Returns:
        dict with keys: rgb_bgr, bboxes, masks, mask_labels, gt_data, internvl_text
        或 None (加载失败)
    """
    fd = Path(frame_dir)
    try:
        # RGB
        rgb_path = fd / "rgb.png"
        if not rgb_path.exists():
            return None
        rgb_bgr = cv2.imread(str(rgb_path))
        if rgb_bgr is None:
            return None

        # bboxes
        bboxes = []
        bbox_path = fd / "bboxes.json"
        if bbox_path.exists():
            with open(bbox_path) as f:
                bboxes = json.load(f)

        # masks
        masks = []
        masks_path = fd / "masks.npy"
        mask_path = fd / "mask.npy"
        if masks_path.exists():
            masks_data = np.load(str(masks_path))
            if masks_data.ndim == 3:
                masks = [masks_data[i].astype(np.uint8) for i in range(masks_data.shape[0])]
            elif masks_data.ndim == 2:
                masks = [masks_data.astype(np.uint8)]
        elif mask_path.exists():
            m = np.load(str(mask_path))
            if m is not None and m.max() > 0:
                masks = [m.astype(np.uint8)]

        # mask_labels
        mask_labels = []
        ml_path = fd / "mask_labels.json"
        if ml_path.exists():
            with open(ml_path) as f:
                mask_labels = json.load(f)

        # GT data
        gt_data = {}
        gt_path = fd / "gt_data.json"
        if gt_path.exists():
            with open(gt_path) as f:
                gt_data = json.load(f)

        # internvl_text
        internvl_text = {}
        text_path = fd / "internvl_text.json"
        if text_path.exists():
            with open(text_path) as f:
                internvl_text = json.load(f)

        return {
            "rgb_bgr": rgb_bgr,
            "bboxes": bboxes,
            "masks": masks,
            "mask_labels": mask_labels,
            "gt_data": gt_data,
            "internvl_text": internvl_text,
        }
    except Exception as e:
        print(f"  ⚠️ 加载 {frame_dir} 失败: {e}")
        return None


def compute_per_frame_metrics(data: dict) -> list[dict]:
    """计算单帧内每个检测物体的 YOLO vs GT / SAM vs GT IoU.

    Returns:
        [{object_index, yolo_cls, gt_cls, bbox_iou, mask_iou, is_good}, ...]
    """
    results = []
    bboxes = data.get("bboxes", [])
    masks = data.get("masks", [])
    gt_data = data.get("gt_data", {})

    gt_bboxes = gt_data.get("bboxes", [])
    if not bboxes or not gt_bboxes:
        return results

    for i, bbox_item in enumerate(bboxes):
        yolo_bbox = bbox_item.get("bbox", [0, 0, 0, 0])
        yolo_cls = bbox_item.get("cls_name", "unknown")

        # 找最佳匹配的 GT bbox
        best_bbox_iou = 0.0
        best_gt_idx = -1
        for j, gt_item in enumerate(gt_bboxes):
            gt_bbox = gt_item.get("bbox", [0, 0, 0, 0])
            if len(gt_bbox) < 4:
                continue
            iou = _compute_bbox_iou(yolo_bbox, gt_bbox)
            if iou > best_bbox_iou:
                best_bbox_iou = iou
                best_gt_idx = j

        gt_cls = ""
        if best_gt_idx >= 0 and best_gt_idx < len(gt_bboxes):
            gt_cls = gt_bboxes[best_gt_idx].get("cls_name", "")

        # mask IoU
        mask_iou = 0.0
        if i < len(masks) and masks[i] is not None:
            pred_mask = masks[i]
            # 尝试从 label 文件加载 GT mask
            label_path = Path(data.get("_frame_dir", "")) / ".." / "label.png"
            # 简化: 使用 GT bbox 作为近似 mask
            if best_gt_idx >= 0:
                gt_bbox = gt_bboxes[best_gt_idx].get("bbox", [0, 0, 0, 0])
                H, W = pred_mask.shape[:2]
                gt_mask_approx = np.zeros((H, W), dtype=np.uint8)
                x1, y1, x2, y2 = [int(v) for v in gt_bbox]
                if x2 > x1 and y2 > y1:
                    gt_mask_approx[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = 1
                mask_iou = _compute_iou(pred_mask > 0, gt_mask_approx > 0)

        results.append({
            "object_index": i,
            "yolo_cls": yolo_cls,
            "gt_cls": gt_cls,
            "bbox_iou": round(best_bbox_iou, 4),
            "mask_iou": round(mask_iou, 4),
            "is_good": best_bbox_iou > 0.3 or mask_iou > 0.3,
            "best_gt_idx": best_gt_idx,
        })

    return results


def render_bbox_comparison(rgb_bgr, bboxes, gt_data, frame_name: str) -> np.ndarray:
    """生成 YOLO bbox vs GT bbox 对比叠加图."""
    out = rgb_bgr.copy()

    # 绘制 GT bboxes (红色)
    for gt_item in gt_data.get("bboxes", []):
        gt_bbox = gt_item.get("bbox", [0, 0, 0, 0])
        if len(gt_bbox) < 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in gt_bbox]
        cv2.rectangle(out, (x1, y1), (x2, y2), COLOR_GT, 2)
        label = f"GT: {gt_item.get('cls_name', '?')}"
        cv2.putText(out, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_GT, 1)

    # 绘制 YOLO bboxes (蓝色) + IoU 标注
    for bbox_item in bboxes:
        yolo_bbox = bbox_item.get("bbox", [0, 0, 0, 0])
        if len(yolo_bbox) < 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in yolo_bbox]
        cv2.rectangle(out, (x1, y1), (x2, y2), COLOR_YOLO, 2)

        # 计算与最佳 GT 的 IoU
        best_iou = 0.0
        for gt_item in gt_data.get("bboxes", []):
            gt_bbox = gt_item.get("bbox", [0, 0, 0, 0])
            if len(gt_bbox) >= 4:
                best_iou = max(best_iou, _compute_bbox_iou(yolo_bbox, gt_bbox))

        label = f"YOLO: {bbox_item.get('cls_name', '?')} IoU={best_iou:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 2)
        cv2.rectangle(out, (x1, y2), (x1 + tw + 6, y2 + th + 8), COLOR_YOLO, -1)
        cv2.putText(out, label, (x1 + 3, y2 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

    # 图例
    legend_items = [
        ("GT (Ground Truth)", COLOR_GT),
        ("YOLO Detection", COLOR_YOLO),
    ]
    _draw_legend(out, legend_items, x=8, y_start=out.shape[0] - 50)

    # 标题
    title_bar = np.full((28, out.shape[1], 3), 240, dtype=np.uint8)
    cv2.putText(title_bar, f"Bbox Comparison: {frame_name}", (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 50), 2)
    return np.vstack([title_bar, out])


def render_mask_comparison(rgb_bgr, masks, mask_labels, gt_data, frame_name: str) -> np.ndarray:
    """生成 SAM mask vs GT mask 双色对比叠加图.

    GT区域=红色, SAM区域=蓝色, 重叠=紫色
    """
    H, W = rgb_bgr.shape[:2]
    out = rgb_bgr.copy().astype(np.float32)

    # GT mask (从 GT bboxes 近似)
    gt_mask = np.zeros((H, W), dtype=np.uint8)
    for gt_item in gt_data.get("bboxes", []):
        gt_bbox = gt_item.get("bbox", [0, 0, 0, 0])
        if len(gt_bbox) >= 4:
            x1, y1, x2, y2 = [int(v) for v in gt_bbox]
            if x2 > x1 and y2 > y1:
                gt_mask[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = 1

    # SAM mask (合并所有检测)
    sam_mask = np.zeros((H, W), dtype=np.uint8)
    for m in (masks or []):
        if m is not None and m.max() > 0:
            sam_mask = np.maximum(sam_mask, (m > 0).astype(np.uint8))

    # 双色叠加
    alpha = 0.45
    gt_bool = gt_mask > 0
    sam_bool = sam_mask > 0
    overlap = gt_bool & sam_bool
    gt_only = gt_bool & ~sam_bool
    sam_only = sam_bool & ~gt_bool

    out[overlap] = out[overlap] * (1 - alpha) + np.array([255, 0, 255], dtype=np.float32) * alpha  # 紫色=重叠
    out[gt_only] = out[gt_only] * (1 - alpha) + np.array([0, 0, 255], dtype=np.float32) * alpha    # 红色=仅GT
    out[sam_only] = out[sam_only] * (1 - alpha) + np.array([255, 0, 0], dtype=np.float32) * alpha  # 蓝色=仅SAM

    out = np.clip(out, 0, 255).astype(np.uint8)

    # IoU 标注
    iou_val = _compute_iou(sam_mask, gt_mask)
    cv2.putText(out, f"Mask IoU = {iou_val:.3f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # 图例
    legend_items = [
        ("GT only (Red)", (0, 0, 255)),
        ("SAM only (Blue)", (255, 0, 0)),
        ("Overlap (Purple)", (255, 0, 255)),
    ]
    _draw_legend(out, legend_items, x=8, y_start=out.shape[0] - 65)

    # 标题
    title_bar = np.full((28, out.shape[1], 3), 240, dtype=np.uint8)
    cv2.putText(title_bar, f"Mask Comparison: {frame_name}  |  IoU={iou_val:.3f}",
                (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 50), 2)
    return np.vstack([title_bar, out])


def main():
    p = argparse.ArgumentParser(
        description="GT 对比可视化 & 好结果筛选器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input_dir", required=True,
                   help="管道输出目录 (包含各帧子目录)")
    p.add_argument("--output_dir", default=None,
                   help="对比图输出目录 (默认: input_dir/gt_comparison)")
    p.add_argument("--min_iou", type=float, default=0.3,
                   help="筛选好结果的最低 IoU 阈值 (默认 0.3)")
    p.add_argument("--n_top", type=int, default=20,
                   help="最多展示前 N 个好结果 (默认 20)")
    p.add_argument("--no_progress", action="store_true")
    args = p.parse_args()

    output_dir = args.output_dir or os.path.join(args.input_dir, "gt_comparison")
    good_dir = os.path.join(output_dir, "good_results")
    all_dir = os.path.join(output_dir, "all_results")
    os.makedirs(good_dir, exist_ok=True)
    os.makedirs(all_dir, exist_ok=True)

    # 发现帧
    frames = discover_frame_dirs(args.input_dir)
    print(f"发现 {len(frames)} 帧")

    if not frames:
        print("❌ 未找到任何帧数据!")
        sys.exit(1)

    # GT 加载器
    gt_loader = YCBGTLoader()

    all_metrics = []
    show_progress = HAS_TQDM and not args.no_progress

    pbar = tqdm(frames, desc="GT对比", unit="帧", ncols=100) if show_progress else frames

    for fi, frame_info in enumerate(pbar):
        frame_dir = frame_info["path"]
        frame_name = frame_info["name"]

        data = load_frame_data(frame_dir, gt_loader)
        if data is None:
            continue

        data["_frame_dir"] = frame_dir

        # 计算指标
        metrics = compute_per_frame_metrics(data)
        if not metrics:
            continue

        best_bbox_iou = max(m.get("bbox_iou", 0) for m in metrics)
        best_mask_iou = max(m.get("mask_iou", 0) for m in metrics)
        is_good = best_bbox_iou >= args.min_iou or best_mask_iou >= args.min_iou

        all_metrics.append({
            "frame_name": frame_name,
            "frame_dir": frame_dir,
            "best_bbox_iou": best_bbox_iou,
            "best_mask_iou": best_mask_iou,
            "is_good": is_good,
            "per_object": metrics,
        })

        # 目标保存目录
        save_dir = good_dir if is_good else all_dir
        frame_save = os.path.join(save_dir, frame_name)
        os.makedirs(frame_save, exist_ok=True)

        # 生成对比图
        try:
            # bbox 对比
            bbox_img = render_bbox_comparison(
                data["rgb_bgr"], data["bboxes"], data["gt_data"], frame_name)
            cv2.imwrite(os.path.join(frame_save, "bbox_comparison.png"), bbox_img)

            # mask 对比
            mask_img = render_mask_comparison(
                data["rgb_bgr"], data["masks"], data["mask_labels"],
                data["gt_data"], frame_name)
            cv2.imwrite(os.path.join(frame_save, "mask_comparison.png"), mask_img)

            # 保存指标
            with open(os.path.join(frame_save, "metrics.json"), "w") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)

            # 复制 internvl_text (如果有)
            text_src = os.path.join(frame_dir, "internvl_text.json")
            if os.path.exists(text_src):
                import shutil
                shutil.copy2(text_src, os.path.join(frame_save, "internvl_text.json"))

        except Exception as e:
            if show_progress:
                tqdm.write(f"  ⚠️ 生成 {frame_name} 对比图失败: {e}")

        if show_progress:
            icon = "✅" if is_good else "  "
            pbar.set_postfix_str(f"{icon} {frame_name[:30]} IoU={best_bbox_iou:.2f}")

    # ── 汇总 ──
    n_total = len(all_metrics)
    n_good = sum(1 for m in all_metrics if m["is_good"])
    bbox_ious = [m["best_bbox_iou"] for m in all_metrics]
    mask_ious = [m["best_mask_iou"] for m in all_metrics]

    # 按 bbox IoU 排序
    ranked = sorted(all_metrics, key=lambda m: m["best_bbox_iou"], reverse=True)

    summary = {
        "input_dir": args.input_dir,
        "output_dir": output_dir,
        "min_iou_threshold": args.min_iou,
        "n_total_frames": n_total,
        "n_good_frames": n_good,
        "good_rate": round(n_good / max(n_total, 1), 3),
        "bbox_iou_mean": round(float(np.mean(bbox_ious)), 4) if bbox_ious else 0,
        "bbox_iou_median": round(float(np.median(bbox_ious)), 4) if bbox_ious else 0,
        "bbox_iou_max": round(float(np.max(bbox_ious)), 4) if bbox_ious else 0,
        "mask_iou_mean": round(float(np.mean(mask_ious)), 4) if mask_ious else 0,
        "mask_iou_median": round(float(np.median(mask_ious)), 4) if mask_ious else 0,
        "mask_iou_max": round(float(np.max(mask_ious)), 4) if mask_ious else 0,
        "top_good": [
            {"frame": m["frame_name"], "bbox_iou": m["best_bbox_iou"], "mask_iou": m["best_mask_iou"]}
            for m in ranked[:args.n_top]
        ],
    }

    # 保存排名
    ranking = [
        {"rank": i + 1, "frame": m["frame_name"], "bbox_iou": m["best_bbox_iou"],
         "mask_iou": m["best_mask_iou"], "is_good": m["is_good"]}
        for i, m in enumerate(ranked)
    ]
    with open(os.path.join(output_dir, "ranking.json"), "w") as f:
        json.dump(ranking, f, ensure_ascii=False, indent=2)

    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ── 终端输出 ──
    print(f"\n{'='*60}")
    print(f"  📊 GT 对比可视化完成")
    print(f"  总帧数: {n_total} | 好结果: {n_good} ({summary['good_rate']:.1%})")
    print(f"  Bbox IoU: mean={summary['bbox_iou_mean']:.3f} "
          f"median={summary['bbox_iou_median']:.3f} max={summary['bbox_iou_max']:.3f}")
    print(f"  Mask IoU: mean={summary['mask_iou_mean']:.3f} "
          f"median={summary['mask_iou_median']:.3f} max={summary['mask_iou_max']:.3f}")
    print(f"  好结果目录: {good_dir}/ ({n_good} 帧)")
    print(f"  全部结果:   {all_dir}/ ({n_total} 帧)")
    print(f"  排名文件:   {output_dir}/ranking.json")
    print(f"  汇总文件:   {output_dir}/summary.json")
    print(f"{'='*60}")

    if n_good > 0:
        print(f"\n  🏆 Top 10 好结果:")
        for r in ranked[:10]:
            icon = "✅" if r["is_good"] else "  "
            print(f"    {icon} {r['frame_name']:40s} bbox_IoU={r['best_bbox_iou']:.3f}  "
                  f"mask_IoU={r['best_mask_iou']:.3f}")


if __name__ == "__main__":
    main()
