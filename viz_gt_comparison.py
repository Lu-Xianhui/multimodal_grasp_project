#!/usr/bin/env python3
"""
GT vs Model 对比可视化生成器 v1

为每个物体生成GT对比图:
  - 分割对比: GT label vs SAM mask (并排 + IoU)
  - 检测对比: GT bbox vs YOLO bbox (叠加 + IoU)
  - 综合报告: 两行四列对比网格

用法:
  python viz_gt_comparison.py --output_dir ./results/ycb_video --n_samples 20
"""

import argparse, json, os, sys, io
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from viz_results import _resize_panel, _add_title, _draw_bbox, _render_table

# ── 常量 ─────────────────────────────────────────────────────────
PANEL_SIZE = 480
FONT_FACE = cv2.FONT_HERSHEY_SIMPLEX
SOURCE_COLORS = {
    "gt": (0, 0, 255),      # 红色: GT
    "yolo": (200, 100, 0),   # 蓝色: YOLO
    "sam": (180, 105, 255),  # 粉色: SAM
}
DEFAULT_COLOR = (150, 150, 150)


def _draw_bbox_dual(img_bgr, bbox, label="object", source="yolo", conf=None):
    """绘制检测框 (支持 GT/YOLO 分色)."""
    out = img_bgr.copy()
    x1, y1, x2, y2 = [int(v) for v in bbox]
    color = SOURCE_COLORS.get(source, DEFAULT_COLOR)
    cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
    text = f"[{source.upper()}] {label}"
    if conf is not None and conf > 0:
        text += f" {conf:.2f}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 2)
    cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(out, text, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    return out


def _draw_seg_dual(rgb_bgr, gt_mask, pred_mask, alpha=0.45):
    """绘制 GT+SAM 双分割对比叠加."""
    H, W = rgb_bgr.shape[:2]
    out = rgb_bgr.copy().astype(np.float32)

    # GT overlay: 红色区域
    if gt_mask is not None and gt_mask.max() > 0:
        gt_bool = gt_mask.astype(bool)
        out[gt_bool] = out[gt_bool] * (1 - alpha) + np.array([0, 0, 255], dtype=np.float32) * alpha
        contours, _ = cv2.findContours(gt_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (0, 0, 255), 2)

    # Pred overlay: 蓝色区域 (半透明, 仅显示与GT不重叠部分)
    if pred_mask is not None and pred_mask.max() > 0:
        pred_bool = pred_mask.astype(bool)
        # 重叠区域显示为紫色
        if gt_mask is not None and gt_mask.max() > 0:
            overlap = pred_bool & gt_mask.astype(bool)
            pred_only = pred_bool & ~gt_mask.astype(bool)
            out[overlap] = out[overlap] * (1 - alpha) + np.array([255, 0, 255], dtype=np.float32) * alpha
            out[pred_only] = out[pred_only] * (1 - alpha) + np.array([255, 0, 0], dtype=np.float32) * alpha
        else:
            out[pred_bool] = out[pred_bool] * (1 - alpha) + np.array([255, 0, 0], dtype=np.float32) * alpha
        contours, _ = cv2.findContours(pred_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (255, 0, 0), 1)

    return np.clip(out, 0, 255).astype(np.uint8)


def _compute_iou(mask_a, mask_b):
    """计算两个二值mask的IoU."""
    a = (mask_a > 0).astype(np.uint8)
    b = (mask_b > 0).astype(np.uint8)
    inter = (a & b).sum()
    union = (a | b).sum()
    return float(inter) / float(union) if union > 0 else 1.0


def _compute_bbox_iou(bbox_a, bbox_b):
    """计算两个xyxy bbox的IoU."""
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


def _render_3d_pointcloud_gt(pc, heatmap, gt_pc=None, title="3D PC + Heatmap"):
    """渲染 3D 点云 + 热力图, 可选叠加 GT mesh 点云."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    fig = plt.figure(figsize=(6, 6), dpi=100)
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=25, azim=-60)

    valid = np.isfinite(pc).all(axis=1) & (pc[:, 2] > 1e-6)
    if not valid.any():
        plt.close(fig)
        return np.full((PANEL_SIZE, PANEL_SIZE, 3), 240, dtype=np.uint8)

    pc_v = pc[valid]
    hm_v = heatmap[valid] if len(heatmap) == len(pc) else np.ones(len(pc_v))

    # 中心化
    centroid = pc_v.mean(axis=0)
    pc_centered = pc_v - centroid
    max_extent = np.abs(pc_centered).max()
    scale = 1.0 / max_extent if max_extent > 1e-6 else 1.0
    pc_scaled = pc_centered * scale

    # 热力图颜色
    vmin = float(np.percentile(hm_v, 1))
    vmax = float(np.percentile(hm_v, 99))
    if vmax - vmin < 1e-9:
        vmin, vmax = float(hm_v.min()), float(hm_v.max())
    if vmax - vmin < 1e-9:
        mu, sigma = float(hm_v.mean()), float(hm_v.std()) + 1e-9
        vmin, vmax = mu - 2*sigma, mu + 2*sigma
    hm_clipped = np.clip(hm_v, vmin, vmax)
    hm_n = (hm_clipped - vmin) / (vmax - vmin + 1e-9)
    colors = cm.jet(hm_n)

    ax.scatter(pc_scaled[:, 0], pc_scaled[:, 1], pc_scaled[:, 2],
               c=colors, s=6, alpha=0.7, marker='o', edgecolors='none', label='Pred PC')

    # GT mesh 点云 (黑色半透明)
    if gt_pc is not None and len(gt_pc) > 0:
        gt_valid = np.isfinite(gt_pc).all(axis=1)
        if gt_valid.any():
            gt_v = gt_pc[gt_valid]
            gt_centered = gt_v - centroid
            gt_scaled = gt_centered * scale
            ax.scatter(gt_scaled[:, 0], gt_scaled[:, 1], gt_scaled[:, 2],
                       c='gray', s=3, alpha=0.3, marker='o', edgecolors='none', label='GT Mesh')

    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_zlim(-1.2, 1.2)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title(title, fontsize=9)
    ax.legend(loc='upper right', fontsize=7)

    sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, shrink=0.5, label='affordance')

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    buf.seek(0)
    data = buf.read()
    if len(data) == 0:
        return np.full((PANEL_SIZE, PANEL_SIZE, 3), 240, dtype=np.uint8)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return np.full((PANEL_SIZE, PANEL_SIZE, 3), 240, dtype=np.uint8)
    return img


def render_gt_comparison(frame_dir, output_path, gt_data=None):
    """生成单帧 GT vs Model 对比报告。

    Panels:
      1. RGB 原图
      2. GT 分割 label (彩色)
      3. SAM 分割 overlay
      4. GT+SAM 双分割对比
      5. YOLO 检测 + bbox
      6. GT 检测 bbox
      7. GT+YOLO 双bbox叠加
      8. 3D点云 + GT mesh对比 (如可用)
      9. 综合指标表格
    """
    rgb_path = os.path.join(frame_dir, "rgb.png")
    gt_seg_path = os.path.join(frame_dir, "gt_seg_overlay.png")
    gt_bbox_path = os.path.join(frame_dir, "gt_bbox_overlay.png")
    pc_path = os.path.join(frame_dir, "point_cloud.npy")
    hm_path = os.path.join(frame_dir, "heatmap.npy")
    mask_path = os.path.join(frame_dir, "mask.npy")
    bbox_path = os.path.join(frame_dir, "bboxes.json")
    gt_json_path = os.path.join(frame_dir, "gt_data.json")

    rgb_bgr = cv2.imread(rgb_path)
    if rgb_bgr is None:
        return None
    H_orig, W_orig = rgb_bgr.shape[:2]

    # 加载数据
    pc = np.load(pc_path) if os.path.isfile(pc_path) else None
    hm = np.load(hm_path).reshape(-1) if os.path.isfile(hm_path) else None
    mask = np.load(mask_path) if os.path.isfile(mask_path) else None
    if mask is not None and mask.max() == 0:
        mask = None

    bboxes = []
    if os.path.isfile(bbox_path):
        with open(bbox_path) as f:
            bboxes = json.load(f)

    if gt_data is None and os.path.isfile(gt_json_path):
        with open(gt_json_path) as f:
            gt_data = json.load(f)

    gt_masks = gt_data.get("masks", {}) if gt_data else {}
    gt_bboxes = gt_data.get("bboxes", []) if gt_data else []
    gt_poses = gt_data.get("poses", []) if gt_data else []
    
    # 提前初始化对比变量 (避免 UnboundLocalError)
    seg_iou = None
    best_det_iou = 0.0

    # ── 生成面板 ──
    panels = {}

    # Panel 1: RGB
    p1 = _resize_panel(rgb_bgr)
    p1 = _add_title(p1, "1. RGB Input")
    panels['rgb'] = p1

    # Panel 2: GT Label (彩色 segmentation)
    if os.path.isfile(gt_seg_path):
        p2 = cv2.imread(gt_seg_path)
        p2 = _resize_panel(p2)
    else:
        p2 = rgb_bgr.copy()
        cv2.putText(p2, "GT Label N/A", (W_orig//2-80, H_orig//2),
                    FONT_FACE, 0.8, (100, 100, 255), 2)
        p2 = _resize_panel(p2)
    p2 = _add_title(p2, "2. GT Segmentation")
    panels['gt_seg'] = p2

    # Panel 3: SAM Overlay
    if mask is not None:
        p3 = rgb_bgr.copy().astype(np.float32)
        mask_bool = mask.astype(bool)
        p3[mask_bool] = p3[mask_bool] * 0.45 + np.array([180, 105, 255], dtype=np.float32) * 0.55
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(p3, contours, -1, (255, 255, 255), 2)
        p3 = np.clip(p3, 0, 255).astype(np.uint8)
    else:
        p3 = rgb_bgr.copy()
    p3 = _resize_panel(p3)
    p3 = _add_title(p3, "3. SAM Overlay")
    panels['sam'] = p3

    # Panel 4: GT vs SAM 双分割对比
    gt_mask = None
    if gt_masks:
        first_cls = list(gt_masks.keys())[0] if isinstance(gt_masks, dict) else 0
        gt_mask = np.array(list(gt_masks.values())[0]) if isinstance(gt_masks, dict) else None
    if mask is not None or gt_mask is not None:
        p4 = _draw_seg_dual(rgb_bgr, gt_mask, mask)
        # 添加图例和IoU
        seg_iou = _compute_iou(mask, gt_mask) if mask is not None and gt_mask is not None else None
        if seg_iou is not None:
            cv2.putText(p4, f"Seg IoU: {seg_iou:.3f}", (10, H_orig - 20),
                        FONT_FACE, 0.6, (0, 255, 0), 2)
        # 图例
        cv2.putText(p4, "GT=Red  SAM=Blue  Overlap=Magenta", (10, H_orig - 50),
                    FONT_FACE, 0.4, (255, 255, 255), 1)
    else:
        p4 = rgb_bgr.copy()
    p4 = _resize_panel(p4)
    title4 = "4. GT+SAM Comparison"
    if seg_iou is not None:
        title4 += f" (IoU={seg_iou:.3f})"
    p4 = _add_title(p4, title4)
    panels['seg_comp'] = p4

    # Panel 5: YOLO Detection
    p5 = rgb_bgr.copy()
    if bboxes:
        for b in bboxes[:10]:
            p5 = _draw_bbox_dual(p5, b.get('bbox', [0, 0, W_orig, H_orig]),
                                 b.get('cls_name', 'object'), source='yolo',
                                 conf=b.get('conf', b.get('score', None)))
    else:
        cv2.putText(p5, "No YOLO detections", (W_orig//2-80, H_orig//2),
                    FONT_FACE, 0.7, (100, 100, 255), 2)
    p5 = _resize_panel(p5)
    p5 = _add_title(p5, f"5. YOLO Detection ({len(bboxes)})")
    panels['yolo_det'] = p5

    # Panel 6: GT Detection
    if os.path.isfile(gt_bbox_path):
        p6 = cv2.imread(gt_bbox_path)
        p6 = _resize_panel(p6)
    elif gt_bboxes:
        p6 = rgb_bgr.copy()
        for b in gt_bboxes:
            p6 = _draw_bbox_dual(p6, b.get('bbox', [0, 0, W_orig, H_orig]),
                                 b.get('cls_name', 'object'), source='gt')
    else:
        p6 = rgb_bgr.copy()
        cv2.putText(p6, "GT BBox N/A", (W_orig//2-60, H_orig//2),
                    FONT_FACE, 0.7, (100, 100, 255), 2)
    p6 = _resize_panel(p6)
    p6 = _add_title(p6, f"6. GT BBoxes ({len(gt_bboxes)})")
    panels['gt_det'] = p6

    # Panel 7: GT+YOLO 双bbox叠加
    p7 = rgb_bgr.copy()
    for b in (gt_bboxes or []):
        p7 = _draw_bbox_dual(p7, b.get('bbox', [0, 0, W_orig, H_orig]),
                             b.get('cls_name', 'object'), source='gt')
    for b in (bboxes or [])[:10]:
        p7 = _draw_bbox_dual(p7, b.get('bbox', [0, 0, W_orig, H_orig]),
                             b.get('cls_name', 'object'), source='yolo',
                             conf=b.get('conf', None))
    # 计算检测IoU
    if gt_bboxes and bboxes:
        best_det_iou = 0
        for db in bboxes:
            for gb in gt_bboxes:
                iou = _compute_bbox_iou(db.get('bbox', [0,0,0,0]), gb.get('bbox', [0,0,0,0]))
                if iou > best_det_iou:
                    best_det_iou = iou
        cv2.putText(p7, f"Best Det IoU: {best_det_iou:.3f}", (10, H_orig - 20),
                    FONT_FACE, 0.6, (0, 255, 0), 2)
    p7 = _resize_panel(p7)
    p7 = _add_title(p7, "7. GT+YOLO Overlay")
    panels['det_comp'] = p7

    # Panel 8: 3D PC 对比 — 预测点云 vs Mesh精确点云
    gt_pc = None
    gt_mesh_path = os.path.join(frame_dir, "point_cloud_mesh.npy")
    if os.path.isfile(gt_mesh_path):
        gt_pc = np.load(gt_mesh_path)
    
    # 加载点云质量指标
    pc_quality = {}
    pc_quality_path = os.path.join(frame_dir, "pc_quality.json")
    if os.path.isfile(pc_quality_path):
        try:
            with open(pc_quality_path) as f:
                pc_quality = json.load(f)
        except Exception:
            pass
    
    if pc is not None and len(pc) > 0:
        # 如果有mesh点云, 显示对比标题与Chamfer距离
        chamfer_str = ""
        if pc_quality.get("chamfer_distance_m") is not None:
            chamfer_str = f" (Chamfer={pc_quality['chamfer_distance_m']*1000:.1f}mm)"
        title = f"Pred (color) + Mesh (gray){chamfer_str}"
        p8 = _render_3d_pointcloud_gt(pc, hm if hm is not None and len(hm)==len(pc) else np.ones(len(pc)),
                                       gt_pc, title)
    else:
        p8 = np.full((PANEL_SIZE, PANEL_SIZE, 3), 240, dtype=np.uint8)
        cv2.putText(p8, "No Point Cloud", (30, PANEL_SIZE//2),
                    FONT_FACE, 0.7, (100, 100, 100), 2)
    p8 = _resize_panel(p8, PANEL_SIZE)
    
    # 标题包含质量信息
    quality_hint = ""
    if pc_quality.get("chamfer_distance_m") is not None:
        quality_hint = f" | Chamfer={pc_quality['chamfer_distance_m']*1000:.1f}mm"
        if pc_quality.get("coverage_ratio") is not None:
            quality_hint += f" Cov={pc_quality['coverage_ratio']:.1%}"
    p8 = _add_title(p8, f"8. 3D PC vs Mesh{quality_hint}")
    panels['pc3d'] = p8

    # ── 拼接 2×4 网格 ──
    grid_keys = ['rgb', 'gt_seg', 'sam', 'seg_comp',
                 'yolo_det', 'gt_det', 'det_comp', 'pc3d']
    row1 = np.hstack([panels[k] for k in grid_keys[:4]])
    row2 = np.hstack([panels[k] for k in grid_keys[4:]])
    grid = np.vstack([row1, row2])

    # ── 底部指标表格 ──
    # 分割指标 (已在函数开头初始化)
    seg_iou_val = seg_iou
    det_iou_val = best_det_iou

    # 加载点云质量
    pc_quality = {}
    pc_qpath = os.path.join(frame_dir, "pc_quality.json")
    if os.path.isfile(pc_qpath):
        try:
            with open(pc_qpath) as f:
                pc_quality = json.load(f)
        except Exception:
            pass
    
    chamfer_str = f"{pc_quality.get('chamfer_distance_m', 0)*1000:.2f}mm" if pc_quality.get('chamfer_distance_m') else "N/A"
    coverage_str = f"{pc_quality.get('coverage_ratio', 0)*100:.1f}%" if pc_quality.get('coverage_ratio') else "N/A"
    
    table_rows = [
        ["Metric", "Value"],
        ["Seg IoU", f"{seg_iou_val:.4f}" if seg_iou_val is not None else "N/A"],
        ["Det IoU (best)", f"{det_iou_val:.4f}" if det_iou_val is not None else "N/A"],
        ["GT Objects", str(len(gt_bboxes))],
        ["YOLO Detections", str(len(bboxes))],
        ["PC Pts (RGB-D)", str(len(pc)) if pc is not None else "N/A"],
        ["PC Chamfer Dist", chamfer_str],
        ["PC Coverage", coverage_str],
        ["Heatmap Range", f"[{hm.min():.4f}, {hm.max():.4f}]" if hm is not None else "N/A"],
    ]
    table_img = _render_table(["Metric", "Value"], table_rows[1:], "GT Comparison Metrics")
    # 确保 table 宽度与 grid 一致
    if table_img.shape[1] != grid.shape[1]:
        table_img = cv2.resize(table_img, (grid.shape[1], table_img.shape[0]))
    
    # 拼接
    final = np.vstack([grid, table_img])
    cv2.rectangle(final, (0, 0), (final.shape[1]-1, final.shape[0]-1), (100, 100, 100), 2)

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    cv2.imwrite(output_path, final)
    print(f"  -> {output_path}")
    return output_path


def main():
    p = argparse.ArgumentParser(description="GT vs Model 对比可视化")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--n_samples", type=int, default=20)
    p.add_argument("--frame", default=None)
    args = p.parse_args()

    # 查找 frames
    frame_dirs = []
    for d in sorted(os.listdir(args.output_dir)):
        dpath = os.path.join(args.output_dir, d)
        if os.path.isdir(dpath) and os.path.isfile(os.path.join(dpath, "rgb.png")):
            # 只选有 GT 数据的
            if os.path.isfile(os.path.join(dpath, "gt_data.json")):
                frame_dirs.append(dpath)

    if not frame_dirs:
        # 回退: 选所有有 rgb.png 的
        for d in sorted(os.listdir(args.output_dir)):
            dpath = os.path.join(args.output_dir, d)
            if os.path.isdir(dpath) and os.path.isfile(os.path.join(dpath, "rgb.png")):
                frame_dirs.append(dpath)

    print(f"找到 {len(frame_dirs)} 个帧目录")

    # 按场景采样
    scenes = {}
    for fd in frame_dirs:
        parts = os.path.basename(fd).split('_')
        scene_id = parts[0] if parts else 'unknown'
        if scene_id not in scenes:
            scenes[scene_id] = []
        scenes[scene_id].append(fd)

    samples = []
    for scene_id, dirs in sorted(scenes.items()):
        samples.extend(dirs[:3])  # 每场景最多3帧

    if len(samples) > args.n_samples:
        samples = samples[:args.n_samples]

    viz_dir = os.path.join(args.output_dir, "visualizations", "gt_comparison")
    os.makedirs(viz_dir, exist_ok=True)

    for fd in samples:
        fname = os.path.basename(fd)
        out_path = os.path.join(viz_dir, f"{fname}_gt_comparison.png")
        try:
            render_gt_comparison(fd, out_path)
        except Exception as e:
            print(f"  SKIP {fname}: {e}")

    print(f"\nGT对比可视化已保存至: {viz_dir}/")


if __name__ == "__main__":
    main()
