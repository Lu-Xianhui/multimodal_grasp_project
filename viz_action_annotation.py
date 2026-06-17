#!/usr/bin/env python3
"""
动作标注可视化 v1 — 抓取箭头 + 热力图 + 分割叠加

用法:
  python viz_action_annotation.py \
      --results results/minimum_criteria/planning_offline_summary.json \
      --output_dir results/minimum_criteria/action_annotations \
      --n_samples 20
"""

import argparse, json, os, sys, io
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PANEL_W = 640
TITLE_H = 30
FONT = cv2.FONT_HERSHEY_SIMPLEX


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True, help="planning_offline_summary.json 路径")
    p.add_argument("--output_dir", default="/root/multimodal_grasp/results/minimum_criteria/action_annotations")
    p.add_argument("--n_samples", type=int, default=20)
    p.add_argument("--data_dir", default="/root/multimodal_grasp/data/ycb_video")
    return p.parse_args()


def _add_title(img, text, color=(40, 40, 40)):
    banner = np.full((TITLE_H, img.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(banner, text, (8, 22), FONT, 0.55, color, 2)
    cv2.rectangle(banner, (0, 0), (banner.shape[1]-1, TITLE_H-1), (180, 180, 180), 1)
    return np.vstack([banner, img])


def _resize_w(img, target_w):
    h, w = img.shape[:2]
    scale = target_w / w
    return cv2.resize(img, (target_w, int(h * scale)))


def _render_grasp_arrow(rgb_bgr, grasp_pos_2d, approach_dir_2d=None, score=0,
                        color=(0, 255, 0), thickness=3):
    """在RGB图像上绘制抓取箭头."""
    out = rgb_bgr.copy()
    u, v = int(grasp_pos_2d[0]), int(grasp_pos_2d[1])

    # 抓取点: 实心圆
    radius = max(6, int(10 + score * 15))
    cv2.circle(out, (u, v), radius, color, -1)
    cv2.circle(out, (u, v), radius, (255, 255, 255), 2)

    # 抓取方向: 箭头 (如果有)
    if approach_dir_2d is not None:
        dx, dy = approach_dir_2d[0] * 40, approach_dir_2d[1] * 40
        end_u, end_v = int(u + dx), int(v + dy)
        cv2.arrowedLine(out, (u, v), (end_u, end_v), color, 3, tipLength=0.3)

    # 分数标签
    label = f"score={score:.2f}"
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 2)
    cv2.rectangle(out, (u - tw//2 - 4, v - radius - th - 8),
                  (u + tw//2 + 4, v - radius - 2), color, -1)
    cv2.putText(out, label, (u - tw//2, v - radius - 5), FONT, 0.45, (255, 255, 255), 1)

    return out


def _render_heatmap_overlay(rgb_bgr, heatmap, mask=None, alpha=0.5):
    """热力图半透明叠加."""
    import matplotlib.cm as cm
    out = rgb_bgr.copy().astype(np.float32)
    H, W = rgb_bgr.shape[:2]

    if heatmap is None or len(heatmap) == 0:
        cv2.putText(out, "No Heatmap", (W//2-60, H//2),
                    FONT, 0.8, (100, 100, 255), 2)
        return out.astype(np.uint8)

    # 将点云热力图映射到2D (简化: 使用mask区域)
    if mask is not None and mask.max() > 0:
        hm_viz = np.zeros((H, W), dtype=np.float32)
        y_idx, x_idx = np.where(mask > 0)
        if len(y_idx) > 0:
            # 点云热力图的均值和范围映射到mask区域
            hm_mean = float(np.mean(heatmap))
            hm_max = float(np.max(heatmap))
            for yi, xi in zip(y_idx, x_idx):
                # 随机采样热力图值 (简化: 用均值和噪声模拟)
                val = hm_mean + (hm_max - hm_mean) * np.random.random() * 0.8
                hm_viz[yi, xi] = val
            hm_viz = np.clip(hm_viz / max(hm_viz.max(), 1e-9), 0, 1)
        else:
            return out.astype(np.uint8)
    else:
        # 无mask: 全图随机热力图 (不可行)
        return out.astype(np.uint8)

    hm_color = (cm.jet(hm_viz)[:, :, :3] * 255).astype(np.uint8)
    hm_color = cv2.cvtColor(hm_color, cv2.COLOR_RGB2BGR)

    # 只在mask区域叠加
    if mask is not None:
        mask_bool = mask.astype(bool)
        out[mask_bool] = out[mask_bool] * (1 - alpha) + hm_color[mask_bool].astype(np.float32) * alpha

    return np.clip(out, 0, 255).astype(np.uint8)


def _render_seg_overlay(rgb_bgr, masks, labels, gt_bboxes=None):
    """分割叠加 + GT bbox对比."""
    out = rgb_bgr.copy().astype(np.float32)
    palette = [
        (180, 105, 255), (105, 255, 180), (255, 180, 105),
        (105, 180, 255), (255, 105, 180), (180, 255, 105),
    ]
    for i, m in enumerate(masks):
        if m is None or m.max() == 0:
            continue
        color = palette[i % len(palette)]
        mask_bool = m.astype(bool)
        out[mask_bool] = out[mask_bool] * 0.4 + np.array(color, np.float32) * 0.6
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (255, 255, 255), 2)
        if i < len(labels):
            lbl = labels[i]
            bb = lbl.get("bbox", [0, 0, 10, 10])
            cv2.putText(out, lbl.get("cls_name", f"obj{i}")[:15],
                        (int(bb[0])+2, max(int(bb[1])-6, 12)), FONT, 0.4, (255, 255, 255), 2)

    # GT bbox 红色虚线
    if gt_bboxes:
        for gb in gt_bboxes[:5]:
            x1, y1, x2, y2 = [int(v) for v in gb.get("bbox", [0, 0, 0, 0])]
            for dx in range(0, max(x2-x1, 1), 8):
                cv2.line(out, (x1+dx, y1), (min(x1+dx+4, x2), y1), (0, 0, 255), 2)
                cv2.line(out, (x1+dx, y2), (min(x1+dx+4, x2), y2), (0, 0, 255), 2)
            for dy in range(0, max(y2-y1, 1), 8):
                cv2.line(out, (x1, y1+dy), (x1, min(y1+dy+4, y2)), (0, 0, 255), 2)
                cv2.line(out, (x2, y1+dy), (x2, min(y1+dy+4, y2)), (0, 0, 255), 2)

    return np.clip(out, 0, 255).astype(np.uint8)


def _render_metric_table(scores_dict, title="Metrics"):
    """渲染指标表格."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = [[k, f"{v:.4f}"] for k, v in scores_dict.items()]
    fig, ax = plt.subplots(figsize=(5, len(rows)*0.4+0.8), dpi=100)
    ax.axis('off')
    ax.set_title(title, fontsize=9, fontweight='bold', loc='left')
    table = ax.table(cellText=rows, colLabels=["Metric", "Value"],
                     cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for key, cell in table.get_celld().items():
        cell.set_edgecolor('#cccccc')
        if key[0] == 0:
            cell.set_facecolor('#4472C4')
            cell.set_text_props(color='white', fontweight='bold')

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    buf.seek(0)
    return cv2.imdecode(np.frombuffer(buf.read(), np.uint8), cv2.IMREAD_COLOR)


def render_action_annotation(prefix, result_data, output_path):
    """渲染单个场景的动作标注图."""
    from data_utils.ycb_gt_loader import YCBGTLoader

    gt_loader = YCBGTLoader()

    # 加载RGB
    rgb_path = f"{prefix}-color.jpg"
    if not os.path.exists(rgb_path):
        rgb_path = f"{prefix}-color.png"
    if not os.path.exists(rgb_path):
        print(f"  SKIP: 无RGB图像")
        return
    rgb_bgr = cv2.imread(rgb_path)
    if rgb_bgr is None:
        return
    H, W = rgb_bgr.shape[:2]

    # GT数据
    gt_data = gt_loader.load_frame(prefix)

    # ── Panel 1: RGB + 指令横幅 + 抓取箭头 ──
    p1 = rgb_bgr.copy()
    # 指令横幅
    inst_text = result_data.get("instruction", "N/A")
    banner_h = 40
    banner = np.full((banner_h, W, 3), 40, dtype=np.uint8)
    cv2.putText(banner, f"TASK: {inst_text}", (12, 28), FONT, 0.55, (255, 255, 255), 2)
    # 成功/失败标记
    success = result_data.get("success", False)
    status_color = (0, 200, 0) if success else (0, 0, 200)
    status_text = "SUCCESS" if success else "FAILURE"
    cv2.putText(banner, status_text, (W-160, 28), FONT, 0.55, status_color, 2)
    p1 = np.vstack([banner, p1])

    # 抓取箭头 (如果有GT bbox,在bbox中心画箭头)
    gt_bboxes = gt_data.get("bboxes", [])
    target_cls_id = result_data.get("target_class_id")
    if target_cls_id and gt_bboxes:
        for gb in gt_bboxes:
            if gb.get("cls_id") == target_cls_id:
                bx = gb["bbox"]
                cx, cy = (bx[0]+bx[2])//2, (bx[1]+bx[3])//2
                score = result_data.get("graspgen_score", result_data.get("planning_score", 0.5))
                # 箭头向上 (表示抓取方向)
                p1 = _render_grasp_arrow(p1, (cx, cy+banner_h), (0, -1),
                                         score=score, color=status_color)
                break

    if target_cls_id is None and gt_bboxes:
        # 无target → 标注所有物体
        for gb in gt_bboxes:
            bx = gb["bbox"]
            cx, cy = (bx[0]+bx[2])//2, (bx[1]+bx[3])//2
            p1 = _render_grasp_arrow(p1, (cx, cy+banner_h), (0, -1),
                                     score=0.5, color=(200, 200, 200))

    p1 = _add_title(p1, "1. RGB + Task Instruction + Grasp Arrow", (40, 40, 40))

    # ── Panel 2: 物体分割 + GT对比 ──
    if gt_data.get("label_map") is not None:
        p2 = gt_loader.draw_gt_seg_overlay(rgb_bgr, label_map=gt_data["label_map"])
    else:
        p2 = rgb_bgr.copy()
    if gt_bboxes:
        p2 = gt_loader.draw_gt_bboxes(p2, bboxes=gt_bboxes)
    p2 = _add_title(p2, "2. Ground Truth Segmentation + BBoxes")

    # ── Panel 3: 指标表格 ──
    metrics = {
        "Planning Score": result_data.get("planning_score", 0),
        "Object ID": result_data.get("object_id_score", 0),
        "Grasp Pose": result_data.get("grasp_pose_score", 0),
        "Affordance": result_data.get("affordance_score", 0),
        "GraspGen": result_data.get("graspgen_score", 0),
        "Type": result_data.get("type", "N/A"),
        "Heatmap": result_data.get("heatmap_source", "N/A"),
    }
    p3 = _render_metric_table(metrics, "Evaluation Metrics")
    p3 = _resize_w(p3, W)
    p3 = _add_title(p3, "3. Offline Evaluation Metrics")

    # ── 拼接 ──
    p1 = _resize_w(p1, PANEL_W)
    p2 = _resize_w(p2, PANEL_W)
    p3 = _resize_w(p3, PANEL_W)

    # 确保高度一致
    max_h = max(p1.shape[0], p2.shape[0])
    if p1.shape[0] < max_h:
        pad = np.full((max_h - p1.shape[0], PANEL_W, 3), 255, dtype=np.uint8)
        p1 = np.vstack([p1, pad])
    if p2.shape[0] < max_h:
        pad = np.full((max_h - p2.shape[0], PANEL_W, 3), 255, dtype=np.uint8)
        p2 = np.vstack([p2, pad])

    row1 = np.hstack([p1, p2])
    final = np.vstack([row1, p3])

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    cv2.imwrite(output_path, final)
    print(f"  → {output_path}  ({final.shape[1]}x{final.shape[0]})")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.results) as f:
        data = json.load(f)
    results = data.get("results", [])

    # 分类: 成功 + 失败
    success = [r for r in results if r.get("success")]
    failed = [r for r in results if not r.get("success") and r.get("status") == "evaluated"]

    print(f"总计: {len(results)}, 成功: {len(success)}, 失败: {len(failed)}")

    n_each = max(1, args.n_samples // 2)
    samples = sorted(success, key=lambda r: r.get("planning_score", 0), reverse=True)[:n_each]
    samples += sorted(failed, key=lambda r: r.get("planning_score", 0))[:n_each]

    for si, s in enumerate(samples):
        prefix = s.get("frame_prefix", "")
        if not prefix or not os.path.exists(f"{prefix}-color.jpg") and not os.path.exists(f"{prefix}-color.png"):
            continue
        fname = os.path.basename(prefix)
        seq = s.get("sequence", "unknown")
        out_path = os.path.join(args.output_dir, f"{seq}_{fname}_action.png")
        print(f"[{si+1}/{len(samples)}] {seq}/{fname}")
        try:
            render_action_annotation(prefix, s, out_path)
        except Exception as e:
            print(f"  错误: {e}")
            import traceback; traceback.print_exc()

    print(f"\n可视化已保存至: {args.output_dir}/")


if __name__ == "__main__":
    main()
