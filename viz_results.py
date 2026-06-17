#!/usr/bin/env python3
"""
9 格流水线可视化报告生成器 v6

v6 (2026-06-15):
  - Panel 3: 按来源 (AABB/YOLO/fallback) 分色绘制 bbox
  - Panel 9: 增强 InternVL 输出显示 (graspable_parts, object_contact_parts, model info)
  - bbox 来源图例

输出格式:
  ┌─────────┬─────────┬─────────┬─────────┐
  │ 1. RGB  │ 2.Depth │ 3.Detect│ 4. SAM  │
  │  input  │  (rain- │  (color │  overlay│
  │         │   bow)  │  coded) │         │
  ├─────────┼─────────┼─────────┼─────────┤
  │ 5.Binary│ 6.Clean │ 7. 3D   │ 8. Num  │
  │  mask   │  mask   │  PC+HM  │  Table  │
  ├─────────┴─────────┴─────────┴─────────┤
  │  9. InternVL Text Reasoning + Status   │
  └────────────────────────────────────────┘

用法:
  python viz_results.py --output_dir ./my_results --frame scene_000_bleach_cleanser
  python viz_results.py --output_dir ./my_results --n_samples 10
"""
import argparse, json, os, sys, io, textwrap
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.cm as cm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── 全局样式 ──────────────────────────────────────────────────
PANEL_SIZE = 480          # 每个面板的目标尺寸 (正方形)
GRID_COLS = 4
FONT_FACE = cv2.FONT_HERSHEY_SIMPLEX
TITLE_H = 28               # 面板标题高度

# ── bbox 来源颜色映射 ──────────────────────────────────────────
SOURCE_COLORS = {
    "aabb_projection": (0, 200, 0),    # 绿色: AABB 投影 (精确)
    "yolo": (200, 100, 0),             # 蓝色: YOLO 检测
    "fallback": (0, 0, 200),           # 红色: 回退全图
    "fallback_full": (0, 0, 200),      # 红色: 回退全图
    "unknown": (150, 150, 150),        # 灰色: 未知来源
}
DEFAULT_BBOX_COLOR = (150, 150, 150)


# ── 辅助函数 ──────────────────────────────────────────────────
def _resize_panel(img, size=PANEL_SIZE):
    """等比缩放 + 居中填充到正方形."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh))
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    y_off = (size - nh) // 2
    x_off = (size - nw) // 2
    canvas[y_off:y_off+nh, x_off:x_off+nw] = resized
    return canvas


def _add_title(panel, title, color=(50, 50, 50)):
    """在面板顶部添加标题条."""
    h = panel.shape[0]
    banner = np.full((TITLE_H, panel.shape[1], 3), 240, dtype=np.uint8)
    cv2.putText(banner, title, (6, 20), FONT_FACE, 0.55, color, 2)
    cv2.rectangle(banner, (0, 0), (banner.shape[1]-1, TITLE_H-1), (180, 180, 180), 1)
    return np.vstack([banner, panel])


def _draw_bbox(img_bgr, bbox, label="object", conf=None, source="unknown"):
    """在图像上绘制检测框，按来源分色。

    Colors:
      aabb_projection → 绿色 (精确 AABB 投影)
      yolo            → 蓝色 (YOLO 检测)
      fallback*       → 红色 (回退)
      unknown         → 灰色
    """
    out = img_bgr.copy()
    x1, y1, x2, y2 = [int(v) for v in bbox]
    color = SOURCE_COLORS.get(source, DEFAULT_BBOX_COLOR)
    cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
    # Label: source prefix + cls_name + conf
    src_short = {"aabb_projection": "AABB", "yolo": "YOLO", "fallback": "FB", "fallback_full": "FB"}.get(source, source[:4])
    text = f"[{src_short}] {label}"
    if conf is not None and conf > 0:
        text += f" {conf:.2f}"
    (tw, th), _ = cv2.getTextSize(text, FONT_FACE, 0.45, 2)
    cv2.rectangle(out, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
    cv2.putText(out, text, (x1 + 3, y1 - 4), FONT_FACE, 0.4, (255, 255, 255), 1)
    return out


def _draw_legend(img, legend_items, x=8, y_start=30, line_h=20):
    """在图像上绘制颜色图例."""
    y = y_start
    for label, color in legend_items:
        cv2.rectangle(img, (x, y - 14), (x + 18, y), color, -1)
        cv2.putText(img, label, (x + 24, y - 2), FONT_FACE, 0.4, (0, 0, 0), 1)
        y += line_h


def _render_3d_pointcloud(pc, heatmap, title="Point Cloud + Heatmap", azim=-60, elev=25):
    """用 matplotlib 渲染 3D 点云 + 热力图. v8: 更好的3D可视化."""
    fig = plt.figure(figsize=(6, 6), dpi=100)
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=elev, azim=azim)

    # 过滤无效点
    valid = np.isfinite(pc).all(axis=1) & (pc[:, 2] > 1e-6)
    if not valid.any():
        plt.close(fig)
        return np.full((500, 500, 3), 255, dtype=np.uint8)

    pc_v = pc[valid]
    hm_v = heatmap[valid] if len(heatmap) == len(pc) else np.ones(len(pc_v))

    # v8: 点云中心化并放大, 使3D结构更可见
    centroid = pc_v.mean(axis=0)
    pc_centered = pc_v - centroid
    # 计算尺度因子: 让点云在图中占据合理空间
    max_extent = np.abs(pc_centered).max()
    if max_extent > 1e-6:
        scale = 1.0 / max_extent  # 归一化到[-1,1]
    else:
        scale = 1.0
    pc_scaled = pc_centered * scale

    # v8: robust min-max 归一化 (替代 P2-P98 百分位裁剪)
    # P2-P98 在低方差热力图上 vmin≈vmax, 导致全蓝无梯度
    # 新方案: 先 clip P1-P99 去掉极端异常值, 再 min-max 归一化
    vmin = float(np.percentile(hm_v, 1))
    vmax = float(np.percentile(hm_v, 99))
    if vmax - vmin < 1e-9:
        vmin, vmax = float(hm_v.min()), float(hm_v.max())
    # 如果范围仍然极小 (热力图几乎均匀), 使用标准差扩展范围
    if vmax - vmin < 1e-9:
        mu = float(hm_v.mean())
        sigma = float(hm_v.std()) + 1e-9
        vmin, vmax = mu - 2*sigma, mu + 2*sigma
    hm_clipped = np.clip(hm_v, vmin, vmax)
    hm_n = (hm_clipped - vmin) / (vmax - vmin + 1e-9)
    colors = cm.jet(hm_n)

    ax.scatter(pc_scaled[:, 0], pc_scaled[:, 1], pc_scaled[:, 2],
               c=colors, s=8, alpha=0.8, marker='o', edgecolors='none')
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    # 固定坐标轴范围使物体居中
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_zlim(-1.2, 1.2)
    ax.set_title(title, fontsize=9)

    # 添加 colorbar (使用裁剪后的范围)
    sm = plt.cm.ScalarMappable(cmap='jet',
                                norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.5, label='affordance')
    cbar.set_label('affordance (robust min-max)', fontsize=7)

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


def _render_table(headers, rows, title="Summary"):
    """用 matplotlib 渲染数据表格."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    fig, ax = plt.subplots(figsize=(n_cols * 1.6, n_rows * 0.45), dpi=100)
    ax.axis('off')
    ax.set_title(title, fontsize=10, fontweight='bold', loc='left')

    table = ax.table(cellText=rows, colLabels=headers,
                     cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.5)

    # 样式
    for key, cell in table.get_celld().items():
        cell.set_edgecolor('#cccccc')
        if key[0] == 0:  # header
            cell.set_facecolor('#4472C4')
            cell.set_text_props(color='white', fontweight='bold')
        else:
            cell.set_facecolor('#f5f5f5')

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight', pad_inches=0.2)
    plt.close(fig)
    buf.seek(0)
    data = buf.read()
    if len(data) == 0:
        return np.full((PANEL_SIZE, PANEL_SIZE, 3), 240, dtype=np.uint8)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return np.full((PANEL_SIZE, PANEL_SIZE, 3), 240, dtype=np.uint8)
    return img


def _render_text_panel(lines, title="VLM Reasoning", width=1920, line_h=22):
    """渲染文本面板 (InternVL 输出 + 流水线状态)."""
    n = len(lines)
    panel_h = max(60, n * line_h + 40)
    canvas = np.full((panel_h, width, 3), 250, dtype=np.uint8)

    # 标题
    cv2.putText(canvas, title, (10, 18), FONT_FACE, 0.5, (50, 50, 150), 2)

    y = 40
    for line in lines:
        color = (0, 0, 0)
        if line.startswith("  OK") or line.startswith("  ✅"):
            color = (0, 140, 0)
        elif line.startswith("  FAIL") or line.startswith("  ❌"):
            color = (0, 0, 200)
        elif line.startswith("──") or line.startswith("==="):
            color = (80, 80, 80)
        elif "graspable" in line.lower() or "handle" in line.lower() or "grip" in line.lower():
            color = (0, 100, 50)  # 深绿色: 抓握部位
        cv2.putText(canvas, line, (14, y), FONT_FACE, 0.38, color, 1)
        y += line_h

    cv2.rectangle(canvas, (2, 2), (width-2, panel_h-2), (180, 180, 180), 1)
    return canvas


# ── 主渲染函数 ─────────────────────────────────────────────────
def render_pipeline_report(frame_dir, output_path, metadata=None, save_panels=True):
    """生成单帧 9 格流水线可视化报告。

    从 frame_dir 读取:
      rgb.png, depth.png, point_cloud.npy, heatmap.npy, mask.npy,
      grasp.npz, bboxes.json, mask_labels.json, internvl_text.json

    当 save_panels=True 时，同时将每个面板的原图保存到 {frame_dir}/panels/ 子目录。
    """
    if metadata is None:
        metadata = {}

    rgb_path = os.path.join(frame_dir, "rgb.png")
    depth_path = os.path.join(frame_dir, "depth.png")
    pc_path = os.path.join(frame_dir, "point_cloud.npy")
    hm_path = os.path.join(frame_dir, "heatmap.npy")
    mask_path = os.path.join(frame_dir, "mask.npy")
    masks_path = os.path.join(frame_dir, "masks.npy")
    mask_labels_path = os.path.join(frame_dir, "mask_labels.json")
    grasp_path = os.path.join(frame_dir, "grasp.npz")
    bbox_path = os.path.join(frame_dir, "bboxes.json")
    text_path = os.path.join(frame_dir, "internvl_text.json")

    # ── 加载数据 ──
    rgb_bgr = cv2.imread(rgb_path)
    if rgb_bgr is None:
        print(f"  SKIP: 无 RGB 图像")
        return None
    H_orig, W_orig = rgb_bgr.shape[:2]

    depth_raw = None
    if os.path.isfile(depth_path):
        depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

    pc = np.load(pc_path) if os.path.isfile(pc_path) else None
    hm = np.load(hm_path).reshape(-1) if os.path.isfile(hm_path) else None

    # 加载 masks: 优先多 mask 文件, 回退到单 mask
    masks = []
    mask_labels = []
    if os.path.isfile(masks_path):
        masks_data = np.load(masks_path)
        if masks_data.ndim == 3:
            masks = [masks_data[i].astype(np.uint8) for i in range(masks_data.shape[0])]
        elif masks_data.ndim == 2:
            masks = [masks_data.astype(np.uint8)]
    elif os.path.isfile(mask_path):
        m = np.load(mask_path)
        if m is not None and m.max() > 0:
            masks = [m.astype(np.uint8)]

    mask = masks[0] if masks else None

    # 加载 mask 标签
    if os.path.isfile(mask_labels_path):
        with open(mask_labels_path) as f:
            mask_labels = json.load(f)

    grasp = {}
    if os.path.isfile(grasp_path):
        g = np.load(grasp_path, allow_pickle=True)
        grasp = {k: g[k] for k in g.keys()}

    bboxes = []
    if os.path.isfile(bbox_path):
        with open(bbox_path) as f:
            bboxes = json.load(f)

    internvl_data = {}
    if os.path.isfile(text_path):
        with open(text_path) as f:
            internvl_data = json.load(f)

    # v7: 读取管道日志获取步骤级诊断
    pipeline_log = {}
    log_path = os.path.join(frame_dir, "pipeline_log.json")
    if os.path.isfile(log_path):
        try:
            with open(log_path) as f:
                pipeline_log = json.load(f)
        except Exception:
            pass

    # v8: 读取 GT 标注数据
    gt_data = {}
    gt_json_path = os.path.join(frame_dir, "gt_data.json")
    if os.path.isfile(gt_json_path):
        try:
            with open(gt_json_path) as f:
                gt_data = json.load(f)
        except Exception:
            pass
    # 提前提取 GT bbox 用于后续面板
    gt_bboxes = gt_data.get("bboxes", [])
    gt_poses = gt_data.get("poses", [])

    # ── 各面板生成 ──
    panels = {}

    # Panel 1: RGB Input
    p1 = _resize_panel(rgb_bgr)
    p1 = _add_title(p1, "1. RGB Input")
    panels['rgb'] = p1

    # Panel 2: Depth Visualization — v8: 零值屏蔽 + 自适应范围
    if depth_raw is not None:
        d_vis = depth_raw.astype(np.float32)
        d_mask = d_vis > 0  # 有效深度mask
        d_valid = d_vis[d_mask]
        # 自动检测深度单位: < 100 → 米制, >= 100 → 毫米制
        if len(d_valid) > 0:
            d_median = float(np.median(d_valid))
            if d_median > 100:  # 毫米 → 转换为米
                d_vis = d_vis / 1000.0
                d_valid = d_valid / 1000.0
                depth_unit = "mm→m"
            else:
                depth_unit = "m"
            # 桌面场景固定范围 [0.3m, 2.5m] — 避免全红
            near_clip, far_clip = 0.3, 2.5
            d_clipped = np.clip(d_vis, near_clip, far_clip)
            # near=warm/red (1.0), far=cool/blue (0.0)
            d_norm = 1.0 - (d_clipped - near_clip) / (far_clip - near_clip + 1e-9)
            d_color = (cm.jet(np.clip(d_norm, 0, 1))[:, :, :3] * 255).astype(np.uint8)
            # 零值/无效深度 → 灰色
            d_color[~d_mask] = [100, 100, 100]
            d_color = cv2.cvtColor(d_color, cv2.COLOR_RGB2BGR)
        else:
            d_color = np.zeros_like(rgb_bgr)
            depth_unit = "empty"
    else:
        gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray = (gray - gray.min()) / (gray.max() - gray.min() + 1e-9)
        d_color = (cm.jet(gray)[:, :, :3] * 255).astype(np.uint8)
        d_color = cv2.cvtColor(d_color, cv2.COLOR_RGB2BGR)
        depth_unit = "N/A"
    p2 = _resize_panel(d_color)
    p2 = _add_title(p2, f"2. Depth (near=warm, far=cool, {depth_unit})")
    panels['depth'] = p2

    # Panel 3: Object Detection — v6: 按来源分色
    p3 = rgb_bgr.copy()
    if bboxes:
        for b in bboxes[:10]:  # 最多显示 10 个框
            bb = b.get('bbox', [0, 0, W_orig, H_orig])
            label = b.get('cls_name', b.get('label', 'object'))
            conf = b.get('conf', b.get('score', None))
            src = b.get('source', 'unknown')
            display_label = label
            p3 = _draw_bbox(p3, bb, display_label, conf, source=src)
        # 添加图例
        legend_items = [
            ("AABB (green)", SOURCE_COLORS["aabb_projection"]),
            ("YOLO (blue)", SOURCE_COLORS["yolo"]),
            ("Fallback (red)", SOURCE_COLORS["fallback"]),
        ]
        _draw_legend(p3, legend_items, x=4, y_start=H_orig - 70, line_h=18)
    else:
        cv2.putText(p3, "No detections", (W_orig//2-80, H_orig//2),
                    FONT_FACE, 0.8, (100, 100, 255), 2)
    p3 = _resize_panel(p3)
    n_aabb = sum(1 for b in bboxes if b.get('source', '') == 'aabb_projection')
    n_yolo = sum(1 for b in bboxes if b.get('source', '') == 'yolo')
    p3 = _add_title(p3, f"3. Detection (A:{n_aabb} Y:{n_yolo})")
    panels['detect'] = p3

    # Panel 4: SAM Overlay — 多 mask 彩色叠加 + 物件标签 + GT轮廓
    p4 = rgb_bgr.copy().astype(np.float32)
    palette = [
        (180, 105, 255),  # 粉红
        (105, 255, 180),  # 绿
        (255, 180, 105),  # 橙
        (105, 180, 255),  # 蓝
        (255, 105, 180),  # 玫红
        (180, 255, 105),  # 黄绿
    ]
    for i, m in enumerate(masks):
        if m is None or m.max() == 0:
            continue
        color = palette[i % len(palette)]
        mask_bool = m.astype(bool)
        p4[mask_bool] = p4[mask_bool] * 0.45 + np.array(color, dtype=np.float32) * 0.55
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(p4, contours, -1, (255, 255, 255), 2)
        if i < len(mask_labels):
            lbl = mask_labels[i]
            cls_name = lbl.get("cls_name", "object")
            bbox_lbl = lbl.get("bbox", [0, 0, 10, 10])
            x1, y1 = int(bbox_lbl[0]), int(bbox_lbl[1])
            cv2.putText(p4, cls_name, (x1 + 2, max(y1 - 6, 12)),
                       FONT_FACE, 0.45, (255, 255, 255), 2)
    
    # v8: 叠加 GT bbox (虚线红色框) 以对比
    if gt_bboxes:
        for gb in gt_bboxes[:5]:
            x1, y1, x2, y2 = [int(v) for v in gb.get("bbox", [0,0,0,0])]
            gt_name = gb.get("cls_name", "GT")
            # 红色虚线
            for dx in range(0, max(x2-x1,1), 8):
                cv2.line(p4, (x1+dx, y1), (min(x1+dx+4, x2), y1), (0,0,255), 2)
                cv2.line(p4, (x1+dx, y2), (min(x1+dx+4, x2), y2), (0,0,255), 2)
            for dy in range(0, max(y2-y1,1), 8):
                cv2.line(p4, (x1, y1+dy), (x1, min(y1+dy+4, y2)), (0,0,255), 2)
                cv2.line(p4, (x2, y1+dy), (x2, min(y1+dy+4, y2)), (0,0,255), 2)
            cv2.putText(p4, f"GT:{gt_name}", (x1+2, y1-5),
                       FONT_FACE, 0.35, (0,0,255), 1)
    
    # v12: SAM mask颜色图例 (类似Panel 3的bbox来源图例)
    if masks:
        legend_y_start = H_orig - 20 * min(len(masks), 6) - 10
        legend_items = []
        for i, m in enumerate(masks):
            if m is None or m.max() == 0:
                continue
            color = palette[i % len(palette)]
            lbl = mask_labels[i] if i < len(mask_labels) else {}
            cls_name = lbl.get("cls_name", f"SAM-{i}")
            conf = lbl.get("conf", 0)
            text = f"SAM-{i}: {cls_name}"
            if conf > 0 and conf < 1.0:
                text += f" {conf:.2f}"
            legend_items.append((text, color))
        if legend_items:
            _draw_legend(p4, legend_items, x=4, y_start=legend_y_start, line_h=18)
    
    p4 = np.clip(p4, 0, 255).astype(np.uint8)
    p4 = _resize_panel(p4)
    label_hint = f" ({len(masks)} obj)" if len(masks) > 1 else ""
    gt_hint = f" +{len(gt_bboxes)}GT" if gt_bboxes else ""
    p4 = _add_title(p4, f"4. SAM Overlay{label_hint}{gt_hint}")
    panels['sam'] = p4

    # Panel 5: Binary Mask
    if mask is not None and mask.max() > 0:
        p5 = (mask.astype(np.uint8) * 255)
        p5 = cv2.cvtColor(p5, cv2.COLOR_GRAY2BGR)
    else:
        p5 = np.zeros_like(rgb_bgr)
    p5 = _resize_panel(p5)
    p5 = _add_title(p5, "5. Binary Mask")
    panels['binary'] = p5

    # Panel 6: Clipped Clean Mask
    if mask is not None and mask.max() > 0:
        p6 = rgb_bgr.copy()
        p6[~mask.astype(bool)] = 0
        mask_bool = mask.astype(bool)
        colored = np.zeros_like(p6)
        colored[:] = (180, 105, 255)
        p6[mask_bool] = cv2.addWeighted(p6[mask_bool], 0.6, colored[mask_bool], 0.4, 0)
    else:
        p6 = rgb_bgr.copy()
    p6 = _resize_panel(p6)
    p6 = _add_title(p6, "6. Clipped Clean Mask")
    panels['clean'] = p6

    # Panel 7: 3D Point Cloud + Heatmap
    if pc is not None and hm is not None and len(pc) == len(hm):
        p7 = _render_3d_pointcloud(pc, hm, "GREAT Heatmap on Point Cloud")
    else:
        p7 = np.full((PANEL_SIZE, PANEL_SIZE, 3), 240, dtype=np.uint8)
        cv2.putText(p7, "No Point Cloud Data", (30, PANEL_SIZE//2),
                    FONT_FACE, 0.7, (100, 100, 100), 2)
    p7 = _resize_panel(p7, PANEL_SIZE)
    p7 = _add_title(p7, "7. 3D Point Cloud + GREAT")
    panels['pc3d'] = p7

    # Panel 8: Numeric Summary Table
    n_points = len(pc) if pc is not None else 0
    hm_min = float(hm.min()) if hm is not None else 0
    hm_max = float(hm.max()) if hm is not None else 0
    hm_mean = float(hm.mean()) if hm is not None else 0

    score = float(grasp.get('score', metadata.get('score', 0)))
    pos = grasp.get('position', metadata.get('position', [0, 0, 0]))
    if hasattr(pos, 'tolist'):
        pos = pos.tolist()

    mask_area_pct = float(mask.mean() * 100) if mask is not None else 0
    vlm_model = internvl_data.get('model', metadata.get('vlm', 'N/A'))
    prompt_src = internvl_data.get('prompt_source', metadata.get('great_source', 'N/A'))
    source_label = internvl_data.get('source', prompt_src)

    # v8: GT 对比指标 (gt_bboxes 和 gt_poses 已在前面提取)
    gt_class_ids = gt_data.get("class_ids_present", [])
    gt_objects_str = ", ".join(
        [b.get("cls_name", "?")[:15] for b in gt_bboxes[:3]]
    ) if gt_bboxes else "N/A"
    if len(gt_bboxes) > 3:
        gt_objects_str += f" +{len(gt_bboxes)-3}"
    
    table_rows = [
        ["Point Cloud", f"{n_points} pts"],
        ["Heatmap Range", f"[{hm_min:.4f}, {hm_max:.4f}]"],
        ["Heatmap Mean", f"{hm_mean:.4f}"],
        ["Grasp Score", f"{score:.4f}"],
        ["Mask Area", f"{mask_area_pct:.1f}%"],
        ["GT Objects", gt_objects_str],
        ["GT BBoxes", f"{len(gt_bboxes)} boxes"],
        ["GT Poses", f"{len(gt_poses)} poses"],
        ["VLM Model", vlm_model],
        ["Prompt Source", source_label],
    ]
    p8 = _render_table(["Metric", "Value"], table_rows, "Numeric Summary")
    p8 = _resize_panel(p8, PANEL_SIZE)
    p8 = _add_title(p8, "8. Numeric Summary")
    panels['table'] = p8

    # ── 拼接 2×4 网格 ──
    grid_keys = ['rgb', 'depth', 'detect', 'sam',
                 'binary', 'clean', 'pc3d', 'table']
    row1 = np.hstack([panels[k] for k in grid_keys[:4]])
    row2 = np.hstack([panels[k] for k in grid_keys[4:]])
    grid = np.vstack([row1, row2])

    # ── 底部文本面板 ──
    # v7: 优先使用 pipeline_log 获取步骤状态
    log_steps = pipeline_log.get("steps", {})
    log_summary = pipeline_log.get("summary", {})
    pipeline_steps = [
        ("1. YOLO Detection  ", "yolo", len(bboxes) > 0),
        ("2. SAM Segmentation ", "sam", len(masks) > 0 and (masks[0].max() > 0 if masks else False)),
        ("3. RGB-D -> PC      ", "point_cloud", pc is not None and len(pc) > 0),
        ("4. GREAT Affordance  ", "great", hm is not None and hm.std() > 1e-6 if hm is not None else False),
        ("5. VLM Prompt Gen   ", "great", bool(internvl_data)),
        ("6. GraspGen Inference", "graspgen", bool(grasp)),
        ("7. Grasp Planning   ", "graspgen", bool(grasp.get('position', None) is not None)),
        ("8. Simulation Execute", "simulation", metadata.get('pipeline_ok', False)),
    ]
    status_lines = []
    for step_name, log_key, fallback_ok in pipeline_steps:
        # 从日志获取精确状态
        log_step = log_steps.get(log_key, {})
        log_status = log_step.get("status", "")
        if log_status == "ok":
            mark = "  OK"
        elif log_status == "mock":
            mark = "  MOCK"
        elif log_status == "skipped":
            mark = "  SKIP"
        elif log_status in ("fail", "no_detection", "no_masks", "insufficient_points"):
            mark = f"  FAIL({log_status})"
        elif fallback_ok:
            mark = "  OK"
        else:
            mark = "  --"
        # 追加耗时
        elapsed = log_step.get("elapsed_ms", 0)
        time_str = f" {elapsed:.0f}ms" if elapsed > 0 else ""
        status_lines.append(f"  {step_name}  {mark}{time_str}")
    # 添加警告和错误计数
    n_warn = log_summary.get("n_warnings", len(pipeline_log.get("warnings", [])))
    n_err = log_summary.get("n_errors", len(pipeline_log.get("errors", [])))
    if n_warn > 0 or n_err > 0:
        status_lines.append(f"  ── Warnings: {n_warn}  Errors: {n_err} ──")

    # InternVL text lines — v6: enhanced display with graspable parts
    vlm_lines = []
    text_human = internvl_data.get('text_human', metadata.get('text_human', []))
    text_object = internvl_data.get('text_object', metadata.get('text_object', []))
    contact_parts = internvl_data.get('object_contact_parts', internvl_data.get('contact_parts', []))
    graspable_parts = internvl_data.get('graspable_parts', internvl_data.get('grip_parts', []))
    model_name = internvl_data.get('model', '')
    prompt_source = internvl_data.get('prompt_source', internvl_data.get('source', ''))

    if text_human or text_object or contact_parts or graspable_parts:
        vlm_lines.append("=== InternVL / GREAT Text Knowledge ===")
        if model_name:
            vlm_lines.append(f"  Model: {model_name}  |  Source: {prompt_source}")

        # text_human phrases
        if text_human:
            if isinstance(text_human, list):
                for th in text_human:
                    # Split comma-joined phrases for readability
                    parts = [p.strip() for p in th.split(",") if p.strip()]
                    for p in parts:
                        vlm_lines.append(f"  >> {p}")
            else:
                vlm_lines.append(f"  >> {str(text_human)}")

        # text_object
        if text_object:
            to = text_object[0] if isinstance(text_object, list) else str(text_object)
            vlm_lines.append(f"  text_object: {to}")

        # graspable_parts (key for grasping tasks)
        if graspable_parts:
            gp_str = ", ".join(str(p) for p in graspable_parts if str(p).strip())
            if gp_str:
                vlm_lines.append(f"  *** GRASPABLE PARTS: {gp_str} ***")

        # object_contact_parts
        if contact_parts:
            cp_str = ", ".join(str(p) for p in contact_parts if str(p).strip())
            if cp_str:
                vlm_lines.append(f"  object_contact_parts: {cp_str}")

        # raw response preview
        raw_resp = internvl_data.get('raw_response', '')
        if raw_resp and len(raw_resp) > 10:
            preview = raw_resp[:300].replace('\n', ' ')
            vlm_lines.append(f"  raw_preview: {preview}...")

    total_w = grid.shape[1]

    # 流水线状态
    status_panel = _render_text_panel(status_lines, "Pipeline Status", total_w, 20)
    bottom_parts = [status_panel]

    if vlm_lines:
        text_panel = _render_text_panel(vlm_lines, "VLM Text Reasoning (InternVL + GREAT)", total_w, 20)
        bottom_parts.insert(0, text_panel)

    bottom = np.vstack(bottom_parts)

    # 最终拼接
    final = np.vstack([grid, bottom])

    # v8: 在顶部添加物体名称横幅
    obj_name = internvl_data.get("object_name", "")
    if not obj_name and mask_labels:
        obj_name = mask_labels[0].get("cls_name", "") if mask_labels else ""
    if not obj_name:
        obj_name = metadata.get("object_name", metadata.get("frame", ""))
    if obj_name:
        banner_h = 36
        banner = np.full((banner_h, final.shape[1], 3), 50, dtype=np.uint8)
        cv2.putText(banner, f"Object: {obj_name}", (14, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.rectangle(banner, (0, 0), (banner.shape[1]-1, banner_h-1), (120, 120, 120), 1)
        final = np.vstack([banner, final])

    # 添加全局边框
    cv2.rectangle(final, (0, 0), (final.shape[1]-1, final.shape[0]-1), (100, 100, 100), 2)

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    cv2.imwrite(output_path, final)
    print(f"  -> {output_path}  ({final.shape[1]}x{final.shape[0]})")

    # P1-A: 保存单独的 panel 原图到 panels/ 子目录
    if save_panels:
        panels_dir = os.path.join(frame_dir, "panels")
        os.makedirs(panels_dir, exist_ok=True)
        panel_names = [
            ("01_rgb_input.png",         panel_rgb),
            ("02_depth_jet.png",         panel_depth),
            ("03_detection_bbox.png",    panel_detect),
            ("04_sam_overlay.png",       panel_sam),
            ("05_mask_binary.png",       panel_mask_binary),
            ("06_mask_clean.png",        panel_mask_clean),
            ("07_pointcloud_3d.png",     panel_pc),
            ("08_summary_table.png",     panel_summary),
        ]
        for name, img in panel_names:
            if img is not None and img.size > 0:
                cv2.imwrite(os.path.join(panels_dir, name), img)

        # 保存 InternVL 文本 (复制或生成纯文本版本)
        text_src = os.path.join(frame_dir, "internvl_text.json")
        if os.path.exists(text_src):
            import shutil
            shutil.copy2(text_src, os.path.join(panels_dir, "09_internvl_text.json"))
            # 也保存纯文本可读版本
            try:
                with open(text_src, "r", encoding="utf-8") as f:
                    tvl = json.load(f)
                txt_lines = []
                for key in ("graspable_parts", "object_contact_parts", "text_human", "text_object"):
                    val = tvl.get(key, "")
                    if val:
                        if isinstance(val, list):
                            txt_lines.append(f"{key}: {', '.join(str(v) for v in val)}")
                        else:
                            txt_lines.append(f"{key}: {val}")
                if txt_lines:
                    with open(os.path.join(panels_dir, "09_internvl_text.txt"), "w", encoding="utf-8") as f:
                        f.write("\n".join(txt_lines))
            except Exception:
                pass

        # 保存 pipeline_log.json 副本
        log_src = os.path.join(frame_dir, "pipeline_log.json")
        if os.path.exists(log_src):
            import shutil
            shutil.copy2(log_src, os.path.join(panels_dir, "00_pipeline_log.json"))

        print(f"  -> panels/ ({len(panel_names)} 张单图 + internvl_text)")

    return output_path


# ── 主入口 ──────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="9 格流水线可视化报告生成器 v6")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--frame", default=None)
    p.add_argument("--n_samples", type=int, default=6)
    args = p.parse_args()

    # 查找结果文件
    res_path = None
    for cand in ["pipeline_results.json", "dual_results.json"]:
        cp = os.path.join(args.output_dir, cand)
        if os.path.isfile(cp):
            res_path = cp
            break
    if not res_path:
        print(f"错误: 找不到结果文件在 {args.output_dir}")
        sys.exit(1)

    with open(res_path) as f:
        data = json.load(f)
    results = data.get("results", [])

    # 分类成功/失败
    success = [r for r in results if r.get("success") or r.get("grasp_success")]
    failed = [r for r in results
              if (r.get("success") is False or r.get("grasp_success") is False)]

    print(f"Total: {len(results)}, OK: {len(success)}, FAIL: {len(failed)}")

    # 选择样本
    samples = []
    if args.frame:
        for r in results:
            fname = r.get("frame", r.get("target", ""))
            if args.frame in str(fname):
                samples.append(r)
        if not samples:
            print(f"警告: 未找到帧 '{args.frame}'，使用自动选择")
            args.frame = None

    if not args.frame:
        n_each = max(1, args.n_samples // 2)
        samples = sorted(success, key=lambda r: r.get("score", 0), reverse=True)[:n_each]
        samples += sorted(failed, key=lambda r: r.get("score", 0), reverse=True)[:n_each]

    viz_dir = os.path.join(args.output_dir, "visualizations")
    os.makedirs(viz_dir, exist_ok=True)

    for r in samples:
        scene_id = r.get('scene', 0)
        if isinstance(scene_id, str):
            scene_str = scene_id
        else:
            scene_str = f"{scene_id:03d}"
        fname = r.get("frame", r.get("target",
                   f"scene_{scene_str}_{r.get('target', 'unknown')}"))
        frame_dir = os.path.join(args.output_dir, fname)

        if not os.path.isdir(frame_dir):
            for d in os.listdir(args.output_dir):
                if fname in d and os.path.isdir(os.path.join(args.output_dir, d)):
                    frame_dir = os.path.join(args.output_dir, d)
                    fname = d
                    break
        if not os.path.isdir(frame_dir):
            print(f"  SKIP {fname}: 无中间文件目录")
            continue

        out_path = os.path.join(viz_dir, f"{fname}_pipeline.png")
        render_pipeline_report(frame_dir, out_path, metadata={
            'score': r.get('score', 0),
            'position': r.get('position', [0, 0, 0]),
            'pipeline_ok': bool(r.get('success') or r.get('grasp_success')),
            'vlm': r.get('vlm_model', 'InternVL3_5-8B'),
            'great_source': r.get('great_prompt_source', 'template'),
        })

    print(f"\n可视化报告已保存至: {viz_dir}/")


if __name__ == "__main__":
    main()
