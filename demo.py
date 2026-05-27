#!/usr/bin/env python3
"""
多模态机械臂抓取规划系统主入口
支持 YOLO26、SAM 3、GREAT、GraspGen、PyBullet 仿真全流程。
"""
import argparse
import sys
import os
import numpy as np
import cv2
import time
import json
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from perception.detection import ObjectDetector
from perception.segmentation import Segmentor
from perception.point_cloud import PointCloudExtractor
from affordance.affordance_predictor import create_affordance_predictor
from planning.grasp_planner import create_grasp_planner
from simulation.sim_env import SimulationEnv

def parse_args():
    parser = argparse.ArgumentParser(description="多模态机械臂抓取规划系统")
    parser.add_argument("--rgb", type=str, default=None, help="RGB 图像路径（若不提供则生成模拟图像）")
    parser.add_argument("--depth", type=str, default=None, help="深度图路径（若不提供则生成模拟深度）")
    parser.add_argument("--instruction", type=str, default="pick up the cup", help="自然语言指令")
    parser.add_argument("--output_dir", type=str, default="./output", help="输出目录")
    parser.add_argument("--visualize", action="store_true", help="是否可视化中间结果")
    parser.add_argument("--run_simulation", action="store_true", help="是否运行仿真")
    parser.add_argument("--skip_grasp_planning", action="store_true", help="仅输出点云和 GREAT heatmap，抓取规划由后续进程完成")
    parser.add_argument("--no_bbox_clip_mask", action="store_true", help="不把 SAM mask 裁剪到 YOLO bbox 内")
    parser.add_argument("--device", type=str, default="auto", help="计算设备（cuda/cpu/mps/auto）")
    parser.add_argument("--camK", type=str, default=None, help="Camera intrinsic matrix path (.npy or JSON), used for RGB-D point-cloud projection")
    parser.add_argument("--yolo_model_path", type=str, default=os.environ.get("YOLO_MODEL", "yolo26s.pt"), help="YOLO model path or model name.")
    parser.add_argument("--sam3_model_path", type=str, default=os.environ.get("SAM3_CHECKPOINT"), help="SAM3 checkpoint path.")
    parser.add_argument("--great_model_path", type=str, default=os.environ.get("GREAT_CHECKPOINT", "models/GREAT.pt"), help="GREAT checkpoint path.")
    parser.add_argument("--mask", type=str, default=None, help="Optional binary or label mask path. When set, detection/SAM are skipped.")
    parser.add_argument("--mask_label", type=int, default=None, help="Label value to extract from --mask. If omitted, nonzero pixels are used.")
    parser.add_argument("--mask_object_name", type=str, default="object", help="Object name used with --mask for text prompting.")
    parser.add_argument(
        "--great_prompt_source",
        choices=["template", "internvl", "auto"],
        default=os.environ.get("GREAT_PROMPT_SOURCE", "template"),
        help="Text source for GREAT: template or InternVL-generated MHACoT-style knowledge.",
    )
    parser.add_argument(
        "--internvl_model_path",
        type=str,
        default=os.environ.get("INTERNVL_MODEL_DIR"),
        help="Local InternVL model directory or Hugging Face model id.",
    )
    return parser.parse_args()

def generate_mock_data():
    """生成模拟 RGB‑D 数据用于测试"""
    H, W = 480, 640
    # RGB 图像：随机颜色背景，中间一个彩色矩形代表物体
    rgb = np.random.randint(0, 255, (H, W, 3), dtype=np.uint8)
    cv2.rectangle(rgb, (W//4, H//4), (3*W//4, 3*H//4), (0, 255, 0), -1)
    # 深度图：假设物体在 0.5‑0.8 米之间
    depth = np.ones((H, W), dtype=np.uint16) * 800  # 毫米
    depth[H//4:3*H//4, W//4:3*W//4] = 600
    return rgb, depth

def save_images(rgb, depth, output_dir):
    """保存图像到输出目录"""
    os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(os.path.join(output_dir, "rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(output_dir, "depth.png"), depth)
    print(f"图像已保存至 {output_dir}")

def _resize_mask(mask, shape_hw):
    """Return a binary uint8 mask at image resolution."""
    H, W = shape_hw
    mask = np.asarray(mask)
    if mask.shape[:2] != (H, W):
        mask = cv2.resize(mask.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8)

def prepare_masks(masks, bboxes, shape_hw, clip_to_bbox=True):
    """Normalize SAM masks and collect QA stats for later inspection."""
    H, W = shape_hw
    prepared = []
    stats = []
    for i, mask in enumerate(masks):
        raw = _resize_mask(mask, (H, W))
        bbox = bboxes[i]["bbox"] if bboxes and i < len(bboxes) else [0, 0, W - 1, H - 1]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W - 1, x2), min(H - 1, y2)

        bbox_mask = np.zeros_like(raw, dtype=np.uint8)
        if x2 >= x1 and y2 >= y1:
            bbox_mask[y1:y2 + 1, x1:x2 + 1] = 1
        raw_area = int(raw.sum())
        outside_area = int((raw * (1 - bbox_mask)).sum())

        final = raw
        if clip_to_bbox:
            final = (raw * bbox_mask).astype(np.uint8)

        final_area = int(final.sum())
        bbox_area = int(bbox_mask.sum())
        stats.append({
            "index": i,
            "bbox_xyxy": [x1, y1, x2, y2],
            "raw_area_pixels": raw_area,
            "raw_area_ratio": raw_area / float(H * W),
            "raw_outside_bbox_pixels": outside_area,
            "raw_outside_bbox_ratio": outside_area / float(max(raw_area, 1)),
            "final_area_pixels": final_area,
            "final_area_ratio": final_area / float(H * W),
            "bbox_coverage_ratio": final_area / float(max(bbox_area, 1)),
            "bbox_clipped": bool(clip_to_bbox),
        })
        prepared.append(final)
    return prepared, stats

def save_mask_outputs(masks, mask_stats, output_dir):
    """Save raw mask arrays/images so segmentation quality can be audited."""
    for i, mask in enumerate(masks):
        np.save(os.path.join(output_dir, f"mask_{i:03d}.npy"), mask.astype(np.uint8))
        cv2.imwrite(os.path.join(output_dir, f"mask_{i:03d}.png"), (mask.astype(np.uint8) * 255))
    with open(os.path.join(output_dir, "mask_stats.json"), "w", encoding="utf-8") as f:
        json.dump(mask_stats, f, ensure_ascii=False, indent=2)

def load_camera_intrinsic(path):
    """Load a 3x3 camera intrinsic matrix for depth-to-point-cloud projection."""
    if not path:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(f"Camera intrinsic file not found: {path}")

    if path.lower().endswith(".npy"):
        mat = np.load(path)
    else:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            if "intrinsic_matrix" in data:
                mat = np.array(data["intrinsic_matrix"], dtype=np.float64)
                if mat.size == 9:
                    mat = mat.reshape(3, 3)
                    if mat[0, 2] == 0 and mat[2, 0] != 0:
                        mat = mat.T
            elif "camK" in data:
                mat = np.array(data["camK"], dtype=np.float64)
            else:
                raise ValueError(f"Unsupported camera intrinsic JSON keys: {sorted(data.keys())}")
        else:
            mat = np.array(data, dtype=np.float64)

    mat = np.asarray(mat, dtype=np.float64)
    if mat.shape != (3, 3):
        raise ValueError(f"Camera intrinsic must be 3x3, got {mat.shape} from {path}")
    return mat

def load_provided_mask(path, label_value, shape_hw):
    """Load an explicit binary or label mask and synthesize a bbox for downstream code."""
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Mask file not found or unreadable: {path}")
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    if label_value is None:
        mask = (raw > 0).astype(np.uint8)
    else:
        mask = (raw == int(label_value)).astype(np.uint8)
    mask = _resize_mask(mask, shape_hw)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise ValueError(f"Provided mask is empty: {path} label={label_value}")
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    return mask, bbox

def draw_fixed_masks(rgb_img, masks, color=(255, 64, 64), alpha=0.45):
    """Deterministic mask overlay for cleaner QA than random-color masks."""
    img = rgb_img.copy().astype(np.float32)
    color_arr = np.array(color, dtype=np.float32)
    for mask in masks:
        hit = mask > 0
        img[hit] = img[hit] * (1 - alpha) + color_arr * alpha
    return img.clip(0, 255).astype(np.uint8)

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 自动检测设备（本地 Mac 强制 CPU，真实 A100 环境用 CUDA）
    if args.device == "auto":
        import torch
        if torch.cuda.is_available():
            args.device = "cuda"
        else:
            args.device = "cpu"  # MPS 兼容性问题，统一用 CPU
    
    print("=== 多模态机械臂抓取规划系统启动 ===")
    print(f"使用设备: {args.device}")
    
    # 1. 加载或生成 RGB‑D 数据
    if args.rgb and args.depth:
        rgb_img = cv2.imread(args.rgb)
        rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
        depth_img = cv2.imread(args.depth, cv2.IMREAD_ANYDEPTH)
    else:
        print("未提供图像，生成模拟数据...")
        rgb_img, depth_img = generate_mock_data()
        save_images(rgb_img, depth_img, args.output_dir)
    
    # 2. 物体检测与分割
    print("步骤1: 物体检测与分割...")
    detector = ObjectDetector(model_name=args.yolo_model_path, device=args.device)
    segmentor = Segmentor(model_type='sam3', device=args.device, model_path=args.sam3_model_path)
    
    if args.mask:
        print(f"Using provided mask: {args.mask}, label={args.mask_label}")
        mask, bbox = load_provided_mask(args.mask, args.mask_label, rgb_img.shape[:2])
        masks = [mask]
        bboxes = [{'bbox': bbox, 'conf': 1.0, 'cls': 0, 'cls_name': args.mask_object_name}]
        print(f"Using provided mask object: {args.mask_object_name}, bbox={bbox}")
    else:
        bboxes = detector.detect(rgb_img)
        print(f"检测到 {len(bboxes)} 个物体")
        masks = segmentor.segment(rgb_img, bboxes)
        print(f"生成 {len(masks)} 个掩码")
    
    # 若未检测到物体，生成默认全图掩码作为回退
    if not bboxes or not masks:
        print("未检测到物体，使用全图掩码作为回退...")
        H, W = rgb_img.shape[:2]
        mask = np.ones((H, W), dtype=np.uint8)
        masks = [mask]
        bboxes = [{'bbox': [0, 0, W, H], 'conf': 1.0, 'cls': 0, 'cls_name': 'object'}]

    masks, mask_stats = prepare_masks(
        masks,
        bboxes,
        rgb_img.shape[:2],
        clip_to_bbox=not args.no_bbox_clip_mask,
    )
    save_mask_outputs(masks, mask_stats, args.output_dir)
    
    if args.visualize:
        # 绘制检测框与掩码
        bbox_img = detector.draw_bboxes(rgb_img, bboxes)
        mask_img = segmentor.draw_masks(rgb_img, masks)
        clean_mask_img = draw_fixed_masks(rgb_img, masks)
        cv2.imwrite(os.path.join(args.output_dir, "detection.png"), cv2.cvtColor(bbox_img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(args.output_dir, "segmentation.png"), cv2.cvtColor(mask_img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(args.output_dir, "segmentation_clean.png"), cv2.cvtColor(clean_mask_img, cv2.COLOR_RGB2BGR))

    # 官方 SAM3 模型很大；分割完成后释放显存，避免后续 GREAT/GraspGen 阶段被挤爆。
    try:
        del segmentor
        del detector
        if args.device == "cuda":
            import torch
            torch.cuda.empty_cache()
        print("已释放检测/分割模型显存")
    except Exception as exc:
        print(f"释放检测/分割模型显存时跳过: {exc}")
    
    # 3. 点云提取
    print("步骤2: 点云提取...")
    camera_intrinsic = load_camera_intrinsic(args.camK)
    if camera_intrinsic is not None:
        print(f"Loaded camera intrinsic from {args.camK}: {camera_intrinsic.tolist()}")
    pc_extractor = PointCloudExtractor(camera_intrinsic=camera_intrinsic)
    object_point_clouds = pc_extractor.extract(rgb_img, depth_img, masks)
    if not object_point_clouds:
        print("未提取到点云，退出")
        return
    # 选择第一个物体
    target_pc = object_point_clouds[0]
    target_pc = pc_extractor.downsample(target_pc, target_num=2048)
    print(f"目标点云形状: {target_pc.shape}")
    
    # 4. 可供性预测
    print("步骤3: 可供性预测...")
    affordance_predictor = create_affordance_predictor(
        'great',
        model_path=args.great_model_path,
        device=args.device,
        prompt_source=args.great_prompt_source,
        prompt_model_path=args.internvl_model_path,
        prompt_output_path=os.path.join(args.output_dir, "great_prompt.json"),
    )
    # 获取检测到的物体名称（用于生成文本知识）
    obj_name = bboxes[0].get('cls_name', 'object') if bboxes else 'object'
    heatmap = affordance_predictor.predict(rgb_img, target_pc, args.instruction, object_name=obj_name)
    print(f"热力图形状: {heatmap.shape}, 均值: {heatmap.mean():.3f}")
    
    # 5. 抓取规划
    print("步骤4: 抓取规划...")
    if args.skip_grasp_planning:
        print("跳过内置抓取规划；可在释放视觉/GREAT 显存后由外部 GraspGen server 生成真实抓取。")
        best_idx = int(np.argmax(heatmap))
        position = target_pc[best_idx].copy()
        position[2] += 0.02
        grasp_pose = {
            'position': position,
            'orientation': np.array([0, 0, 0, 1]),
            'score': 0.0,
            'source': 'skipped',
        }
    else:
        grasp_planner = create_grasp_planner('graspgen', model_path='models/graspgen.pth', device=args.device)
        grasp_pose = grasp_planner.plan(target_pc, heatmap)
    print(f"抓取位姿: 位置 {grasp_pose['position']}, 分数 {grasp_pose['score']:.3f}")
    
    # 6. 仿真执行（可选）
    if args.run_simulation:
        print("步骤5: 仿真执行...")
        sim_env = SimulationEnv(gui=True)
        # 加载一个简单的物体模型（此处使用 YCB 物体，假设已下载）
        try:
            sim_env.load_ycb_object("003_cracker_box", position=grasp_pose['position'])
        except:
            print("YCB 物体未找到，使用默认方块")
            # 加载一个方块作为替代
            import pybullet as p
            cube = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05,0.05,0.05])
            p.createMultiBody(baseMass=0.1, baseCollisionShapeIndex=cube, basePosition=grasp_pose['position'])
        
        success = sim_env.execute_grasp(grasp_pose)
        if success:
            print("抓取成功！")
        else:
            print("抓取失败。")
        time.sleep(2)
        sim_env.disconnect()
    
    # 7. 保存结果
    print("步骤6: 保存结果...")
    np.save(os.path.join(args.output_dir, "point_cloud.npy"), target_pc)
    np.save(os.path.join(args.output_dir, "heatmap.npy"), heatmap)
    with open(os.path.join(args.output_dir, "grasp_pose.txt"), "w") as f:
        f.write(f"position: {grasp_pose['position']}\n")
        f.write(f"orientation: {grasp_pose['orientation']}\n")
        f.write(f"score: {grasp_pose['score']}\n")
        if 'source' in grasp_pose:
            f.write(f"source: {grasp_pose['source']}\n")
    
    print("=== 流程结束 ===")
    print(f"所有输出已保存至 {args.output_dir}")

if __name__ == "__main__":
    main()
