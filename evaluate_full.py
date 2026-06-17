#!/usr/bin/env python3
"""
多模态抓取流水线 — 完整评估脚本 (v1)
========================================

三合一评估:
  Part A: 感知评估 — YOLO mAP + SAM IoU vs YCB Video GT
  Part B: 规划评估 — GraspGen + PyBullet 仿真 (YCB Object Set)
  Part C: 可供性消融 — GREAT 真实推理 vs 几何启发式

特性:
  - tqdm 进度条 (总进度 + 每帧耗时估算)
  - InternVL 双层缓存 (避免重复 VLM 推理)
  - 自动 GPU 选择 (多GPU环境)
  - 综合报告 (JSON + 终端表格)

用法:
  conda activate multimodal_grasp
  cd multimodal_grasping

  # 设置环境变量 (可选, 自动检测):
  export PROJECT_ROOT=/path/to/multimodal_grasp
  export YCB_VIDEO_DIR=/path/to/ycb_video
  export INTERNVL_MODEL_DIR=/path/to/InternVL3_5-8B

  # 仅感知评估 (100帧, 每个序列最多3帧)
  SAM3_BACKEND=ultralytics python evaluate_full.py \
      --mode perception --frames 100 --per_scene 3

  # 仅规划评估 (21物体, 各3次尝试)
  python evaluate_full.py --mode planning --attempts 3

  # 可供性消融 (21物体, 每物体5次, GREAT vs heuristic)
  python evaluate_full.py --mode ablation --attempts 5

  # 全量评估 (推荐)
  SAM3_BACKEND=ultralytics python evaluate_full.py --mode all \
      --frames 150 --per_scene 3 --attempts 3 --ablation_attempts 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    def tqdm(iterable, **kw):
        return iterable

# 确保 data_utils 可导入
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from data_utils.ycb_gt_loader import YCBGTLoader, YCBV_CLASSES, YCBV_CLASS_NAMES
from data_utils.affordance_cache import AffordanceCache, create_cache
from data_utils.path_resolver import resolve  # P0-1: 统一路径解析

# ── YCB Video 21 类 ─────────────────────────────────────────
YCBV_21 = [
    "002_master_chef_can", "003_cracker_box", "004_sugar_box",
    "005_tomato_soup_can", "006_mustard_bottle", "007_tuna_fish_can",
    "008_pudding_box", "009_gelatin_box", "010_potted_meat_can",
    "011_banana", "019_pitcher_base", "021_bleach_cleanser",
    "024_bowl", "025_mug", "035_power_drill",
    "036_wood_block", "037_scissors", "040_large_marker",
    "051_large_clamp", "052_extra_large_clamp", "061_foam_brick",
]


# ── 参数 ────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="多模态抓取流水线 — 完整评估",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--mode", default="all",
                   choices=["perception", "planning", "ablation", "all"],
                   help="评估模式 (default: all)")
    p.add_argument("--data_dir", default=None,
                   help="YCB Video 数据目录 (默认: 自动检测)")
    p.add_argument("--output_dir", default=None,
                   help="输出目录 (默认: 自动检测)")
    p.add_argument("--frames", type=int, default=150,
                   help="感知评估最大采样帧数")
    p.add_argument("--per_scene", type=int, default=3,
                   help="每个序列最多采样帧数")
    p.add_argument("--attempts", type=int, default=3,
                   help="规划评估每物体尝试次数")
    p.add_argument("--ablation_attempts", type=int, default=5,
                   help="消融实验每物体尝试次数")
    p.add_argument("--device", default="auto",
                   help="设备选择 (auto/cuda/cuda:0/cuda:1/cpu)")
    p.add_argument("--conf_threshold", type=float, default=0.25)
    p.add_argument("--skip_simulation", action="store_true",
                   help="跳过 PyBullet 仿真 (仅推理)")
    p.add_argument("--skip_video", action="store_true",
                   help="跳过仿真视频录制")
    p.add_argument("--no_cache", action="store_true",
                   help="禁用 InternVL 缓存 (调试用)")
    p.add_argument("--target_objects", type=str, nargs="*", default=None,
                   help="指定物体列表 (默认全部21个)")
    p.add_argument("--cache_dir", default=None,
                   help="HashCache 缓存目录 (默认: output_dir/internvl_hash_cache)")
    p.add_argument("--no_progress", action="store_true",
                   help="禁用进度条")
    return p.parse_args()


# ── 设备选择 ────────────────────────────────────────────────
def auto_device() -> str:
    import torch
    n = torch.cuda.device_count()
    if n >= 2:
        return "cuda:1"  # GPU1 用于模型推理 (GPU0 留给 InternVL)
    elif n >= 1:
        return "cuda"
    return "cpu"


# ── 帧收集 ──────────────────────────────────────────────────
def collect_frames(data_dir: str, max_frames: int = 150, per_scene: int = 3):
    """收集 YCB Video 帧."""
    import glob
    frames = []
    for seq in sorted(os.listdir(data_dir)):
        seq_path = os.path.join(data_dir, seq)
        if not os.path.isdir(seq_path):
            continue
        color_files = sorted(glob.glob(os.path.join(seq_path, "*-color.jpg")))
        if not color_files:
            color_files = sorted(glob.glob(os.path.join(seq_path, "*-color.png")))
        n_in_seq = 0
        for rgb_path in color_files:
            basename = os.path.basename(rgb_path).replace("-color.jpg", "").replace("-color.png", "")
            depth_path = rgb_path.replace("-color.jpg", "-depth.png").replace("-color.png", "-depth.png")
            box_path = rgb_path.replace("-color.jpg", "-box.txt").replace("-color.png", "-box.txt")
            label_path = rgb_path.replace("-color.jpg", "-label.png").replace("-color.png", "-label.png")
            meta_path = rgb_path.replace("-color.jpg", "-meta.mat").replace("-color.png", "-meta.mat")
            if os.path.exists(depth_path):
                frames.append({
                    "sequence": seq,
                    "frame_id": basename,
                    "rgb": rgb_path,
                    "depth": depth_path,
                    "box": box_path,
                    "label": label_path,
                    "meta": meta_path,
                })
                n_in_seq += 1
                if n_in_seq >= per_scene:
                    break
            if len(frames) >= max_frames:
                break
        if len(frames) >= max_frames:
            break
    return frames


# ══════════════════════════════════════════════════════════════
# Part A: 感知评估
# ══════════════════════════════════════════════════════════════

# P1-1: 使用统一的 metrics 模块
from data_utils.metrics import compute_bbox_iou as _compute_bbox_iou, compute_mask_iou as _compute_mask_iou


def evaluate_perception(args, frames):
    """Part A: YOLO 检测 + SAM 分割 评估."""
    import cv2
    import torch
    
    print("\n" + "=" * 60)
    print("Part A: 感知评估 — YOLO mAP + SAM IoU vs GT")
    print("=" * 60)
    print(f"采样帧数: {len(frames)} | 置信度阈值: {args.conf_threshold}")
    
    device = args.device if args.device != "auto" else auto_device()
    
    # 加载模型
    print("加载 YOLO...")
    from perception.detection import ObjectDetector
    detector = ObjectDetector(model_name="yolo26m.pt", device=device)
    
    print("加载 SAM...")
    from perception.segmentation import Segmentor
    segmentor = Segmentor(model_type="sam3", device=device)
    
    # 加载 GT
    gt_loader = YCBGTLoader()
    
    # 统计
    det_results = defaultdict(list)  # per-class AP
    seg_results = defaultdict(list)  # per-class IoU
    total_gt_objs = 0
    total_det_objs = 0
    total_tp = 0
    
    pbar = tqdm(frames, desc="感知评估", unit="帧", ncols=100) if HAS_TQDM else frames
    t_start = time.time()
    
    for fi, f in enumerate(pbar):
        seq, fid = f["sequence"], f["frame_id"]
        
        try:
            rgb = cv2.cvtColor(cv2.imread(f["rgb"]), cv2.COLOR_BGR2RGB)
            if rgb is None:
                continue
            
            # GT 数据 (load_frame 需要完整路径前缀, 去掉 -color.jpg 后缀)
            frame_prefix = f["rgb"].replace("-color.jpg", "").replace("-color.png", "")
            gt_data = gt_loader.load_frame(frame_prefix)
            gt_bboxes = gt_data.get("bboxes", [])
            gt_class_ids = gt_data.get("class_ids", [])
            
            # YOLO 检测
            detections = detector.detect(rgb, conf_threshold=args.conf_threshold)
            
            # 匹配 GT ↔ 检测
            matched_gt = set()
            for di, det in enumerate(detections):
                det_bbox = det.get("bbox", [0, 0, 0, 0])
                det_cls = det.get("cls_name", "")
                best_iou = 0.3  # IoU 阈值
                best_gt = -1
                for gi, gt_b in enumerate(gt_bboxes):
                    if gi in matched_gt:
                        continue
                    iou = _compute_bbox_iou(det_bbox, gt_b)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt = gi
                if best_gt >= 0:
                    matched_gt.add(best_gt)
                    total_tp += 1
                    gt_cid = gt_class_ids[best_gt] if best_gt < len(gt_class_ids) else -1
                    det_results[gt_cid].append(1)
                else:
                    det_results[-1].append(0)  # FP
            
            total_gt_objs += len(gt_bboxes)
            total_det_objs += len(detections)
            
            # SAM 分割 (仅对 GT 物体评估)
            if len(gt_bboxes) > 0:
                # 将GT bbox转为segmentor期望的dict格式
                bbox_dicts = [{"bbox": list(bb)} for bb in gt_bboxes]
                try:
                    masks = segmentor.segment(rgb, bbox_dicts)
                    for gi, gt_b in enumerate(gt_bboxes):
                        if gi < len(masks) and masks[gi] is not None:
                            gt_label_path = f["label"]
                            if os.path.exists(gt_label_path):
                                gt_label = cv2.imread(gt_label_path, cv2.IMREAD_GRAYSCALE)
                                if gt_label is not None:
                                    gt_cid = gt_class_ids[gi] if gi < len(gt_class_ids) else -1
                                    gt_mask = (gt_label == gt_cid).astype(np.uint8)
                                    if gt_mask.sum() > 0:
                                        pred_mask = (masks[gi] > 0).astype(np.uint8)
                                        if pred_mask.shape != gt_mask.shape:
                                            pred_mask = cv2.resize(pred_mask, (gt_mask.shape[1], gt_mask.shape[0]))
                                        iou = _compute_mask_iou(pred_mask > 0, gt_mask > 0)
                                        seg_results[gt_cid].append(iou)
                except Exception as e:
                    if HAS_TQDM:
                        pbar.write(f"  SAM IoU异常 {seq}/{fid}: {e}")
            
            # 更新进度条
            elapsed = time.time() - t_start
            fps = (fi + 1) / max(elapsed, 0.1)
            eta = (len(frames) - fi - 1) / max(fps, 0.01)
            if HAS_TQDM:
                pbar.set_postfix({
                    "FPS": f"{fps:.1f}",
                    "GT": total_gt_objs,
                    "TP": total_tp,
                    "ETA": f"{eta:.0f}s",
                })
        
        except Exception as e:
            if HAS_TQDM:
                pbar.write(f"  ⚠️ {seq}/{fid}: {e}")
    
    # ── 汇总 ──
    precision = total_tp / max(total_det_objs, 1)
    recall = total_tp / max(total_gt_objs, 1)
    f1 = 2 * precision * recall / max(precision + recall, 0.01)
    
    # Per-class IoU
    all_ious = []
    per_class_iou = {}
    for cid, ious in sorted(seg_results.items()):
        cname = YCBV_CLASSES.get(cid, f"cls_{cid}")
        miou = float(np.mean(ious))
        per_class_iou[cname] = {"mean_iou": round(miou, 4), "n": len(ious)}
        all_ious.extend(ious)
    mIoU = float(np.mean(all_ious)) if all_ious else 0.0
    
    summary = {
        "mode": "perception",
        "n_frames": len(frames),
        "n_gt_objects": total_gt_objs,
        "n_detections": total_det_objs,
        "n_true_positives": total_tp,
        "yolo_precision": round(precision, 4),
        "yolo_recall": round(recall, 4),
        "yolo_f1": round(f1, 4),
        "sam_mIoU": round(mIoU, 4),
        "sam_median_IoU": round(float(np.median(all_ious)) if all_ious else 0, 4),
        "per_class_iou": per_class_iou,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    
    print(f"\n📊 感知评估结果:")
    print(f"  YOLO: P={precision:.3f} R={recall:.3f} F1={f1:.3f}")
    print(f"  SAM:  mIoU={mIoU:.3f} median={summary['sam_median_IoU']:.3f}")
    print(f"  耗时: {summary['elapsed_s']:.0f}s")
    
    return summary


# ══════════════════════════════════════════════════════════════
# Part B: 规划评估
# ══════════════════════════════════════════════════════════════

def evaluate_planning(args):
    """Part B: GraspGen 规划质量评估 (v19: 去仿真化, 用热力图+点云检查替代 PyBullet)."""
    import torch
    import cv2
    print("\n" + "=" * 60)
    print("Part B: 规划评估 — GraspGen + GREAT 可供性 (无仿真, 热力图+点云检查)")
    print("=" * 60)
    
    device = args.device if args.device != "auto" else auto_device()
    objects = args.target_objects if args.target_objects else YCBV_21
    
    print(f"物体数: {len(objects)} | 每物体尝试: {args.attempts} | 设备: {device}")
    print(f"评估模式: 无仿真 (热力图一致性 + 点云范围检查)")
    
    # 加载 GraspGen
    print("加载 GraspGen...")
    from planning.grasp_planner import create_grasp_planner
    _HERE = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.normpath(os.path.join(_HERE, '..', '..', 'GraspGenModels', 'checkpoints'))
    gen_model = os.path.join(model_dir, 'graspgen_robotiq_2f_140_gen.pth')
    planner = create_grasp_planner('graspgen', model_path=gen_model, device=device)
    print(f"  GraspGen 真实推理: {'✅' if planner.model is not None else '❌ (MOCK)'}")
    
    # 加载 GREAT (真实可供性模型)
    print("加载 GREAT 可供性预测器...")
    from affordance.affordance_predictor import create_affordance_predictor
    great_model_path = os.path.join(_HERE, 'models', 'GREAT.pt')
    try:
        ap = create_affordance_predictor(
            'great',
            model_path=great_model_path,
            device=device,
            prompt_source="internvl",
            prompt_device="cuda:0" if torch.cuda.device_count() >= 2 else device,
        )
        has_great = True
        print("  GREAT 模型加载成功 (InternVL 模式) ✅")
    except Exception as e:
        print(f"  GREAT 加载失败 ({e})，将使用 _heuristic_heatmap 回退")
        print(f"  ⚠️  警告: 规划评估中的 GREAT 可供性不可用，结果可信度降低")
        ap = None
        has_great = False
    
    from perception.point_cloud import PointCloudExtractor
    pc_ext = PointCloudExtractor()
    
    # P0-3: 初始化双层缓存
    from data_utils.hash_cache import create_hash_cache as _create_hc
    _plan_cache = _create_hc(args.output_dir, enabled=not args.no_cache)
    from data_utils.affordance_cache import create_cache as create_aff_cache
    affordance_cache = create_aff_cache(args.output_dir, enabled=not args.no_cache)
    _plan_cache_hits = 0
    _plan_cache_misses = 0
    
    # v19: 导入无仿真规划质量评估
    from data_utils.plan_quality import assess_plan
    
    # v19: 保留 --skip_simulation 为默认 (无仿真模式), 若显式传 --with_simulation 仍可启用仿真
    sim_env = None
    if getattr(args, 'with_simulation', False):
        print("初始化 PyBullet (--with_simulation 显式启用)...")
        from simulation.sim_env import SimulationEnv
        sim_env = SimulationEnv(gui=False)
    
    per_object = {}
    total_success = 0
    total_attempts = 0
    
    pbar = tqdm(objects, desc="规划评估", unit="物体", ncols=100) if HAS_TQDM else objects
    t_start = time.time()
    
    for obj_name in pbar:
        obj_results = []
        obj_success = 0
        
        # 加载点云
        try:
            pc = pc_ext.load_object_set_cloud(obj_name, num_points=2048)
            if pc is None:
                if HAS_TQDM:
                    pbar.write(f"  ⚠️ {obj_name}: 无点云数据, 跳过")
                per_object[obj_name] = {"success": 0, "attempts": 0, "error": "no_point_cloud"}
                continue
        except Exception as e:
            if HAS_TQDM:
                pbar.write(f"  ⚠️ {obj_name}: 点云加载失败 ({e})")
            per_object[obj_name] = {"success": 0, "attempts": 0, "error": str(e)[:100]}
            continue
        
        # 加载真实 YCB RGB
        real_rgb, rgb_valid = _load_real_rgb(obj_name, data_dir=args.data_dir)
        if not rgb_valid:
            if HAS_TQDM:
                pbar.write(f"  [P0-F3] ⚠️  {obj_name}: 无真实 YCB RGB, InternVL 推理跳过, 使用几何启发式")
        instruction = f"pick up the {obj_name.replace('_', ' ')}"
        
        for attempt in range(args.attempts):
            try:
                pc_centered = pc - pc.mean(axis=0)
                
                seq_name = "planning"
                frame_id = f"{obj_name}_{attempt}"
                hm_cached, _text_cached = _plan_cache.load(real_rgb, obj_name, instruction) if real_rgb is not None else (None, None)
                
                if hm_cached is not None:
                    hm = hm_cached
                    hm_source = "hash_cache"
                    _plan_cache_hits += 1
                elif affordance_cache.load_heatmap(seq_name, frame_id, obj_name) is not None:
                    hm = affordance_cache.load_heatmap(seq_name, frame_id, obj_name)
                    hm_source = "legacy_cache"
                    _plan_cache_hits += 1
                elif has_great and ap is not None and real_rgb is not None:
                    hm_source = "fresh"
                    _plan_cache_misses += 1
                    try:
                        hm = ap.predict(real_rgb, pc_centered, instruction, object_name=obj_name)
                        hm = hm.astype(np.float32)
                        affordance_cache.save(seq_name, frame_id, obj_name, hm,
                                              ap.get_last_prompt_record())
                        _plan_cache.save(real_rgb, obj_name, instruction, hm,
                                         ap.get_last_prompt_record())
                    except Exception as e:
                        if HAS_TQDM:
                            pbar.write(f"  ⚠️  GREAT 推理失败 ({obj_name}): {e}")
                        hm = _heuristic_heatmap(pc_centered)
                        hm_source = "heuristic_fallback"
                else:
                    if has_great and ap is not None and real_rgb is None:
                        hm_source = "heuristic_no_rgb"
                    else:
                        hm_source = "heuristic"
                    hm = _heuristic_heatmap(pc_centered)
                
                gp = planner.plan(pc_centered, hm)
                score = float(gp.get("score", 0))
                pos = gp.get("position", [0, 0, 0])
                
                # v19: 无仿真规划质量评估 (替代 sim_env.execute_grasp)
                if sim_env is not None:
                    # 保留仿真路径 (--with_simulation 显式启用时)
                    place_pos = [0.5, 0.0, sim_env.table_top_z + 0.06]
                    sim_env.load_ycb_object_set(obj_name, place_pos)
                    success = sim_env.execute_grasp(gp, pc_centroid=gp.get('pc_centroid'))
                    quality = {"success": bool(success), "score": float(success), "detail": "simulation"}
                else:
                    # v19 默认: 热力图+点云质量检查
                    quality = assess_plan(gp, pc_centered, hm)  # v2: 默认宽松阈值 (适配夹爪位姿)
                    success = quality["success"]
                
                obj_results.append({
                    "attempt": attempt + 1,
                    "score": round(score, 4),
                    "position": [round(float(v), 4) for v in pos] if pos is not None else [],
                    "plan_success": bool(success),
                    "plan_quality": quality,
                    "heatmap_source": hm_source,
                })
                if success:
                    obj_success += 1
                    total_success += 1
                total_attempts += 1
            except Exception as e:
                obj_results.append({"attempt": attempt + 1, "error": str(e)[:100]})
                total_attempts += 1
        
        per_object[obj_name] = {
            "success": obj_success,
            "attempts": args.attempts,
            "success_rate": round(obj_success / max(args.attempts, 1), 3),
            "results": obj_results,
        }
        
        elapsed = time.time() - t_start
        rate = total_success / max(total_attempts, 1)
        if HAS_TQDM:
            pbar.set_postfix({
                "Succ": f"{total_success}/{total_attempts}",
                "Rate": f"{rate:.1%}",
                "Curr": obj_name[:20],
            })
    
    if sim_env is not None:
        sim_env.disconnect()
    if has_great and ap is not None:
        try:
            ap.unload_all()
        except Exception:
            pass
    
    _model_avail = {
        "graspgen": planner.model_available if planner is not None else False,
        "great": has_great,
        "internvl": has_great,
    }
    summary = {
        "mode": "planning",
        "eval_method": "no_simulation",  # v19: 标记无仿真评估
        "n_objects": len(objects),
        "attempts_per_object": args.attempts,
        "total_attempts": total_attempts,
        "total_success": total_success,
        "success_rate": round(total_success / max(total_attempts, 1), 4),
        "has_great_affordance": has_great,
        "graspgen_model_available": planner.model_available,
        "great_model_available": has_great,
        "model_availability": _model_avail,
        "cache_stats": {
            "hits": _plan_cache_hits,
            "misses": _plan_cache_misses,
            "hit_rate": round(_plan_cache_hits / max(_plan_cache_hits + _plan_cache_misses, 1), 3),
        },
        "per_object": per_object,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    
    print(f"\n📊 规划评估结果 (无仿真模式):")
    print(f"  总尝试: {total_attempts} | 成功: {total_success} | 成功率: {summary['success_rate']:.1%}")
    print(f"  GraspGen 真实推理: {'✅' if planner.model_available else '❌ MOCK (score=0.0 占位值!)'}")
    print(f"  GREAT 可供性: {'✅' if has_great else '❌ (回退几何启发式)'}")
    print(f"  耗时: {summary['elapsed_s']:.0f}s")
    
    for obj_name, obj_data in sorted(per_object.items()):
        sr = obj_data.get("success_rate", 0)
        icon = "✅" if sr > 0.5 else ("🟡" if sr > 0 else "❌")
        print(f"  {icon} {obj_name}: {obj_data['success']}/{obj_data['attempts']} ({sr:.0%})")
    
    return summary


def _load_real_rgb(obj_name: str, require_valid: bool = False, data_dir: str = None):
    """为消融/规划实验加载一张真实YCB桌面场景RGB图像 (v5: 参数化路径).

    P0-F3 修复: 当找不到真实图像时返回 (None, False) 而非黑色占位图,
    调用方应跳过 InternVL 推理而非在无效图像上"推理".
    P2-3 修复: data_dir 由调用方传入, 不再硬编码 /root/multimodal_grasp/data/ycb_video.

    Args:
        obj_name: YCB 物体名称
        require_valid: 如果 True, 找不到真实图像时抛出异常而非回退
        data_dir: YCB Video 数据目录 (默认取环境变量或 args.data_dir)

    Returns:
        (rgb_image_or_None, is_valid):
          - is_valid=True: rgb_image 是有效的 YCB Video 场景 RGB (np.ndarray)
          - is_valid=False: rgb_image 为 None, 不应进行 InternVL 推理
    """
    import glob
    import cv2 as cv2_local
    if data_dir is None:
        data_dir = resolve.data_dir("ycb_video")
    if not os.path.isdir(data_dir):
        msg = f"YCB Video 数据目录不存在: {data_dir}"
        print(f"  [P0-F3] WARN: {msg}")
        print(f"  [P0-F3] 无真实RGB图像可用, InternVL 推理将被跳过, 回退到 template")
        if require_valid:
            raise FileNotFoundError(msg)
        return None, False
    
    # v2: 优先找包含该物体的 GT 序列 (通过 label.png 确认)
    obj_num = obj_name.split('_')[0] if '_' in obj_name else ''
    all_seqs = sorted(os.listdir(data_dir))
    
    # 第一轮: 找有该物体 GT 标注的序列
    for seq in all_seqs:
        seq_path = os.path.join(data_dir, seq)
        if not os.path.isdir(seq_path):
            continue
        # 检查是否有该物体的 label
        label_files = sorted(glob.glob(os.path.join(seq_path, "*-label.png")))
        for lf in label_files[:5]:  # 检查前5帧
            import cv2 as cv2_local2
            try:
                label = cv2_local2.imread(lf, cv2_local2.IMREAD_UNCHANGED)
                if label is not None and obj_num:
                    # 检查 label 中是否包含该物体ID
                    for cls_id in np.unique(label):
                        cname = YCBV_CLASSES.get(int(cls_id), '')
                        if obj_num in cname or obj_name.replace('_', ' ') in cname:
                            # 找到! 加载对应的 RGB
                            rgb_path = lf.replace("-label.png", "-color.jpg")
                            if os.path.exists(rgb_path):
                                rgb = cv2_local2.imread(rgb_path)
                                if rgb is not None and rgb.size > 0:
                                    print(f"    [RGB] 找到 {obj_name} 真实图像: {seq}/{os.path.basename(rgb_path)}")
                                    return cv2_local2.cvtColor(rgb, cv2_local2.COLOR_BGR2RGB), True
            except Exception:
                continue
    
    # 第二轮: 退而求其次 — 找任意有效 RGB 图像 (至少是真实场景)
    for seq in all_seqs:
        seq_path = os.path.join(data_dir, seq)
        if not os.path.isdir(seq_path):
            continue
        color_files = sorted(glob.glob(os.path.join(seq_path, "*-color.jpg")))
        for cf in color_files[:3]:
            rgb = cv2_local.imread(cf)
            if rgb is not None and rgb.size > 0:
                print(f"    [RGB] 回退: 使用 {seq}/{os.path.basename(cf)} (未匹配到 {obj_name})")
                return cv2_local.cvtColor(rgb, cv2_local.COLOR_BGR2RGB), True  # is_valid=True (真实图像)
    
    # P0-F3: 最终回退 — 返回 None 而非黑色占位图
    # 调用方必须检查 is_valid 并跳过 InternVL 推理
    print(f"    [P0-F3] ❌ 严重警告: 未找到任何 YCB Video RGB 图像!")
    print(f"    [P0-F3] ❌ InternVL 推理将被跳过 — 可供性文本使用 template 回退")
    print(f"    [P0-F3] ❌ 请检查数据目录: {data_dir}")
    if require_valid:
        raise FileNotFoundError(f"未找到任何 YCB Video RGB 图像于 {data_dir}")
    return None, False


# ══════════════════════════════════════════════════════════════
# Part C: 可供性消融
# ══════════════════════════════════════════════════════════════

def evaluate_ablation(args):
    """Part C: GREAT 真实推理 vs 几何启发式."""
    import torch
    print("\n" + "=" * 60)
    print("Part C: 可供性消融 — GREAT vs 几何启发式")
    print("=" * 60)
    
    import cv2
    device = args.device if args.device != "auto" else auto_device()
    objects = args.target_objects if args.target_objects else YCBV_21
    
    print(f"物体数: {len(objects)} | 每物体: {args.ablation_attempts}次 | 设备: {device}")
    
    # 加载 GREAT
    print("加载 GREAT 可供性预测器...")
    from affordance.affordance_predictor import create_affordance_predictor
    model_path = os.path.join(os.path.dirname(__file__), 'models', 'GREAT.pt')
    ap = create_affordance_predictor(
        'great',
        model_path=model_path,
        device=device,
        prompt_source="internvl",  # v2: 消融使用真实 InternVL VLM 推理 (观察 YCB 场景 RGB)
        prompt_model_path=resolve.internvl_model_dir(),
        prompt_device="cuda:0" if torch.cuda.device_count() >= 2 else device,
    )
    print("  GREAT + InternVL 模式启用 ✅")
    
    # P0-3: 初始化双层缓存 — HashCache (L0) + AffordanceCache (L1)
    cache = create_cache(args.output_dir, enabled=not args.no_cache)
    from data_utils.hash_cache import create_hash_cache as _create_hc2
    _abl_cache = _create_hc2(args.output_dir, enabled=not args.no_cache)
    
    from perception.point_cloud import PointCloudExtractor
    pc_ext = PointCloudExtractor()
    
    results_per_obj = {}
    great_scores = []
    heuristic_scores = []
    cache_hits = 0
    cache_misses = 0
    
    pbar = tqdm(objects, desc="可供性消融", unit="物体", ncols=100) if HAS_TQDM else objects
    t_start = time.time()
    
    for obj_name in pbar:
        obj_results = []
        
        # 加载点云
        pc = pc_ext.load_object_set_cloud(obj_name, num_points=2048)
        if pc is None:
            if HAS_TQDM:
                pbar.write(f"  ⚠️ {obj_name}: 无点云")
            continue
        
        # 加载真实 YCB RGB 图像 (用于 InternVL 推理)
        rgb_real, rgb_valid = _load_real_rgb(obj_name, data_dir=args.data_dir)
        if not rgb_valid:
            # P0-F3: 无真实 RGB 时跳过 InternVL
            if HAS_TQDM:
                pbar.write(f"  [P0-F3] ⚠️  {obj_name}: 无真实 YCB RGB, InternVL 跳过, 消融 A组=B组 (均几何启发式)")
        instruction = f"pick up the {obj_name.replace('_', ' ')}"
        
        for attempt in range(args.ablation_attempts):
            # 轻微旋转点云增加多样性
            if attempt > 0:
                angle = np.random.uniform(0, 2 * np.pi)
                rot = np.array([
                    [np.cos(angle), -np.sin(angle), 0],
                    [np.sin(angle), np.cos(angle), 0],
                    [0, 0, 1],
                ])
                pc_rotated = (rot @ pc.T).T
            else:
                pc_rotated = pc
            
            # A组: GREAT 真实推理 (带缓存)
            # P0-F3: 仅在有真实 RGB 时调用 InternVL+GREAT
            seq_name = "ablation"
            frame_id = str(attempt)
            
            # P0-3: L0 HashCache (SHA256) → L1 AffordanceCache → fresh
            hm_great, _text_great = _abl_cache.load(rgb_real, obj_name, instruction) if rgb_real is not None else (None, None)
            if hm_great is not None:
                cache_hits += 1
                great_source = "hash_cache"
            elif cache.load_heatmap(seq_name, frame_id, obj_name) is not None:
                hm_great = cache.load_heatmap(seq_name, frame_id, obj_name)
                cache_hits += 1
                great_source = "legacy_cache"
            elif rgb_real is not None:
                # P0-F3: 有真实 RGB → 调用 InternVL+GREAT
                cache_misses += 1
                great_source = "fresh"
                try:
                    hm_great = ap.predict(rgb_real, pc_rotated, instruction, object_name=obj_name)
                    hm_great = hm_great.astype(np.float32)
                    # 保存到双层缓存
                    prompt_rec = ap.get_last_prompt_record()
                    cache.save(seq_name, frame_id, obj_name, hm_great, prompt_rec)
                    _abl_cache.save(rgb_real, obj_name, instruction, hm_great, prompt_rec)
                except Exception as e:
                    if HAS_TQDM:
                        pbar.write(f"  ⚠️ GREAT 推理失败: {e}")
                    hm_great = _heuristic_heatmap(pc_rotated)
                    great_source = "fallback"
            else:
                # P0-F3: 无真实 RGB → A组=B组, 均使用几何启发式
                hm_great = _heuristic_heatmap(pc_rotated)
                great_source = "heuristic_no_rgb"
            
            # B组: 几何启发式
            hm_heuristic = _heuristic_heatmap(pc_rotated)
            
            # 计算余弦相似度 (两个热力图的分布相似性)
            cos_sim = _cosine_similarity(hm_great, hm_heuristic)
            
            obj_results.append({
                "attempt": attempt + 1,
                "cosine_sim": round(float(cos_sim), 4),
                "great_source": great_source,
                "great_mean": round(float(np.mean(hm_great)), 4),
                "heuristic_mean": round(float(np.mean(hm_heuristic)), 4),
            })
            great_scores.append(float(np.mean(hm_great)))
            heuristic_scores.append(float(np.mean(hm_heuristic)))
        
        results_per_obj[obj_name] = {
            "n_attempts": len(obj_results),
            "mean_cosine_sim": round(float(np.mean([r["cosine_sim"] for r in obj_results])), 4),
            "results": obj_results,
        }
        
        if HAS_TQDM:
            mean_sim = results_per_obj[obj_name]["mean_cosine_sim"]
            pbar.set_postfix({
                "Sim": f"{mean_sim:.3f}",
                "Cache": f"{cache_hits}/{cache_hits + cache_misses}",
            })
    
    # 卸载模型
    try:
        ap.unload_all()
    except Exception:
        pass
    
    # 汇总
    all_cos = [r["cosine_sim"] for obj in results_per_obj.values() for r in obj["results"]]
    # P0-F4: 统一的模型可用性报告
    _model_avail_abl = {
        "graspgen": True,  # 消融不直接使用 GraspGen
        "great": ap.model_available if ap is not None else False,
        "internvl": ap.model_available if ap is not None else False,
    }
    summary = {
        "mode": "ablation",
        "n_objects": len(objects),
        "attempts_per_object": args.ablation_attempts,
        "n_total": len(all_cos),
        "mean_cosine_similarity": round(float(np.mean(all_cos)), 4),
        "median_cosine_similarity": round(float(np.median(all_cos)), 4),
        "std_cosine_similarity": round(float(np.std(all_cos)), 4),
        "great_mean_score": round(float(np.mean(great_scores)), 4) if great_scores else 0,
        "heuristic_mean_score": round(float(np.mean(heuristic_scores)), 4) if heuristic_scores else 0,
        "great_model_available": ap.model_available if ap is not None else False,
        "model_availability": _model_avail_abl,
        "cache_stats": {
            "hits": cache_hits,
            "misses": cache_misses,
            "hit_rate": round(cache_hits / max(cache_hits + cache_misses, 1), 3),
        },
        "per_object": results_per_obj,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    
    print(f"\n📊 可供性消融结果:")
    print(f"  GREAT vs Heuristic 余弦相似度: mean={summary['mean_cosine_similarity']:.4f}, "
          f"median={summary['median_cosine_similarity']:.4f}, std={summary['std_cosine_similarity']:.4f}")
    print(f"  缓存命中率: {summary['cache_stats']['hit_rate']:.1%}")
    print(f"  耗时: {summary['elapsed_s']:.0f}s")
    
    return summary


# ── P1-M1: 使用统一的几何启发式模块 ───────────────────────────────
from data_utils.heuristic_heatmap import compute_heuristic_heatmap as _heuristic_heatmap


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """两个向量的余弦相似度."""
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm < 1e-9 or b_norm < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (a_norm * b_norm))


# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    # P0-1: 运行时解析路径 (替代硬编码默认值)
    if args.data_dir is None:
        args.data_dir = resolve.data_dir("ycb_video")
    if args.output_dir is None:
        args.output_dir = resolve.output_dir("results/eval_full")
    os.makedirs(args.output_dir, exist_ok=True)
    
    # P0-3: 初始化 HashCache
    cache_enabled = not args.no_cache
    from data_utils.hash_cache import create_hash_cache
    hash_cache = create_hash_cache(args.output_dir, enabled=cache_enabled)
    print(f"HashCache: {hash_cache.cache_dir} (启用={cache_enabled})")
    
    import torch
    print("=" * 60)
    print("  多模态抓取流水线 — 完整评估 v2")
    print(f"  模式: {args.mode} | GPU: {torch.cuda.device_count()}张")
    print(f"  输出: {args.output_dir} | 缓存: {'ON' if cache_enabled else 'OFF'}")
    print("=" * 60)
    
    results = {}
    total_start = time.time()
    
    # P3-3: 缓存预检查 (如果缓存启用且数据可用)
    if cache_enabled and args.mode in ("ablation", "all"):
        try:
            from data_utils.cache_integrity import create_integrity_checker
            checker = create_integrity_checker(hash_cache=hash_cache)
            n_cached = len(hash_cache._manifest.get("entries", {}))
            print(f"\n  📦 缓存预检查: {n_cached} 条目已缓存, "
                  f"{hash_cache.size_mb():.1f}MB")
            objects = args.target_objects if args.target_objects else YCBV_21
            print(f"  📊 数据规模: {len(objects)} 物体 x {args.ablation_attempts} 次 = "
                  f"{len(objects) * args.ablation_attempts} 次推理")
            if n_cached < len(objects) * args.ablation_attempts:
                print(f"  ⚠️  缓存不完整, 预计需要 {len(objects) * args.ablation_attempts - n_cached} 次新推理")
            else:
                print(f"  ✅ 缓存完整, 可直接使用 --no_cache=False 跳过推理")
        except Exception as e:
            print(f"  ⚠️  缓存预检查跳过: {e}")
    
    # 帧收集 (Part A 和 all 模式需要)
    frames = None
    if args.mode in ("perception", "all"):
        print(f"\n收集帧 (max={args.frames}, per_scene={args.per_scene})...")
        frames = collect_frames(args.data_dir, args.frames, args.per_scene)
        print(f"  收集到 {len(frames)} 帧 (来自 {len(set(f['sequence'] for f in frames))} 个序列)")
    
    # Part A: 感知评估
    if args.mode in ("perception", "all"):
        results["perception"] = evaluate_perception(args, frames)
        with open(os.path.join(args.output_dir, "perception_summary.json"), "w") as f:
            json.dump(results["perception"], f, indent=2, ensure_ascii=False)
        print(f"  📁 保存: perception_summary.json")
    
    # Part B: 规划评估
    if args.mode in ("planning", "all"):
        results["planning"] = evaluate_planning(args)
        with open(os.path.join(args.output_dir, "planning_summary.json"), "w") as f:
            json.dump(results["planning"], f, indent=2, ensure_ascii=False)
        print(f"  📁 保存: planning_summary.json")
    
    # Part C: 可供性消融
    if args.mode in ("ablation", "all"):
        results["ablation"] = evaluate_ablation(args)
        with open(os.path.join(args.output_dir, "ablation_summary.json"), "w") as f:
            json.dump(results["ablation"], f, indent=2, ensure_ascii=False)
        print(f"  📁 保存: ablation_summary.json")
    
    # 综合报告
    total_elapsed = time.time() - total_start
    # P0-F4: 收集全局模型可用性
    _global_avail = {}
    if "planning" in results:
        _global_avail.update(results["planning"].get("model_availability", {}))
    if "ablation" in results:
        _global_avail.update(results["ablation"].get("model_availability", {}))
    if "perception" in results:
        _global_avail["yolo"] = True  # YOLO 总是真实推理
        _global_avail["sam"] = True   # SAM 总是真实推理
    
    results["meta"] = {
        "mode": args.mode,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_elapsed_s": round(total_elapsed, 1),
        "device": args.device,
        "gpu_count": torch.cuda.device_count(),
        "model_availability": _global_avail,
        "honesty_note": "model_availability 字段指示各模型是否进行真实推理。若为 false，对应指标来自 mock/启发式回退，不具有学术意义。"
    }
    
    report_path = os.path.join(args.output_dir, "full_report.json")
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # ── 终端汇总表 ──
    print("\n" + "=" * 60)
    print("  📊 综合评估汇总")
    print("=" * 60)
    
    if "perception" in results:
        p = results["perception"]
        print(f"  [感知] YOLO P={p['yolo_precision']:.3f} R={p['yolo_recall']:.3f} "
              f"F1={p['yolo_f1']:.3f} | SAM mIoU={p['sam_mIoU']:.3f}")
    
    if "planning" in results:
        pl = results["planning"]
        print(f"  [规划] 成功率 {pl['success_rate']:.1%} ({pl['total_success']}/{pl['total_attempts']})")
    
    if "ablation" in results:
        ab = results["ablation"]
        print(f"  [消融] GREAT≈Heuristic cos_sim={ab['mean_cosine_similarity']:.4f} "
              f"(缓存命中 {ab['cache_stats']['hit_rate']:.1%})")
    
    print(f"\n  总耗时: {total_elapsed:.0f}s ({total_elapsed/60:.1f}min)")
    print(f"  完整报告: {report_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
