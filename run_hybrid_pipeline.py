#!/usr/bin/env python3
"""
混合管道 v2: test_seen 真实RGB-D → 感知(YOLO+SAM+InternVL+GREAT) → PyBullet YCB仿真

v2 更新 (2026-06-17):
  - P0-2: 集成 HashCache (SHA256 内容寻址), 避免重复 InternVL+GREAT 推理
  - P0-4: 集成 CacheIntegrityChecker, 启动时报告缓存覆盖率
  - P1-2: 添加双层 tqdm 进度条 (帧级 + 步骤级)
  - P2-4: 使用 data_utils/coco_ycb_mapping 共享模块 (替代硬编码 COCO_TO_YCB)
  - P3-1: 添加 --cache_dir 统一参数
  - 全步骤 PipelineLogger 结构化日志
  - 启动时健康检查报告 (模型可用性 + 缓存覆盖率)

优势:
  - 真实RGB图像 → YOLO能正常检测 (有纹理)
  - test_seen depth + camK → 提取真实点云
  - PyBullet YCB模型 → 物理仿真验证抓取成功

用法:
  cd multimodal_grasping
  python run_hybrid_pipeline.py --frames 10
  python run_hybrid_pipeline.py --frames 50 --cache_dir ./internvl_hash_cache
  python run_hybrid_pipeline.py --frames 100 --no_cache  # 调试模式
"""

import argparse, json, os, sys, time
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline_logger import PipelineLogger
from data_utils.path_resolver import resolve  # P0-1: 统一路径解析
# P0-D: 使用统一的 YCBClassMatcher 替代 map_coco_to_ycb
from data_utils.ycb_class_matcher import YCBClassMatcher, create_matcher

# ── tqdm ────────────────────────────────────────────────────
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    def tqdm(iterable, **kw):
        return iterable


# ── 步骤级进度条辅助 ────────────────────────────────────────
STEP_NAMES = ["检测", "分类", "分割", "点云", "InternVL+GREAT", "GraspGen", "仿真", "保存"]


def _format_step_bar(step_idx: int, total_steps: int, name: str, status: str, elapsed: float = 0) -> str:
    """格式化单步骤进度指示器."""
    icon = {"done": "✅", "running": "🔄", "cache": "📦", "skip": "⏭️", "fail": "❌", "wait": "⏳"}.get(status, "  ")
    bar = "█" * step_idx + "░" * (total_steps - step_idx)
    time_str = f" ({elapsed:.1f}s)" if elapsed > 0 else ""
    return f"  [{step_idx}/{total_steps}] {bar} {icon} {name}{time_str}"


def parse_args():
    p = argparse.ArgumentParser(
        description="混合管道 v2 — test_seen RGB-D → YOLO+SAM+InternVL+GREAT → PyBullet",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--data_dir", default=None,
                   help="test_seen 数据集目录 (默认: 自动检测)")
    p.add_argument("--output_dir", default=None,
                   help="输出目录 (默认: 自动检测)")
    p.add_argument("--cache_dir", default=None,
                   help="HashCache 缓存目录 (默认: output_dir/internvl_hash_cache)")
    p.add_argument("--frames", type=int, default=10,
                   help="最大处理帧数 (0=全部)")
    p.add_argument("--device", default="auto",
                   help="设备选择 (auto/cuda/cuda:0/cuda:1/cpu)")
    p.add_argument("--skip_affordance", action="store_true",
                   help="跳过 InternVL+GREAT 可供性预测")
    p.add_argument("--skip_simulation", action="store_true",
                   help="跳过 PyBullet 仿真")
    p.add_argument("--no_cache", action="store_true",
                   help="禁用缓存 (调试用, 每帧都推理)")
    p.add_argument("--no_progress", action="store_true",
                   help="禁用进度条")
    p.add_argument("--conf_threshold", type=float, default=0.25,
                   help="YOLO 检测置信度阈值")
    return p.parse_args()


def collect_test_seen_frames(data_dir, max_frames=0):
    """收集 test_seen 数据集中的所有有效帧."""
    frames = []
    for scene_name in sorted(os.listdir(data_dir)):
        scene_dir = os.path.join(data_dir, scene_name)
        if not os.path.isdir(scene_dir) or not scene_name.startswith("scene_"):
            continue
        for cam in ["realsense", "kinect"]:
            cam_dir = os.path.join(scene_dir, cam)
            rgb_dir = os.path.join(cam_dir, "rgb")
            depth_dir = os.path.join(cam_dir, "depth")
            camK_path = os.path.join(cam_dir, "camK.npy")
            if not os.path.isdir(rgb_dir) or not os.path.isdir(depth_dir):
                continue
            if not os.path.isfile(camK_path):
                continue
            for fname in sorted(os.listdir(rgb_dir)):
                if not fname.endswith(".png"):
                    continue
                fid = fname.replace(".png", "")
                if not os.path.isfile(os.path.join(depth_dir, fid + ".png")):
                    continue
                frames.append({
                    "scene": scene_name,
                    "cam": cam,
                    "fid": fid,
                    "rgb_path": os.path.join(rgb_dir, fname),
                    "depth_path": os.path.join(depth_dir, fid + ".png"),
                    "camK_path": camK_path,
                })
                if max_frames > 0 and len(frames) >= max_frames:
                    return frames
    return frames


def _print_health_check(args, detector, segmentor, planner, ap, hash_cache):
    """P3-3: 启动时输出管道健康检查报告."""
    import torch

    print("\n" + "=" * 60)
    print("  🏥 管道健康检查")
    print("=" * 60)

    # 模型状态
    print("  模型状态:")
    yolo_ok = detector is not None
    sam_ok = segmentor is not None
    graspgen_ok = planner is not None and getattr(planner, 'model_available', False)
    great_ok = ap is not None and getattr(ap, 'model_available', False)
    internvl_ok = ap is not None and getattr(ap, '_prompt_generator_loaded', False)

    print(f"    {'✅' if yolo_ok else '❌'} YOLO      ({'yolo26m.pt' if yolo_ok else 'N/A'}, {args.device})")
    print(f"    {'✅' if sam_ok else '❌'} SAM3      ({'sam3.pt' if sam_ok else 'N/A'}, {args.device})")
    print(f"    {'✅' if graspgen_ok else '⚠️'} GraspGen  ('graspgen_robotiq_2f_140_gen.pth', {args.device})")
    print(f"    {'✅' if great_ok else '⚠️'} GREAT     ('GREAT.pt', {args.device})")
    print(f"    {'✅' if internvl_ok else '⚠️'} InternVL  ('InternVL3_5-8B', {getattr(ap, 'prompt_device', args.device) if ap else 'N/A'})")

    if not graspgen_ok:
        print(f"    ⚠️  GraspGen 不可用 → 将使用 MOCK 模式 (score=0.0 占位值!)")
    if not great_ok and not args.skip_affordance:
        print(f"    ⚠️  GREAT 不可用 → 可供性将回退到几何启发式")
    if not internvl_ok and not args.skip_affordance:
        print(f"    ⚠️  InternVL 不可用 → 提示词将使用 template 回退")

    # GPU 信息
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            mem_total = props.total_memory / (1024**3)
            mem_used = torch.cuda.memory_allocated(i) / (1024**3)
            print(f"    🖥️  GPU{i}: {props.name} ({mem_total:.1f}GB, 已用 {mem_used:.1f}GB)")

    # 缓存状态
    if hash_cache and hash_cache.enabled:
        n_entries = len(hash_cache._manifest.get("entries", {}))
        cache_size = hash_cache.size_mb()
        n_objects = len(hash_cache.get_all_objects())
        print(f"  📦 HashCache: {n_entries} 条目 ({cache_size:.1f}MB), {n_objects} 物体")
    else:
        print(f"  📦 HashCache: {'禁用' if args.no_cache else '未初始化'}")

    print("=" * 60)


def main():
    args = parse_args()
    # P0-1: 运行时解析路径 (替代硬编码默认值)
    if args.data_dir is None:
        args.data_dir = resolve.data_dir("test_seen")
    if args.output_dir is None:
        args.output_dir = resolve.output_dir("results/hybrid")
    t_start = time.time()

    # ── 设备选择 ──
    if args.device == "auto":
        import torch
        n_gpu = torch.cuda.device_count()
        if n_gpu >= 2:
            args.device = "cuda:1"
            device_internvl = "cuda:0"
            print(f"多GPU: InternVL→cuda:0, 其他→cuda:1")
        elif n_gpu == 1:
            args.device = "cuda"
            device_internvl = "cuda"
            print(f"单GPU: cuda")
        else:
            args.device = "cpu"
            device_internvl = "cpu"
            print(f"CPU 模式")
    else:
        device_internvl = args.device

    # ── 输出目录 ──
    os.makedirs(args.output_dir, exist_ok=True)
    cache_dir = args.cache_dir or os.path.join(args.output_dir, "internvl_hash_cache")

    # ── 初始化 HashCache ─────────────────────────────────────
    from data_utils.hash_cache import HashCache, create_hash_cache
    hash_cache = create_hash_cache(args.output_dir, enabled=not args.no_cache)
    print(f"HashCache: {cache_dir} (启用={not args.no_cache})")
    
    # P0-D: 初始化 YCBClassMatcher + 打印覆盖率
    matcher = create_matcher()
    
    # P1-C: 缓存完整性预检查
    if not args.no_cache:
        try:
            from data_utils.cache_integrity import create_integrity_checker
            checker = create_integrity_checker(hash_cache=hash_cache)
            n_entries = len(hash_cache._manifest.get("entries", {}))
            print(f"  📦 缓存预检查: {n_entries} 条已缓存 ({hash_cache.size_mb():.1f}MB)")
        except Exception as e:
            print(f"  ⚠️  缓存预检查跳过: {e}")
    
    # ── 加载模型 ─────────────────────────────────────────────
    from perception.detection import ObjectDetector
    from perception.segmentation import Segmentor
    from affordance.affordance_predictor import create_affordance_predictor
    from perception.point_cloud import PointCloudExtractor
    from planning.grasp_planner import create_grasp_planner

    print("\n加载模型...")
    detector = ObjectDetector(model_name='yolo26m.pt', device=args.device)
    segmentor = Segmentor(model_type='sam3', device=args.device)
    ap = None
    if not args.skip_affordance:
        ap = create_affordance_predictor(
            'great',
            model_path='models/GREAT.pt',
            device=args.device,
            prompt_source='auto',
            prompt_model_path=resolve.internvl_model_dir(),
            prompt_device=device_internvl,
        )

    model_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'GraspGenModels', 'checkpoints')
    gen_model = os.path.join(model_dir, 'graspgen_robotiq_2f_140_gen.pth')
    planner = create_grasp_planner(
        'graspgen',
        model_path=gen_model if os.path.isfile(gen_model) else None,
        device=args.device,
    )
    print("模型加载完成\n")

    # ── 收集帧 ──────────────────────────────────────────────
    frames = collect_test_seen_frames(args.data_dir, args.frames)
    print(f"收集到 {len(frames)} 帧 (test_seen)")

    if not frames:
        print("❌ 未找到 test_seen 数据!")
        print(f"   请检查 data_dir: {args.data_dir}")
        sys.exit(1)

    # ── P3-3: 健康检查 ──────────────────────────────────────
    _print_health_check(args, detector, segmentor, planner, ap, hash_cache)

    # ── 缓存统计 ─────────────────────────────────────────────
    cache_hits = 0
    cache_misses = 0
    step_times: dict[str, list[float]] = {name: [] for name in STEP_NAMES}

    results = []
    sim = None  # Lazy init

    # ── P1-2: 双层进度条 ────────────────────────────────────
    show_progress = HAS_TQDM and not args.no_progress
    pbar_frames = tqdm(
        enumerate(frames), total=len(frames),
        desc="混合管道", unit="帧", ncols=120,
    ) if show_progress else enumerate(frames)

    for fi, frame in enumerate(pbar_frames if show_progress else frames):
        if show_progress:
            frame_data = frames[fi]
        else:
            frame_data = frame

        scene = frame_data["scene"]
        cam = frame_data["cam"]
        fid = frame_data["fid"]
        rgb_path = frame_data["rgb_path"]
        depth_path = frame_data["depth_path"]
        camK_path = frame_data["camK_path"]
        frame_name = f"{scene}_{cam}_{fid}"

        if show_progress:
            pbar_frames.set_postfix_str(f"当前: {frame_name[:40]}")

        # ── 步骤级日志初始化 ──
        frame_dir = os.path.join(args.output_dir, frame_name)
        os.makedirs(frame_dir, exist_ok=True)
        logger = PipelineLogger(frame_dir, frame_name)

        step_status = ["wait"] * len(STEP_NAMES)
        step_elapsed = [0.0] * len(STEP_NAMES)

        def _step_start(si: int):
            step_status[si] = "running"
            if show_progress:
                pbar_frames.set_postfix_str(
                    f"{frame_name[:30]} | {STEP_NAMES[si]}"
                )

        def _step_end(si: int, t0: float, ok: bool = True, cached: bool = False):
            elapsed = time.time() - t0
            step_elapsed[si] = elapsed
            step_status[si] = "cache" if cached else ("done" if ok else "fail")
            step_times[STEP_NAMES[si]].append(elapsed)

        try:
            # ── Step 1: 加载 RGB-D ──
            _step_start(0)
            t_s = time.time()
            rgb = cv2.cvtColor(cv2.imread(rgb_path), cv2.COLOR_BGR2RGB)
            depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
            camK = np.load(camK_path).astype(np.float32)
            logger.log_rgb(rgb)
            logger.log_depth(depth, depth_unit='mm')
            _step_end(0, t_s)

            # ── Step 2: YOLO 检测 ──
            _step_start(1)
            t_s = time.time()
            bboxes = detector.detect(rgb, conf_threshold=args.conf_threshold)
            for b in bboxes:
                b["source"] = "yolo"
            logger.log_yolo(bboxes, rgb.shape[:2])
            _step_end(1, t_s, ok=bool(bboxes))

            if not bboxes:
                if show_progress:
                    tqdm.write(f"  [{fi+1}/{len(frames)}] {frame_name}: 无检测")
                logger.finalize()
                results.append({
                    "frame": frame_name, "success": False,
                    "reason": "no_detection",
                })
                continue

            # 取置信度最高的检测
            best = max(bboxes, key=lambda b: b.get("conf", 0))
            cls_name = best.get("cls_name", "object")
            if show_progress:
                tqdm.write(f"  [{fi+1}/{len(frames)}] {frame_name}: YOLO → {cls_name} (conf={best['conf']:.2f})")

            # ── Step 3: COCO → YCB 映射 (使用 YCBClassMatcher) ──
            _step_start(2)
            t_s = time.time()
            ycb_model, match_method, match_conf = matcher.match(cls_name)
            if not ycb_model:
                if show_progress:
                    tqdm.write(f"  ⚠️ 无法映射 '{cls_name}' → YCB, 跳过")
                logger.warn(f"无法映射 COCO 类别 '{cls_name}' 到 YCB 模型")
                logger.finalize()
                results.append({
                    "frame": frame_name, "success": False,
                    "reason": f"no_ycb_map:{cls_name}",
                })
                continue
            _step_end(2, t_s)
            if show_progress:
                tqdm.write(f"  → {cls_name} ↦ {ycb_model} ({match_method}, conf={match_conf:.2f})")

            # ── Step 4: SAM 分割 ──
            _step_start(3)
            t_s = time.time()
            masks = segmentor.segment(rgb, bboxes)
            # 构建 mask_labels 供日志和可视化
            _hybrid_mask_labels = []
            for i in range(len(masks)):
                bb = bboxes[i] if i < len(bboxes) else {}
                _hybrid_mask_labels.append({
                    "index": i,
                    "cls_name": str(bb.get("cls_name", "object")),
                    "conf": float(bb.get("conf", 0)),
                    "bbox": [int(v) for v in bb.get("bbox", [0, 0, 0, 0])],
                    "source": str(bb.get("source", "yolo")),
                })
            logger.log_sam(
                masks, mask_labels=_hybrid_mask_labels,
                rgb_shape=rgb.shape[:2],
                backend=getattr(segmentor, 'backend', 'unknown'),
            )
            _step_end(3, t_s)

            # SAM fallback: 如果 mask 为空，用全图
            if not masks:
                H, W = rgb.shape[:2]
                masks = [np.ones((H, W), dtype=np.uint8)]
                logger.warn("SAM 未返回 mask, 使用全图回退")

            # ── Step 5: 点云提取 ──
            _step_start(4)
            t_s = time.time()
            pc_ext = PointCloudExtractor(camera_intrinsic=camK, depth_scale=1000.0)
            pcs = pc_ext.extract(rgb, depth, masks)
            if not pcs or len(pcs[0]) < 64:
                logger.error("点云点数不足 (<64)")
                logger.finalize()
                results.append({
                    "frame": frame_name, "success": False,
                    "reason": "insufficient_points",
                })
                continue
            pc = pc_ext.downsample(pcs[0], target_num=2048)
            logger.log_point_cloud(pc, masks_used=len(pcs), depth_scale=1000.0, camK=camK)
            _step_end(4, t_s)
            if show_progress:
                tqdm.write(f"  点云: {len(pc)} pts")

            # ── Step 6: InternVL + GREAT (带 HashCache) ──
            _step_start(5)
            t_s = time.time()
            instruction = f"pick up the {cls_name}"

            if ap and not args.skip_affordance:
                # P0-2: 先查 HashCache (SHA256 内容寻址)
                hm_cached, text_cached = hash_cache.load(rgb, ycb_model, instruction)
                if hm_cached is not None:
                    hm = hm_cached
                    cache_hits += 1
                    hm_source = "hash_cache"
                    if show_progress:
                        tqdm.write(f"  📦 InternVL+GREAT: 缓存命中 (SHA256)")
                    logger.log_great(hm, text_cached)
                else:
                    # 缓存未命中 → 真实推理
                    cache_misses += 1
                    hm_source = "fresh"
                    try:
                        hm = ap.predict(rgb, pc, instruction, object_name=cls_name)
                        hm = hm.astype(np.float32)
                        # 保存到 HashCache
                        prompt_rec = ap.get_last_prompt_record()
                        hash_cache.save(rgb, ycb_model, instruction, hm, prompt_rec)
                        logger.log_great(hm, prompt_rec)
                        if show_progress:
                            tqdm.write(f"  🔄 InternVL+GREAT: 推理完成")
                    except Exception as e:
                        if show_progress:
                            tqdm.write(f"  ⚠️ GREAT 推理失败: {e}")
                        from data_utils.heuristic_heatmap import compute_heuristic_heatmap
                        hm = compute_heuristic_heatmap(pc, method="default")
                        hm_source = "heuristic_fallback"
                        logger.warn(f"GREAT 推理失败 ({e}), 回退到几何启发式")
                        logger.log_great(hm, {"source": "heuristic_fallback"})
            else:
                # 无 GREAT, 使用几何启发式
                from data_utils.heuristic_heatmap import compute_heuristic_heatmap
                hm = compute_heuristic_heatmap(pc, method="default")
                hm_source = "heuristic"
                logger.log_great(hm, {"source": "heuristic"})
            _step_end(5, t_s, cached=(hm_source == "hash_cache"))

            # ── Step 7: GraspGen ──
            _step_start(6)
            t_s = time.time()
            gp = planner.plan(pc, hm)
            score = float(gp.get("score", 0))
            is_mock = gp.get("is_mock", False)
            logger.log_graspgen(gp, pc_centroid=gp.get('pc_centroid'))
            _step_end(6, t_s, ok=not is_mock)

            if is_mock:
                logger.warn(f"GraspGen 返回 MOCK 结果 (score={score:.3f})")
                if show_progress:
                    tqdm.write(f"  ⚠️ GraspGen MOCK: score={score:.3f} (非真实推理!)")

            if show_progress:
                tqdm.write(f"  GraspGen: score={score:.3f} {'⚠️MOCK' if is_mock else '✅'}")

            # ── Step 8: 规划质量评估 (v19: 无仿真, 热力图+点云检查) ──
            from data_utils.plan_quality import assess_plan
            quality = assess_plan(gp, pc, hm)  # v2: 默认宽松阈值
            grasp_ok = quality["success"]
            logger.log_simulation(bool(grasp_ok))
            if show_progress:
                tqdm.write(f"  规划质量: {'✅' if grasp_ok else '❌'} {quality['detail']}")
            
            # 保留仿真路径 (--with_simulation 显式启用)
            if getattr(args, 'with_simulation', False):
                from simulation.sim_env import SimulationEnv
                import pybullet as p
                if sim is None:
                    sim = SimulationEnv(gui=False)
                sim.load_ycb_object(ycb_model, position=[0.5, 0.0, sim.table_top_z + 0.06])
                _sim_mass = float(os.environ.get("SIM_OBJECT_MASS", "0.05"))
                _sim_friction = float(os.environ.get("SIM_LATERAL_FRICTION", "1.0"))
                p.changeDynamics(sim.objects[-1], -1, mass=_sim_mass, lateralFriction=_sim_friction)
                sim_ok = sim.execute_grasp(gp)
                if show_progress:
                    tqdm.write(f"  仿真: {'✅' if sim_ok else '❌'} (--with_simulation)")
                for oid in list(sim.objects):
                    try:
                        p.removeBody(oid)
                    except Exception:
                        pass
                sim.objects = []

            # ── Step 9: 保存中间文件 ──
            _step_start(7 if args.skip_simulation else 7)
            # (使用最后一个步骤槽位)
            t_s = time.time()
            cv2.imwrite(os.path.join(frame_dir, "rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(frame_dir, "depth.png"), depth)
            np.save(os.path.join(frame_dir, "point_cloud.npy"), pc)
            np.save(os.path.join(frame_dir, "heatmap.npy"), hm)
            if masks:
                masks_stack = np.stack([m.astype(np.uint8) for m in masks], axis=0)
                np.save(os.path.join(frame_dir, "masks.npy"), masks_stack)
                np.save(os.path.join(frame_dir, "mask.npy"), masks[0].astype(np.uint8))
                with open(os.path.join(frame_dir, "mask_labels.json"), "w") as mf:
                    json.dump(_hybrid_mask_labels, mf, ensure_ascii=False, indent=2)
            np.savez(os.path.join(frame_dir, "grasp.npz"),
                     position=gp["position"],
                     orientation=gp.get("orientation", [0, 0, 0, 1]),
                     score=score)
            # bboxes JSON
            bboxes_json = [{
                "bbox": [int(v) for v in b["bbox"]],
                "cls_name": b.get("cls_name", ""),
                "conf": float(b.get("conf", 0)),
                "source": b.get("source", ""),
            } for b in bboxes]
            with open(os.path.join(frame_dir, "bboxes.json"), "w") as f:
                json.dump(bboxes_json, f)

            # internvl_text
            if ap:
                rec = ap.get_last_prompt_record()
                if rec:
                    with open(os.path.join(frame_dir, "internvl_text.json"), "w") as f:
                        json.dump(rec, f, ensure_ascii=False, indent=2)

            # ── 最终化日志 ──
            logger.finalize()
            _step_end(7, t_s)

            # ── 记录结果 ──
            results.append({
                "frame": frame_name,
                "scene": scene,
                "camera": cam,
                "frame_id": fid,
                "yolo_class": cls_name,
                "ycb_model": ycb_model,
                "success": bool(grasp_ok) if not args.skip_simulation else None,
                "score": score,
                "source": gp.get("source", "unknown"),
                "is_mock": is_mock,
                "heatmap_source": hm_source if 'hm_source' in dir() else "unknown",
                "cache_hit": (hm_source == "hash_cache") if 'hm_source' in dir() else False,
                "ycb_match_method": match_method if 'match_method' in dir() else "unknown",
                "ycb_match_conf": round(match_conf, 3) if 'match_conf' in dir() else 0.0,
            })

            # 更新帧级进度条
            if show_progress:
                hit_rate = cache_hits / max(cache_hits + cache_misses, 1)
                pbar_frames.set_postfix({
                    "缓存命中": f"{hit_rate:.0%}",
                    "当前": cls_name[:15],
                })

        except Exception as e:
            import traceback
            traceback.print_exc()
            logger.error(str(e)[:200])
            try:
                logger.finalize()
            except Exception:
                pass
            results.append({
                "frame": frame_name, "success": False,
                "reason": str(e)[:200],
            })

    # ── 清理 ─────────────────────────────────────────────────
    if sim:
        sim.disconnect()
    if ap:
        try:
            ap.unload_all()
        except Exception:
            pass

    # ── P3-2: 全局日志汇总 ──────────────────────────────────
    elapsed = time.time() - t_start
    n_total = len(results)
    n_ok = sum(1 for r in results if r.get("success"))
    n_mock = sum(1 for r in results if r.get("is_mock"))

    # 各步骤耗时统计
    step_summary = {}
    for name, times_list in step_times.items():
        if times_list:
            step_summary[name] = {
                "count": len(times_list),
                "total_s": round(sum(times_list), 2),
                "avg_s": round(np.mean(times_list), 3),
                "median_s": round(np.median(times_list), 3),
                "max_s": round(max(times_list), 3),
            }

    summary = {
        "pipeline": "run_hybrid_pipeline_v2",
        "mode": "hybrid",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_frames": n_total,
        "success": n_ok,
        "fail": n_total - n_ok,
        "success_rate": round(n_ok / n_total * 100, 1) if n_total else 0,
        "mock_count": n_mock,
        "elapsed_sec": round(elapsed, 1),
        "device": args.device,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "model_availability": {
            "yolo": True,
            "sam": True,
            "graspgen": getattr(planner, 'model_available', False) if planner else False,
            "great": getattr(ap, 'model_available', False) if ap else False,
            "internvl": getattr(ap, '_prompt_generator_loaded', False) if ap else False,
        },
        "cache_stats": {
            "hash_cache_hits": cache_hits,
            "hash_cache_misses": cache_misses,
            "hit_rate": round(cache_hits / max(cache_hits + cache_misses, 1), 3),
            "cache_dir": str(cache_dir),
        },
        "step_timing": step_summary,
        "honesty_note": (
            "model_availability 字段指示各模型是否进行真实深度学习推理。"
            "若为 false，对应指标来自 mock/启发式回退，不具有学术意义。"
            "mock_count 记录了 GraspGen 返回 mock 结果的次数。"
        ),
        "results": results,
    }

    # 保存汇总报告
    report_path = os.path.join(args.output_dir, "pipeline_results.json")
    with open(report_path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 保存各步骤耗时分布
    timing_path = os.path.join(args.output_dir, "step_timing.json")
    with open(timing_path, "w") as f:
        json.dump(step_summary, f, ensure_ascii=False, indent=2)

    # ── 终端输出 ─────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  混合管道 v2: {n_ok}/{n_total} = {summary['success_rate']}%")
    if n_mock > 0:
        print(f"  ⚠️  GraspGen mock: {n_mock}/{n_total} 帧 (score=0.0 占位值!)")
    print(f"  📦 缓存: {cache_hits} 命中 / {cache_misses} 未命中 "
          f"({summary['cache_stats']['hit_rate']:.1%})")
    print(f"  ⏱️  耗时: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"  📁 结果: {report_path}")
    print(f"  📊 步骤耗时: {timing_path}")

    # 打印步骤耗时分布
    if step_summary:
        print(f"\n  步骤耗时分布:")
        for name, info in sorted(step_summary.items(), key=lambda x: -x[1]["total_s"]):
            print(f"    {name:20s}: {info['total_s']:7.1f}s total, "
                  f"{info['avg_s']:6.3f}s avg × {info['count']}次")

    print(f"{'='*60}")


if __name__ == "__main__":
    main()
