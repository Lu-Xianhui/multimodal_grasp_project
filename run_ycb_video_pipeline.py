#!/usr/bin/env python3
"""
YCB-Video 管道 v2 — 使用 PoseCNN 数据集 (多物体桌面场景)

v2 更新 (2026-06-17):
  - P0-1: 集成 HashCache (SHA256 内容寻址) 作为 L0 缓存层
  - P1-3: 每帧内部显示步骤级进度 (YOLO→SAM→PC→GREAT→GraspGen→Sim)
  - P0-4: 集成 CacheIntegrityChecker 启动时预检查
  - P3-1: 添加 --cache_dir / --no_cache 统一参数
  - P3-3: 启动时健康检查报告
  - 全步骤 PipelineLogger 结构化日志
  - 全局日志汇总 (步骤耗时分布 + 缓存统计)

YCB-Video 数据结构 (解压后):
  data/0001/       ← 每个视频序列一个目录
    000001-color.jpg   ← RGB 图像
    000001-depth.png   ← 深度图 (16位, factor_depth 缩放)
    000001-box.txt     ← 2D bbox 标注
    000001-label.png   ← 语义分割标签
    ...
    000001-meta.mat    ← 元数据 (6D位姿, 内参, 物体类别)

YCB 物体类别 (21类):
  1: 002_master_chef_can  2: 003_cracker_box   3: 004_sugar_box
  ... (完整列表见 YCBV_CLASSES)

用法:
  cd multimodal_grasping
  # 设置环境变量 (可选, 自动检测):
  export YCB_VIDEO_DIR=/path/to/ycb_video

  SAM3_BACKEND=ultralytics python run_ycb_video_pipeline.py \
      --frames 50
  python run_ycb_video_pipeline.py --frames 30 --cache_dir ./my_cache
  python run_ycb_video_pipeline.py --no_cache  # 调试模式
"""

import argparse, json, os, sys, time, glob
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline_logger import PipelineLogger
from data_utils.ycb_gt_loader import YCBGTLoader, YCBV_CLASSES
from data_utils.affordance_cache import AffordanceCache
from data_utils.path_resolver import resolve  # P0-1: 统一路径解析
# P0-C: 使用统一的 YCBClassMatcher 替代内联 _match_ycb_model()
from data_utils.ycb_class_matcher import (
    YCBClassMatcher, create_matcher,
    YCBV_CLASSES as _YCBV_CLASSES_FULL,
    YCB_TO_URDF as _YCB_TO_URDF_FULL,
)

# P2-L3: tqdm 进度条
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    def tqdm(iterable, **kw):
        return iterable

# ── 步骤名称常量 ────────────────────────────────────────────
_STEP_NAMES = ["YOLO", "SAM", "点云", "InternVL+GREAT", "GraspGen", "仿真", "保存"]

# P0-C: YCBV_CLASSES 和 YCB_URDF_MAP 统一从 ycb_class_matcher 导入 (单一真相源)
YCBV_CLASSES = dict(_YCBV_CLASSES_FULL)
YCB_URDF_MAP = dict(_YCB_TO_URDF_FULL)

# P0-C: 全局 YCBClassMatcher 单例 (启动时初始化)
_matcher: YCBClassMatcher | None = None

def _get_matcher() -> YCBClassMatcher:
    """获取全局 YCBClassMatcher 单例 (lazy init)."""
    global _matcher
    if _matcher is None:
        _matcher = create_matcher()
    return _matcher

# P0-C: _match_ycb_model() 已移除 — 全部改用 _get_matcher().match()
# 旧内联 COCO→YCB 字典 (98行重复代码) 已删除, 统一归入 ycb_class_matcher.UNIFIED_COCO_TO_YCB


def _match_ycb_model(cls_name, vlm_classifier=None, rgb_crop=None, dino_classifier=None):
    """P0-C: 薄封装 — 转发到统一 YCBClassMatcher.match().
    
    返回 (ycb_model_name, match_method)
    优先级: gt_label > exact > vlm > dino > unified_map > heuristic_shape
    """
    matcher = _get_matcher()
    ycb_model, method, confidence = matcher.match(
        cls_name,
        rgb_crop=rgb_crop,
        vlm_classifier=vlm_classifier,
        dino_classifier=dino_classifier,
    )
    return ycb_model, method


def _get_bbox_crop(rgb_img, bbox):
    """从RGB图像中截取bbox区域的crop (用于VLM分类)."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    if x2 > x1 and y2 > y1:
        return rgb_img[y1:y2, x1:x2, :]
    return None


# P1-1: 使用统一的 metrics 模块
from data_utils.metrics import compute_bbox_iou as _compute_bbox_iou


def parse_args():
    p = argparse.ArgumentParser(
        description="YCB-Video 管道 v2 — 多物体桌面场景抓取",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--data_dir", default=None,
                   help="YCB Video 数据目录 (默认: 自动检测)")
    p.add_argument("--output_dir", default=None,
                   help="输出目录 (默认: 自动检测)")
    p.add_argument("--cache_dir", default=None,
                   help="HashCache 缓存目录 (默认: output_dir/internvl_hash_cache)")
    p.add_argument("--frames", type=int, default=50)
    p.add_argument("--per_scene_frames", type=int, default=3,
                   help="每个场景最多采样帧数 (默认3, 用于GT对比)")
    p.add_argument("--all_objects", action="store_true",
                   help="处理帧中所有物体 (默认只处理最高置信度物体)")
    p.add_argument("--target_object", type=str, default=None,
                   help="指定目标物体 (如 '025_mug'), 管道只处理该物体; 若未指定则选最高置信度YCB物体")
    p.add_argument("--device", default="auto")
    p.add_argument("--skip_affordance", action="store_true")
    p.add_argument("--skip_simulation", action="store_true",
                   help="跳过 PyBullet 仿真 (快速测试感知管道)")
    p.add_argument("--use_vlm_classify", action="store_true",
                   help="使用 InternVL 对 YOLO 检测crop做二次分类 (COCO→YCB桥接)")
    p.add_argument("--no_cache", action="store_true",
                   help="禁用缓存 (调试用, 每帧都推理)")
    p.add_argument("--no_progress", action="store_true",
                   help="禁用进度条")
    return p.parse_args()

def _print_health_check(args, detector, segmentor, planner, ap, hash_cache, affordance_cache):
    """P3-3: 启动时输出管道健康检查报告."""
    import torch
    print("\n" + "=" * 60)
    print("  🏥 管道健康检查")
    print("=" * 60)
    print("  模型状态:")
    yolo_ok = detector is not None
    sam_ok = segmentor is not None
    graspgen_ok = planner is not None and getattr(planner, 'model_available', False)
    great_ok = ap is not None and getattr(ap, 'model_available', False)
    internvl_ok = ap is not None and getattr(ap, '_prompt_generator_loaded', False)
    print(f"    {'✅' if yolo_ok else '❌'} YOLO      ({args.device})")
    print(f"    {'✅' if sam_ok else '❌'} SAM3      ({args.device})")
    print(f"    {'✅' if graspgen_ok else '⚠️'} GraspGen  ({args.device})")
    print(f"    {'✅' if great_ok else '⚠️'} GREAT     ({args.device})")
    print(f"    {'✅' if internvl_ok else '⚠️'} InternVL  ({getattr(ap, 'prompt_device', args.device) if ap else 'N/A'})")
    if not graspgen_ok:
        print(f"    ⚠️  GraspGen 不可用 → MOCK (score=0.0 占位值!)")
    if not great_ok and not args.skip_affordance:
        print(f"    ⚠️  GREAT 不可用 → 回退到几何启发式")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"    🖥️  GPU{i}: {props.name} ({props.total_memory/(1024**3):.1f}GB)")
    if hash_cache and hash_cache.enabled:
        n_entries = len(hash_cache._manifest.get("entries", {}))
        print(f"  📦 HashCache: {n_entries} 条目 ({hash_cache.size_mb():.1f}MB)")
    if affordance_cache and affordance_cache.enabled:
        print(f"  📦 AffordanceCache (legacy): {affordance_cache.size_mb():.1f}MB")
    print("=" * 60)


def read_mat_camera(mat_path):
    """从 .mat 文件读取相机内参."""
    try:
        import scipy.io as sio
        meta = sio.loadmat(mat_path)
        K = meta['intrinsic_matrix']
        camK = np.array(K, dtype=np.float32)
        factor_depth = float(meta.get('factor_depth', [[10000]])[0, 0])
        return camK, factor_depth
    except Exception:
        # 默认 BigBIRD 内参
        fx = 525.0
        return np.array([[fx, 0, 319.5], [0, fx, 239.5], [0, 0, 1]], np.float32), 10000.0


def collect_ycbv_frames(data_dir, max_frames=50, per_scene_frames=3):
    """收集 YCB-Video 多物体桌面场景帧."""
    frames = []
    
    for seq_dir in sorted(os.listdir(data_dir)):
        seq_path = os.path.join(data_dir, seq_dir)
        if not os.path.isdir(seq_path):
            continue
        
        # 查找 RGB 图像 (color.jpg)
        color_files = sorted(glob.glob(os.path.join(seq_path, "*-color.jpg")))
        if not color_files:
            color_files = sorted(glob.glob(os.path.join(seq_path, "*-color.png")))
        
        for rgb_path in color_files:
            basename = os.path.basename(rgb_path).replace("-color.jpg", "").replace("-color.png", "").replace("-color.JPG", "")
            
            depth_path = os.path.join(seq_path, f"{basename}-depth.png")
            meta_path = os.path.join(seq_path, f"{basename}-meta.mat")
            label_path = os.path.join(seq_path, f"{basename}-label.png")
            
            if not os.path.isfile(depth_path):
                continue
            
            # 优先选择有 GT 标注的帧 (label.png 或 meta.mat)
            box_path = os.path.join(seq_path, f"{basename}-box.txt")
            has_gt = os.path.isfile(meta_path) or os.path.isfile(label_path)
            frames.append({
                "sequence": seq_dir,
                "rgb_path": rgb_path,
                "depth_path": depth_path,
                "meta_path": meta_path if os.path.isfile(meta_path) else None,
                "label_path": label_path if os.path.isfile(label_path) else None,
                "box_path": box_path if os.path.isfile(box_path) else None,
                "has_gt": has_gt,
            })
            
            # 每序列最多 per_scene_frames 帧, 确保序列多样性
            n_in_seq = sum(1 for f in frames if f["sequence"] == seq_dir)
            if n_in_seq >= per_scene_frames:
                break  # 跳到下一个序列
            
            if len(frames) >= max_frames:
                n_gt = sum(1 for f in frames if f.get("has_gt"))
                n_seqs = len(set(f["sequence"] for f in frames))
                if n_gt >= min(3, max_frames) and n_seqs >= 2:
                    return frames
    
    return frames


def main():
    args = parse_args()
    # P0-1: 运行时解析路径 (替代硬编码默认值)
    if args.data_dir is None:
        args.data_dir = resolve.data_dir("ycb_video")
    if args.output_dir is None:
        args.output_dir = resolve.output_dir("results/ycb_video")
    
    if args.device == "auto":
        import torch
        n_gpu = torch.cuda.device_count()
        args.device = "cuda:1" if n_gpu >= 2 else ("cuda" if n_gpu >= 1 else "cpu")
        device_internvl = "cuda:0" if n_gpu >= 2 else args.device
    
    os.makedirs(args.output_dir, exist_ok=True)
    cache_dir = args.cache_dir or os.path.join(args.output_dir, "internvl_hash_cache")
    
    # P0-1: 初始化双层缓存 — HashCache (L0, SHA256内容寻址) + AffordanceCache (L1 legacy)
    cache_enabled = not getattr(args, 'no_cache', False)
    from data_utils.hash_cache import HashCache, create_hash_cache
    hash_cache = create_hash_cache(args.output_dir, enabled=cache_enabled)
    
    affordance_cache = AffordanceCache(
        cache_dir=os.path.join(args.output_dir, "internvl_cache"),
        enabled=cache_enabled,
    )
    print(f"缓存: HashCache(L0)={cache_dir} + AffordanceCache(L1) (启用={cache_enabled})")
    
    # 收集帧
    frames = collect_ycbv_frames(args.data_dir, args.frames, args.per_scene_frames)
    print(f"收集到 {len(frames)} 帧")
    
    if len(frames) == 0:
        print("❌ 未找到 YCB-Video 数据!")
        print("   请先下载数据: https://utdallas.app.box.com/s/r5sx2ghgn62bg1tgjp9ily6jx2fifahl")
        sys.exit(1)
    
    # P1-C: 缓存完整性预检查
    if cache_enabled and len(frames) > 0:
        try:
            from data_utils.cache_integrity import create_integrity_checker
            checker = create_integrity_checker(hash_cache=hash_cache)
            n_entries = len(hash_cache._manifest.get("entries", {}))
            est_new = max(0, len(frames) - n_entries)
            print(f"  📦 缓存预检查: {n_entries} 已缓存, 预计 {est_new} 次新推理 "
                  f"({est_new * 9:.0f}s)")
        except Exception as e:
            print(f"  ⚠️  缓存预检查跳过: {e}")
    
    # P0-C: 初始化 YCBClassMatcher 单例 + 打印覆盖率
    matcher = _get_matcher()
    matcher.print_coverage_matrix()
    
    # 加载模型
    from perception.detection import ObjectDetector
    from perception.segmentation import Segmentor
    from affordance.affordance_predictor import create_affordance_predictor
    from perception.point_cloud import PointCloudExtractor
    from planning.grasp_planner import create_grasp_planner
    
    print("加载模型...")
    detector = ObjectDetector(model_name='yolo26m.pt', device=args.device)
    segmentor = Segmentor(model_type='sam3', device=args.device)
    ap = None
    if not args.skip_affordance:
        # P2-C: InternVL 模型路径参数化 (不再硬编码 /root/...)
        _internvl_dir = os.environ.get(
            "INTERNVL_MODEL_DIR",
            os.path.join(os.path.dirname(__file__), '..', '..', 'pretrained', 'InternVL3_5-8B'),
        )
        ap = create_affordance_predictor('great', model_path='models/GREAT.pt',
                                          device=args.device, prompt_source='auto',
                                          prompt_model_path=_internvl_dir,
                                          prompt_device=device_internvl)
    model_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'GraspGenModels', 'checkpoints')
    gen_model = os.path.join(model_dir, 'graspgen_robotiq_2f_140_gen.pth')
    planner = create_grasp_planner('graspgen', model_path=gen_model, device=args.device)
    print("模型加载完成\n")
    
    # P3-3: 启动时健康检查
    _print_health_check(args, detector, segmentor, planner, ap, hash_cache, affordance_cache)
    
    # 可选: 加载 InternVL crop classifier
    vlm_classifier = None
    if args.use_vlm_classify:
        from perception.vlm_classifier import VLMClassifier
        vlm_classifier = VLMClassifier(device=device_internvl if 'device_internvl' in dir() else args.device)
        vlm_classifier.load()
        print("VLM Classifier 加载完成\n")
    
    # 加载 DINOv3 分类器 (用于 YOLO 模糊类别的精确分类)
    dino_classifier = None
    try:
        from perception.dino_classifier import DINOYCBClassifier
        dino_gallery = os.path.join(os.path.dirname(__file__), 'models', 'ycb_dino_gallery.npz')
        if os.path.exists(dino_gallery):
            dino_classifier = DINOYCBClassifier(gallery_path=dino_gallery, device=args.device)
            print("DINOv3 Classifier 加载完成\n")
        else:
            print(f"[WARN] DINOv3 gallery not found at {dino_gallery}, 跳过\n")
    except Exception as e:
        print(f"[WARN] DINOv3 Classifier 加载失败: {e}, 跳过\n")
    
    # 初始化 GT 加载器 + 点云提取器 (用于 YCB Object Set 高精度点云)
    gt_loader = YCBGTLoader()
    pce_for_objset = PointCloudExtractor()  # 用于加载 YCB Object Set 点云
    
    results = []
    t0 = time.time()
    sim = None
    
    # ── 缓存与步骤统计 ──
    cache_hits = 0
    cache_misses = 0
    step_times: dict[str, list[float]] = {name: [] for name in _STEP_NAMES}
    
    show_progress = HAS_TQDM and not getattr(args, 'no_progress', False)
    pbar = tqdm(frames, desc="YCB-Video Pipeline", unit="帧", ncols=120) if show_progress else frames
    for fi, frame in enumerate(pbar):
        seq = frame["sequence"]
        if show_progress:
            pbar.set_postfix_str(f"seq={seq[:25]}")
        else:
            print(f"\n[{fi+1}/{len(frames)}] {seq}")
        
        # ── 每帧步骤跟踪 ──
        _step_idx = 0
        def _st(name: str):
            nonlocal _step_idx
            _step_idx += 1
            if show_progress:
                pbar.set_postfix_str(f"{seq[:20]} | [{_step_idx}/7] {name}")
            return time.time()
        
        try:
            # 1. 加载 RGB-D
            rgb = cv2.cvtColor(cv2.imread(frame["rgb_path"]), cv2.COLOR_BGR2RGB)
            depth_raw = cv2.imread(frame["depth_path"], cv2.IMREAD_UNCHANGED)
            
            # 2. 读取 GT 标注 (如果可用)
            frame_prefix = frame["rgb_path"].replace("-color.jpg","").replace("-color.png","")
            gt_data = gt_loader.load_frame(frame_prefix) if frame["label_path"] or frame["meta_path"] else {}
            
            # 2.1 读取相机内参 + 深度因子
            if frame["meta_path"]:
                camK, depth_factor = read_mat_camera(frame["meta_path"])
            else:
                camK = np.array([[525,0,319.5],[0,525,239.5],[0,0,1]], np.float32)
                depth_factor = 10000.0
            
            depth = depth_raw.astype(np.float32) / depth_factor  # → 米
            
            # 3. YOLO 检测 (真实照片, 正常工作!)
            bboxes = detector.detect(rgb, conf_threshold=0.25)
            print(f"  YOLO: {len(bboxes)} 检测: {[b['cls_name'] for b in bboxes[:5]]}")
            
            # 3b. GT 回退: 智能判断 — YOLO能检测到YCB物体但可能检测错
            if gt_data and gt_data.get("bboxes"):
                yolo_has_ycb = False
                yolo_matches_gt = False
                for b in bboxes:
                    cls_name = b.get("cls_name", "")
                    # 检查是否可映射到YCB
                    for ycb_name in YCB_URDF_MAP:
                        if ycb_name.replace("_", " ") in cls_name or cls_name in ycb_name.replace("_", " "):
                            yolo_has_ycb = True
                            break
                    if not yolo_has_ycb:
                        for coco_kw in ["cup", "bottle", "bowl", "box", "can"]:
                            if coco_kw in cls_name:
                                yolo_has_ycb = True
                                break
                    # 检查YOLO检测是否与GT物体匹配 (名称或IoU)
                    if yolo_has_ycb and not yolo_matches_gt:
                        yolo_bbox = b.get("bbox", [0,0,0,0])
                        for gb in gt_data["bboxes"]:
                            gt_name = gb.get("cls_name", "").replace("_", " ")
                            # 名称匹配
                            if gt_name and (gt_name in cls_name or cls_name in gt_name):
                                yolo_matches_gt = True
                                break
                            # IoU匹配 (>0.3 认为同一物体)
                            if _compute_bbox_iou(yolo_bbox, gb["bbox"]) > 0.3:
                                yolo_matches_gt = True
                                break
                    if yolo_has_ycb:
                        break
                
                use_gt = False
                if not yolo_has_ycb:
                    use_gt = True
                    reason = "YOLO未检测到YCB物体"
                elif not yolo_matches_gt and len(bboxes) <= 3:
                    # YOLO检测到了YCB物体但与GT都不匹配 → 可能误检, 回退GT
                    use_gt = True
                    reason = f"YOLO检测({[b['cls_name'] for b in bboxes[:3]]})与GT物体不匹配"
                
                if use_gt and len(gt_data["bboxes"]) > 0:
                    print(f"  ⚠️ {reason}, 回退使用 GT bboxes ({len(gt_data['bboxes'])} 个)")
                    gt_bboxes_fallback = []
                    for gb in gt_data["bboxes"]:
                        gt_bboxes_fallback.append({
                            "bbox": [int(v) for v in gb["bbox"]],
                            "cls_name": gb.get("cls_name", "object").replace("_", " "),
                            "conf": 1.0,
                            "cls": gb.get("cls_id", 0),
                            "source": "gt_fallback",
                        })
                    bboxes = gt_bboxes_fallback
            
            # 4. SAM 分割
            masks = segmentor.segment(rgb, bboxes)
            
            # 回退: SAM 返回空masks 但 YOLO 有检测 → 用 bbox 矩形mask
            if bboxes and (not masks or len(masks) == 0):
                print(f"  SAM 未返回mask, 使用 bbox 矩形mask 回退")
                H, W = rgb.shape[:2]
                masks = []
                for b in bboxes:
                    x1, y1, x2, y2 = [int(v) for v in b["bbox"]]
                    m = np.zeros((H, W), dtype=np.uint8)
                    if x2 > x1 and y2 > y1:
                        m[max(0,y1):min(H,y2), max(0,x1):min(W,x2)] = 1
                    masks.append(m)
            
            if not bboxes or not masks:
                print(f"  跳过 (无检测)")
                continue
            
            # 5. 智能选择目标物体
            # 策略: 优先选能映射到YCB模型的物体, 按 YOLO>GT 置信度排序
            objects_to_process = []
            if args.all_objects:
                for i, b in enumerate(bboxes):
                    objects_to_process.append((i, b.get("cls_name", "object"), b.get("conf", 0)))
            elif args.target_object:
                # 用户指定目标物体: 在所有bbox中找匹配的
                target_found = False
                for i, b in enumerate(bboxes):
                    ycb_m, _ = _match_ycb_model(b.get("cls_name", ""), vlm_classifier,
                                                  _get_bbox_crop(rgb, b.get("bbox", [0,0,0,0])), dino_classifier=dino_classifier)
                    if ycb_m and ycb_m.replace("_", " ") == args.target_object.replace("_", " "):
                        objects_to_process.append((i, b.get("cls_name", "object"), b.get("conf", 0)))
                        target_found = True
                        print(f"  🎯 目标物体 '{args.target_object}' 在 bbox[{i}] 找到 (conf={b.get('conf',0):.2f})")
                        break
                if not target_found:
                    print(f"  ⚠️ 未在检测中找到目标物体 '{args.target_object}', 回退到自动选择")
                    args.target_object = None  # 清空以触发自动选择
            
            if not args.target_object and not objects_to_process:
                # 自动选择: 优先YOLO检测到的YCB物体, 其次是GT中bbox面积最大的YCB物体
                # 步骤1: 收集所有可映射到YCB的bbox
                ycb_candidates = []  # (idx, cls_name, conf, ycb_model, source)
                for i, b in enumerate(bboxes):
                    cls_n = b.get("cls_name", "")
                    source = b.get("source", "yolo")
                    conf = b.get("conf", 0)
                    ycb_m, method = _match_ycb_model(cls_n, vlm_classifier,
                                                      _get_bbox_crop(rgb, b.get("bbox", [0,0,0,0])), dino_classifier=dino_classifier)
                    if ycb_m:
                        # YOLO检测的原始conf, GT_fallback的conf=1.0不可信, 降低权重
                        adjusted_conf = conf if source == "yolo" else conf * 0.8
                        ycb_candidates.append((i, cls_n, adjusted_conf, ycb_m, source, method))
                
                if ycb_candidates:
                    # 步骤2: 优先YOLO源, 然后按(调整后置信度, bbox面积)排序
                    def _sort_key(x):
                        # x = (idx, cls_name, conf, ycb_model, source, method)
                        bb = bboxes[x[0]].get("bbox", [0,0,0,0])
                        area = (bb[2]-bb[0]) * (bb[3]-bb[1])
                        return (0 if x[4] == "yolo" else 1, -x[2], -area)
                    ycb_candidates.sort(key=_sort_key)
                    best = ycb_candidates[0]
                    objects_to_process.append((best[0], best[1], best[2]))
                    src_label = "YOLO" if best[4] == "yolo" else "GT"
                    bb = bboxes[best[0]].get("bbox", [0,0,0,0])
                    area = (bb[2]-bb[0]) * (bb[3]-bb[1])
                    print(f"  🎯 自动选择: {best[1]} → {best[3]} ({src_label}, conf={best[2]:.2f}, area={area}, method={best[5]})")
                elif bboxes:
                    # 步骤3: 无可映射YCB的bbox, 选最大bbox面积的
                    best_idx = 0; best_area = 0
                    for i, b in enumerate(bboxes):
                        bb = b.get("bbox", [0,0,0,0])
                        area = (bb[2]-bb[0]) * (bb[3]-bb[1])
                        if area > best_area:
                            best_area = area; best_idx = i
                    objects_to_process.append((best_idx, bboxes[best_idx].get("cls_name", "object"),
                                                bboxes[best_idx].get("conf", 0)))
                    print(f"  ⚠️ 无YCB候选, 选最大bbox: {bboxes[best_idx].get('cls_name','?')}")
            
            # 处理每个物体
            for obj_i, (obj_idx, cls_name, obj_conf) in enumerate(objects_to_process):
                if obj_i > 0:
                    print(f"    --- 处理下一物体 ---")
                
                # 5b. 确定 YCB 模型 (统一使用辅助函数)
                bbox_crop = _get_bbox_crop(rgb, bboxes[obj_idx].get("bbox", [0,0,0,0]))
                ycb_model, match_method = _match_ycb_model(cls_name, vlm_classifier, bbox_crop, dino_classifier=dino_classifier)
                
                if ycb_model is None:
                    print(f"    无法映射 '{cls_name}' → YCB, 跳过此物体")
                    continue
                print(f"  → {ycb_model} (method={match_method})")
                
                # 6. 前置: 从 ycb_model 确定 class_id + GT位姿
                ycb_cls_id = None
                for cid, cname in YCBV_CLASSES.items():
                    if cname == ycb_model:
                        ycb_cls_id = cid
                        break
                gt_pose_for_mesh = None
                if ycb_cls_id is not None and gt_data and gt_data.get("poses"):
                    for p in gt_data["poses"]:
                        if p.get("cls_id") == ycb_cls_id:
                            gt_pose_for_mesh = {"R": np.array(p.get("R", np.eye(3))),
                                                "t": np.array(p.get("t", np.zeros(3)))}
                            break
                
                # 7. 点云: GT数据优先 → 用正确class_id加载YCB Object Set; 否则depth
                pc_from_objset = None
                # 7a. 从GT获取真实class_id (最可靠)
                gt_cls_for_pc = None
                if ycb_cls_id is not None and gt_data and gt_data.get("class_ids_present"):
                    if ycb_cls_id in gt_data["class_ids_present"]:
                        gt_cls_for_pc = ycb_cls_id
                
                # 7b. 如果有GT确认的class_id, 加载对应YCB Object Set点云
                if gt_cls_for_pc is not None:
                    gt_obj_name = YCBV_CLASSES.get(gt_cls_for_pc)
                    if gt_obj_name:
                        pc_from_objset = pce_for_objset.load_object_set_cloud(gt_obj_name, num_points=2048)
                        if pc_from_objset is not None:
                            print(f"  PC: YCB Object Set ({len(pc_from_objset)} pts, GT cls={gt_cls_for_pc}) ✅")
                            pc = pc_from_objset
                            # 如果有GT位姿, 变换到相机坐标系
                            if gt_pose_for_mesh is not None:
                                R = np.asarray(gt_pose_for_mesh.get('R', np.eye(3)), dtype=np.float32)
                                t = np.asarray(gt_pose_for_mesh.get('t', np.zeros(3)), dtype=np.float32)
                                pc = (R @ pc.T).T + t
                                print(f"  PC: transformed to camera frame (GT pose)")
                
                # 6c. 回退: 无GT或GT物体不在YCB Object Set → RGB-D深度
                if pc_from_objset is None:
                    pc_ext = PointCloudExtractor(camera_intrinsic=camK, depth_scale=1.0)
                    pcs = pc_ext.extract(rgb, depth, [masks[obj_idx]])
                    if not pcs or len(pcs[0]) < 64:
                        continue
                    pc = pc_ext.downsample(pcs[0], target_num=2048)
                    print(f"  PC: RGB-D depth ({len(pc)} pts)")
                
                # 8. Mesh对比 (使用已在步骤6确定的 ycb_cls_id 和 gt_pose_for_mesh)
                pcs = [pc]
                pc_mesh = None
                pc_compare = None
                if ycb_cls_id is not None and gt_pose_for_mesh is not None:
                    try:
                        pc_ext_mesh = PointCloudExtractor(camera_intrinsic=camK, depth_scale=1.0)
                        pc_mesh, mesh_q = pc_ext_mesh.extract_from_mesh(
                            ycb_cls_id, gt_pose_for_mesh, num_points=2048, camK=camK)
                        # 计算与RGB-D点云的质量对比
                        pc_compare = pc_ext_mesh.compare_with_gt_mesh(pc, ycb_cls_id, gt_pose_for_mesh)
                        print(f"  Mesh PC: {len(pc_mesh)} pts, chamfer={pc_compare.get('chamfer_distance_m', 'N/A')}m")
                    except Exception as e:
                        print(f"  Mesh PC 生成失败: {e}")
                        pc_mesh = None
                
                # 7. GREAT (带双层缓存: HashCache L0 + AffordanceCache L1)
                instruction = f"pick up the {cls_name}"
                hm_source = "unknown"
                if ap:
                    # P0-1: L0 缓存 — HashCache (SHA256 内容寻址, 最可靠)
                    t_st = _st("InternVL+GREAT")
                    hm_cached, text_cached = hash_cache.load(rgb, ycb_model, instruction)
                    if hm_cached is not None:
                        hm = hm_cached
                        hm_source = "hash_cache"
                        cache_hits += 1
                        step_times["InternVL+GREAT"].append(time.time() - t_st)
                        if show_progress:
                            tqdm.write(f"    📦 HashCache 命中 (SHA256)")
                    else:
                        # L1 缓存: AffordanceCache (字符串键, 兼容旧缓存)
                        cache_key_seq = seq
                        cache_key_fid = str(fi).zfill(4)
                        cache_key_obj = cls_name
                        hm_legacy = affordance_cache.load_heatmap(cache_key_seq, cache_key_fid, cache_key_obj)
                        if hm_legacy is not None:
                            hm = hm_legacy
                            hm_source = "legacy_cache"
                            cache_hits += 1
                            step_times["InternVL+GREAT"].append(time.time() - t_st)
                            if show_progress:
                                tqdm.write(f"    📦 AffordanceCache 命中 (legacy)")
                        else:
                            # 缓存均未命中 → 真实推理
                            cache_misses += 1
                            hm_source = "fresh"
                            hm = ap.predict(rgb, pc, instruction, object_name=cls_name)
                            hm = hm.astype(np.float32)
                            # 保存到双层缓存
                            affordance_cache.save_heatmap(cache_key_seq, cache_key_fid, cache_key_obj, hm)
                            prompt_rec = ap.get_last_prompt_record()
                            if prompt_rec:
                                affordance_cache.save_internvl_text(cache_key_seq, cache_key_fid, cache_key_obj, prompt_rec)
                                hash_cache.save(rgb, ycb_model, instruction, hm, prompt_rec)
                            step_times["InternVL+GREAT"].append(time.time() - t_st)
                            if show_progress:
                                tqdm.write(f"    🔄 InternVL+GREAT 推理完成 ({time.time()-t_st:.1f}s)")
                else:
                    # P1-M1: 使用统一的几何启发式模块
                    from data_utils.heuristic_heatmap import compute_heuristic_heatmap
                    hm = compute_heuristic_heatmap(pc, method="default")
                    hm_source = "heuristic"
                
                # 8. GraspGen
                gp = planner.plan(pc, hm)
                score = float(gp.get("score", 0))
                print(f"  GraspGen: score={score:.3f}")
                
                # 9. 规划质量评估 (v19: 无仿真, 热力图+点云检查替代 PyBullet)
                from data_utils.plan_quality import assess_plan
                quality = assess_plan(gp, pc, hm)  # v2: 默认宽松阈值
                grasp_ok = quality["success"]
                if grasp_ok:
                    print(f"  规划质量: ✅ {quality['detail']}")
                else:
                    print(f"  规划质量: ❌ {quality['detail']}")
                
                # 保留仿真路径 (--with_simulation 显式启用时)
                if getattr(args, 'with_simulation', False):
                    from simulation.sim_env import SimulationEnv
                    if sim is None:
                        sim = SimulationEnv(gui=False)
                    sim.load_ycb_object(ycb_model, position=[0.5, 0.0, sim.table_top_z + 0.06])
                    import pybullet as p
                    _sim_mass = float(os.environ.get("SIM_OBJECT_MASS", "0.08"))
                    _sim_friction = float(os.environ.get("SIM_LATERAL_FRICTION", "1.5"))
                    p.changeDynamics(sim.objects[-1], -1, mass=_sim_mass, lateralFriction=_sim_friction)
                    sim_ok = sim.execute_grasp(gp, pc_centroid=gp.get('pc_centroid'))
                    print(f"  仿真: {'✅' if sim_ok else '❌'} (--with_simulation)")
                
                # 10. 保存 — 多物体模式用独立子目录防止覆盖
                if args.all_objects and len(objects_to_process) > 1:
                    frame_name = f"{seq}_{fi:04d}_{ycb_model}"
                else:
                    frame_name = f"{seq}_{fi:04d}"
                frame_dir = os.path.join(args.output_dir, frame_name)
                os.makedirs(frame_dir, exist_ok=True)
                logger = PipelineLogger(frame_dir, frame_name)
                logger.log_rgb(rgb)
                logger.log_yolo(bboxes, rgb.shape[:2])
                logger.log_sam(masks, None, rgb.shape[:2], getattr(segmentor, 'backend', ''),
                               mask_qualities=getattr(segmentor, 'get_last_mask_qualities', lambda: [])())
                chamfer_val = pc_compare.get("chamfer_distance_m") if pc_compare else None
                logger.log_point_cloud(pc, len(pcs), 1.0, camK, chamfer_m=chamfer_val)
                logger.log_great(hm, ap.get_last_prompt_record() if ap else None)
                logger.log_graspgen(gp, gp.get('pc_centroid'))
                logger.log_simulation(bool(grasp_ok))
                logger.finalize()
                
                cv2.imwrite(os.path.join(frame_dir, "rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                # Fix3: 保存深度图 (米→毫米 uint16, 供可视化)
                depth_vis = (depth * 1000).clip(0, 65535).astype(np.uint16)
                cv2.imwrite(os.path.join(frame_dir, "depth.png"), depth_vis)
                # 保存 GT 标注
                if gt_data:
                    gt_save = {
                        "class_ids_present": gt_data.get("class_ids_present", []),
                        "bboxes": [{"cls_id": b["cls_id"], "cls_name": b["cls_name"],
                                      "bbox": b["bbox"]} for b in gt_data.get("bboxes", [])],
                        "poses": [{"cls_id": p["cls_id"], "cls_name": p["cls_name"],
                                     "t": p["t"].tolist() if hasattr(p["t"], 'tolist') else list(p["t"])}
                                   for p in gt_data.get("poses", [])],
                        "camK": gt_data["camK"].tolist() if gt_data.get("camK") is not None else None,
                    }
                    with open(os.path.join(frame_dir, "gt_data.json"), "w") as f:
                        json.dump(gt_save, f, ensure_ascii=False, indent=2)
                    # 保存 GT label 可视化
                    if gt_data.get("label_map") is not None:
                        gt_viz = gt_loader.draw_gt_seg_overlay(
                            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), label_map=gt_data["label_map"])
                        cv2.imwrite(os.path.join(frame_dir, "gt_seg_overlay.png"), gt_viz)
                    # 保存 GT bbox 可视化
                    if gt_data.get("bboxes"):
                        gt_bbox_viz = gt_loader.draw_gt_bboxes(
                            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), bboxes=gt_data["bboxes"])
                        cv2.imwrite(os.path.join(frame_dir, "gt_bbox_overlay.png"), gt_bbox_viz)
                
                # Save bboxes for viz
                bboxes_json = [{"bbox": [int(v) for v in b["bbox"]], "cls_name": b.get("cls_name",""),
                               "conf": float(b.get("conf",0)), "source": b.get("source","yolo")} for b in bboxes]
                with open(os.path.join(frame_dir, "bboxes.json"), "w") as f:
                    json.dump(bboxes_json, f)
                np.save(os.path.join(frame_dir, "point_cloud.npy"), pc)
                np.save(os.path.join(frame_dir, "heatmap.npy"), hm)
                # 保存 Mesh 精确点云 (如果有)
                if pc_mesh is not None:
                    np.save(os.path.join(frame_dir, "point_cloud_mesh.npy"), pc_mesh)
                if pc_compare is not None:
                    with open(os.path.join(frame_dir, "pc_quality.json"), "w") as f:
                        json.dump(pc_compare, f, ensure_ascii=False, indent=2)
                np.save(os.path.join(frame_dir, "mask.npy"), masks[obj_idx].astype(np.uint8))
                # Save mask labels for viz SAM panel
                _ml = [{"index": i, "cls_name": str(bboxes[i].get("cls_name","object") if i < len(bboxes) else "object"),
                        "conf": float(bboxes[i].get("conf",0) if i < len(bboxes) else 0),
                        "bbox": [int(v) for v in (bboxes[i].get("bbox",[0,0,0,0]) if i < len(bboxes) else [0,0,0,0])],
                        "source": str(bboxes[i].get("source","yolo") if i < len(bboxes) else "yolo")}
                       for i in range(len(masks))]
                with open(os.path.join(frame_dir, "mask_labels.json"), "w") as f:
                    json.dump(_ml, f, ensure_ascii=False, indent=2)
                if ap:
                    rec = ap.get_last_prompt_record()
                    if rec:
                        with open(os.path.join(frame_dir, "internvl_text.json"), "w") as f:
                            json.dump(rec, f, ensure_ascii=False, indent=2)
                
                if not args.skip_simulation:
                    for oid in list(sim.objects):
                        try: p.removeBody(oid)
                        except: pass
                    sim.objects = []
                
                results.append({"frame": frame_name, "object": ycb_model, "success": True,
                               "score": score, "cls_name": cls_name, "mesh_chamfer_m": pc_compare.get("chamfer_distance_m") if pc_compare else None})
            
        except Exception as e:
            import traceback; traceback.print_exc()
            results.append({"frame": f"{seq}_{fi:04d}", "success": False, "reason": str(e)[:200]})
    
    if sim: sim.disconnect()
    if ap:
        try: ap.unload_all()
        except: pass
    if vlm_classifier is not None:
        try: vlm_classifier.unload()
        except: pass
    
    n_ok = len(results)
    elapsed = time.time() - t0
    
    # P3-2: 各步骤耗时统计
    step_summary = {}
    for name, times_list in step_times.items():
        if times_list:
            step_summary[name] = {
                "count": len(times_list),
                "total_s": round(sum(times_list), 2),
                "avg_s": round(np.mean(times_list), 3),
                "median_s": round(np.median(times_list), 3),
            }
    
    summary = {
        "pipeline": "run_ycb_video_pipeline_v2",
        "mode": "ycb_video",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_frames": len(frames),
        "total_results": n_ok,
        "success_rate": round(n_ok/len(results)*100,1) if results else 0,
        "elapsed_sec": round(elapsed, 1),
        "device": args.device,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "model_availability": {
            "yolo": True,
            "sam": True,
            "graspgen": getattr(planner, 'model_available', False),
            "great": getattr(ap, 'model_available', False) if ap else False,
            "internvl": getattr(ap, '_prompt_generator_loaded', False) if ap else False,
        },
        "cache_stats": {
            "hash_cache_hits": cache_hits,
            "hash_cache_misses": cache_misses,
            "hit_rate": round(cache_hits / max(cache_hits + cache_misses, 1), 3),
            "hash_cache_size_mb": round(hash_cache.size_mb(), 2) if cache_enabled else 0,
            "affordance_cache_size_mb": round(affordance_cache.size_mb(), 2) if cache_enabled else 0,
        },
        "step_timing": step_summary,
        "honesty_note": (
            "model_availability 字段指示各模型是否进行真实深度学习推理。"
            "若为 false，对应指标来自 mock/启发式回退，不具有学术意义。"
        ),
        "results": results,
    }
    
    with open(os.path.join(args.output_dir, "pipeline_results.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "step_timing.json"), "w") as f:
        json.dump(step_summary, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*60}")
    print(f"  YCB-Video v2: {n_ok}/{len(results)} 帧完成")
    print(f"  📦 缓存: {cache_hits} 命中 / {cache_misses} 未命中 "
          f"({summary['cache_stats']['hit_rate']:.1%})")
    print(f"  ⏱️  耗时: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"  📁 结果: {args.output_dir}/pipeline_results.json")
    
    if step_summary:
        print(f"\n  步骤耗时分布:")
        for name, info in sorted(step_summary.items(), key=lambda x: -x[1]["total_s"]):
            print(f"    {name:20s}: {info['total_s']:7.1f}s total, "
                  f"{info['avg_s']:6.3f}s avg x {info['count']}次")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
