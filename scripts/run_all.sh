#!/bin/bash
# ============================================================
# 多模态抓取流水线 — 一键运行全部评估 + 可视化 + GT 对比
# ============================================================
# 用法:
#   bash scripts/run_all.sh                        # 全量运行
#   bash scripts/run_all.sh --quick                 # 快速验证 (30帧)
#   bash scripts/run_all.sh --skip-ycb-video        # 跳过 ycb_video 管道
#   bash scripts/run_all.sh --skip-hybrid           # 跳过 hybrid 管道
#   bash scripts/run_all.sh --visualize-only        # 仅运行可视化 (数据已就绪)
# ============================================================
set -euo pipefail

# ── 配置 ────────────────────────────────────────────────────
CONDA_ENV="${CONDA_ENV:-multimodal_grasp}"
PROJECT_ROOT="${PROJECT_ROOT:-/root/multimodal_grasp}"
CODE_DIR="${PROJECT_ROOT}/rgbd_affordance_grasp_code_only/multimodal_grasping"
DATA_DIR="${DATA_DIR:-${PROJECT_ROOT}/data/ycb_video}"
TEST_SEEN_DIR="${TEST_SEEN_DIR:-${PROJECT_ROOT}/test_seen}"
OUTPUT_BASE="${OUTPUT_BASE:-${PROJECT_ROOT}/results}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="${OUTPUT_BASE}/logs"
MAIN_LOG="${LOG_DIR}/run_all_${TIMESTAMP}.log"

# ── 颜色 ────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; CYAN='\033[0;36m'; NC='\033[0m'

log()   { echo -e "${GREEN}[$(date +%H:%M:%S)]${NC} $*" | tee -a "$MAIN_LOG"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*" | tee -a "$MAIN_LOG"; }
err()   { echo -e "${RED}[ERR]${NC} $*" | tee -a "$MAIN_LOG"; }
info()  { echo -e "${BLUE}[INFO]${NC} $*" | tee -a "$MAIN_LOG"; }
step()  { echo -e "${CYAN}[STEP]${NC} $*" | tee -a "$MAIN_LOG"; }
section() {
    echo "" | tee -a "$MAIN_LOG"
    echo -e "${CYAN}════════════════════════════════════════════════════════════${NC}" | tee -a "$MAIN_LOG"
    echo -e "${CYAN}  $*${NC}" | tee -a "$MAIN_LOG"
    echo -e "${CYAN}════════════════════════════════════════════════════════════${NC}" | tee -a "$MAIN_LOG"
}

# ── 参数解析 ────────────────────────────────────────────────
MODE="full"
SKIP_YCB_VIDEO=false
SKIP_HYBRID=false
VIZ_ONLY=false
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --quick)
            MODE="quick"; shift ;;
        --skip-ycb-video)
            SKIP_YCB_VIDEO=true; shift ;;
        --skip-hybrid)
            SKIP_HYBRID=true; shift ;;
        --visualize-only)
            VIZ_ONLY=true; shift ;;
        --output-base)
            OUTPUT_BASE="$2"; shift 2 ;;
        --data-dir)
            DATA_DIR="$2"; shift 2 ;;
        *)
            EXTRA_ARGS="$EXTRA_ARGS $1"; shift ;;
    esac
done

# ── 目录准备 ────────────────────────────────────────────────
mkdir -p "$LOG_DIR"
echo "" > "$MAIN_LOG"

# ── Banner ──────────────────────────────────────────────────
echo -e "${BLUE}"
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║     多模态抓取流水线 — 一键全量评估 v2                        ║"
echo "╠══════════════════════════════════════════════════════════════╣"
echo "║  模式:     $MODE"
echo "║  时间:     $(date '+%Y-%m-%d %H:%M:%S')"
echo "║  日志:     $MAIN_LOG"
echo "║  输出:     $OUTPUT_BASE"
echo "╚══════════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# ══════════════════════════════════════════════════════════════
# 阶段 0: 环境检查
# ══════════════════════════════════════════════════════════════
section "阶段 0: 环境检查"

# conda
if ! command -v conda &>/dev/null; then
    err "conda 未安装, 退出"
    exit 1
fi
log "conda: $(conda --version 2>/dev/null)"

# conda env
if ! conda env list 2>/dev/null | grep -q "$CONDA_ENV"; then
    err "conda 环境 '$CONDA_ENV' 不存在"
    exit 1
fi
log "conda 环境: $CONDA_ENV ✅"

# GPU
GPU_COUNT=$(conda run -n "$CONDA_ENV" python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "0")
log "GPU: ${GPU_COUNT} 张"

# Python 版本
PY_VER=$(conda run -n "$CONDA_ENV" python --version 2>&1)
log "Python: $PY_VER"

# tqdm
if ! conda run -n "$CONDA_ENV" python -c "import tqdm" 2>/dev/null; then
    warn "tqdm 未安装, 正在安装..."
    conda run -n "$CONDA_ENV" pip install tqdm -q
    log "tqdm 安装完成"
fi

# 数据检查
if [[ -d "$DATA_DIR" ]]; then
    SEQ_COUNT=$(ls -d "$DATA_DIR"/*/ 2>/dev/null | wc -l)
    log "YCB Video 序列: ${SEQ_COUNT} 个"
else
    warn "YCB Video 数据目录不存在: $DATA_DIR"
    warn "评估管道可能失败，继续..."
fi

if [[ -d "$TEST_SEEN_DIR" ]]; then
    SCENE_COUNT=$(ls -d "$TEST_SEEN_DIR"/scene_*/ 2>/dev/null | wc -l)
    log "test_seen 场景: ${SCENE_COUNT} 个"
else
    warn "test_seen 数据目录不存在: $TEST_SEEN_DIR"
fi

# ══════════════════════════════════════════════════════════════
# 阶段 1: 打印 YCBClassMatcher 覆盖率矩阵
# ══════════════════════════════════════════════════════════════
section "阶段 1: COCO→YCB 类别覆盖矩阵"

cd "$CODE_DIR"
conda run -n "$CONDA_ENV" python -c "
from data_utils.ycb_class_matcher import create_matcher
m = create_matcher()
m.print_coverage_matrix()
" 2>&1 | tee -a "$MAIN_LOG"

# ══════════════════════════════════════════════════════════════
# 阶段 2: 评估管道 (evaluate_full.py)
# ══════════════════════════════════════════════════════════════
section "阶段 2: 评估管道 (感知 + 规划 + 消融)"

EVAL_OUTPUT="${OUTPUT_BASE}/eval_full"
mkdir -p "$EVAL_OUTPUT"

if $VIZ_ONLY; then
    log "跳过评估 (--visualize-only)"
else
    case "$MODE" in
        quick)
            log "快速验证模式 (30帧感知, 跳过仿真)"
            EVAL_CMD="SAM3_BACKEND=ultralytics python evaluate_full.py \
                --mode perception \
                --data_dir '$DATA_DIR' \
                --output_dir '$EVAL_OUTPUT' \
                --frames 30 --per_scene 2 \
                --skip_simulation"
            ;;
        *)
            log "全量评估 (150帧感知 + 21x3规划 + 21x5消融)"
            EVAL_CMD="SAM3_BACKEND=ultralytics python evaluate_full.py \
                --mode all \
                --data_dir '$DATA_DIR' \
                --output_dir '$EVAL_OUTPUT' \
                --frames 150 --per_scene 3 \
                --attempts 3 --ablation_attempts 5"
            ;;
    esac

    step "运行: $EVAL_CMD"
    START_TIME=$(date +%s)
    set +e
    bash -c "conda run -n '$CONDA_ENV' $EVAL_CMD" 2>&1 | tee -a "$MAIN_LOG"
    EVAL_EXIT=$?
    set -e
    END_TIME=$(date +%s)
    ELAPSED=$((END_TIME - START_TIME))

    if [[ $EVAL_EXIT -eq 0 ]]; then
        log "✅ 评估完成 (${ELAPSED}s / $((ELAPSED/60))min $((ELAPSED%60))s)"
    else
        warn "⚠️ 评估退出码: $EVAL_EXIT (部分可能失败)"
    fi
fi

# ══════════════════════════════════════════════════════════════
# 阶段 3: YCB-Video 管道
# ══════════════════════════════════════════════════════════════
if $SKIP_YCB_VIDEO; then
    log "跳过 YCB-Video 管道 (--skip-ycb-video)"
elif $VIZ_ONLY; then
    log "跳过 YCB-Video 管道 (--visualize-only)"
else
    section "阶段 3: YCB-Video 管道"

    YCB_OUTPUT="${OUTPUT_BASE}/ycb_video"
    mkdir -p "$YCB_OUTPUT"

    YCB_FRAMES=50
    [[ "$MODE" == "quick" ]] && YCB_FRAMES=10

    YCB_CMD="SAM3_BACKEND=ultralytics python run_ycb_video_pipeline.py \
        --data_dir '$DATA_DIR' \
        --output_dir '$YCB_OUTPUT' \
        --frames $YCB_FRAMES --per_scene_frames 2"

    step "运行: $YCB_CMD"
    START_TIME=$(date +%s)
    set +e
    bash -c "conda run -n '$CONDA_ENV' $YCB_CMD" 2>&1 | tee -a "$MAIN_LOG"
    YCB_EXIT=$?
    set -e
    END_TIME=$(date +%s)
    ELAPSED=$((END_TIME - START_TIME))

    if [[ $YCB_EXIT -eq 0 ]]; then
        log "✅ YCB-Video 管道完成 (${ELAPSED}s)"
    else
        warn "⚠️ YCB-Video 管道退出码: $YCB_EXIT"
    fi
fi

# ══════════════════════════════════════════════════════════════
# 阶段 4: Hybrid 管道
# ══════════════════════════════════════════════════════════════
if $SKIP_HYBRID; then
    log "跳过 Hybrid 管道 (--skip-hybrid)"
elif $VIZ_ONLY; then
    log "跳过 Hybrid 管道 (--visualize-only)"
else
    section "阶段 4: Hybrid 管道 (test_seen RGB + YCB 仿真)"

    HYBRID_OUTPUT="${OUTPUT_BASE}/hybrid"
    mkdir -p "$HYBRID_OUTPUT"

    HYBRID_FRAMES=20
    [[ "$MODE" == "quick" ]] && HYBRID_FRAMES=5

    HYBRID_CMD="SAM3_BACKEND=ultralytics python run_hybrid_pipeline.py \
        --data_dir '$TEST_SEEN_DIR' \
        --output_dir '$HYBRID_OUTPUT' \
        --frames $HYBRID_FRAMES"

    step "运行: $HYBRID_CMD"
    START_TIME=$(date +%s)
    set +e
    bash -c "conda run -n '$CONDA_ENV' $HYBRID_CMD" 2>&1 | tee -a "$MAIN_LOG"
    HYBRID_EXIT=$?
    set -e
    END_TIME=$(date +%s)
    ELAPSED=$((END_TIME - START_TIME))

    if [[ $HYBRID_EXIT -eq 0 ]]; then
        log "✅ Hybrid 管道完成 (${ELAPSED}s)"
    else
        warn "⚠️ Hybrid 管道退出码: $HYBRID_EXIT"
    fi
fi

# ══════════════════════════════════════════════════════════════
# 阶段 5: 可视化 — 9格报告 (viz_results.py)
# ══════════════════════════════════════════════════════════════
section "阶段 5: 9格可视化报告"

for RESULT_DIR in "$EVAL_OUTPUT" "$YCB_OUTPUT" "$HYBRID_OUTPUT"; do
    if [[ -d "$RESULT_DIR" ]] && [[ -f "$RESULT_DIR/pipeline_results.json" ]] || \
       [[ -f "$RESULT_DIR/full_report.json" ]] || \
       [[ -f "$RESULT_DIR/perception_summary.json" ]]; then
        log "生成 9格报告: $RESULT_DIR"
        set +e
        conda run -n "$CONDA_ENV" python viz_results.py \
            --output_dir "$RESULT_DIR" --n_samples 10 2>&1 | tee -a "$MAIN_LOG"
        set -e
    else
        warn "跳过 $RESULT_DIR (无结果文件)"
    fi
done

# ══════════════════════════════════════════════════════════════
# 阶段 6: GT 对比可视化 (viz_pipeline_integration.py)
# ══════════════════════════════════════════════════════════════
section "阶段 6: GT 对比可视化 & 好结果筛选"

for RESULT_DIR in "$YCB_OUTPUT" "$HYBRID_OUTPUT"; do
    if [[ -d "$RESULT_DIR" ]]; then
        # 检查是否有帧子目录
        FRAME_COUNT=$(find "$RESULT_DIR" -maxdepth 2 -name "rgb.png" 2>/dev/null | wc -l)
        if [[ $FRAME_COUNT -gt 0 ]]; then
            log "GT 对比: $RESULT_DIR ($FRAME_COUNT 帧)"
            GT_OUT="${RESULT_DIR}/gt_comparison"
            set +e
            conda run -n "$CONDA_ENV" python viz_pipeline_integration.py \
                --input_dir "$RESULT_DIR" \
                --output_dir "$GT_OUT" \
                --min_iou 0.3 --n_top 15 2>&1 | tee -a "$MAIN_LOG"
            set -e
        else
            warn "跳过 $RESULT_DIR (无帧数据)"
        fi
    fi
done

# ══════════════════════════════════════════════════════════════
# 阶段 7: 汇总报告
# ══════════════════════════════════════════════════════════════
section "阶段 7: 汇总报告"

log "输出目录结构:"
echo "" | tee -a "$MAIN_LOG"
for DIR in "$EVAL_OUTPUT" "$YCB_OUTPUT" "$HYBRID_OUTPUT"; do
    if [[ -d "$DIR" ]]; then
        SIZE=$(du -sh "$DIR" 2>/dev/null | cut -f1)
        log "  $DIR  ($SIZE)"
        # 列出关键文件
        for KEY_FILE in full_report.json pipeline_results.json perception_summary.json \
                        planning_summary.json ablation_summary.json \
                        step_timing.json; do
            if [[ -f "$DIR/$KEY_FILE" ]]; then
                log "    📄 $KEY_FILE"
            fi
        done
        # GT 对比
        if [[ -d "$DIR/gt_comparison" ]]; then
            log "    📊 gt_comparison/ (GT 对比图)"
        fi
        # 可视化
        if [[ -d "$DIR/visualizations" ]]; then
            VIZ_COUNT=$(ls "$DIR/visualizations"/*.png 2>/dev/null | wc -l)
            log "    🖼️  visualizations/ ($VIZ_COUNT 张 9格报告)"
        fi
    fi
done

# 打印关键指标 (如果有 evaluate_full 结果)
if [[ -f "$EVAL_OUTPUT/full_report.json" ]]; then
    echo "" | tee -a "$MAIN_LOG"
    log "📊 关键指标预览:"
    conda run -n "$CONDA_ENV" python -c "
import json
with open('${EVAL_OUTPUT}/full_report.json') as f:
    r = json.load(f)
if 'perception' in r:
    p = r['perception']
    print(f\"  感知: YOLO P={p['yolo_precision']:.3f} R={p['yolo_recall']:.3f} F1={p['yolo_f1']:.3f} | SAM mIoU={p['sam_mIoU']:.3f}\")
if 'planning' in r:
    pl = r['planning']
    print(f\"  规划: {pl['success_rate']:.1%} ({pl['total_success']}/{pl['total_attempts']})\")
    if 'model_availability' in pl:
        ma = pl['model_availability']
        print(f\"  模型: GraspGen={'✅' if ma.get('graspgen') else '❌MOCK'} GREAT={'✅' if ma.get('great') else '❌MOCK'} InternVL={'✅' if ma.get('internvl') else '❌MOCK'}\")
if 'ablation' in r:
    ab = r['ablation']
    print(f\"  消融: GREAT≈Heuristic cos_sim={ab['mean_cosine_similarity']:.4f} (缓存命中率 {ab['cache_stats']['hit_rate']:.1%})\")
" 2>&1 | tee -a "$MAIN_LOG"
fi

# ══════════════════════════════════════════════════════════════
# 完成
# ══════════════════════════════════════════════════════════════
TOTAL_END=$(date +%s)
echo "" | tee -a "$MAIN_LOG"
echo -e "${BLUE}╔══════════════════════════════════════════════════════════════╗"
echo -e "║     ✅ 一键评估完成                                          ║"
echo -e "╠══════════════════════════════════════════════════════════════╣"
echo -e "║  日志:     $MAIN_LOG"
echo -e "║  输出:     $OUTPUT_BASE"
if [[ -d "$EVAL_OUTPUT" ]]; then
    echo -e "║  评估:     $EVAL_OUTPUT"
fi
if [[ -d "$YCB_OUTPUT" ]] && ! $SKIP_YCB_VIDEO; then
    echo -e "║  YCB:      $YCB_OUTPUT"
fi
if [[ -d "$HYBRID_OUTPUT" ]] && ! $SKIP_HYBRID; then
    echo -e "║  Hybrid:   $HYBRID_OUTPUT"
fi
echo -e "╚══════════════════════════════════════════════════════════════╝${NC}"
echo ""
echo "查看完整日志: cat $MAIN_LOG"
echo ""
