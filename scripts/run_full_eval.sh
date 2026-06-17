#!/bin/bash
# ============================================================
# 多模态抓取流水线 — 一键完整评估 + 报告编译
# ============================================================
# 用法:
#   bash run_full_eval.sh                # 全量评估 (推荐)
#   bash run_full_eval.sh --quick        # 快速验证 (30帧感知 + 跳过仿真)
#   bash run_full_eval.sh --perception   # 仅感知评估
#   bash run_full_eval.sh --compile-only # 仅编译 PDF
# ============================================================
set -euo pipefail

# ── 配置 ────────────────────────────────────────────────────
CONDA_ENV="multimodal_grasp"
PROJECT_ROOT="/root/multimodal_grasp"
CODE_DIR="${PROJECT_ROOT}/rgbd_affordance_grasp_code_only/multimodal_grasping"
DATA_DIR="${PROJECT_ROOT}/data/ycb_video"
OUTPUT_DIR="${PROJECT_ROOT}/results/eval_full"
REPORT_DIR="${PROJECT_ROOT}/report_extracted/final_report_cn_latex_source/final_report_cn"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${OUTPUT_DIR}/eval_${TIMESTAMP}.log"

# ── 颜色 ────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; NC='\033[0m' # No Color

log()  { echo -e "${GREEN}[$(date +%H:%M:%S)]${NC} $*" | tee -a "$LOG_FILE"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*" | tee -a "$LOG_FILE"; }
err()  { echo -e "${RED}[ERR]${NC} $*" | tee -a "$LOG_FILE"; }
info() { echo -e "${BLUE}[INFO]${NC} $*" | tee -a "$LOG_FILE"; }

# ── 参数解析 ────────────────────────────────────────────────
MODE="all"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --quick)       MODE="quick"; shift ;;
        --perception)  MODE="perception"; shift ;;
        --planning)    MODE="planning"; shift ;;
        --ablation)    MODE="ablation"; shift ;;
        --compile-only) MODE="compile"; shift ;;
        --output)      OUTPUT_DIR="$2"; shift 2 ;;
        *)             echo "未知参数: $1"; exit 1 ;;
    esac
done

# ── 目录准备 ────────────────────────────────────────────────
mkdir -p "$OUTPUT_DIR"
echo "" > "$LOG_FILE"

echo -e "${BLUE}"
echo "╔══════════════════════════════════════════════════════════╗"
echo "║     多模态抓取流水线 — 完整评估                          ║"
echo "╠══════════════════════════════════════════════════════════╣"
echo "║  模式: $MODE"
echo "║  输出: $OUTPUT_DIR"
echo "║  日志: $LOG_FILE"
echo "║  时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "╚══════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# ── 环境检查 ────────────────────────────────────────────────
log "检查环境..."

# conda
if ! command -v conda &>/dev/null; then
    err "conda 未安装, 退出"
    exit 1
fi
log "  conda: $(conda --version 2>/dev/null)"

# conda env
if ! conda env list 2>/dev/null | grep -q "$CONDA_ENV"; then
    err "conda 环境 '$CONDA_ENV' 不存在"
    exit 1
fi
log "  环境: $CONDA_ENV ✅"

# GPU
GPU_COUNT=$(conda run -n "$CONDA_ENV" python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "0")
log "  GPU: ${GPU_COUNT} 张"

# 数据
SEQ_COUNT=$(ls -d "$DATA_DIR"/*/ 2>/dev/null | wc -l)
log "  YCB Video 序列: ${SEQ_COUNT} 个"

if [[ "$SEQ_COUNT" -lt 10 ]]; then
    err "YCB Video 数据不足 (${SEQ_COUNT} 序列), 请检查 $DATA_DIR"
    exit 1
fi

# tqdm
HAS_TQDM=$(conda run -n "$CONDA_ENV" python -c "import tqdm; print('ok')" 2>/dev/null || echo "")
if [[ -z "$HAS_TQDM" ]]; then
    warn "tqdm 未安装, 正在安装..."
    conda run -n "$CONDA_ENV" pip install tqdm -q
    log "  tqdm 安装完成"
fi

# xelatex (for PDF compilation)
XELATEX_READY=false
if command -v xelatex &>/dev/null; then
    XELATEX_READY=true
    log "  xelatex: 就绪 ✅"
else
    warn "  xelatex: 未安装 (PDF 编译将跳过)"
fi

# ── 模式选择 ────────────────────────────────────────────────
cd "$CODE_DIR"

case "$MODE" in
    quick)
        log "快速验证模式 (30帧 感知 + 跳过仿真)"
        EVAL_CMD="SAM3_BACKEND=ultralytics python evaluate_full.py \
            --mode perception \
            --data_dir '$DATA_DIR' \
            --output_dir '$OUTPUT_DIR' \
            --frames 30 --per_scene 2 \
            --conf_threshold 0.25"
        ;;
    perception)
        log "仅感知评估 (100帧)"
        EVAL_CMD="SAM3_BACKEND=ultralytics python evaluate_full.py \
            --mode perception \
            --data_dir '$DATA_DIR' \
            --output_dir '$OUTPUT_DIR' \
            --frames 100 --per_scene 3"
        ;;
    planning)
        log "仅规划评估 (21物体 × 3次)"
        EVAL_CMD="python evaluate_full.py \
            --mode planning \
            --output_dir '$OUTPUT_DIR' \
            --attempts 3"
        ;;
    ablation)
        log "仅可供性消融 (21物体 × 5次)"
        EVAL_CMD="python evaluate_full.py \
            --mode ablation \
            --output_dir '$OUTPUT_DIR' \
            --ablation_attempts 5"
        ;;
    compile)
        log "跳过评估, 仅编译 PDF"
        EVAL_CMD=""
        ;;
    all)
        log "全量评估 (150帧 感知 + 21物体×3 规划 + 21物体×5 消融) — v2: 启用仿真"
        EVAL_CMD="SAM3_BACKEND=ultralytics python evaluate_full.py \
            --mode all \
            --data_dir '$DATA_DIR' \
            --output_dir '$OUTPUT_DIR' \
            --frames 150 --per_scene 3 \
            --attempts 3 --ablation_attempts 5"
        ;;
esac

# ── 运行评估 ────────────────────────────────────────────────
if [[ -n "$EVAL_CMD" ]]; then
    echo ""
    log "═══════════════════════════════════════════════════════════"
    log "  开始评估"
    log "═══════════════════════════════════════════════════════════"
    echo ""
    
    START_TIME=$(date +%s)
    
    # 运行评估, 同时输出到终端和日志
    set +e  # 允许失败, 不中断脚本
    bash -c "conda run -n '$CONDA_ENV' $EVAL_CMD" 2>&1 | tee -a "$LOG_FILE"
    EVAL_EXIT=$?
    set -e
    
    END_TIME=$(date +%s)
    ELAPSED=$((END_TIME - START_TIME))
    
    echo ""
    if [[ $EVAL_EXIT -eq 0 ]]; then
        log "✅ 评估完成 (耗时: ${ELAPSED}s / $((ELAPSED/60))min $((ELAPSED%60))s)"
    else
        warn "⚠️ 评估退出码: $EVAL_EXIT (可能有部分失败, 检查日志)"
    fi
    
    # 检查输出
    if [[ -f "${OUTPUT_DIR}/full_report.json" ]]; then
        log "📊 综合报告: ${OUTPUT_DIR}/full_report.json"
    fi
    if [[ -f "${OUTPUT_DIR}/perception_summary.json" ]]; then
        log "📊 感知报告: ${OUTPUT_DIR}/perception_summary.json"
    fi
    if [[ -f "${OUTPUT_DIR}/planning_summary.json" ]]; then
        log "📊 规划报告: ${OUTPUT_DIR}/planning_summary.json"
    fi
    if [[ -f "${OUTPUT_DIR}/ablation_summary.json" ]]; then
        log "📊 消融报告: ${OUTPUT_DIR}/ablation_summary.json"
    fi
else
    log "跳过评估 (compile-only 模式)"
fi

# ── 编译 PDF ────────────────────────────────────────────────
if $XELATEX_READY; then
    echo ""
    log "═══════════════════════════════════════════════════════════"
    log "  编译 PDF 报告"
    log "═══════════════════════════════════════════════════════════"
    
    cd "$REPORT_DIR"
    
    # 第一次编译 (生成 aux/bbl)
    log "  xelatex #1..."
    xelatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null 2>&1 || true
    
    # 第二次编译 (解析引用)
    log "  xelatex #2..."
    xelatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null 2>&1 || true
    
    if [[ -f "main.pdf" ]]; then
        PDF_SIZE=$(du -h main.pdf | cut -f1)
        log "✅ PDF 编译成功: ${REPORT_DIR}/main.pdf (${PDF_SIZE})"
    else
        err "❌ PDF 编译失败, 检查 ${REPORT_DIR}/main.log"
    fi
else
    warn "跳过 PDF 编译 (xelatex 未安装)"
    warn "安装命令: apt-get install -y texlive-xetex texlive-latex-recommended texlive-latex-extra texlive-lang-chinese"
fi

# ── 汇总 ────────────────────────────────────────────────────
echo ""
echo -e "${BLUE}╔══════════════════════════════════════════════════════════╗"
echo -e "║     评估完成                                             ║"
echo -e "╠══════════════════════════════════════════════════════════╣"
echo -e "║  输出目录: $OUTPUT_DIR"
echo -e "║  日志文件: $LOG_FILE"
if [[ -f "${REPORT_DIR}/main.pdf" ]]; then
    echo -e "║  报告 PDF: ${REPORT_DIR}/main.pdf"
fi
echo -e "╚══════════════════════════════════════════════════════════╝${NC}"

# 打印关键指标 (如果有)
if [[ -f "${OUTPUT_DIR}/full_report.json" ]]; then
    echo ""
    echo "📊 关键指标预览:"
    conda run -n "$CONDA_ENV" python -c "
import json
with open('${OUTPUT_DIR}/full_report.json') as f:
    r = json.load(f)
if 'perception' in r:
    p = r['perception']
    print(f\"  感知: YOLO P={p['yolo_precision']:.3f} R={p['yolo_recall']:.3f} F1={p['yolo_f1']:.3f} | SAM mIoU={p['sam_mIoU']:.3f}\")
if 'planning' in r:
    pl = r['planning']
    print(f\"  规划: {pl['success_rate']:.1%} ({pl['total_success']}/{pl['total_attempts']})\")
if 'ablation' in r:
    ab = r['ablation']
    print(f\"  消融: GREAT≈Heuristic cos_sim={ab['mean_cosine_similarity']:.4f} (缓存命中率 {ab['cache_stats']['hit_rate']:.1%})\")
" 2>/dev/null || true
fi

echo ""
echo "查看详细日志: cat $LOG_FILE"
