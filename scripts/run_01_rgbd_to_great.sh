#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-auto}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/stage1_rgbd_great}"
INSTRUCTION="${INSTRUCTION:-pick up the object}"
GREAT_PROMPT_SOURCE="${GREAT_PROMPT_SOURCE:-internvl}"

: "${RGB:?Set RGB=/path/to/rgb_image}"
: "${DEPTH:?Set DEPTH=/path/to/depth_image}"

YOLO_MODEL="${YOLO_MODEL:-models/yolo26s.pt}"
SAM3_CHECKPOINT="${SAM3_CHECKPOINT:-models/sam3.1_multiplex.pt}"
GREAT_CHECKPOINT="${GREAT_CHECKPOINT:-models/GREAT.pt}"
SAM3_OFFICIAL_ROOT="${SAM3_OFFICIAL_ROOT:-$ROOT_DIR/pretrained/sam3-main}"

export SAM3_BACKEND="${SAM3_BACKEND:-official}"
export SAM3_OFFICIAL_ROOT
export SAM3_CHECKPOINT
export GREAT_CHECKPOINT
export GREAT_PROMPT_SOURCE
export INTERNVL_MODEL_DIR="${INTERNVL_MODEL_DIR:-models/InternVL3_5-4B}"
export INTERNVL_MAX_TILES="${INTERNVL_MAX_TILES:-4}"

args=(
  multimodal_grasping/demo.py
  --rgb "$RGB"
  --depth "$DEPTH"
  --instruction "$INSTRUCTION"
  --output_dir "$OUTPUT_DIR"
  --device "$DEVICE"
  --yolo_model_path "$YOLO_MODEL"
  --sam3_model_path "$SAM3_CHECKPOINT"
  --great_model_path "$GREAT_CHECKPOINT"
  --great_prompt_source "$GREAT_PROMPT_SOURCE"
  --internvl_model_path "$INTERNVL_MODEL_DIR"
  --visualize
  --skip_grasp_planning
)

if [[ -n "${CAMK:-}" ]]; then
  args+=(--camK "$CAMK")
fi

"$PYTHON_BIN" "${args[@]}"

echo "Stage 1 outputs written to: $OUTPUT_DIR"

