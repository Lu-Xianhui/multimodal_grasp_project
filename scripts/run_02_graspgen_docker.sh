#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
SRC_DIR="${SRC_DIR:-outputs/stage1_rgbd_great}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/stage2_graspgen}"
GRASPGEN_DIR="${GRASPGEN_DIR:-$ROOT_DIR/pretrained/GraspGen-main}"
GRASPGEN_MODELS_DIR="${GRASPGEN_MODELS_DIR:-$ROOT_DIR/models/GraspGenModels}"
GRASPGEN_SERVER_IMAGE="${GRASPGEN_SERVER_IMAGE:-graspgen-server:latest}"
GRASPGEN_DOCKERFILE="${GRASPGEN_DOCKERFILE:-$GRASPGEN_DIR/docker/graspgen_infer_cuda128.dockerfile}"
GRASPGEN_CONTAINER_NAME="${GRASPGEN_CONTAINER_NAME:-graspgen_server_pipeline}"
GRASPGEN_SERVER_HOST="${GRASPGEN_SERVER_HOST:-127.0.0.1}"
GRASPGEN_SERVER_PORT="${GRASPGEN_SERVER_PORT:-15556}"
GRASPGEN_GRIPPER_CONFIG="${GRASPGEN_GRIPPER_CONFIG:-/models/checkpoints/graspgen_robotiq_2f_140.yml}"
DOCKER_GPU_ARGS="${DOCKER_GPU_ARGS:---gpus all}"
KEEP_GRASPGEN_SERVER="${KEEP_GRASPGEN_SERVER:-0}"

mkdir -p "$OUTPUT_DIR"
cp "$SRC_DIR/point_cloud.npy" "$OUTPUT_DIR/point_cloud.npy"
cp "$SRC_DIR/heatmap.npy" "$OUTPUT_DIR/heatmap.npy"
cp "$SRC_DIR/mask_stats.json" "$OUTPUT_DIR/mask_stats.json" 2>/dev/null || true
cp "$SRC_DIR/segmentation_clean.png" "$OUTPUT_DIR/segmentation_clean.png" 2>/dev/null || true
cp "$SRC_DIR/great_prompt.json" "$OUTPUT_DIR/great_prompt.json" 2>/dev/null || true

if ! docker image inspect "$GRASPGEN_SERVER_IMAGE" >/dev/null 2>&1; then
  if [[ ! -f "$GRASPGEN_DOCKERFILE" ]]; then
    echo "Missing Docker image $GRASPGEN_SERVER_IMAGE and Dockerfile $GRASPGEN_DOCKERFILE" >&2
    exit 1
  fi
  docker build -f "$GRASPGEN_DOCKERFILE" -t "$GRASPGEN_SERVER_IMAGE" "$GRASPGEN_DIR"
fi

cleanup() {
  docker logs "$GRASPGEN_CONTAINER_NAME" > "$OUTPUT_DIR/graspgen_server.log" 2>&1 || true
  if [[ "$KEEP_GRASPGEN_SERVER" != "1" ]]; then
    docker rm -f "$GRASPGEN_CONTAINER_NAME" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

docker rm -f "$GRASPGEN_CONTAINER_NAME" >/dev/null 2>&1 || true
docker run -d \
  --name "$GRASPGEN_CONTAINER_NAME" \
  $DOCKER_GPU_ARGS \
  -p "$GRASPGEN_SERVER_PORT:$GRASPGEN_SERVER_PORT" \
  --shm-size "${GRASPGEN_SHM_SIZE:-8g}" \
  -v "$GRASPGEN_MODELS_DIR:/models:ro" \
  -e NVIDIA_DISABLE_REQUIRE=1 \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  "$GRASPGEN_SERVER_IMAGE" \
  --gripper_config "$GRASPGEN_GRIPPER_CONFIG" \
  --port "$GRASPGEN_SERVER_PORT" >/dev/null

: > "$OUTPUT_DIR/graspgen_health.log"
ready=0
for _ in $(seq 1 "${GRASPGEN_HEALTH_RETRIES:-90}"); do
  if PYTHONPATH="$GRASPGEN_DIR:${PYTHONPATH:-}" "$PYTHON_BIN" scripts/graspgen_zmq_plan.py \
    --health-only \
    --host "$GRASPGEN_SERVER_HOST" \
    --port "$GRASPGEN_SERVER_PORT" >> "$OUTPUT_DIR/graspgen_health.log" 2>&1; then
    ready=1
    break
  fi
  sleep "${GRASPGEN_HEALTH_INTERVAL:-3}"
done

if [[ "$ready" != "1" ]]; then
  echo "GraspGen server did not become healthy" >&2
  exit 1
fi

PYTHONPATH="$GRASPGEN_DIR:${PYTHONPATH:-}" "$PYTHON_BIN" scripts/graspgen_zmq_plan.py \
  --host "$GRASPGEN_SERVER_HOST" \
  --port "$GRASPGEN_SERVER_PORT" \
  --point-cloud "$OUTPUT_DIR/point_cloud.npy" \
  --heatmap "$OUTPUT_DIR/heatmap.npy" \
  --heatmap-mode "${GRASPGEN_HEATMAP_MODE:-none}" \
  --heatmap-strength "${GRASPGEN_HEATMAP_STRENGTH:-0.85}" \
  --heatmap-gamma "${GRASPGEN_HEATMAP_GAMMA:-1.0}" \
  --heatmap-top-ratio "${GRASPGEN_HEATMAP_TOP_RATIO:-0.35}" \
  --heatmap-seed "${GRASPGEN_HEATMAP_SEED:-0}" \
  --num-grasps "${GRASPGEN_NUM_GRASPS:-200}" \
  --topk "${GRASPGEN_TOPK:-50}" \
  --min-grasps "${GRASPGEN_MIN_GRASPS:-10}" \
  --max-tries "${GRASPGEN_MAX_TRIES:-6}" \
  --output-dir "$OUTPUT_DIR" 2>&1 | tee "$OUTPUT_DIR/graspgen_client.log"

echo "Stage 2 outputs written to: $OUTPUT_DIR"
