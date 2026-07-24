#!/bin/bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: bash bash_scripts/local_render_metrics_scene.sh <run_name_or_model_root> <scene_name> <source_path> [extra render args...]"
  echo "Examples:"
  echo "  CUDA_VISIBLE_DEVICES=0 bash bash_scripts/local_render_metrics_scene.sh dense_scale1_memquery train /data/public/wrt/vision/pjx/dataset/colmap_tandt_db/tandt/train"
  echo "  CUDA_VISIBLE_DEVICES=0 bash bash_scripts/local_render_metrics_scene.sh ./outputs/dense_scale1_memquery train /data/public/wrt/vision/pjx/dataset/colmap_tandt_db/tandt/train"
  exit 1
fi

RUN_REF="$1"
SCENE_NAME="$2"
SOURCE_PATH="$3"
shift 3

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_ROOT="${MODEL_ROOT:-outputs}"
ITERATION="${ITERATION:-30000}"
RENDER_SCALE="${RENDER_SCALE:-2}"
SKIP_RENDER="${SKIP_RENDER:-0}"
SKIP_METRICS="${SKIP_METRICS:-0}"

case "${RUN_REF}" in
  /*|./*|../*|*/*)
    MODEL_PATH="${RUN_REF}/${SCENE_NAME}"
    ;;
  *)
    MODEL_PATH="${MODEL_ROOT}/${RUN_REF}/${SCENE_NAME}"
    ;;
esac

EXTRA_ARGS=("$@")
for ((i = 0; i < ${#EXTRA_ARGS[@]}; i++)); do
  if [ "${EXTRA_ARGS[$i]}" = "--render_scale" ] || [[ "${EXTRA_ARGS[$i]}" == --render_scale=* ]]; then
    echo "ERROR: local_render_metrics_scene.sh owns --render_scale." >&2
    echo "       Use RENDER_SCALE=<n> to change render scale, or call render.py manually for special cases." >&2
    exit 1
  fi
done

if [ ! -d "${MODEL_PATH}" ]; then
  echo "[ntm-render-metrics] skip ${SCENE_NAME}: model path not found: ${MODEL_PATH}"
  exit 0
fi

echo "[ntm-render-metrics] scene=${SCENE_NAME}"
echo "[ntm-render-metrics] source=${SOURCE_PATH}"
echo "[ntm-render-metrics] model=${MODEL_PATH}"
echo "[ntm-render-metrics] iteration=${ITERATION}"
echo "[ntm-render-metrics] render_scale=${RENDER_SCALE}"
echo "[ntm-render-metrics] cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"

if [ "${SKIP_RENDER}" != "1" ]; then
  "${PYTHON_BIN}" render.py \
    --iteration "${ITERATION}" \
    -s "${SOURCE_PATH}" \
    -m "${MODEL_PATH}" \
    --skip_train \
    --quiet \
    --eval \
    --render_mode combined \
    --render_scale "${RENDER_SCALE}" \
    "${EXTRA_ARGS[@]}"
fi

if [ "${SKIP_METRICS}" != "1" ]; then
  "${PYTHON_BIN}" metrics.py -m "${MODEL_PATH}"
fi
