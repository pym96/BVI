#!/bin/bash
set -euo pipefail

if [ "$#" -lt 4 ]; then
  echo "Usage: bash bash_scripts/local_train_fixed_mesh_absolute_scene.sh <run_name> <combined_model_root> <scene_name> <source_path> [extra train args...]"
  echo "Example:"
  echo "  CUDA_VISIBLE_DEVICES=0 bash bash_scripts/local_train_fixed_mesh_absolute_scene.sh fixed_abs_1_2 outputs/dense_training1_render2 garden /data/public/wrt/vision/pjx/dataset/360_v2/garden"
  exit 1
fi

RUN_NAME="$1"
COMBINED_MODEL_ROOT="$2"
SCENE_NAME="$3"
SOURCE_PATH="$4"
shift 4

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_ROOT="${MODEL_ROOT:-outputs}"
SOURCE_ITERATION="${SOURCE_ITERATION:-30000}"
TRAIN_ITERATIONS="${TRAIN_ITERATIONS:-30000}"
SKIP_RENDER="${SKIP_RENDER:-0}"
SKIP_METRICS="${SKIP_METRICS:-0}"
TRAIN_RENDER_SCALE="${TRAIN_RENDER_SCALE:-1}"
RENDER_SCALE="${RENDER_SCALE:-2}"
MODEL_PATH="${MODEL_ROOT}/${RUN_NAME}/${SCENE_NAME}"
COMBINED_MODEL_PATH="${COMBINED_MODEL_ROOT}/${SCENE_NAME}"
METHOD_NAME="ours_${TRAIN_ITERATIONS}_fixed_mesh_absolute_r${RENDER_SCALE}"

if [ ! -d "${COMBINED_MODEL_PATH}" ]; then
  echo "ERROR: combined checkpoint directory not found: ${COMBINED_MODEL_PATH}" >&2
  exit 1
fi

echo "[fixed-mesh-absolute] scene=${SCENE_NAME}"
echo "[fixed-mesh-absolute] source_data=${SOURCE_PATH}"
echo "[fixed-mesh-absolute] combined_model=${COMBINED_MODEL_PATH}"
echo "[fixed-mesh-absolute] output_model=${MODEL_PATH}"

"${PYTHON_BIN}" train_fixed_mesh_absolute.py \
  -s "${SOURCE_PATH}" \
  -m "${MODEL_PATH}" \
  --source_model_path "${COMBINED_MODEL_PATH}" \
  --source_iteration "${SOURCE_ITERATION}" \
  --iterations "${TRAIN_ITERATIONS}" \
  --scene_name "${SCENE_NAME}" \
  --quiet \
  --eval \
  --texture_query_mode dense \
  --texture_limit 1 \
  --render_scale "${TRAIN_RENDER_SCALE}" \
  "$@"

if [ "${SKIP_RENDER}" != "1" ]; then
  "${PYTHON_BIN}" render_fixed_mesh_absolute.py \
    --iteration "${TRAIN_ITERATIONS}" \
    -s "${SOURCE_PATH}" \
    -m "${MODEL_PATH}" \
    --skip_train \
    --quiet \
    --render_scale "${RENDER_SCALE}" \
    --render_tag "fixed_mesh_absolute_r${RENDER_SCALE}"
fi

if [ "${SKIP_METRICS}" != "1" ]; then
  if "${PYTHON_BIN}" metrics.py -h 2>&1 | grep -q -- "--method_filter"; then
    "${PYTHON_BIN}" metrics.py \
      -m "${MODEL_PATH}" \
      --method_filter "${METHOD_NAME}"
  else
    "${PYTHON_BIN}" metrics.py -m "${MODEL_PATH}"
  fi
fi
