#!/bin/bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: bash bash_scripts/local_eval_scene.sh <run_name> <scene_name> <source_path> [common args and optional --indoor]"
  echo "Example:"
  echo "  CUDA_VISIBLE_DEVICES=0 bash bash_scripts/local_eval_scene.sh bench_ntm train /data/public/wrt/vision/pjx/dataset/colmap_tandt_db/tandt/train --render_mode combined --texture_upsample_cap 2"
  exit 1
fi

RUN_NAME="$1"
SCENE_NAME="$2"
SOURCE_PATH="$3"
shift 3

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_ROOT="${MODEL_ROOT:-outputs}"
ITERATION="${ITERATION:-30000}"
MODEL_PATH="${MODEL_ROOT}/${RUN_NAME}/${SCENE_NAME}"

mkdir -p "$(dirname "${MODEL_PATH}")"

COMMON_ARGS=()
TRAIN_ONLY_ARGS=()

ARGS=("$@")
INDEX=0
ARGC=${#ARGS[@]}
while [ "${INDEX}" -lt "${ARGC}" ]; do
  ARG="${ARGS[${INDEX}]}"
  if [ "${ARG}" = "--indoor" ]; then
    TRAIN_ONLY_ARGS+=("${ARG}")
    INDEX=$((INDEX + 1))
    continue
  fi

  COMMON_ARGS+=("${ARG}")
  NEXT_INDEX=$((INDEX + 1))
  if [ "${NEXT_INDEX}" -lt "${ARGC}" ] && [[ ! "${ARGS[${NEXT_INDEX}]}" =~ ^-- ]]; then
    COMMON_ARGS+=("${ARGS[${NEXT_INDEX}]}")
    INDEX=$((INDEX + 2))
  else
    INDEX=$((INDEX + 1))
  fi
done

echo "[ntm-local] scene=${SCENE_NAME}"
echo "[ntm-local] source=${SOURCE_PATH}"
echo "[ntm-local] model=${MODEL_PATH}"
echo "[ntm-local] cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"

"${PYTHON_BIN}" train.py \
  -s "${SOURCE_PATH}" \
  -m "${MODEL_PATH}" \
  --scene_name "${SCENE_NAME}" \
  --quiet \
  --eval \
  "${COMMON_ARGS[@]}" \
  "${TRAIN_ONLY_ARGS[@]}"

"${PYTHON_BIN}" render.py \
  --iteration "${ITERATION}" \
  -s "${SOURCE_PATH}" \
  -m "${MODEL_PATH}" \
  --skip_train \
  --quiet \
  "${COMMON_ARGS[@]}"

"${PYTHON_BIN}" metrics.py -m "${MODEL_PATH}"
