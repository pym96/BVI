#!/bin/bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: bash bash_scripts/local_train_scene.sh <run_name> <scene_name> <source_path> [train/render args...]"
  echo "Example:"
  echo "  CUDA_VISIBLE_DEVICES=0 bash bash_scripts/local_train_scene.sh gabor_v2_tandt train /data/public/wrt/vision/pjx/dataset/colmap_tandt_db/tandt/train"
  exit 1
fi

RUN_NAME="$1"
SCENE_NAME="$2"
SOURCE_PATH="$3"
shift 3

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_ROOT="${MODEL_ROOT:-outputs}"
ITERATION="${ITERATION:-30000}"
SKIP_RENDER="${SKIP_RENDER:-0}"
SKIP_METRICS="${SKIP_METRICS:-0}"
MODEL_PATH="${MODEL_ROOT}/${RUN_NAME}/${SCENE_NAME}"

mkdir -p "$(dirname "${MODEL_PATH}")"

echo "[ntm-clean-train] scene=${SCENE_NAME}"
echo "[ntm-clean-train] source=${SOURCE_PATH}"
echo "[ntm-clean-train] model=${MODEL_PATH}"
echo "[ntm-clean-train] cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"
echo "[ntm-clean-train] iteration=${ITERATION}"

COMMON_ARGS=()
TRAIN_ONLY_ARGS=()

ARGS=("$@")
INDEX=0
ARGC=${#ARGS[@]}
while [ "${INDEX}" -lt "${ARGC}" ]; do
  ARG="${ARGS[${INDEX}]}"
  case "${ARG}" in
    --indoor)
      TRAIN_ONLY_ARGS+=("${ARG}")
      INDEX=$((INDEX + 1))
      continue
      ;;
    --texture_loss_target)
      TRAIN_ONLY_ARGS+=("${ARG}")
      NEXT_INDEX=$((INDEX + 1))
      if [ "${NEXT_INDEX}" -ge "${ARGC}" ] || [[ "${ARGS[${NEXT_INDEX}]}" =~ ^-- ]]; then
        echo "ERROR: --texture_loss_target requires a value: auto, gt, residual, image_only, or none" >&2
        exit 1
      fi
      TRAIN_ONLY_ARGS+=("${ARGS[${NEXT_INDEX}]}")
      INDEX=$((INDEX + 2))
      continue
      ;;
    --image_loss_weight|--lambda_texture)
      TRAIN_ONLY_ARGS+=("${ARG}")
      NEXT_INDEX=$((INDEX + 1))
      if [ "${NEXT_INDEX}" -ge "${ARGC}" ] || [[ "${ARGS[${NEXT_INDEX}]}" =~ ^-- ]]; then
        echo "ERROR: ${ARG} requires a numeric value" >&2
        exit 1
      fi
      TRAIN_ONLY_ARGS+=("${ARGS[${NEXT_INDEX}]}")
      INDEX=$((INDEX + 2))
      continue
      ;;
  esac

  COMMON_ARGS+=("${ARG}")
  NEXT_INDEX=$((INDEX + 1))
  if [ "${NEXT_INDEX}" -lt "${ARGC}" ] && [[ ! "${ARGS[${NEXT_INDEX}]}" =~ ^-- ]]; then
    COMMON_ARGS+=("${ARGS[${NEXT_INDEX}]}")
    INDEX=$((INDEX + 2))
  else
    INDEX=$((INDEX + 1))
  fi
done

"${PYTHON_BIN}" train.py \
  -s "${SOURCE_PATH}" \
  -m "${MODEL_PATH}" \
  --scene_name "${SCENE_NAME}" \
  --quiet \
  --eval \
  --render_mode combined \
  "${COMMON_ARGS[@]}" \
  "${TRAIN_ONLY_ARGS[@]}"

if [ "${SKIP_RENDER}" != "1" ]; then
  echo "[ntm-clean-train] render test split for scene=${SCENE_NAME}"
  "${PYTHON_BIN}" render.py \
    --iteration "${ITERATION}" \
    -s "${SOURCE_PATH}" \
    -m "${MODEL_PATH}" \
    --skip_train \
    --quiet \
    "${COMMON_ARGS[@]}"
fi

if [ "${SKIP_METRICS}" != "1" ]; then
  echo "[ntm-clean-train] metrics for scene=${SCENE_NAME}"
  "${PYTHON_BIN}" metrics.py -m "${MODEL_PATH}"
fi
