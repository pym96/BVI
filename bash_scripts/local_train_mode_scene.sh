#!/bin/bash
set -euo pipefail

if [ "$#" -lt 4 ]; then
  echo "Usage: bash bash_scripts/local_train_mode_scene.sh <render_mode> <run_name> <scene_name> <source_path> [train/render args...]"
  echo "Modes: combined, base_only"
  echo "Environment:"
  echo "  TRAIN_RENDER_SCALE=<n>  Optional render scale used by train.py."
  echo "  RENDER_SCALE=<n>        Optional render scale used by post-training render.py."
  echo "  RENDER_TAG=<tag>               Optional output method suffix."
  echo "  SKIP_RENDER=1                  Skip render.py."
  echo "  SKIP_METRICS=1                 Skip metrics.py."
  exit 1
fi

RENDER_MODE="$1"
RUN_NAME="$2"
SCENE_NAME="$3"
SOURCE_PATH="$4"
shift 4

case "${RENDER_MODE}" in
  combined|base_only)
    ;;
  *)
    echo "ERROR: render_mode must be one of: combined, base_only" >&2
    exit 1
    ;;
esac

PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_ROOT="${MODEL_ROOT:-outputs}"
ITERATION="${ITERATION:-30000}"
SKIP_RENDER="${SKIP_RENDER:-0}"
SKIP_METRICS="${SKIP_METRICS:-0}"
TRAIN_RENDER_SCALE="${TRAIN_RENDER_SCALE:-}"
RENDER_SCALE="${RENDER_SCALE:-}"
RENDER_TAG="${RENDER_TAG:-}"
MODEL_PATH="${MODEL_ROOT}/${RUN_NAME}/${SCENE_NAME}"
LOG_PREFIX="[ntm-${RENDER_MODE}-train]"

if [ -n "${RENDER_TAG}" ]; then
  METHOD_NAME="ours_${ITERATION}_${RENDER_TAG}"
else
  METHOD_NAME="ours_${ITERATION}"
fi

mkdir -p "$(dirname "${MODEL_PATH}")"

echo "${LOG_PREFIX} scene=${SCENE_NAME}"
echo "${LOG_PREFIX} source=${SOURCE_PATH}"
echo "${LOG_PREFIX} model=${MODEL_PATH}"
echo "${LOG_PREFIX} cuda_visible_devices=${CUDA_VISIBLE_DEVICES:-unset}"
echo "${LOG_PREFIX} iteration=${ITERATION}"
echo "${LOG_PREFIX} render_mode=${RENDER_MODE}"
echo "${LOG_PREFIX} train_render_scale=${TRAIN_RENDER_SCALE:-unset}"
echo "${LOG_PREFIX} eval_render_scale=${RENDER_SCALE:-unset}"
echo "${LOG_PREFIX} render_tag=${RENDER_TAG:-unset}"

COMMON_ARGS=()
TRAIN_ONLY_ARGS=()

ARGS=("$@")
INDEX=0
ARGC=${#ARGS[@]}
while [ "${INDEX}" -lt "${ARGC}" ]; do
  ARG="${ARGS[${INDEX}]}"
  case "${ARG}" in
    --render_mode|--render_mode=*|--render_scale|--render_scale=*|--render_tag|--render_tag=*)
      echo "ERROR: ${ARG} is controlled by local_train_mode_scene.sh." >&2
      echo "Use the render_mode positional argument, TRAIN_RENDER_SCALE, RENDER_SCALE, or RENDER_TAG." >&2
      exit 1
      ;;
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

TRAIN_SCALE_ARGS=()
if [ -n "${TRAIN_RENDER_SCALE}" ]; then
  TRAIN_SCALE_ARGS+=(--render_scale "${TRAIN_RENDER_SCALE}")
fi

"${PYTHON_BIN}" train.py \
  -s "${SOURCE_PATH}" \
  -m "${MODEL_PATH}" \
  --scene_name "${SCENE_NAME}" \
  --quiet \
  --eval \
  --render_mode "${RENDER_MODE}" \
  "${TRAIN_SCALE_ARGS[@]}" \
  "${COMMON_ARGS[@]}" \
  "${TRAIN_ONLY_ARGS[@]}"

if [ "${SKIP_RENDER}" != "1" ]; then
  RENDER_SCALE_ARGS=()
  if [ -n "${RENDER_SCALE}" ]; then
    RENDER_SCALE_ARGS+=(--render_scale "${RENDER_SCALE}")
  fi
  RENDER_TAG_ARGS=()
  if [ -n "${RENDER_TAG}" ]; then
    RENDER_TAG_ARGS+=(--render_tag "${RENDER_TAG}")
  fi

  echo "${LOG_PREFIX} render test split for scene=${SCENE_NAME}"
  "${PYTHON_BIN}" render.py \
    --iteration "${ITERATION}" \
    -s "${SOURCE_PATH}" \
    -m "${MODEL_PATH}" \
    --skip_train \
    --quiet \
    --render_mode "${RENDER_MODE}" \
    "${RENDER_SCALE_ARGS[@]}" \
    "${RENDER_TAG_ARGS[@]}" \
    "${COMMON_ARGS[@]}"
fi

if [ "${SKIP_METRICS}" != "1" ]; then
  echo "${LOG_PREFIX} metrics for scene=${SCENE_NAME}, method=${METHOD_NAME}"
  if "${PYTHON_BIN}" metrics.py -h 2>&1 | grep -q -- "--method_filter"; then
    "${PYTHON_BIN}" metrics.py \
      -m "${MODEL_PATH}" \
      --method_filter "${METHOD_NAME}"
  else
    echo "${LOG_PREFIX} WARNING: metrics.py does not support --method_filter; evaluating all rendered methods under ${MODEL_PATH}." >&2
    "${PYTHON_BIN}" metrics.py -m "${MODEL_PATH}"
  fi
fi
