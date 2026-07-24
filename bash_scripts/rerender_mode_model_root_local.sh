#!/bin/bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: bash bash_scripts/rerender_mode_model_root_local.sh <render_mode> <model_root> [dataset_root] [render_scale] [extra render args...]"
  echo "Modes: combined, base_only"
  exit 1
fi

RENDER_MODE="$1"
MODEL_ROOT_PATH="$2"
DATASET_ROOT="${3:-/data/public/wrt/vision/pjx/dataset}"
RENDER_SCALE="${4:-2}"
if [ "$#" -ge 4 ]; then
  shift 4
elif [ "$#" -ge 3 ]; then
  shift 3
else
  shift 2
fi

case "${RENDER_MODE}" in
  combined|base_only)
    ;;
  *)
    echo "ERROR: render_mode must be one of: combined, base_only" >&2
    exit 1
    ;;
esac

PYTHON_BIN="${PYTHON_BIN:-python}"
ITERATION="${ITERATION:-30000}"
RUN_METRICS="${RUN_METRICS:-1}"
RENDER_TAG="${RENDER_TAG:-}"
LOG_PREFIX="[ntm-${RENDER_MODE}-rerender]"

if [ -n "${RENDER_TAG}" ]; then
  METHOD_NAME="ours_${ITERATION}_${RENDER_TAG}"
else
  METHOD_NAME="ours_${ITERATION}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

EXTRA_ARGS=("$@")
for ((i = 0; i < ${#EXTRA_ARGS[@]}; i++)); do
  if [ "${EXTRA_ARGS[$i]}" = "--render_mode" ] || [[ "${EXTRA_ARGS[$i]}" == --render_mode=* ]] || \
     [ "${EXTRA_ARGS[$i]}" = "--render_tag" ] || [[ "${EXTRA_ARGS[$i]}" == --render_tag=* ]] || \
     [ "${EXTRA_ARGS[$i]}" = "--render_scale" ] || [[ "${EXTRA_ARGS[$i]}" == --render_scale=* ]]; then
    echo "ERROR: rerender_mode_model_root_local.sh owns --render_mode, --render_tag, and --render_scale." >&2
    exit 1
  fi
done

source_for_scene() {
  local scene="$1"
  case "${scene}" in
    train|truck|Barn|Caterpillar|Courthouse|Ignatius|Meetingroom)
      echo "${DATASET_ROOT}/colmap_tandt_db/tandt/${scene}"
      ;;
    drjohnson|playroom)
      echo "${DATASET_ROOT}/colmap_tandt_db/db/${scene}"
      ;;
    bicycle|garden|stump|flowers|treehill|room|counter|kitchen|bonsai)
      echo "${DATASET_ROOT}/360_v2/${scene}"
      ;;
    *)
      echo ""
      ;;
  esac
}

for model_path in "${MODEL_ROOT_PATH}"/*; do
  [ -d "${model_path}" ] || continue
  scene="$(basename "${model_path}")"
  source_path="$(source_for_scene "${scene}")"

  if [ -z "${source_path}" ]; then
    echo "${LOG_PREFIX} skip ${scene}: unknown dataset mapping"
    continue
  fi
  if [ ! -d "${source_path}" ]; then
    echo "${LOG_PREFIX} skip ${scene}: source not found: ${source_path}"
    continue
  fi
  if [ ! -d "${model_path}/point_cloud/iteration_${ITERATION}" ]; then
    echo "${LOG_PREFIX} skip ${scene}: checkpoint not found: ${model_path}/point_cloud/iteration_${ITERATION}"
    continue
  fi

  echo "${LOG_PREFIX} scene=${scene}"
  echo "${LOG_PREFIX} model=${model_path}"
  echo "${LOG_PREFIX} source=${source_path}"
  echo "${LOG_PREFIX} iteration=${ITERATION}"
  echo "${LOG_PREFIX} render_mode=${RENDER_MODE}"
  echo "${LOG_PREFIX} render_scale=${RENDER_SCALE}"
  echo "${LOG_PREFIX} render_tag=${RENDER_TAG:-unset}"

  RENDER_TAG_ARGS=()
  if [ -n "${RENDER_TAG}" ]; then
    RENDER_TAG_ARGS+=(--render_tag "${RENDER_TAG}")
  fi

  "${PYTHON_BIN}" render.py \
    -m "${model_path}" \
    -s "${source_path}" \
    --iteration "${ITERATION}" \
    --skip_train \
    --quiet \
    --render_mode "${RENDER_MODE}" \
    --render_scale "${RENDER_SCALE}" \
    "${RENDER_TAG_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"

  if [ "${RUN_METRICS}" = "1" ]; then
    if "${PYTHON_BIN}" metrics.py -h 2>&1 | grep -q -- "--method_filter"; then
      "${PYTHON_BIN}" metrics.py \
        -m "${model_path}" \
        --method_filter "${METHOD_NAME}"
    else
      echo "${LOG_PREFIX} WARNING: metrics.py does not support --method_filter; evaluating all rendered methods under ${model_path}." >&2
      "${PYTHON_BIN}" metrics.py -m "${model_path}"
    fi
  fi
done
