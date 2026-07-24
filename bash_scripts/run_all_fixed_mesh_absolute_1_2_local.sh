#!/bin/bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: bash bash_scripts/run_all_fixed_mesh_absolute_1_2_local.sh <run_name> <combined_model_root> [dataset_root] [extra train args...]"
  echo "Example:"
  echo "  CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_fixed_mesh_absolute_1_2_local.sh fixed_abs_1_2 outputs/dense_training1_render2 /data/public/wrt/vision/pjx/dataset"
  echo ""
  echo "Optional: set SCENES=\"garden room truck\" for a pilot subset."
  exit 1
fi

RUN_NAME="$1"
COMBINED_MODEL_ROOT="$2"
DATASET_ROOT="${3:-/data/public/wrt/vision/pjx/dataset}"
PYTHON_BIN="${PYTHON_BIN:-python}"
if [ "$#" -ge 3 ]; then
  shift 3
else
  shift 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Matched paper protocol: optimize at renderer scale 1 and evaluate at scale 2.
export TRAIN_RENDER_SCALE=1
export RENDER_SCALE=2

DEFAULT_SCENES="bicycle flowers garden stump treehill room counter kitchen bonsai truck train drjohnson playroom"
read -r -a SCENE_ARRAY <<< "${SCENES:-${DEFAULT_SCENES}}"

scene_source_path() {
  local scene="$1"
  case "${scene}" in
    bicycle|flowers|garden|stump|treehill|room|counter|kitchen|bonsai)
      echo "${DATASET_ROOT}/360_v2/${scene}"
      ;;
    truck|train)
      echo "${DATASET_ROOT}/colmap_tandt_db/tandt/${scene}"
      ;;
    drjohnson|playroom)
      echo "${DATASET_ROOT}/colmap_tandt_db/db/${scene}"
      ;;
    *)
      echo "ERROR: unsupported 13-scene benchmark name: ${scene}" >&2
      return 1
      ;;
  esac
}

for scene in "${SCENE_ARRAY[@]}"; do
  source_path="$(scene_source_path "${scene}")"
  if [ ! -d "${source_path}" ]; then
    echo "[fixed-mesh-absolute] skip ${scene}: dataset not found at ${source_path}"
    continue
  fi

  extra_args=("$@")
  case "${scene}" in
    room|counter|kitchen|bonsai|drjohnson|playroom)
      extra_args+=(--indoor)
      ;;
  esac

  bash bash_scripts/local_train_fixed_mesh_absolute_scene.sh \
    "${RUN_NAME}" \
    "${COMBINED_MODEL_ROOT}" \
    "${scene}" \
    "${source_path}" \
    "${extra_args[@]}"

  "${PYTHON_BIN}" tools/summarize_fixed_mesh_absolute.py \
    "${MODEL_ROOT:-outputs}/${RUN_NAME}" \
    --reference-root "${COMBINED_MODEL_ROOT}"
done
