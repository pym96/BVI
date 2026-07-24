#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: bash bash_scripts/run_all_render_metrics_local.sh <run_name_or_model_root> [dataset_root] [extra render args...]"
  echo "Examples:"
  echo "  CUDA_VISIBLE_DEVICES=3 bash bash_scripts/run_all_render_metrics_local.sh dense_scale1_memquery /data/public/wrt/vision/pjx/dataset"
  echo "  CUDA_VISIBLE_DEVICES=3 bash bash_scripts/run_all_render_metrics_local.sh ./outputs/dense_scale1_memquery /data/public/wrt/vision/pjx/dataset"
  echo "Set RENDER_SCALE=2 to control render scale; default is 2."
  exit 1
fi

RUN_REF="$1"
DATASET_ROOT="${2:-/data/public/wrt/vision/pjx/dataset}"
if [ "$#" -ge 2 ]; then
  shift 2
else
  shift 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

render_scene() {
  local scene_name="$1"
  local source_path="$2"
  shift 2
  if [ -d "${source_path}" ]; then
    bash bash_scripts/local_render_metrics_scene.sh "${RUN_REF}" "${scene_name}" "${source_path}" "$@"
  else
    echo "[ntm-render-metrics] skip ${scene_name}: source not found: ${source_path}"
  fi
}

TANDT_ROOT="${DATASET_ROOT}/colmap_tandt_db/tandt"
DB_ROOT="${DATASET_ROOT}/colmap_tandt_db/db"
M360_ROOT="${DATASET_ROOT}/360_v2"

for scene in truck train; do
  render_scene "${scene}" "${TANDT_ROOT}/${scene}" "$@"
done

for scene in drjohnson playroom; do
  render_scene "${scene}" "${DB_ROOT}/${scene}" "$@"
done

for scene in bicycle garden stump flowers treehill room counter kitchen bonsai; do
  render_scene "${scene}" "${M360_ROOT}/${scene}" "$@"
done
