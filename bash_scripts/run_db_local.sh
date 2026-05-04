#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: bash bash_scripts/run_db_local.sh <run_name> [dataset_root]"
  echo "Example:"
  echo "  CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_db_local.sh bench_ntm /data/public/wrt/vision/pjx/dataset/colmap_tandt_db/db"
  exit 1
fi

RUN_NAME="$1"
DATASET_ROOT="${2:-/data/public/wrt/vision/pjx/dataset/colmap_tandt_db/db}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

for scene in drjohnson playroom; do
  if [ -d "${DATASET_ROOT}/${scene}" ]; then
    bash bash_scripts/local_eval_scene.sh "${RUN_NAME}" "${scene}" "${DATASET_ROOT}/${scene}" --render_mode combined --texture_upsample_cap 2 --indoor
  else
    echo "[ntm-local] skip ${scene}: ${DATASET_ROOT}/${scene} not found"
  fi
done

python tools/aggregate_benchmark.py --run_name "${RUN_NAME}" --suite deep_blending
