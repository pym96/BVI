#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: bash bash_scripts/run_tandt_local.sh <run_name> [dataset_root]"
  echo "Example:"
  echo "  CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_tandt_local.sh bench_ntm /data/public/wrt/vision/pjx/dataset/colmap_tandt_db/tandt"
  exit 1
fi

RUN_NAME="$1"
DATASET_ROOT="${2:-/data/public/wrt/vision/pjx/dataset/colmap_tandt_db/tandt}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

bash bash_scripts/local_eval_scene.sh "${RUN_NAME}" train "${DATASET_ROOT}/train" --render_mode combined --texture_upsample_cap 2

if [ -d "${DATASET_ROOT}/truck" ]; then
  bash bash_scripts/local_eval_scene.sh "${RUN_NAME}" truck "${DATASET_ROOT}/truck" --render_mode combined --texture_upsample_cap 2
else
  echo "[ntm-local] skip truck: ${DATASET_ROOT}/truck not found"
fi

python tools/aggregate_benchmark.py --run_name "${RUN_NAME}" --suite tandt
