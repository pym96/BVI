#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: bash bash_scripts/run_all_train_local.sh <run_name> [dataset_root] [extra train/render args...]"
  echo "Example:"
  echo "  CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_train_local.sh gabor_v2 /data/public/wrt/vision/pjx/dataset"
  echo "Set SKIP_RENDER=1 or SKIP_METRICS=1 to disable validation stages."
  exit 1
fi

RUN_NAME="$1"
DATASET_ROOT="${2:-/data/public/wrt/vision/pjx/dataset}"
if [ "$#" -ge 2 ]; then
  shift 2
else
  shift 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

bash bash_scripts/run_tandt_train_local.sh "${RUN_NAME}" "${DATASET_ROOT}/colmap_tandt_db/tandt" "$@"
bash bash_scripts/run_db_train_local.sh "${RUN_NAME}" "${DATASET_ROOT}/colmap_tandt_db/db" "$@"
bash bash_scripts/run_m360_train_local.sh "${RUN_NAME}" "${DATASET_ROOT}/360_v2" "$@"
