#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: bash bash_scripts/run_all_local.sh <run_name> [dataset_root]"
  echo "Example:"
  echo "  CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_local.sh bench_ntm /data/public/wrt/vision/pjx/dataset"
  exit 1
fi

RUN_NAME="$1"
DATASET_ROOT="${2:-/data/public/wrt/vision/pjx/dataset}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

bash bash_scripts/run_tandt_local.sh "${RUN_NAME}" "${DATASET_ROOT}/colmap_tandt_db/tandt"
bash bash_scripts/run_db_local.sh "${RUN_NAME}" "${DATASET_ROOT}/colmap_tandt_db/db"
bash bash_scripts/run_m360_local.sh "${RUN_NAME}" "${DATASET_ROOT}/360_v2"

python tools/aggregate_benchmark.py --run_name "${RUN_NAME}" --suite paper_main
