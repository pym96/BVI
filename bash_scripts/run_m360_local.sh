#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: bash bash_scripts/run_m360_local.sh <run_name> [dataset_root]"
  echo "Example:"
  echo "  CUDA_VISIBLE_DEVICES=1 bash bash_scripts/run_m360_local.sh bench_ntm /data/public/wrt/vision/pjx/dataset/360_v2"
  exit 1
fi

RUN_NAME="$1"
DATASET_ROOT="${2:-/data/public/wrt/vision/pjx/dataset/360_v2}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUTDOOR_SCENES=(bicycle garden stump)
INDOOR_SCENES=(room counter kitchen bonsai)

cd "${REPO_ROOT}"

for scene in "${OUTDOOR_SCENES[@]}"; do
  bash bash_scripts/local_eval_scene.sh "${RUN_NAME}" "${scene}" "${DATASET_ROOT}/${scene}" --render_mode combined --texture_upsample_cap 2
done

for scene in "${INDOOR_SCENES[@]}"; do
  bash bash_scripts/local_eval_scene.sh "${RUN_NAME}" "${scene}" "${DATASET_ROOT}/${scene}" --render_mode combined --texture_upsample_cap 2 --indoor
done

python tools/aggregate_benchmark.py --run_name "${RUN_NAME}" --suite m360_all
