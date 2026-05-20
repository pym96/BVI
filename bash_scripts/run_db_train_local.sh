#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: bash bash_scripts/run_db_train_local.sh <run_name> [dataset_root] [extra train args...]"
  echo "Example:"
  echo "  CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_db_train_local.sh gabor_v2 /data/public/wrt/vision/pjx/dataset/colmap_tandt_db/db"
  exit 1
fi

RUN_NAME="$1"
DATASET_ROOT="${2:-/data/public/wrt/vision/pjx/dataset/colmap_tandt_db/db}"
if [ "$#" -ge 2 ]; then
  shift 2
else
  shift 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

for scene in drjohnson playroom; do
  if [ -d "${DATASET_ROOT}/${scene}" ]; then
    bash bash_scripts/local_train_scene.sh "${RUN_NAME}" "${scene}" "${DATASET_ROOT}/${scene}" --indoor "$@"
  else
    echo "[ntm-clean-train] skip ${scene}: ${DATASET_ROOT}/${scene} not found"
  fi
done
