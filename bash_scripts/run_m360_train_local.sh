#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: bash bash_scripts/run_m360_train_local.sh <run_name> [dataset_root] [extra train args...]"
  echo "Example:"
  echo "  CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_m360_train_local.sh gabor_v2 /data/public/wrt/vision/pjx/dataset/360_v2"
  exit 1
fi

RUN_NAME="$1"
DATASET_ROOT="${2:-/data/public/wrt/vision/pjx/dataset/360_v2}"
if [ "$#" -ge 2 ]; then
  shift 2
else
  shift 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUTDOOR_SCENES=(bicycle garden stump flowers treehill)
INDOOR_SCENES=(room counter kitchen bonsai)

cd "${REPO_ROOT}"

for scene in "${OUTDOOR_SCENES[@]}"; do
  if [ -d "${DATASET_ROOT}/${scene}" ]; then
    bash bash_scripts/local_train_scene.sh "${RUN_NAME}" "${scene}" "${DATASET_ROOT}/${scene}" "$@"
  else
    echo "[ntm-clean-train] skip ${scene}: ${DATASET_ROOT}/${scene} not found"
  fi
done

for scene in "${INDOOR_SCENES[@]}"; do
  if [ -d "${DATASET_ROOT}/${scene}" ]; then
    bash bash_scripts/local_train_scene.sh "${RUN_NAME}" "${scene}" "${DATASET_ROOT}/${scene}" --indoor "$@"
  else
    echo "[ntm-clean-train] skip ${scene}: ${DATASET_ROOT}/${scene} not found"
  fi
done
