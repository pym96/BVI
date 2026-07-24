#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: bash bash_scripts/run_all_bvi_paper_1_2_local.sh <run_name> [dataset_root] [extra train/render args...]"
  echo "Example:"
  echo "  CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_bvi_paper_1_2_local.sh bvi_main_1_2 /path/to/datasets"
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

# The 13 scenes reported in the paper.
export TANDT_SCENES="truck train"
export DB_SCENES="drjohnson playroom"
export M360_OUTDOOR_SCENES="bicycle flowers garden stump treehill"
export M360_INDOOR_SCENES="room counter kitchen bonsai"

# Matched paper protocol: train at renderer scale 1 and evaluate at scale 2.
export TRAIN_RENDER_SCALE=1
export RENDER_SCALE=2

bash bash_scripts/run_selected_train1_render2_local.sh \
  combined \
  "${RUN_NAME}" \
  "${DATASET_ROOT}" \
  --texture_query_mode dense \
  --texture_limit 1 \
  --texture_candidate_mode max_alpha_transmittance \
  --texture_loss_target residual \
  --image_loss_weight 1 \
  "$@"
