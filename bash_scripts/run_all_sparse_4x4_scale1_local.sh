#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: bash bash_scripts/run_all_sparse_4x4_scale1_local.sh <run_name> [dataset_root] [extra train/render args...]"
  echo "Example:"
  echo "  CUDA_VISIBLE_DEVICES=2 bash bash_scripts/run_all_sparse_4x4_scale1_local.sh gabor_v2_sparse_4x4_fused_1 /data/public/wrt/vision/pjx/dataset"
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

bash bash_scripts/run_all_train_local.sh \
  "${RUN_NAME}" \
  "${DATASET_ROOT}" \
  --texture_query_mode sparse_separable \
  --texture_limit 1 \
  --texture_upsample_cap 1 \
  --local_basis_count 4 \
  --residual_sh_degree 1 \
  --mlp_output_dim 48 \
  "$@"
