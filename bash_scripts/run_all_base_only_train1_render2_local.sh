#!/bin/bash
set -euo pipefail

export TANDT_SCENES="${TANDT_SCENES:-truck train}"
export DB_SCENES="${DB_SCENES:-drjohnson playroom}"
export M360_OUTDOOR_SCENES="${M360_OUTDOOR_SCENES:-bicycle garden stump flowers treehill}"
export M360_INDOOR_SCENES="${M360_INDOOR_SCENES:-room counter kitchen bonsai}"
export RENDER_TAG="${RENDER_TAG:-base_only_r${RENDER_SCALE:-2}}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/run_selected_train1_render2_local.sh" base_only "$@"
