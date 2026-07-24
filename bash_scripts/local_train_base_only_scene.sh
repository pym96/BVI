#!/bin/bash
set -euo pipefail

export TRAIN_RENDER_SCALE="${TRAIN_RENDER_SCALE:-1}"
export RENDER_SCALE="${RENDER_SCALE:-2}"
export RENDER_TAG="${RENDER_TAG:-base_only_r${RENDER_SCALE}}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/local_train_mode_scene.sh" base_only "$@"
