#!/bin/bash
set -euo pipefail

RENDER_SCALE_FOR_TAG="${3:-2}"
export RENDER_TAG="${RENDER_TAG:-base_only_r${RENDER_SCALE_FOR_TAG}}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/rerender_mode_model_root_local.sh" base_only "$@"
