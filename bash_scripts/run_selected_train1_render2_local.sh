#!/bin/bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: bash bash_scripts/run_selected_train1_render2_local.sh <render_mode> <run_name> [dataset_root] [extra train/render args...]"
  echo "Modes: combined, base_only"
  echo "Scene-list environment overrides:"
  echo "  TANDT_SCENES=\"truck train\""
  echo "  DB_SCENES=\"drjohnson playroom\""
  echo "  M360_OUTDOOR_SCENES=\"bicycle garden stump flowers treehill\""
  echo "  M360_INDOOR_SCENES=\"room counter kitchen bonsai\""
  exit 1
fi

RENDER_MODE="$1"
RUN_NAME="$2"
DATASET_ROOT="${3:-/data/public/wrt/vision/pjx/dataset}"
if [ "$#" -ge 3 ]; then
  shift 3
else
  shift 2
fi

case "${RENDER_MODE}" in
  combined|base_only)
    ;;
  *)
    echo "ERROR: render_mode must be one of: combined, base_only" >&2
    exit 1
    ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

export TRAIN_RENDER_SCALE="${TRAIN_RENDER_SCALE:-1}"
export RENDER_SCALE="${RENDER_SCALE:-2}"
if [ -z "${RENDER_TAG:-}" ] && [ "${RENDER_MODE}" != "combined" ]; then
  export RENDER_TAG="${RENDER_MODE}_r${RENDER_SCALE}"
fi

TANDT_ROOT="${DATASET_ROOT}/colmap_tandt_db/tandt"
DB_ROOT="${DATASET_ROOT}/colmap_tandt_db/db"
M360_ROOT="${DATASET_ROOT}/360_v2"

read -r -a TANDT_SCENE_ARRAY <<< "${TANDT_SCENES:-truck train}"
read -r -a DB_SCENE_ARRAY <<< "${DB_SCENES:-drjohnson playroom}"
read -r -a M360_OUTDOOR_SCENE_ARRAY <<< "${M360_OUTDOOR_SCENES:-bicycle flowers garden stump treehill}"
read -r -a M360_INDOOR_SCENE_ARRAY <<< "${M360_INDOOR_SCENES:-room counter kitchen bonsai}"

run_scene() {
  local scene_name="$1"
  local source_path="$2"
  shift 2

  if [ -z "${scene_name}" ]; then
    return 0
  fi

  if [ -d "${source_path}" ]; then
    bash bash_scripts/local_train_mode_scene.sh \
      "${RENDER_MODE}" \
      "${RUN_NAME}" \
      "${scene_name}" \
      "${source_path}" \
      "$@"
  else
    echo "[ntm-${RENDER_MODE}-train] skip ${scene_name}: ${source_path} not found"
  fi
}

for scene in "${TANDT_SCENE_ARRAY[@]}"; do
  run_scene "${scene}" "${TANDT_ROOT}/${scene}" "$@"
done

for scene in "${DB_SCENE_ARRAY[@]}"; do
  run_scene "${scene}" "${DB_ROOT}/${scene}" --indoor "$@"
done

for scene in "${M360_OUTDOOR_SCENE_ARRAY[@]}"; do
  run_scene "${scene}" "${M360_ROOT}/${scene}" "$@"
done

for scene in "${M360_INDOOR_SCENE_ARRAY[@]}"; do
  run_scene "${scene}" "${M360_ROOT}/${scene}" --indoor "$@"
done
