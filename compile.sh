#!/usr/bin/env bash
# Avoid stale objects when switching address conventions.
set -euo pipefail
cd "$(dirname "$0")"
variant=${1:-perspective}
case "$variant" in perspective|affine|affine-guarded) ;; *) echo "Expected perspective, affine or affine-guarded" >&2; exit 2 ;; esac
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
src=submodules/diff-ntm-rasterization
cp -R "$src"/{setup.py,cuda_rasterizer,diff_ntm_rasterization,include,ext.cpp,rasterize_points.cu,rasterize_points.h} "$stage/"
mkdir -p "$stage/third_party/glm"
cp -R "$src/third_party/glm/glm" "$stage/third_party/glm/"
if [[ "$variant" != affine ]]; then
    patch -s -d "$stage" -p1 < "configs/native/$variant.diff"
fi
BVI_NATIVE_VARIANT="$variant" python -m pip install --no-deps --no-build-isolation --no-cache-dir --force-reinstall "$stage"
python -c 'import sys; from diff_ntm_rasterization import _C; assert _C.address_variant == sys.argv[1], _C.__file__' "$variant"

