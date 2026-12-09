"""Check the actually loaded extension, rather than a file on disk."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def require_variant(*variants):
    from diff_ntm_rasterization import _C
    actual = getattr(_C, "address_variant", None)
    if actual not in variants:
        raise RuntimeError(f"Expected {variants}, loaded {actual} at {_C.__file__}. Run bash compile.sh {variants[0]}.")
    return {"address_variant": actual, "extension": _C.__file__}


def verify_pc_runtime():
    return require_variant("perspective")
