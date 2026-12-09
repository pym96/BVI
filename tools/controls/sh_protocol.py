"""Frozen and trainable tensor checks for SH refitting."""
import hashlib
import json
from pathlib import Path

FROZEN = {"vertices": "triangles_points", "_triangle_indices": "_triangle_indices",
          "vertex_weight": "vertex_weight", "_sigma": "sigma"}
SH = {"_features_dc": "features_dc", "_features_rest": "features_rest"}


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def tensor_record(value):
    value = value.detach().contiguous().cpu()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.numpy().tobytes())
    return {"sha256": digest.hexdigest(), "shape": list(value.shape),
            "dtype": str(value.dtype), "numel": value.numel()}


def fingerprint(model, names=FROZEN):
    return {name: tensor_record(getattr(model, name)) for name in names}


def configure_sh_only(model):
    for name in (*FROZEN, "_opacity", "grid", "weights", "biases"):
        value = getattr(model, name, None)
        if hasattr(value, "requires_grad_"):
            value.requires_grad_(False)
    for name in SH:
        getattr(model, name).requires_grad_(True)
    model.neural_texture_enabled = False
    return tuple(getattr(model, name) for name in SH)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)
