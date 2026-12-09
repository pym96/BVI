"""Isolated frozen-base formulation control; never modifies renderer/CUDA."""
import hashlib
import torch
import torch.nn.functional as F
from ntm_renderer import render
from utils.sh_utils import eval_sh

FROZEN = ("vertices", "_triangle_indices", "vertex_weight", "_sigma",
          "_features_dc", "_features_rest")

def fingerprint(model):
    result = {}
    for name in FROZEN:
        value = getattr(model, name).detach().contiguous().cpu()
        h = hashlib.sha256()
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.numpy().tobytes(order="C"))
        result[name] = h.hexdigest()
    return result

@torch.no_grad()
def freeze_base(model):
    for name in FROZEN:
        getattr(model, name).requires_grad_(False)
    if isinstance(model._opacity, torch.Tensor):
        model._opacity.requires_grad_(False)

@torch.no_grad()
def vertex_rgb(model, camera):
    features = model.get_features.transpose(1, 2).contiguous()
    directions = F.normalize(model.vertices - camera.camera_center, dim=-1)
    return (eval_sh(model.active_sh_degree, features, directions) + .5).clamp_min(0)

@torch.no_grad()
def project_vertices(vertices, matrix, width, height):
    # Exact scalar layout/epsilon from forward.cu preprocessing.
    m = matrix.flatten()
    x, y, z = vertices.unbind(-1)
    cx = m[0]*x + m[4]*y + m[8]*z + m[12]
    cy = m[1]*x + m[5]*y + m[9]*z + m[13]
    cw = m[3]*x + m[7]*y + m[11]*z + m[15]
    iw = 1 / (cw + 1e-7)
    uv = torch.stack((((cx*iw+1)*width-1)*.5,
                      ((cy*iw+1)*height-1)*.5), -1)
    return uv, iw

@torch.no_grad()
def screen_bary(uv, xy):
    e0, e1, v = uv[:,1]-uv[:,0], uv[:,2]-uv[:,0], xy-uv[:,0]
    den = e0[:,0]*e1[:,1] - e1[:,0]*e0[:,1]
    if not torch.isfinite(den).all() or (den.abs() < 1e-20).any():
        raise FloatingPointError("Selected degenerate/nonfinite projected triangle")
    b = (v[:,0]*e1[:,1] - e1[:,0]*v[:,1]) / den
    c = (-v[:,0]*e0[:,1] + e0[:,0]*v[:,1]) / den
    return torch.stack((1-b-c, b, c), -1)

@torch.no_grad()
def compose(pkg, removed, mode, size):
    if mode not in ("residual", "replacement"):
        raise ValueError(mode)
    image = pkg["out_no_texture"] + pkg["out_texture"]
    if mode == "replacement":
        image = image - removed
    return F.interpolate(image[None], size=size, mode="area")[0]
