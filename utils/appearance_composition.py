"""Matched joint-training composition control; no CUDA changes.

Keep BVI's stopped attachment and exported-contribution paths. Production
subtraction keeps vertex-SH gradients, but stops its geometric addresses
and directions; the original Native SH base supplies geometry gradients.
The generic helpers can also test live-geometry derivatives explicitly.
This is not Nexels' full backward.
"""
import torch
import torch.nn.functional as F

from utils.sh_utils import eval_sh


COMPOSITIONS = ("residual", "local_replacement")


def validate_composition(value):
    if value not in COMPOSITIONS:
        raise ValueError(f"appearance_composition must be one of {COMPOSITIONS}, got {value!r}")
    return value


def vertex_rgb(model, camera, detach_geometry=False):
    """Re-evaluate selected RGB; keep SH gradients, optionally stop attachment."""
    vertices = model.get_vertices.detach() if detach_geometry else model.get_vertices
    directions = F.normalize(vertices - camera.camera_center, dim=-1)
    features = model.get_features.transpose(1, 2).contiguous()
    return (eval_sh(model.active_sh_degree, features, directions) + 0.5).clamp_min(0)


def selected_affine_base(triangles, rgb, ids, weights, barys, height, width, chunk=131072):
    """Production: use the renderer's EXISTING affine address; no reprojection.

    Address/weight inputs are stopped, SH->rgb remains live. This is just the
    eligible selected triangle's original weighted RGB, not the whole base.
    """
    if ids.numel() != height*width or weights.numel() != height*width:
        raise ValueError('Local replacement requires dense K=1')
    ids = ids.reshape(-1).detach().long()
    weights = weights.reshape(-1).detach()
    barys = barys.reshape(-1,2).detach()
    locations = ((ids>=0)&(weights>.1)).nonzero().flatten()
    output = rgb.new_zeros((height*width,3))
    for start in range(0,locations.numel(),chunk):
        loc = locations[start:start+chunk]
        corners = triangles[ids[loc]].long()
        first = barys[loc]
        bary = torch.cat((first,1-first.sum(-1,keepdim=True)),dim=-1)
        color = (bary[...,None]*rgb[corners]).sum(1)
        output.index_copy_(0,loc,color*weights[loc,None])
    return output.reshape(height,width,3).permute(2,0,1)
