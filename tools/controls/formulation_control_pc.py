"""PC-query control: recover affine weights ONLY for inherited base RGB."""
import sys
from pathlib import Path
import torch

from formulation_control import (fingerprint, freeze_base, vertex_rgb,
                                 project_vertices, screen_bary, compose)
from ntm_renderer import render
from runtime import verify_pc_runtime

def p99_nearest(values):
    # torch.quantile rejects >2**24 elements. Use full-data nearest rank,
    # not a hidden subsample; the index uses exact integer arithmetic.
    rank=(99*values.numel()+99)//100
    return float(torch.kthvalue(values.reshape(-1),max(rank,1)).values)

@torch.no_grad()
def recover_affine(q, inverse_w, projected_affine):
    """Invert q_i=(a_i/w_i)/sum(a/w); preserve source's tiny-norm fallback."""
    # Detection uses reprojected screen weights only for the source fallback.
    # Regular samples use exported q, avoiding skinny-triangle reprojection error.
    source_norm = (projected_affine * inverse_w).sum(-1)
    magnitude = source_norm.abs()
    ambiguous = (magnitude > 0.5e-8) & (magnitude < 2e-8)
    if ambiguous.any():
        raise FloatingPointError("Ambiguous native PC fallback threshold; inspect sample")
    fallback = magnitude <= 1e-8
    a = q.double() / inverse_w.double()
    denominator = a.sum(-1, keepdim=True)
    unsafe = (~torch.isfinite(denominator[:,0]) |
              (denominator[:,0].abs() < 1e-20)) & ~fallback
    if unsafe.any():
        raise FloatingPointError("Cannot invert a corrected barycentric address")
    denominator = torch.where(fallback[:,None], torch.ones_like(denominator), denominator)
    affine = (a / denominator).to(q.dtype)
    affine = torch.where(fallback[:,None], q, affine)
    if not torch.isfinite(affine).all():
        raise FloatingPointError("Nonfinite recovered base-color weights")
    return affine, fallback

@torch.no_grad()
def selected_base(pkg, model, camera, rgb, chunk=131072, check_address=False):
    ids = pkg["texture_ids"]
    weights = pkg["texture_weights"]
    height, width = pkg["out_no_texture"].shape[-2:]
    if ids.numel() != height*width:
        raise ValueError("Predeclared PC control requires dense K=1")
    ids, weights = ids.reshape(-1).long(), weights.reshape(-1)
    locations = ((ids >= 0) & (weights > .1)).nonzero().flatten()
    uv, iw = project_vertices(model.vertices, camera.full_proj_transform, width, height)
    output = torch.zeros((height*width,3),device=rgb.device,dtype=rgb.dtype)
    errors, color_errors = [], []
    fallback_count = 0
    for start in range(0,len(locations),chunk):
        loc = locations[start:start+chunk]
        corners = model._triangle_indices[ids[loc]].long()
        exported = pkg["texture_barys"].reshape(-1,2)[loc]
        q = torch.cat((exported,1-exported.sum(-1,keepdim=True)),-1)
        xy = torch.stack((loc % width, loc // width),-1).to(rgb.dtype)
        screen = screen_bary(uv[corners],xy)
        bary, fallback = recover_affine(q,iw[corners],screen)
        fallback_count += int(fallback.sum())
        colors = (bary[...,None]*rgb[corners]).sum(1)
        output[loc] = colors*weights[loc,None]
        if check_address:
            corrected = screen*iw[corners]
            norm = corrected.sum(-1,keepdim=True)
            corrected = corrected / torch.where(fallback[:,None],torch.ones_like(norm),norm)
            corrected = torch.where(fallback[:,None],screen,corrected)
            errors.append(torch.stack(((corrected[:,:2]-exported).abs().flatten(),
                                       (screen[:,:2]-exported).abs().flatten()),-1))
            color_errors.append((bary-screen).abs().flatten())
    checks = {"eligible_queries":int(locations.numel()),"native_fallback_count":fallback_count,
              "base_color_weights":"inverse-PC normalization; source small-norm fallback retained"}
    if check_address and errors:
        e = torch.cat(errors)
        c = torch.cat(color_errors)
        checks.update(address_max=float(e[:,0].max()),address_mean=float(e[:,0].mean()),
                      address_p99=p99_nearest(e[:,0]),affine_p99=p99_nearest(e[:,1]),
                      inverse_vs_reprojected_affine_p99=p99_nearest(c),
                      inverse_vs_reprojected_affine_max=float(c.max()),
                      quantile_definition="full-data nearest-rank empirical p99 via kthvalue")
    return output.reshape(height,width,3).permute(2,0,1),checks

def controlled_render(camera,model,pipe,background,mode):
    rgb = vertex_rgb(model,camera)
    pkg = render(camera,model,pipe,background,override_color=rgb,render_aux=False)
    removed,checks = selected_base(pkg,model,camera,rgb)
    return compose(pkg,removed,mode,(camera.image_height,camera.image_width)),checks
