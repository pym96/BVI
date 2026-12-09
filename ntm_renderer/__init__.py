#
# The original code is under the following copyright:
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE_GS.md file.
#
# For inquiries contact george.drettakis@inria.fr
#
# The modifications of the code are under the following copyright:
# Copyright (C) 2025, University of Liege
# TELIM research group, http://www.telecom.ulg.ac.be/
# All rights reserved.
# The modifications are under the LICENSE.md file.
#
# For inquiries contact jan.held@uliege.be
#

import torch
import math
from diff_ntm_rasterization import (
    NTMeshRasterizationSettings,
    NTMeshRasterizer,
    RenderFlags,
    TextureCandidateModes,
)
from scene.ntmesh_model import NTMeshModel
from utils.sh_utils import eval_sh
from utils.point_utils import depth_to_normal
import torch.nn.functional as F


def normals_world_to_view(view, normal_world):
    # normal_world: [H,W,3]
    # c2w: camera -> world; so R_cw = c2w[:3,:3].T maps world -> camera
    c2w = (view.world_view_transform.T).inverse()
    R_cw = c2w[:3,:3].T  # world->camera rotation

    H, W, _ = normal_world.shape
    n_cam = (R_cw @ normal_world.reshape(-1,3).T).T.reshape(H,W,3)
    n_cam = F.normalize(n_cam, dim=-1)

    # Optional: ensure normals face the camera (negative z if your camera looks along -Z)
    # Flip so z <= 0 (adjust sign according to your convention)
    flip = (n_cam[...,2] > 0).unsqueeze(-1)
    n_cam = torch.where(flip, -n_cam, n_cam)

    return n_cam  # view-space normals [H,W,3]


def transform_point_4x3(points, matrix):
    """
    Transform 3D points using a 4x4 matrix (matches the CUDA implementation exactly)
    points: (N, 3) tensor of 3D points
    matrix: (4, 4) transformation matrix (COLUMN-MAJOR like OpenGL/CUDA)
    returns: (N, 3) transformed points
    """
    # The CUDA code uses column-major layout
    # We need to manually implement the exact same transformation
    
    # Flatten the matrix to access elements like CUDA does
    m = matrix.flatten()
    
    # Pre-allocate output
    transformed = torch.zeros_like(points)
    
    # Apply the EXACT same transformation as CUDA's transformPoint4x3
    transformed[:, 0] = m[0] * points[:, 0] + m[4] * points[:, 1] + m[8] * points[:, 2] + m[12]
    transformed[:, 1] = m[1] * points[:, 0] + m[5] * points[:, 1] + m[9] * points[:, 2] + m[13]
    transformed[:, 2] = m[2] * points[:, 0] + m[6] * points[:, 1] + m[10] * points[:, 2] + m[14]
    
    return transformed


def compute_image_2d_pytorch_exact(vertices, projmatrix, W, H):
    """
    EXACT match to the CUDA kernel implementation - ROW-MAJOR matrix layout
    """
    # Flatten the matrix to access elements like CUDA does
    m = projmatrix.flatten()
    
    # Transform each vertex exactly like the CUDA kernel
    x = vertices[:, 0]
    y = vertices[:, 1] 
    z = vertices[:, 2]
    
    # EXACT same calculation as transformPoint4x4 in CUDA (ROW-MAJOR)
    p_clip_x = m[0] * x + m[4] * y + m[8] * z + m[12]   # row0: m[0], m[4], m[8], m[12]
    p_clip_y = m[1] * x + m[5] * y + m[9] * z + m[13]   # row1: m[1], m[5], m[9], m[13]
    p_clip_z = m[2] * x + m[6] * y + m[10] * z + m[14]  # row2: m[2], m[6], m[10], m[14]
    p_clip_w = m[3] * x + m[7] * y + m[11] * z + m[15]  # row3: m[3], m[7], m[11], m[15]
    
    # Perspective division (same as CUDA)
    invw = 1.0 / (p_clip_w + 1e-8)
    ndc_x = p_clip_x * invw
    ndc_y = p_clip_y * invw
    
    # Map from NDC [-1, 1] to image coordinates [0, W] and [0, H]
    # Note: Using exact logic from mesh-splatting to prevent lambda_vertex explosions.
    image_x = ((ndc_x + 1.0) * W - 1.0) * 0.5
    image_y = ((ndc_y + 1.0) * H - 1.0) * 0.5
    
    # Stack to get (V, 2) output
    image_2D_pytorch = torch.stack((image_x, image_y), dim=1)
    
    
    return image_2D_pytorch


def parse_texture_candidate_mode(texture_candidate_mode):
    if texture_candidate_mode == "max_alpha_transmittance":
        return TextureCandidateModes.MaxAlphaTransmittance
    if texture_candidate_mode == "max_alpha":
        return TextureCandidateModes.MaxAlpha
    if texture_candidate_mode == "nearest_depth":
        return TextureCandidateModes.NearestDepth
    raise ValueError(
        "--texture_candidate_mode must be one of: "
        "max_alpha_transmittance, max_alpha, nearest_depth"
    )


def render(
    viewpoint_camera,
    pc: NTMeshModel,
    pipe,
    bg_color: torch.Tensor,
    scaling_modifier=1.0,
    override_color=None,
    render_flag=None,
    render_aux=True,
):
    """
    Render the scene. 
    Background tensor (bg_color) must be on GPU!
    
    Args:
        render_flag: RenderFlags value to control output composition.
                     None defaults to RenderFlags.VisualizeBaseAndTexture.
                     Use RenderFlags.VisualizeBase for base-only ablation.
        render_aux: When False, return the rendered image and lightweight
                    texture-selection metadata only. This is used by render.py
                    FPS measurement to avoid timing training-only diagnostics
                    such as normals, depths, and vertex projections.
    """
    triangles_indices = pc.get_triangle_indices  # the idx of the 3 vertices of each triangl
    vertices = pc.get_vertices # contains all the vertices of the triangles
    vertex_weights = pc.get_vertex_weight  # contains the weights of the vertices for each vertex in the triangles
    scaling = torch.zeros_like(triangles_indices[:, 0], dtype=pc.get_triangles_points.dtype, requires_grad=True, device="cuda").detach()

    vertex_index = pc._triangle_indices.shape[0]

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    
    H_init = int(viewpoint_camera.image_height)
    W_init = int(viewpoint_camera.image_width)
    
    resolved_flag = render_flag if render_flag is not None else RenderFlags.VisualizeBaseAndTexture
    show_base = (resolved_flag & RenderFlags.VisualizeBase) != 0
    show_texture = (resolved_flag & RenderFlags.VisualizeTexture) != 0
    if not show_base:
        raise ValueError("Render flags must include the base path.")
    neural_texture_enabled = getattr(pc, "neural_texture_enabled", True)
    effective_texture_limit = pc.texture_limit if (show_texture and neural_texture_enabled) else 0

    render_scale = getattr(pipe, "render_scale", 0)
    if render_scale < 0:
        raise ValueError("--render_scale must be non-negative; use 0 to follow the model scale.")
    upsample = render_scale if render_scale > 0 else pc.scaling

    H = upsample * H_init
    W = upsample * W_init

    texture_max_coeff = (pc.max_texture_app_degree + 1)**2
    texture_sh_degree = pc.active_texture_sh_degree if neural_texture_enabled else 0
    
    raster_settings = NTMeshRasterizationSettings(
        image_height = H,
        image_width = W,
        tanfovx = tanfovx,
        tanfovy = tanfovy,
        bg = bg_color,
        scale_modifier = scaling_modifier,
        viewmatrix = viewpoint_camera.world_view_transform,
        projmatrix = viewpoint_camera.full_proj_transform,
        sh_degree = pc.active_sh_degree,
        texture_sh_degree = texture_sh_degree,
        texture_max_coeff = texture_max_coeff,
        texture_limit = effective_texture_limit,
        texture_candidate_mode = parse_texture_candidate_mode(
            getattr(pipe, "texture_candidate_mode", "max_alpha_transmittance")
        ),
        texture_query_mode = pc.texture_query_mode,
        grid_threshold_factor = pipe.grid_threshold_factor,
        campos = viewpoint_camera.camera_center,
        prefiltered = False,
        render_flag = resolved_flag,
        debug = pipe.debug        
    )
    
    rasterizer = NTMeshRasterizer(raster_settings=raster_settings, 
                                  hash_grid_settings=pc.hash_grid_settings,
                                  mlp_settings=pc.mlp_settings)
    
    sigma = pc.get_sigma
    
    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features

    else:
        colors_precomp = override_color
        
    grid = pc.grid if neural_texture_enabled else torch.empty(0, device=vertices.device)
    weights = pc.weights if neural_texture_enabled else torch.empty(0, device=vertices.device)
    biases = pc.biases if neural_texture_enabled else torch.empty(0, device=vertices.device)

    outputs = rasterizer(vertices, 
                         triangles_indices, 
                         vertex_weights.squeeze(), 
                         grid, 
                         weights, 
                         biases, 
                         sigma,
                         scaling,
                         shs,
                         colors_precomp)
    
    # rendered_image is out_colors = out_color(base map) + out_texture(neural map)   
    rendered_image, radii, scaling, out_others, max_blending, was_rendered, extra_info = outputs
    
    if pc.appearance_composition == "local_replacement" and show_texture:
        from diff_ntm_rasterization import _C
        from utils.appearance_composition import selected_affine_base, vertex_rgb
        if _C.address_variant not in ("affine", "affine-guarded") or effective_texture_limit != 1 or pc.texture_query_mode != 0:
            raise ValueError("Joint replacement requires an affine build and dense K=1.")
        rendered_image = rendered_image - selected_affine_base(
            triangles_indices, vertex_rgb(pc, viewpoint_camera, detach_geometry=True),
            extra_info["texture_ids"], extra_info["texture_weights"], extra_info["texture_barys"], H, W,
        )

    radii = radii[:vertex_index]
    scaling = scaling[:vertex_index]
    max_blending = max_blending[:vertex_index]
       
    rendered_image = rendered_image
    img_hr = rendered_image.unsqueeze(0)  # -> [1, 3, H, W]
    img_ds_area = F.interpolate(img_hr, size=(H_init, W_init), mode="area")  # [1, 3, H0, W0]
    rendered_image_small = img_ds_area.squeeze(0)

    texture_ids = extra_info["texture_ids"]
    texture_weights = extra_info["texture_weights"]
    texture_depths = extra_info["texture_depths"]
    texture_barys = extra_info["texture_barys"]

    if not render_aux:
        return {
            "render": rendered_image_small,
            "texture_ids": texture_ids,
            "texture_weights": texture_weights,
            "texture_depths": texture_depths,
            "texture_barys": texture_barys,
            "out_no_texture": extra_info["out_no_texture"],
            "out_texture": extra_info["out_texture"],
        }

    V = vertices.shape[0]
    idx = triangles_indices[was_rendered > 0].reshape(-1).long()
    vertex_rendered = torch.zeros(V, device=triangles_indices.device, dtype=was_rendered.dtype)
    vertex_rendered.index_fill_(0, idx, 1)

    vertices_cam = transform_point_4x3(vertices, viewpoint_camera.world_view_transform,)  # (V, 3)
    vertex_depths_pytorch =vertices_cam[:, 2]  # (V,)
    image_2D_pytorch = compute_image_2d_pytorch_exact(vertices, viewpoint_camera.full_proj_transform, W_init, H_init)
    
    rets =  {"render": rendered_image_small,
            "visibility_filter" : radii > 0,
            "radii": radii, 
            "scaling": scaling,
            "max_blending": max_blending,
            "vertex_depth_out": vertex_depths_pytorch,
            "image_2D": image_2D_pytorch,
            "vertex_rendered": vertex_rendered,
            "full_image": rendered_image,
            "render_normal_full": out_others[2:5],
            "triangle_was_rendered": was_rendered,
            "texture_ids": texture_ids,
            "texture_weights": texture_weights,
            "texture_depths": texture_depths,
            "texture_barys": texture_barys,
            "out_no_texture": extra_info["out_no_texture"],
            "out_texture": extra_info["out_texture"],
        }    

    # texture_bary_b0  = out_others[7, :, :]       
    # texture_bary_b1  = out_others[8, :, :]       
    # texture_bary_b2  = 1.0 - texture_bary_b0 - texture_bary_b1
    
    # additional regularizations
    render_alpha = out_others[1:2, :, :]  
    img_hr = render_alpha.unsqueeze(0)  # -> [1, 3, H, W]
    img_ds_area = F.interpolate(img_hr, size=(H_init, W_init), mode="area")  # [1, 3, H0, W0]
    render_alpha = img_ds_area.squeeze(0)

    # get normal map
    # transform normal from view space to world space
    out_normal = out_others[2:5, :, :] 
    img_hr = out_normal.unsqueeze(0)  # -> [1, 3, H, W]
    img_ds_area = F.interpolate(img_hr, size=(H_init, W_init), mode="area")  # [1, 3, H0, W0]
    out_normal = img_ds_area.squeeze(0)
    out_normal = (out_normal.permute(1,2,0) @ (viewpoint_camera.world_view_transform[:3,:3].T)).permute(2,0,1)
    
    # get median depth map
    out_mid_depth = out_others[5:6, :, :]   
    img_hr = out_mid_depth.unsqueeze(0)  # -> [1, 3, H, W]
    img_ds_area = F.interpolate(img_hr, size=(H_init, W_init), mode="area")  # [1, 3, H0, W0]
    out_mid_depth = img_ds_area.squeeze(0)
    out_mid_depth = torch.nan_to_num(out_mid_depth, 0, 0)

    # get expected depth map
    out_depth = out_others[0:1, :, :]      
    img_hr = out_depth.unsqueeze(0)  # -> [1, 3, H, W]
    img_ds_area = F.interpolate(img_hr, size=(H_init, W_init), mode="area")  # [1, 3, H0, W0]
    out_depth = img_ds_area.squeeze(0)
    out_depth = torch.nan_to_num(out_depth, 0, 0)    
    
    # gets the id per pixel of the triangle influencing it
    render_id = out_others[6:7]
    
    surf_depth = out_mid_depth
    
    # assume the depth points form the 'surface' and generate psudo surface normal for regularizations.
    surf_normal = depth_to_normal(viewpoint_camera, surf_depth)
    surf_normal = surf_normal.permute(2,0,1)
    # remember to multiply with accum_alpha since render_normal is unnormalized.
    surf_normal = surf_normal * (render_alpha).detach()

    rets.update({
            'rend_alpha': render_alpha,
            'rend_normal': out_normal,
            'rend_ids': render_id,
            'surf_depth': surf_depth,
            'surf_normal': surf_normal,
            "expected_depth": out_depth,
            "depth_full": out_others[0, :, :] 
    })

    return rets
