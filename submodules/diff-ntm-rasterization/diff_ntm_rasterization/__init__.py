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

from typing import Callable, Optional, NamedTuple, Tuple, Any
import torch.nn as nn
import torch
from .utils import _make_lazy_cuda_func, cpu_deep_copy_tuple
from .query_field import NTMeshField
from .texture_strategies import (
    TextureQueryModes,
    texture_mesh_centroid,
    texture_mesh_dense,
    texture_mesh_sparse_separable,
)


def rasterizeTriangles(vertices,triangles_indices,vertex_weights,sigma,sh,colors_precomp,scaling,
                       raster_settings, hash_grid_settings, mlp_settings):
    
    return _RasterizeTriangles.apply(
        vertices,
        triangles_indices,
        vertex_weights,
        sigma,
        sh,
        colors_precomp,
        scaling,
        raster_settings,
        hash_grid_settings,
        mlp_settings
    )    


class _RasterizeTriangles(torch.autograd.Function):
    
    @staticmethod
    def forward(
        ctx,
        vertices,
        triangles_indices,
        vertex_weights,
        sigma,
        sh,
        colors_precomp,
        scaling,
        raster_settings,
        hash_grid_settings,
        mlp_settings
    ):
        sigma_for_cpp = sigma.mean().item() if isinstance(sigma, torch.Tensor) else sigma
        args = (
            raster_settings.bg.contiguous(),
            vertices,
            triangles_indices,
            vertex_weights,
            sigma_for_cpp,
            colors_precomp,
            scaling,
            raster_settings.viewmatrix.contiguous(),
            raster_settings.projmatrix.contiguous(),
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            raster_settings.image_height,
            raster_settings.image_width,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos.contiguous(),
            raster_settings.texture_limit,
            raster_settings.texture_candidate_mode,
            raster_settings.prefiltered,
            raster_settings.render_flag,
            raster_settings.debug
        )

        # Invoke C++/CUDA rasterizer
        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args) # Copy them before they can be corrupted
            try:
                outputs = _make_lazy_cuda_func("rasterize_triangles")(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_fw.dump")
                print("\nAn error occured in forward. Please forward snapshot_fw.dump for debugging.")
                raise ex
        else:
            outputs = _make_lazy_cuda_func("rasterize_triangles")(*args)       
       
        num_rendered, out_color, out_others, radii, was_rendered = outputs[0:5]
        out_texture_ids, out_texture_weights, out_texture_depths, out_texture_barys = outputs[5:9]
        geomBuffer, binningBuffer, imgBuffer, scaling, max_blending = outputs[9:14]
          
        
        ctx.raster_settings = raster_settings
        ctx.hash_grid_settings = hash_grid_settings
        ctx.mlp_settings = mlp_settings
        
        ctx.num_rendered = num_rendered

        # out_errors = torch.zeros_like(out_depth)  
        ctx.sigma = sigma_for_cpp      
        
        ctx.save_for_backward(
            vertices,
            triangles_indices,
            vertex_weights,
            colors_precomp,
            radii,
            sh,
            geomBuffer,
            binningBuffer,
            imgBuffer,
            out_texture_ids,
            out_texture_weights
        )
        
        return (out_color, radii, scaling, out_others, max_blending, 
                was_rendered, out_texture_ids, out_texture_weights, out_texture_depths, out_texture_barys)
        
        
    @staticmethod
    def backward(ctx, grad_out_color, _grad_radii, _grad_scaling, grad_out_others, 
                 _grad_max_blending, _grad_was_rendered, 
                 _grad_texture_ids, _grad_texture_weights, _grad_texture_depths, _grad_texture_barys):

        num_rendered = ctx.num_rendered
        raster_settings = ctx.raster_settings

        (
            vertices,
            triangles_indices,
            vertex_weights,
            colors_precomp,
            radii,
            sh,
            geomBuffer,
            binningBuffer,
            imgBuffer,
            out_texture_ids,
            out_texture_weights,
        ) = ctx.saved_tensors
        sigma = ctx.sigma

        args = (
            raster_settings.bg,
            vertices,
            triangles_indices,
            vertex_weights,
            sigma,
            radii,
            colors_precomp,
            raster_settings.viewmatrix,
            raster_settings.projmatrix,
            raster_settings.tanfovx,
            raster_settings.tanfovy,
            grad_out_color,
            grad_out_others,
            sh,
            raster_settings.sh_degree,
            raster_settings.campos,
            geomBuffer,
            num_rendered,
            binningBuffer,
            imgBuffer,
            raster_settings.debug,
        )

        if raster_settings.debug:
            cpu_args = cpu_deep_copy_tuple(args)
            try:
                grad_vertices, grad_vertice_weights, grad_colors_precomp, grad_sh = _make_lazy_cuda_func("rasterize_triangles_backward")(*args)
            except Exception as ex:
                torch.save(cpu_args, "snapshot_bw.dump")
                print("\nAn error occured in backward. Writing snapshot_bw.dump for debugging.\n")
                raise ex
        else:
            grad_vertices, grad_vertice_weights, grad_colors_precomp, grad_sh = _make_lazy_cuda_func("rasterize_triangles_backward")(*args)


        if sh is not None and grad_sh is not None:
            if grad_sh.shape != sh.shape:
                grad_sh = torch.zeros_like(sh)
                
        grads = (
            grad_vertices,       # vertices
            None,                # triangles_indices
            grad_vertice_weights,# vertex_weights
            None,                # sigma
            grad_sh,             # sh
            grad_colors_precomp, # colors_precomp
            None,                # scaling
            None,                # raster_settings
            None,                # hash_grid_settings
            None,                # mlp_settings
        )
        return grads
    

class RenderFlags:
    None_              = 0
    VisualizeGeometry  = 1 << 0
    VisualizeBase      = 1 << 1
    VisualizeTexture   = 1 << 2
    VisualizeBaseAndTexture = VisualizeBase | VisualizeTexture
    VisualizeTextureOnly    = VisualizeTexture

class TextureCandidateModes:
    MaxAlphaTransmittance = 0
    MaxAlpha = 1
    NearestDepth = 2

# NamedTuple: const / constexpr in C++. A safety guard for hyper parameter
class NTMeshRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int 
    tanfovx : float
    tanfovy : float
    bg : torch.Tensor 
    scale_modifier : float
    viewmatrix : torch.Tensor
    projmatrix : torch.Tensor
    sh_degree : int
    texture_sh_degree : int
    texture_max_coeff : int
    campos : torch.Tensor
    grid_threshold_factor : float
    texture_limit : int
    texture_candidate_mode: int
    texture_query_mode: int
    local_basis_count: int
    residual_sh_degree: int
    prefiltered : bool
    render_flag: RenderFlags 
    debug : bool

    
class NTMeshRasterizer(nn.Module):

    def __init__(self, raster_settings, hash_grid_settings, mlp_settings):
        super().__init__()
        self.raster_settings = raster_settings
        self.hash_grid_settings = hash_grid_settings
        self.mlp_settings = mlp_settings
        
    def forward(self, vertices, triangles_indices, vertex_weights, grid,
               weights, biases, sigma, scaling, shs = None, colors_precomp = None):
        
        raster_settings = self.raster_settings
        hash_grid_settings = self.hash_grid_settings
        mlp_settings = self.mlp_settings
        
        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception('Please provide excatly one of either SHs or precomputed colors!')
        
        if shs is None:
            shs = torch.Tensor([]).cuda()
        if colors_precomp is None:
            colors_precomp = torch.Tensor([]).cuda()    
            
        outputs =  rasterizeTriangles(
            vertices, triangles_indices, vertex_weights,sigma, shs, 
            colors_precomp, scaling, raster_settings,
            hash_grid_settings, mlp_settings
        )    
        
        out_color, radii, scaling, out_others, max_blending, was_rendered, *texture_info = outputs
        
        out_depth        = out_others[0, :, :]       
        out_alpha        = out_others[1, :, :]      
        out_normal       = out_others[2:5, :, :]     
        out_mid_depth    = out_others[5, :, :]      
        out_distortion   = out_others[6, :, :]    
        
        texture_ids = texture_info[0]
        texture_weights = texture_info[1]
        texture_depths = texture_info[2]
        texture_barys = texture_info[3]
        
        show_base    = (raster_settings.render_flag & RenderFlags.VisualizeBase) != 0
        show_texture = (raster_settings.render_flag & RenderFlags.VisualizeTexture) != 0

        if raster_settings.texture_limit > 0 and show_texture:
            if raster_settings.texture_query_mode == TextureQueryModes.Dense:
                out_texture = texture_mesh_dense(
                        vertices,
                        triangles_indices,
                        grid,
                        weights,
                        biases,
                        raster_settings,
                        hash_grid_settings,
                        mlp_settings,
                        texture_ids,
                        texture_weights,
                        texture_barys,
                      )
            elif raster_settings.texture_query_mode == TextureQueryModes.Centroid:
                out_texture = texture_mesh_centroid(
                        vertices,
                        triangles_indices,
                        grid,
                        weights,
                        biases,
                        raster_settings,
                        hash_grid_settings,
                        mlp_settings,
                        texture_ids,
                        texture_weights,
                        texture_barys,
                      )
            elif raster_settings.texture_query_mode == TextureQueryModes.SparseSeparable:
                out_texture = texture_mesh_sparse_separable(
                        vertices,
                        triangles_indices,
                        grid,
                        weights,
                        biases,
                        raster_settings,
                        hash_grid_settings,
                        mlp_settings,
                        texture_ids,
                        texture_weights,
                        texture_barys,
                      )
            else:
                raise RuntimeError(f"Unknown texture_query_mode: {raster_settings.texture_query_mode}")
        else:
            out_texture = torch.zeros_like(out_color)

        # Conditional output based on RenderFlags
        if show_base and show_texture:
            out_colors = out_color + out_texture
        elif show_texture:
            out_colors = out_texture
        elif show_base:
            out_colors = out_color
        else:
            out_colors = torch.zeros_like(out_color)
        extra_info = {
            "texture_ids": texture_ids,
            "texture_weights": texture_weights,
            "texture_depths": texture_depths,
            "texture_barys": texture_barys,
            "out_no_texture": out_color,
            "out_texture": out_texture,
        }       
        
        return out_colors, radii, scaling, out_others, max_blending, was_rendered, extra_info
       
        
    
    
class NTMeshHashGridSettings(NamedTuple):
    num_levels: int
    table_size: int
    num_features: int
    prime0: int
    prime1: int
    prime2: int
    scale_min: float
    scale_factor: float
    
class NTMeshMLPSettings(NamedTuple):
    num_layers: int
    input_dim: int
    hidden_dim: int
    output_dim: int
    input_bias: float
    activation_mode: int
    output_activation_mode: int
    
class SparseGaussianAdam:
    pass
