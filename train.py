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

import os
import time
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim, vertex_depth_loss_hr
from ntm_renderer import render
import sys
from scene import NTMeshModel, Scene
from utils.general_utils import safe_state, get_expon_lr_func
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams, NeTxParams, update_indoor
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False
import lpips    
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
    print("Using fused SSIM for faster training.")
except:
    FUSED_SSIM_AVAILABLE = False
try:
    from torchviz import make_dot
    TORCH_VIZ_FOUND = True
except ImportError:
    TORCH_VIZ_FOUND = False    
try:
    from diff_ntm_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
    print("Sparse Adam optimizer available")
except:
    SPARSE_ADAM_AVAILABLE = False
from utils.render_utils import generate_path, create_videos


def normalize_render_mode(render_mode):
    if render_mode in (None, "", "combined"):
        return "combined"
    return render_mode

def enforce_render_mode_param_state(triangles, frozen_group_names):
    for group in triangles.optimizer.param_groups:
        is_frozen = group["name"] in frozen_group_names
        if is_frozen:
            group["lr"] = 0.0
        for param in group["params"]:
            param.requires_grad_(not is_frozen)

def resize_like(image, target):
    if image.shape[-2:] == target.shape[-2:]:
        return image
    return F.interpolate(
        image.unsqueeze(0),
        size=target.shape[-2:],
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)

def format_wall_clock_duration(total_seconds):
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = total_seconds - hours * 3600 - minutes * 60
    return f"{hours}h {minutes}m {seconds:.2f}s"

def bytes_to_mib(num_bytes):
    return num_bytes / (1024.0 * 1024.0)

def cuda_memory_stats(device=None):
    if not torch.cuda.is_available():
        return {
            "current_allocated_bytes": 0,
            "peak_allocated_bytes": 0,
            "current_reserved_bytes": 0,
            "peak_reserved_bytes": 0,
        }
    if device is None:
        device = torch.cuda.current_device()
    return {
        "current_allocated_bytes": torch.cuda.memory_allocated(device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "current_reserved_bytes": torch.cuda.memory_reserved(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }

def training(
        dataset, 
        opt, 
        pipe, 
        next_settings,
        testing_iterations,
        saving_iterations,
        checkpoint_iterations,
        checkpoint,
        debug_from,
        scene_name,
        use_sparse_adam,
        lpips_fn,
        render_flag=None,
    ):
    
    first_iter = 0
    
    tb_writer =  prepare_output_and_logger(dataset)
    
    # --- Mode-specific workflow: freeze irrelevant param groups ---
    from diff_ntm_rasterization import RenderFlags
    show_base    = render_flag is None or (render_flag & RenderFlags.VisualizeBase) != 0
    show_texture = render_flag is None or (render_flag & RenderFlags.VisualizeTexture) != 0
    residual_only_mode = show_texture and not show_base
    texture_loss_target = getattr(opt, "texture_loss_target", "auto")
    if texture_loss_target == "final":
        texture_loss_target = "image_only"
    if texture_loss_target not in ("auto", "gt", "residual", "image_only", "none"):
        raise ValueError("--texture_loss_target must be one of: auto, gt, residual, image_only, none")
    print(f"Texture loss target: {texture_loss_target}")
    image_loss_weight = float(getattr(opt, "image_loss_weight", 1.0))
    if image_loss_weight < 0:
        raise ValueError("--image_loss_weight must be non-negative")
    if texture_loss_target == "image_only" and image_loss_weight <= 0:
        raise ValueError("--texture_loss_target image_only requires --image_loss_weight > 0")
    print(f"Image loss weight: {image_loss_weight}")
    frozen_group_names = set()

    triangles = NTMeshModel(
        dataset.sh_degree,
        dataset.texture_sh_degree,
        next_settings,
        enable_neural_texture=show_texture,
    )
    scene = Scene(dataset, triangles, opt.set_weight, opt.set_sigma)
    
    triangles.training_setup(opt)
    triangles.add_percentage = opt.add_percentage
    
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        triangles.restore(model_params, opt)

    if not show_base:
        # Texture-only: freeze SH feature parameters
        frozen_group_names.update(("f_dc", "f_rest"))
    if not show_texture:
        # Base-only: freeze hash grid and MLP parameters
        frozen_group_names.update(("hash_grid", "mlp"))
        print("Base-only structural decoupling: neural texture state disabled at model construction.")
    enforce_render_mode_param_state(triangles, frozen_group_names)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = scene.getTrainCameras().copy()
    number_of_training_views = len(viewpoint_stack)

    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    training_wall_start = time.perf_counter()
    executed_iterations = max(0, opt.iterations - first_iter + 1)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    
    # define the scheduler for sigma and opacity: Training begins
    initial_sigma = opt.set_sigma
    final_sigma = 0.0001
    sigma_start = opt.sigma_start
    total_iters = opt.sigma_until

    init_opacity = 0.1
    final_opacity = .9999
    total_iters_opacity = opt.final_opacity_iter

    lambda_weight = opt.lambda_weight
    prune_triangles = opt.prune_triangles_threshold
    prune_size = opt.prune_size
    start_upsampling = opt.start_upsampling
    splitt_large_triangles = opt.splitt_large_triangles
    triangles.size_probs_zero = opt.size_probs_zero
    triangles.size_probs_zero_image_space = opt.size_probs_zero_image_space
    
    need_delaunay = False

    run_restricted_delaunay = opt.densify_until_iter + 1000

    depth_l1_weight = get_expon_lr_func(opt.depth_lambda_init, opt.depth_lambda_final, max_steps=opt.iterations)
    
    import math
    prev_vertices_num = -math.inf
    
    for iteration in range(first_iter, opt.iterations + 1):
        if need_delaunay:
            with torch.no_grad():
                triangles.run_restricted_delaunay()
            need_delaunay = False

        # Supersampling
        if iteration == start_upsampling:
            triangles.scaling = opt.upscaling_factor
        if iteration == start_upsampling + 5000:
            triangles.scaling = 2

        iter_start.record()
        triangles.update_learning_rate(iteration)
        enforce_render_mode_param_state(triangles, frozen_group_names)
        
        triangle_vertex_weights_debug = triangles.opacity_activation(
                triangles.vertex_weight[triangles._triangle_indices]
        ) 
        
        min_weights_debug = triangle_vertex_weights_debug.min(dim=1).values  
  
        avg_min_weight = min_weights_debug.mean().item()
                            
        current_vertices_num = triangles.vertices.shape[0]
            
        if not opt.use_learnable_sigma:
            if iteration < sigma_start:
                current_sigma = initial_sigma
            else:
                progress = (iteration - sigma_start) / (total_iters - sigma_start)
                progress = min(progress, 1.0)
                current_sigma = initial_sigma - (initial_sigma - final_sigma) * progress
            
            triangles.set_sigma(current_sigma)
            
            
        if iteration % 1000 == 0 and show_base:
            triangles.oneupSHdegree()
        if show_texture and opt.texture_sh_unlock_steps > 0 and iteration % opt.texture_sh_unlock_steps == 0:
            triangles.oneupTextureSHdegree()

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        if not viewpoint_stack or len(scene.getTrainCameras()) + iteration == opt.iterations:
            viewpoint_stack = scene.getTrainCameras().copy()
            if len(scene.getTrainCameras()) + iteration == opt.iterations:
                triangles.importance_score = torch.zeros((triangles._triangle_indices.shape[0]), dtype=torch.float, device="cuda") # reset to 0 to ensure that everything is deleted with an importance score of 0
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        triangles.optimizer.zero_grad(set_to_none=True)
        render_pkg = render(viewpoint_cam, triangles, pipe, bg, render_flag=render_flag)

        image = render_pkg["render"]
        
        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        if getattr(viewpoint_cam, "normal_map", None) is not None:
            gt_normal = viewpoint_cam.normal_map.cuda()
            seg_hr = gt_normal.unsqueeze(0)  # -> [1, 3, H, W]
            seg_ds_area = F.interpolate(seg_hr, size=(gt_image.shape[1], gt_image.shape[2]), mode="area")  # [1, 3, H0, W0]
            gt_normal = seg_ds_area.squeeze(0)  # -> [3, H0, W0]
        else:
            gt_normal = None 
        
        # l1 loss
        L1_loss = l1_loss(image, gt_image)
        
        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(image, gt_image)        
            
        image_size = render_pkg["scaling"].detach()
        mask = image_size > triangles.image_size
            
        triangles.image_size[mask] = image_size[mask]
    
        importance_score = render_pkg["max_blending"].detach()
        mask = importance_score > triangles.importance_score
        triangles.importance_score[mask] = importance_score[mask]

        pixel_count = render_pkg["triangle_was_rendered"].detach() # Not used but could be useful. Gives per triangle, the number of pixels it covered in the current render
        mask = pixel_count > triangles.pixel_count
        triangles.pixel_count[mask] = pixel_count[mask]
        
        image_reconstruction_loss = (1.0 - opt.lambda_dssim) * L1_loss + opt.lambda_dssim * (1.0 - ssim_value)
        final_loss = image_loss_weight * image_reconstruction_loss

        # Opacity loss, infinite for this loss 
        Lweight_pure = 0.0
        lambda_weight = opt.lambda_weight if iteration < opt.start_opacity_floor else 0
        if lambda_weight > 0:
            mask_out = triangles.vertices.shape[0]
            vertex_weights = triangles.get_vertex_weight[:mask_out][triangles._triangle_indices]
            Lweight_pure = vertex_weights.mean()
            Lweight = lambda_weight * Lweight_pure
            final_loss += Lweight
        else:
            Lweight = 0

        # Vertex depth regularization
        Lvertex_depth_pure = 0.0
        lambda_vertex = opt.lambda_vertex if iteration > opt.start_vertex_opt else 0
        if lambda_vertex > 0:
            depth_down = render_pkg["surf_depth"]
            vertex_depth_out = render_pkg["vertex_depth_out"]
            image_2D = render_pkg["image_2D"]
            vertex_rendered = render_pkg["vertex_rendered"]
            Lvertex_depth_pure = vertex_depth_loss_hr(
                vertex_depth_out,
                image_2D,
                vertex_rendered,
                depth_down,
                max_diff_threshold=opt.max_diff_threshold,
            )
            Lvertex_depth = lambda_vertex * Lvertex_depth_pure
            final_loss += Lvertex_depth
        else:
            Lvertex_depth = 0

        # Depth loss
        Ll1depth_pure = 0.0
        if depth_l1_weight(iteration) > 0 and getattr(viewpoint_cam, "invdepthmap", None) is not None:
            invDepth = 1.0 / (render_pkg["expected_depth"] + 1e-6)
            mono_invdepth = viewpoint_cam.invdepthmap.cuda()
            depth_mask = viewpoint_cam.depth_mask.cuda()
            Ll1depth_pure = torch.abs((invDepth  - mono_invdepth) * depth_mask).mean()
            Ll1depth = depth_l1_weight(iteration) * Ll1depth_pure 
            final_loss += Ll1depth
        else:
            Ll1depth = 0

        rend_normal = render_pkg['rend_normal']
        surf_normal = render_pkg['surf_normal']

        # Normal regularization (2DGS)
        Lnormal_pure = 0.0
        lambda_normal = opt.lambda_normals if iteration > opt.iteration_mesh else 0
        if lambda_normal > 0:
            normal_error = (1 - (rend_normal * surf_normal).sum(dim=0))[None]
            Lnormal_pure = normal_error.mean()
            Lnormal = lambda_normal * Lnormal_pure
            final_loss += Lnormal
        else:
            Lnormal = 0

        # supervised normal loss
        normal_loss_super = 0
        if gt_normal is not None:
            lambda_normals_super = opt.lambda_normals_super if iteration > opt.iteration_mesh else 0
            normal_error = (1 - (rend_normal * gt_normal).sum(dim=0))[None]
            normal_loss_super = lambda_normals_super * (normal_error).mean()
            final_loss += normal_loss_super

            
        Ltexture = 0.0
        if opt.lambda_texture > 0 and show_texture and texture_loss_target not in ("image_only", "none"):
            out_texture = render_pkg["out_texture"]
            resolved_texture_target = texture_loss_target
            if resolved_texture_target == "auto":
                resolved_texture_target = "residual" if show_base else "gt"

            if resolved_texture_target == "residual" and show_base:
                base_image = resize_like(render_pkg["out_no_texture"].detach(), gt_image)
                out_texture = resize_like(out_texture, gt_image)
                texture_target = gt_image - base_image
            else:
                weights = render_pkg["texture_weights"] * (render_pkg["texture_ids"] != -1).float()
                weights = torch.sum(weights, dim=0, keepdim=True)
                out_texture = resize_like(out_texture / (weights + 1e-6), gt_image)
                texture_target = gt_image

            Ltexture = opt.lambda_texture * l1_loss(out_texture, texture_target)
            final_loss += Ltexture
            Ltexture = Ltexture.item()

        iter_end.record()
        
        Lgrid = 0.0
        if opt.lambda_grid > 0 and show_texture:
            grid_scalings = triangles.hash_grid_settings.scale_min * torch.pow(triangles.hash_grid_settings.scale_factor, torch.arange(triangles.hash_grid_settings.num_levels, device="cuda").float())
            Lgrid = opt.lambda_grid * torch.sum(triangles.grid**2 / grid_scalings[:,None,None]**3)
            final_loss += Lgrid
            Lgrid = Lgrid.item()
        final_loss_is_finite = torch.all(torch.isfinite(final_loss)).item()
        if not final_loss_is_finite:
            if residual_only_mode:
                print(f"[Iter {iteration}] Non-finite final_loss in residual_only mode; skipping backward/update.")
                continue
            assert final_loss_is_finite
        
        final_loss.backward()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * final_loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.5f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()


            # --- NEW: Collect all losses into a dictionary ---
            loss_dict = {
                'L1_loss': L1_loss.item() if isinstance(L1_loss, torch.Tensor) else L1_loss,
                'SSIM_loss': (1.0 - ssim_value).item() if isinstance(ssim_value, torch.Tensor) else (1.0 - ssim_value),
                'image_reconstruction_loss': image_reconstruction_loss.item() if isinstance(image_reconstruction_loss, torch.Tensor) else image_reconstruction_loss,
                'image_loss_weight': image_loss_weight,
                'opacity_loss': Lweight.item() if isinstance(Lweight, torch.Tensor) else Lweight,
                'vertex_depth_loss': Lvertex_depth.item() if isinstance(Lvertex_depth, torch.Tensor) else Lvertex_depth,
                'depth_loss': Ll1depth.item() if isinstance(Ll1depth, torch.Tensor) else Ll1depth,
                'normal_loss': Lnormal.item() if isinstance(Lnormal, torch.Tensor) else Lnormal,
                'normal_loss_super': normal_loss_super.item() if isinstance(normal_loss_super, torch.Tensor) else normal_loss_super,
                'texture_loss': Ltexture,
                'grid_loss': Lgrid,
                'total_loss': final_loss.item()
            }
            
            # TensorBoard logging
            training_report(
                    tb_writer, scene_name, iteration, loss_dict,
                    l1_loss, iter_start.elapsed_time(iter_end),
                    testing_iterations, scene, render, (pipe, background), lpips_fn,
                    render_flag=render_flag)

            # Handle pruning operations
            if iteration % 500 == 0 and iteration < run_restricted_delaunay:
                
                # Building masks to delete triangles
                triangle_vertex_weights = triangles.opacity_activation(
                    triangles.vertex_weight[triangles._triangle_indices]
                ) 
                min_weights = triangle_vertex_weights.min(dim=1).values
                
                mask_opacity     = (min_weights <= prune_triangles).squeeze()              # delete if too low
                mask_importance  = (triangles.importance_score <= prune_triangles).squeeze()  # delete if too low
                mask_size        = (triangles.image_size > prune_size).squeeze()                 # delete if too big

                delete_mask = mask_opacity | mask_size

                if number_of_training_views < 500: # only delete if the number of views are below 500. Otherwise, we might delete too much
                    delete_mask = delete_mask | mask_importance

                keep_mask   = ~delete_mask 

                if iteration > opt.start_pruning:
                    triangles.prune_triangles(keep_mask)
             
                # We prune vertices that are no longer used
                device = triangles.vertices.device
                used_vertex_mask = torch.zeros(triangles.vertices.shape[0], 
                                            dtype=torch.bool, 
                                            device=device)
                if triangles._triangle_indices.numel() > 0:
                    flat_indices = triangles._triangle_indices.flatten()
                    used_vertex_mask[flat_indices] = True
                
                weight_mask = (triangles.get_vertex_weight.squeeze() >= prune_triangles)
                mask_out = triangles.vertices.shape[0]
                vertex_mask = weight_mask[:mask_out] | used_vertex_mask

                triangles._prune_vertices(vertex_mask)


                triangle_vertex_weights = triangles.opacity_activation(
                    triangles.vertex_weight[triangles._triangle_indices]
                )  # [T,3]

                needs_densification = (iteration < opt.densify_until_iter and 
                                     iteration % opt.densification_interval == 0 and 
                                     iteration > opt.densify_from_iter)
                
                if needs_densification:
                    triangles.add_new_gs(iteration, cap_max=opt.max_points, splitt_large_triangles=splitt_large_triangles)
                    enforce_render_mode_param_state(triangles, frozen_group_names)
   

                if iteration > opt.start_opacity_floor:
                    start_iter = opt.start_opacity_floor
                    end_iter = total_iters_opacity  # the iteration where you want to reach final_opacity
                    a = min(1.0, max(0.0, (iteration - start_iter) / max(1, end_iter - start_iter)))
                    current_opacity = init_opacity + (final_opacity - init_opacity) * a
                    current_opacity = min(current_opacity, final_opacity)
                    triangles.update_min_weight(current_opacity)

                    prune_triangles += 0.01 
                    mask_out = triangles.vertices.shape[0]
                    triangle_vertex_weights = triangles.get_vertex_weight[:mask_out][triangles._triangle_indices]
            elif iteration == run_restricted_delaunay:
                need_delaunay = True
            elif iteration % 500 == 0 and iteration > run_restricted_delaunay + 1000:

                if iteration > opt.start_opacity_floor:
                    start_iter = opt.start_opacity_floor
                    end_iter = total_iters_opacity  # the iteration where you want to reach final_opacity
                    a = min(1.0, max(0.0, (iteration - start_iter) / max(1, end_iter - start_iter)))
                    current_opacity = init_opacity + (final_opacity - init_opacity) * a
                    current_opacity = min(current_opacity, final_opacity)
                    triangles.update_min_weight(current_opacity)


            # Save model at specified iterations
            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving model")
                scene.save(iteration)

            # Save checkpoint at specified iterations
            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving checkpoint")
                torch.save((triangles.capture(), iteration),
                           os.path.join(scene.model_path, f"chkpnt{iteration}.pth"))

            if iteration < opt.iterations:
                enforce_render_mode_param_state(triangles, frozen_group_names)
                triangles.optimizer.step()
                triangles.optimizer.zero_grad(set_to_none = True)

    # Match mesh-splatting final cleanup before saving the final model.
    with torch.no_grad():
        viewpoint_stack = scene.getTrainCameras().copy()
        triangles.importance_score = torch.zeros(
            (triangles._triangle_indices.shape[0]),
            dtype=torch.float,
            device="cuda",
        )
        while viewpoint_stack:
            viewpoint_cam = viewpoint_stack.pop(0)
            render_pkg = render(viewpoint_cam, triangles, pipe, background, render_flag=render_flag)

            importance_score = render_pkg["max_blending"].detach()
            mask = importance_score > triangles.importance_score
            triangles.importance_score[mask] = importance_score[mask]

        mask_importance = (triangles.importance_score <= 0.5).squeeze()
        triangles.prune_triangles(~mask_importance)

        device = triangles.vertices.device
        used_vertex_mask = torch.zeros(
            triangles.vertices.shape[0],
            dtype=torch.bool,
            device=device,
        )
        if triangles._triangle_indices.numel() > 0:
            flat_indices = triangles._triangle_indices.flatten()
            used_vertex_mask[flat_indices] = True

        triangles._prune_vertices(used_vertex_mask)
        enforce_render_mode_param_state(triangles, frozen_group_names)
        scene.save(opt.iterations)

    total_wall_seconds = time.perf_counter() - training_wall_start
    avg_wall_seconds = total_wall_seconds / executed_iterations if executed_iterations > 0 else 0.0
    formatted_total_time = format_wall_clock_duration(total_wall_seconds)
    memory_stats = cuda_memory_stats()
    summary_line = (
        f"[train.py] wall-clock training time: {formatted_total_time} total, "
        f"{avg_wall_seconds:.4f}s/iter over {executed_iterations} iterations"
    )
    summary_path = os.path.join(dataset.model_path, "training_time_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as summary_file:
        summary_file.write(summary_line + "\n")
        summary_file.write(f"total_wall_seconds={total_wall_seconds:.6f}\n")
        summary_file.write(f"avg_wall_seconds_per_iter={avg_wall_seconds:.6f}\n")
        summary_file.write(f"executed_iterations={executed_iterations}\n")
        summary_file.write(f"current_allocated_bytes={memory_stats['current_allocated_bytes']}\n")
        summary_file.write(f"peak_allocated_bytes={memory_stats['peak_allocated_bytes']}\n")
        summary_file.write(f"current_reserved_bytes={memory_stats['current_reserved_bytes']}\n")
        summary_file.write(f"peak_reserved_bytes={memory_stats['peak_reserved_bytes']}\n")
        summary_file.write(f"current_allocated_mib={bytes_to_mib(memory_stats['current_allocated_bytes']):.3f}\n")
        summary_file.write(f"peak_allocated_mib={bytes_to_mib(memory_stats['peak_allocated_bytes']):.3f}\n")
        summary_file.write(f"current_reserved_mib={bytes_to_mib(memory_stats['current_reserved_bytes']):.3f}\n")
        summary_file.write(f"peak_reserved_mib={bytes_to_mib(memory_stats['peak_reserved_bytes']):.3f}\n")

    if tb_writer:
        tb_writer.add_scalar("train_wall_time/total_seconds", total_wall_seconds, opt.iterations)
        tb_writer.add_scalar("train_wall_time/avg_seconds_per_iter", avg_wall_seconds, opt.iterations)
        tb_writer.add_scalar("train_cuda_memory/peak_allocated_mib", bytes_to_mib(memory_stats["peak_allocated_bytes"]), opt.iterations)
        tb_writer.add_scalar("train_cuda_memory/peak_reserved_mib", bytes_to_mib(memory_stats["peak_reserved_bytes"]), opt.iterations)

    print("Training is done")
    print(summary_line)
    print(
        "[train.py] peak CUDA memory: "
        f"{bytes_to_mib(memory_stats['peak_allocated_bytes']):.1f} MiB allocated, "
        f"{bytes_to_mib(memory_stats['peak_reserved_bytes']):.1f} MiB reserved"
    )


def training_report(tb_writer, scene_name, iteration, loss_dict, loss_fn, elapsed, testing_iterations, scene, renderFunc, renderArgs, lpips_fn, render_flag=None):
    if tb_writer:
        # Dynamically log all losses passed in the dictionary
        for loss_name, loss_val in loss_dict.items():
            tb_writer.add_scalar(f'train_losses/{loss_name}', loss_val, iteration)
            
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Periodic evaluation on test/train sets
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = (
            {'name': 'test', 'cameras': scene.getTestCameras()},
            {'name': 'train', 'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]},
        )

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                pixel_loss_test = 0.0
                psnr_test = 0.0
                ssim_test = 0.0
                lpips_test = 0.0
                total_time = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record()
                    image = torch.clamp(renderFunc(viewpoint, scene.triangles, *renderArgs, render_flag=render_flag)["render"], 0.0, 1.0)
                    end_event.record()
                    torch.cuda.synchronize()
                    runtime = start_event.elapsed_time(end_event)
                    total_time += runtime

                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    pixel_loss_test += loss_fn(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                    ssim_test += ssim(image, gt_image).mean().double()
                    lpips_test += lpips_fn(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                pixel_loss_test /= len(config['cameras'])
                ssim_test /= len(config['cameras'])
                lpips_test /= len(config['cameras'])
                total_time /= len(config['cameras'])
                fps = 1000.0 / total_time
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {} SSIM {} LPIPS {} FPS {}".format(
                    iteration, config['name'], pixel_loss_test, psnr_test, ssim_test, lpips_test, fps))

                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', pixel_loss_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - ssim', ssim_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - lpips', lpips_test, iteration)

        torch.cuda.empty_cache()
            

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    ntp = NeTxParams(parser)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 10_000, 15_000, 20_000, 25_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)

    parser.add_argument('--wandb_name', default="Test", type=str)
    parser.add_argument('--scene_name', default="Garden", type=str)
    parser.add_argument("--use_sparse_adam", action="store_true", default=True)
    parser.add_argument("--indoor", action="store_true", default=False)
    parser.add_argument("--render_mode", type=str, default="combined",
                        choices=["combined", "residual_only", "base_only"],
                        help="Ablation render mode: 'combined' (base+residual), 'residual_only', or 'base_only'")

    args = parser.parse_args(sys.argv[1:])
    args.render_mode = normalize_render_mode(args.render_mode)
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    lpips_fn = lpips.LPIPS(net='vgg').to(device="cuda")

    # Initialize system state (RNG)
    safe_state(args.quiet)

    lps = lp.extract(args)
    lps.render_mode = args.render_mode
    ops = op.extract(args)
    pps = pp.extract(args)

    if args.indoor:
        ops = update_indoor(ops)

    # Map CLI render_mode to RenderFlags
    from diff_ntm_rasterization import RenderFlags
    RENDER_MODE_MAP = {
        "combined":     RenderFlags.VisualizeBaseAndTexture,
        "residual_only": RenderFlags.VisualizeTextureOnly,
        "base_only":    RenderFlags.VisualizeBase,
    }
    render_flag = RENDER_MODE_MAP[args.render_mode]
    print(f"Render mode: {args.render_mode} (flag={render_flag})")

    # Configure and run training
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    
    training(lps,
             ops,
             pps,
             ntp,
             args.test_iterations,
             args.save_iterations,
             args.checkpoint_iterations,
             args.start_checkpoint,
             args.debug_from,
             args.scene_name,
             args.use_sparse_adam,
             lpips_fn,
             render_flag=render_flag,
             )

    print("\nTraining complete")
