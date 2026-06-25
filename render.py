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
# Copyright (C) 2024, University of Liege, KAUST and University of Oxford
# TELIM research group, http://www.telecom.ulg.ac.be/
# IVUL research group, https://ivul.kaust.edu.sa/
# VGG research group, https://www.robots.ox.ac.uk/~vgg/
# All rights reserved.
# The modifications are under the LICENSE.md file.
#
# For inquiries contact jan.held@uliege.be
#

import torch
from scene import Scene
import os
import sys
from tqdm import tqdm
from os import makedirs
from ntm_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, NeTxParams, get_combined_args
from scene.ntmesh_model import NTMeshModel
from diff_ntm_rasterization import RenderFlags, TextureCandidateModes, TextureQueryModes

RENDER_MODE_MAP = {
    "combined": RenderFlags.VisualizeBaseAndTexture,
    "residual_only": RenderFlags.VisualizeTextureOnly,
    "base_only": RenderFlags.VisualizeBase,
}


def normalize_render_mode(render_mode: str | None) -> str:
    if render_mode in (None, "", "combined"):
        return "combined"
    # Backward compatibility for old cfg_args / experiment folders.
    if render_mode == "texture_only":
        return "residual_only"
    return render_mode

def texture_query_mode_name(texture_query_mode):
    if texture_query_mode == TextureQueryModes.Dense:
        return "dense"
    if texture_query_mode == TextureQueryModes.Centroid:
        return "centroid"
    if texture_query_mode == TextureQueryModes.SparseSeparable:
        return "sparse_separable"
    return f"unknown_{texture_query_mode}"

def texture_candidate_mode_name(texture_candidate_mode):
    if isinstance(texture_candidate_mode, str):
        return texture_candidate_mode
    if texture_candidate_mode == TextureCandidateModes.MaxAlphaTransmittance:
        return "max_alpha_transmittance"
    if texture_candidate_mode == TextureCandidateModes.MaxAlpha:
        return "max_alpha"
    if texture_candidate_mode == TextureCandidateModes.NearestDepth:
        return "nearest_depth"
    return f"unknown_{texture_candidate_mode}"

def parse_texture_query_mode(texture_query_mode):
    if texture_query_mode == "dense":
        return TextureQueryModes.Dense
    if texture_query_mode == "centroid":
        return TextureQueryModes.Centroid
    if texture_query_mode == "sparse_separable":
        return TextureQueryModes.SparseSeparable
    raise ValueError("--render_texture_query_mode_override must be one of: checkpoint, dense, centroid, sparse_separable")

def cli_option_was_provided(option_name: str) -> bool:
    return any(arg == option_name or arg.startswith(f"{option_name}=") for arg in sys.argv[1:])

def resolve_render_texture_query_mode_override(args):
    if args.render_texture_query_mode_override != "checkpoint":
        return args.render_texture_query_mode_override
    if cli_option_was_provided("--texture_query_mode"):
        return args.texture_query_mode
    return "checkpoint"

def estimate_query_summary(render_pkg, triangles):
    texture_ids = render_pkg.get("texture_ids", None)
    texture_weights = render_pkg.get("texture_weights", None)
    if texture_ids is None or texture_weights is None or texture_ids.numel() == 0:
        return {
            "candidate_count": 0,
            "valid_sample_count": 0,
            "unique_triangle_count": 0,
            "dense_query_count": 0,
            "centroid_query_count": 0,
            "sparse_anchor_query_count": 0,
            "executed_query_count": 0,
            "hash_grid_activation_elements": 0,
            "hash_grid_activation_bytes_fp16": 0,
            "mlp_output_elements": 0,
            "mlp_output_bytes_fp32": 0,
            "query_input_bytes_fp32": 0,
        }

    ids = texture_ids.reshape(-1).long()
    weights = texture_weights.reshape(-1)
    candidate_mask = ids != -1
    valid_mask = candidate_mask & (weights > 0.1)
    valid_ids = ids[valid_mask]

    candidate_count = int(candidate_mask.sum().item())
    valid_sample_count = int(valid_ids.numel())
    unique_triangle_count = int(torch.unique(valid_ids).numel()) if valid_sample_count > 0 else 0
    dense_query_count = valid_sample_count
    centroid_query_count = unique_triangle_count
    sparse_anchor_query_count = 4 * unique_triangle_count

    texture_query_mode = getattr(triangles, "texture_query_mode", TextureQueryModes.Dense)
    if texture_query_mode == TextureQueryModes.SparseSeparable:
        executed_query_count = sparse_anchor_query_count
    elif texture_query_mode == TextureQueryModes.Centroid:
        executed_query_count = centroid_query_count
    elif texture_query_mode == TextureQueryModes.Dense:
        executed_query_count = dense_query_count
    else:
        executed_query_count = 0

    num_levels = getattr(triangles.hash_grid_settings, "num_levels", 0)
    num_features = getattr(triangles.hash_grid_settings, "num_features", 0)
    mlp_output_dim = getattr(triangles.mlp_settings, "output_dim", 0)
    hash_grid_activation_elements = executed_query_count * num_levels * num_features
    mlp_output_elements = executed_query_count * mlp_output_dim

    return {
        "candidate_count": candidate_count,
        "valid_sample_count": valid_sample_count,
        "unique_triangle_count": unique_triangle_count,
        "dense_query_count": dense_query_count,
        "centroid_query_count": centroid_query_count,
        "sparse_anchor_query_count": sparse_anchor_query_count,
        "executed_query_count": executed_query_count,
        "hash_grid_activation_elements": hash_grid_activation_elements,
        "hash_grid_activation_bytes_fp16": hash_grid_activation_elements * 2,
        "mlp_output_elements": mlp_output_elements,
        "mlp_output_bytes_fp32": mlp_output_elements * 4,
        "query_input_bytes_fp32": executed_query_count * 3 * 4,
    }

def render_set(model_path, name, iteration, views, triangles, pipeline, background, render_flag, render_mode, render_tag=""):
    method_name = "ours_{}".format(iteration)
    if render_tag:
        method_name = f"{method_name}_{render_tag}"
    method_path = os.path.join(model_path, name, method_name)
    render_path = os.path.join(method_path, "renders")
    gts_path = os.path.join(method_path, "gt")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)

    total_render_ms = 0.0
    query_totals = {
        "candidate_count": 0,
        "valid_sample_count": 0,
        "unique_triangle_count": 0,
        "dense_query_count": 0,
        "centroid_query_count": 0,
        "sparse_anchor_query_count": 0,
        "executed_query_count": 0,
        "hash_grid_activation_elements": 0,
        "hash_grid_activation_bytes_fp16": 0,
        "mlp_output_elements": 0,
        "mlp_output_bytes_fp32": 0,
        "query_input_bytes_fp32": 0,
    }
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        render_pkg = render(view, triangles, pipeline, background, render_flag=render_flag)
        rendering = render_pkg["render"]
        end_event.record()
        torch.cuda.synchronize()
        total_render_ms += start_event.elapsed_time(end_event)
        query_summary = estimate_query_summary(render_pkg, triangles)
        for key, value in query_summary.items():
            query_totals[key] += value
        gt = view.original_image[0:3, :, :]
        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))

    if len(views) > 0 and total_render_ms > 0:
        avg_render_ms = total_render_ms / len(views)
        fps = 1000.0 / avg_render_ms
        summary_line = f"[render.py] {name} split render-only timing: {avg_render_ms:.3f} ms/view, {fps:.2f} FPS"
        summary_path = os.path.join(method_path, "render_time_summary.txt")
        with open(summary_path, "w", encoding="utf-8") as summary_file:
            summary_file.write(summary_line + "\n")
            summary_file.write(f"split={name}\n")
            summary_file.write(f"num_views={len(views)}\n")
            summary_file.write(f"total_render_ms={total_render_ms:.6f}\n")
            summary_file.write(f"avg_render_ms_per_view={avg_render_ms:.6f}\n")
            summary_file.write(f"fps={fps:.6f}\n")
            summary_file.write(f"render_mode={render_mode}\n")
            summary_file.write(f"render_tag={render_tag}\n")
            summary_file.write(f"render_upsample_cap={getattr(pipeline, 'render_upsample_cap', 0)}\n")
            summary_file.write(f"texture_upsample_cap={getattr(pipeline, 'texture_upsample_cap', 0)}\n")
            summary_file.write(f"texture_query_mode={texture_query_mode_name(getattr(triangles, 'texture_query_mode', -1))}\n")
            summary_file.write(f"texture_candidate_mode={texture_candidate_mode_name(getattr(pipeline, 'texture_candidate_mode', -1))}\n")
            for key, value in query_totals.items():
                summary_file.write(f"{key}={value}\n")
                summary_file.write(f"avg_{key}_per_view={value / len(views):.6f}\n")
            dense_total = query_totals["dense_query_count"]
            centroid_total = query_totals["centroid_query_count"]
            sparse_total = query_totals["sparse_anchor_query_count"]
            executed_total = query_totals["executed_query_count"]
            if dense_total > 0:
                summary_file.write(f"centroid_to_dense_query_ratio={centroid_total / dense_total:.6f}\n")
                summary_file.write(f"sparse_anchor_to_dense_query_ratio={sparse_total / dense_total:.6f}\n")
                summary_file.write(f"executed_to_dense_query_ratio={executed_total / dense_total:.6f}\n")
        print(summary_line)
    else:
        print(f"[render.py] {name} split render-only timing unavailable.")

def render_sets(
    dataset : ModelParams,
    iteration : int,
    pipeline : PipelineParams,
    next_settings: NeTxParams,
    skip_train : bool,
    skip_test : bool,
    render_mode : str,
    render_texture_query_mode_override : str,
    render_tag : str,
):
    with torch.no_grad():
        render_mode = normalize_render_mode(render_mode)
        render_flag = RENDER_MODE_MAP[render_mode]
        show_texture = (render_flag & RenderFlags.VisualizeTexture) != 0
        triangles = NTMeshModel(
            dataset.sh_degree,
            dataset.texture_sh_degree,
            next_settings,
            enable_neural_texture=show_texture,
        )
        triangles.scaling = 4
        scene = Scene(args=dataset,
                  triangles=triangles,
                  init_opacity=None,
                  set_sigma=None,
                  load_iteration=iteration,
                  shuffle=False)
        loaded_texture_query_mode = triangles.texture_query_mode
        if render_texture_query_mode_override != "checkpoint":
            triangles.texture_query_mode = parse_texture_query_mode(render_texture_query_mode_override)
            print(
                "[render.py] overriding texture_query_mode for render: "
                f"{texture_query_mode_name(loaded_texture_query_mode)} -> "
                f"{texture_query_mode_name(triangles.texture_query_mode)}"
            )

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        if not show_texture:
            print("Base-only structural decoupling active during rendering.")

        if not skip_train:
             render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), triangles, pipeline, background, render_flag, render_mode, render_tag)

        if not skip_test:
             render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), triangles, pipeline, background, render_flag, render_mode, render_tag)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    ntp = NeTxParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--render_mode", type=str, default=None,
                        choices=["combined", "residual_only", "base_only"],
                        help="Render mode: 'combined', 'residual_only', or 'base_only'.")
    parser.add_argument("--render_texture_query_mode_override", type=str, default="checkpoint",
                        choices=["checkpoint", "dense", "centroid", "sparse_separable"],
                        help=(
                            "Render-only texture query mode override. Default keeps the checkpoint mode, "
                            "unless --texture_query_mode is explicitly provided on the render.py CLI."
                        ))
    parser.add_argument(
        "--render_tag",
        type=str,
        default="",
        help="Optional suffix appended to the output method folder, e.g. ours_30000_base_only_r2.",
    )
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(
        model.extract(args),
        args.iteration,
        pipeline.extract(args),
        ntp.extract(args),
        args.skip_train,
        args.skip_test,
        args.render_mode,
        resolve_render_texture_query_mode_override(args),
        args.render_tag,
    )
