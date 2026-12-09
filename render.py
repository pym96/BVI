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
from utils.summary_utils import summarize_texture_queries, write_render_runtime_summary
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, NeTxParams, get_combined_args
from scene.ntmesh_model import NTMeshModel
from diff_ntm_rasterization import RenderFlags, TextureQueryModes

RENDER_MODE_MAP = {
    "combined": RenderFlags.VisualizeBaseAndTexture,
    "base_only": RenderFlags.VisualizeBase,
}


def normalize_render_mode(render_mode: str | None) -> str:
    if render_mode in (None, "", "combined"):
        return "combined"
    return render_mode

def texture_query_mode_name(texture_query_mode):
    if texture_query_mode == TextureQueryModes.Dense:
        return "dense"
    if texture_query_mode == TextureQueryModes.Centroid:
        return "centroid"
    if texture_query_mode == TextureQueryModes.SparseAnchor:
        return "sparse_anchor"
    return f"unknown_{texture_query_mode}"

def parse_texture_query_mode(texture_query_mode):
    if texture_query_mode == "dense":
        return TextureQueryModes.Dense
    if texture_query_mode == "centroid":
        return TextureQueryModes.Centroid
    if texture_query_mode == "sparse_anchor":
        return TextureQueryModes.SparseAnchor
    raise ValueError("--render_texture_query_mode_override must be one of: checkpoint, dense, centroid, sparse_anchor")

def cli_option_was_provided(option_name: str) -> bool:
    return any(arg == option_name or arg.startswith(f"{option_name}=") for arg in sys.argv[1:])

def resolve_render_texture_query_mode_override(args):
    if args.render_texture_query_mode_override != "checkpoint":
        return args.render_texture_query_mode_override
    if cli_option_was_provided("--texture_query_mode"):
        return args.texture_query_mode
    return "checkpoint"

def render_set(model_path, name, iteration, views, triangles, pipeline, background, render_flag, render_tag="", component_view=None):
    method_name = "ours_{}".format(iteration)
    if render_tag:
        method_name = f"{method_name}_{render_tag}"
    method_path = os.path.join(model_path, name, method_name)
    render_path = os.path.join(method_path, "renders")
    gts_path = os.path.join(method_path, "gt")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)

    log_runtime_summary = getattr(pipeline, "log_runtime_summary", False)
    total_render_ms = 0.0
    query_totals = None
    if log_runtime_summary:
        query_totals = {
            "candidate_count": 0,
            "valid_sample_count": 0,
            "unique_triangle_count": 0,
        }
    if component_view is not None and (not 0 <= component_view < len(views) or render_flag != RENDER_MODE_MAP["combined"] or triangles.appearance_composition != "residual"):
        raise ValueError("Choose an existing view of an additive combined checkpoint for component export")
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        if log_runtime_summary:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        render_pkg = render(
            view,
            triangles,
            pipeline,
            background,
            render_flag=render_flag,
            render_aux=False,
        )
        rendering = render_pkg["render"]
        if log_runtime_summary:
            end_event.record()
            torch.cuda.synchronize()
            total_render_ms += start_event.elapsed_time(end_event)
            query_stats = summarize_texture_queries(render_pkg)
            for key, value in query_stats.items():
                query_totals[key] += value
        if idx == component_view:
            import numpy as np
            from torch.nn.functional import interpolate
            def resolved(key):
                return interpolate(render_pkg[key][None], size=rendering.shape[-2:], mode="area")[0].float().cpu().numpy()
            np.savez_compressed(os.path.join(method_path, f"components_{idx:05d}.npz"),
                                base=resolved("out_no_texture"), residual=resolved("out_texture"),
                                camera=view.image_name)
        gt = view.original_image[0:3, :, :]
        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))

    if log_runtime_summary and len(views) > 0 and total_render_ms > 0:
        render_scaling = (
            pipeline.render_scale
            if pipeline.render_scale > 0
            else triangles.scaling
        )
        summary_line = write_render_runtime_summary(
            os.path.join(method_path, "render_time_summary.txt"),
            name,
            len(views),
            render_scaling,
            total_render_ms,
            triangles.texture_query_mode,
            texture_query_mode_name(triangles.texture_query_mode),
            pipeline.texture_candidate_mode,
            query_totals,
            triangles.hash_grid_settings,
            triangles.mlp_settings,
            TextureQueryModes,
        )
        print(summary_line)
    elif log_runtime_summary:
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
    component_view=None,
):
    with torch.no_grad():
        render_mode = normalize_render_mode(render_mode)
        if render_mode not in RENDER_MODE_MAP:
            raise ValueError("--render_mode must be one of: combined, base_only")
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
             render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), triangles, pipeline, background, render_flag, render_tag)

        if not skip_test:
             render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), triangles, pipeline, background, render_flag, render_tag, component_view)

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
                        choices=["combined", "base_only"],
                        help="Render mode: 'combined' or 'base_only'.")
    parser.add_argument("--render_texture_query_mode_override", type=str, default="checkpoint",
                        choices=["checkpoint", "dense", "centroid", "sparse_anchor"],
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
    parser.add_argument("--component-view", type=int, help="Save float RGB base/residual for this held-out view index")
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
        args.component_view,
    )
