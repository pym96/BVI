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
from tqdm import tqdm
from os import makedirs
from ntm_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, NeTxParams, get_combined_args
from scene.ntmesh_model import NTMeshModel
from diff_ntm_rasterization import RenderFlags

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

def render_set(model_path, name, method_name, views, triangles, pipeline, background, render_flag):
    render_path = os.path.join(model_path, name, method_name, "renders")
    gts_path = os.path.join(model_path, name, method_name, "gt")
    method_path = os.path.join(model_path, name, method_name)

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)

    total_render_ms = 0.0
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        rendering = render(view, triangles, pipeline, background, render_flag=render_flag)["render"]
        end_event.record()
        torch.cuda.synchronize()
        total_render_ms += start_event.elapsed_time(end_event)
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
        print(summary_line)
    else:
        print(f"[render.py] {name} split render-only timing unavailable.")

def render_sets(
    dataset: ModelParams,
    iteration: int,
    pipeline: PipelineParams,
    next_settings: NeTxParams,
    skip_train: bool,
    skip_test: bool,
    render_mode: str,
    render_tag: str | None,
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

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        if not show_texture:
            print("Base-only structural decoupling active during rendering.")
        method_name = f"ours_{scene.loaded_iter}"
        if render_tag:
            method_name = f"{method_name}_{render_tag}"

        if not skip_train:
             render_set(dataset.model_path, "train", method_name, scene.getTrainCameras(), triangles, pipeline, background, render_flag)

        if not skip_test:
             render_set(dataset.model_path, "test", method_name, scene.getTestCameras(), triangles, pipeline, background, render_flag)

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
    parser.add_argument(
        "--render_tag",
        type=str,
        default="",
        help="Optional suffix appended to the output method folder, e.g. ours_30000_cap2.",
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
        args.render_tag,
    )
