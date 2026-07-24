#
# The original code is under the following copyright:
# Copyright (C) 2024, Inria, University of Liege, KAUST and University of Oxford
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#

"""Render a camera trajectory to video from an existing NTM checkpoint."""

import os
from argparse import ArgumentParser

import torch
import torchvision
from tqdm import tqdm

from arguments import ModelParams, NeTxParams, PipelineParams, get_combined_args
from diff_ntm_rasterization import RenderFlags
from ntm_renderer import render
from scene import Scene
from scene.ntmesh_model import NTMeshModel
from utils.general_utils import safe_state
from utils.render_utils import create_videos, generate_path, generate_zoom_trajectory


RENDER_MODE_MAP = {
    "combined": RenderFlags.VisualizeBaseAndTexture,
    "base_only": RenderFlags.VisualizeBase,
}


def resolve_checkpoint(model_path: str, iteration: int) -> tuple[int, str]:
    """Resolve an existing checkpoint without allowing scene initialization."""
    point_cloud_dir = os.path.join(model_path, "point_cloud")
    if iteration == -1:
        try:
            checkpoint_iterations = [
                int(name.removeprefix("iteration_"))
                for name in os.listdir(point_cloud_dir)
                if name.startswith("iteration_")
                and name.removeprefix("iteration_").isdigit()
                and os.path.isfile(
                    os.path.join(point_cloud_dir, name, "point_cloud_state_dict.pt")
                )
            ]
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Checkpoint directory does not exist: {point_cloud_dir}"
            ) from exc
        if not checkpoint_iterations:
            raise FileNotFoundError(
                f"No iteration_*/point_cloud_state_dict.pt checkpoint found in {point_cloud_dir}"
            )
        iteration = max(checkpoint_iterations)
    elif iteration <= 0:
        raise ValueError("--iteration must be -1 (latest checkpoint) or a positive integer.")

    checkpoint_path = os.path.join(
        point_cloud_dir,
        f"iteration_{iteration}",
        "point_cloud_state_dict.pt",
    )
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    return iteration, checkpoint_path


def output_video_parts(save_as: str) -> tuple[str, str]:
    output_path = os.path.abspath(save_as)
    if output_path.lower().endswith(".mp4"):
        output_path = output_path[:-4]
    output_name = os.path.basename(output_path)
    if not output_name:
        raise ValueError("--save_as must include a video filename.")
    return os.path.dirname(output_path), output_name


def main():
    parser = ArgumentParser(
        description="Render an MP4 camera trajectory from an existing NTM checkpoint."
    )
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    neural_texture = NeTxParams(parser)
    parser.add_argument(
        "--iteration",
        default=-1,
        type=int,
        help="Checkpoint iteration; -1 selects the latest existing checkpoint.",
    )
    parser.add_argument("--save_as", default="output_video", type=str)
    parser.add_argument("--num_frames", default=1200, type=int)
    parser.add_argument("--fps", default=30.0, type=float)
    parser.add_argument(
        "--trajectory",
        default="ellipse",
        choices=["ellipse", "zoom"],
    )
    parser.add_argument("--zoom_start", default=0, type=int)
    parser.add_argument("--zoom_duration", default=120, type=int)
    parser.add_argument("--zoom_intensity", default=2.0, type=float)
    parser.add_argument(
        "--render_mode",
        default=None,
        choices=["combined", "base_only"],
        help="Defaults to the checkpoint configuration, or combined when unspecified.",
    )
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)

    if args.num_frames <= 0:
        raise ValueError("--num_frames must be positive.")
    if args.fps <= 0:
        raise ValueError("--fps must be positive.")
    if args.trajectory == "zoom":
        if args.zoom_start < 0:
            raise ValueError("--zoom_start must be non-negative.")
        if args.zoom_duration <= 0:
            raise ValueError("--zoom_duration must be positive.")
        if args.zoom_intensity <= 0:
            raise ValueError("--zoom_intensity must be positive.")

    dataset = model.extract(args)
    pipe = pipeline.extract(args)
    neural_texture_settings = neural_texture.extract(args)
    checkpoint_iteration, checkpoint_path = resolve_checkpoint(
        dataset.model_path, args.iteration
    )

    render_mode = getattr(args, "render_mode", None) or "combined"
    render_flag = RENDER_MODE_MAP[render_mode]
    show_texture = (render_flag & RenderFlags.VisualizeTexture) != 0

    safe_state(args.quiet)
    print(f"Loading checkpoint only: {checkpoint_path}")
    triangles = NTMeshModel(
        dataset.sh_degree,
        dataset.texture_sh_degree,
        neural_texture_settings,
        enable_neural_texture=show_texture,
    )
    triangles.scaling = 4
    scene = Scene(
        args=dataset,
        triangles=triangles,
        init_opacity=None,
        set_sigma=None,
        load_iteration=checkpoint_iteration,
        shuffle=False,
    )

    if show_texture and not triangles.neural_texture_enabled:
        print(
            "Checkpoint has no enabled neural texture; rendering its base appearance only."
        )

    train_cameras = scene.getTrainCameras()
    if not train_cameras:
        raise RuntimeError("Cannot generate a trajectory without training cameras.")
    if args.trajectory == "zoom":
        camera_trajectory = generate_zoom_trajectory(
            train_cameras,
            n_frames=args.num_frames,
            zoom_start=args.zoom_start,
            zoom_duration=args.zoom_duration,
            zoom_intensity=args.zoom_intensity,
        )
    else:
        camera_trajectory = generate_path(
            train_cameras,
            n_frames=args.num_frames,
        )

    background_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(
        background_color,
        dtype=torch.float32,
        device="cuda",
    )
    trajectory_dir = os.path.join(dataset.model_path, "traj")
    render_dir = os.path.join(trajectory_dir, "renders")
    os.makedirs(render_dir, exist_ok=True)

    with torch.no_grad():
        for index, view in enumerate(
            tqdm(camera_trajectory, desc="Rendering video frames")
        ):
            render_package = render(
                view,
                triangles,
                pipe,
                background,
                render_flag=render_flag,
                render_aux=False,
            )
            torchvision.utils.save_image(
                render_package["render"],
                os.path.join(render_dir, f"{index:05d}.png"),
            )

    video_dir, video_name = output_video_parts(args.save_as)
    video_path = create_videos(
        video_dir,
        trajectory_dir,
        video_name,
        num_frames=args.num_frames,
        fps=args.fps,
        file_suffix="",
    )
    print(f"Video saved as {video_path}")


if __name__ == "__main__":
    main()
