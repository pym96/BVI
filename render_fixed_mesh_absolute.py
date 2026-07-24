import os
import sys
import time
from argparse import ArgumentParser
from os import makedirs

import torch
import torchvision
from tqdm import tqdm

from arguments import ModelParams, NeTxParams, PipelineParams, get_combined_args
from ntm_renderer import render
from scene import NTMeshModel, Scene
from utils.fixed_mesh_absolute_utils import compose_absolute_image
from utils.general_utils import safe_state


def render_set(
    model_path,
    name,
    iteration,
    views,
    model,
    pipeline,
    background,
    render_tag,
):
    from diff_ntm_rasterization import RenderFlags

    method_name = f"ours_{iteration}"
    if render_tag:
        method_name = f"{method_name}_{render_tag}"
    method_path = os.path.join(model_path, name, method_name)
    render_path = os.path.join(method_path, "renders")
    ground_truth_path = os.path.join(method_path, "gt")
    makedirs(render_path, exist_ok=True)
    makedirs(ground_truth_path, exist_ok=True)

    elapsed_seconds = []
    zero_vertex_color = torch.zeros(
        (model.get_vertices.shape[0], 3),
        dtype=torch.float32,
        device="cuda",
    )
    for index, view in enumerate(tqdm(views, desc=f"Rendering {name}")):
        torch.cuda.synchronize()
        start = time.perf_counter()
        render_pkg = render(
            view,
            model,
            pipeline,
            background,
            override_color=zero_vertex_color,
            render_flag=RenderFlags.VisualizeBaseAndTexture,
            render_aux=False,
        )
        absolute_image = compose_absolute_image(
            render_pkg,
            view.original_image.shape[-2:],
        )
        torch.cuda.synchronize()
        elapsed_seconds.append(time.perf_counter() - start)

        torchvision.utils.save_image(
            absolute_image,
            os.path.join(render_path, f"{index:05d}.png"),
        )
        torchvision.utils.save_image(
            view.original_image[:3, :, :],
            os.path.join(ground_truth_path, f"{index:05d}.png"),
        )

    summary_path = os.path.join(method_path, "render_time_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as handle:
        total = sum(elapsed_seconds)
        count = len(elapsed_seconds)
        handle.write("mode=fixed_mesh_absolute\n")
        handle.write(f"rendered_views={count}\n")
        handle.write(f"total_seconds={total:.6f}\n")
        handle.write(f"average_seconds={total / count if count else 0.0:.6f}\n")
        handle.write(f"fps={count / total if total > 0 else 0.0:.6f}\n")


def render_sets(dataset, iteration, pipeline, neural_texture_args, skip_train, skip_test, render_tag):
    with torch.no_grad():
        model = NTMeshModel(
            dataset.sh_degree,
            dataset.texture_sh_degree,
            neural_texture_args,
            enable_neural_texture=True,
        )
        model.scaling = 4
        scene = Scene(
            dataset,
            model,
            init_opacity=None,
            set_sigma=None,
            load_iteration=iteration,
            shuffle=False,
        )
        background_values = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(
            background_values,
            dtype=torch.float32,
            device="cuda",
        )

        if not skip_train:
            render_set(
                dataset.model_path,
                "train",
                scene.loaded_iter,
                scene.getTrainCameras(),
                model,
                pipeline,
                background,
                render_tag,
            )
        if not skip_test:
            render_set(
                dataset.model_path,
                "test",
                scene.loaded_iter,
                scene.getTestCameras(),
                model,
                pipeline,
                background,
                render_tag,
            )


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Render a fixed-mesh absolute neural appearance checkpoint."
    )
    model_params = ModelParams(parser, sentinel=True)
    pipeline_params = PipelineParams(parser)
    neural_texture_params = NeTxParams(parser, sentinel=True)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--render_tag",
        type=str,
        default="fixed_mesh_absolute_r2",
    )

    args = get_combined_args(parser)
    safe_state(args.quiet)
    render_sets(
        model_params.extract(args),
        args.iteration,
        pipeline_params.extract(args),
        neural_texture_params.extract(args),
        args.skip_train,
        args.skip_test,
        args.render_tag,
    )
