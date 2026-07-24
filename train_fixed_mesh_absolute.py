#
# Fixed-mesh absolute neural appearance control for BVI.
#
# This entry point intentionally does not reuse MeshSplatting's structural
# optimization loop. It loads a completed combined checkpoint, freezes its
# geometry/topology/opacity, disables vertex-SH appearance, and optimizes only
# a freshly initialized neural field for absolute color.
#

import json
import os
import sys
import time
import uuid
from argparse import ArgumentParser, Namespace
from copy import copy
from random import randint

import torch
from tqdm import tqdm

from arguments import (
    ModelParams,
    NeTxParams,
    OptimizationParams,
    PipelineParams,
    update_indoor,
)
from ntm_renderer import render
from scene import NTMeshModel, Scene
from utils.fixed_mesh_absolute_utils import (
    assert_frozen_mesh_unchanged,
    assert_no_frozen_gradients,
    build_field_only_optimizer,
    compose_absolute_image,
    freeze_mesh_and_disable_vertex_appearance,
    reset_neural_field,
    snapshot_frozen_mesh,
    update_field_learning_rates,
)
from utils.general_utils import safe_state
from utils.loss_utils import l1_loss, ssim

try:
    from fused_ssim import fused_ssim

    FUSED_SSIM_AVAILABLE = True
except ImportError:
    FUSED_SSIM_AVAILABLE = False

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def prepare_output(args):
    if not args.model_path:
        unique_string = os.getenv("OAR_JOB_ID", str(uuid.uuid4()))
        args.model_path = os.path.join("./output", unique_string[:10])

    output_path = os.path.abspath(args.model_path)
    source_path = os.path.abspath(args.source_model_path)
    if output_path == source_path:
        raise ValueError("Output model path must differ from --source_model_path.")

    final_checkpoint = os.path.join(
        output_path,
        "point_cloud",
        f"iteration_{args.iterations}",
        "point_cloud_state_dict.pt",
    )
    if os.path.exists(final_checkpoint):
        raise FileExistsError(
            f"Refusing to overwrite existing fixed-mesh result: {final_checkpoint}"
        )

    args.model_path = output_path
    os.makedirs(output_path, exist_ok=True)
    with open(os.path.join(output_path, "cfg_args"), "w", encoding="utf-8") as handle:
        handle.write(str(Namespace(**vars(args))))

    writer = SummaryWriter(output_path) if TENSORBOARD_FOUND else None
    return output_path, writer


def save_metadata(
    output_path,
    source_model_path,
    source_iteration,
    snapshot,
    iterations,
):
    metadata = {
        "mode": "fixed_mesh_absolute",
        "source_model_path": os.path.abspath(source_model_path),
        "source_iteration": int(source_iteration),
        "iterations": int(iterations),
        "frozen_mesh_shapes": {
            name: list(shape) for name, shape in snapshot.shapes.items()
        },
        "frozen_mesh_sha256": snapshot.digests,
        "vertex_sh_base_enabled": False,
        "structural_optimization_enabled": False,
        "neural_field_reinitialized": True,
    }
    with open(
        os.path.join(output_path, "fixed_mesh_absolute_metadata.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(metadata, handle, indent=2)


def train_fixed_mesh_absolute(
    dataset,
    optimization_args,
    pipeline,
    neural_texture_args,
    source_model_path,
    source_iteration,
    save_iterations,
    scene_name,
    tensorboard_writer,
):
    from diff_ntm_rasterization import RenderFlags

    source_dataset = copy(dataset)
    source_dataset.model_path = os.path.abspath(source_model_path)

    model = NTMeshModel(
        dataset.sh_degree,
        dataset.texture_sh_degree,
        neural_texture_args,
        enable_neural_texture=True,
    )
    model.scaling = 1
    scene = Scene(
        source_dataset,
        model,
        optimization_args.set_weight,
        optimization_args.set_sigma,
        load_iteration=source_iteration,
    )
    if scene.loaded_iter is None:
        raise RuntimeError("The fixed-mesh control requires a completed checkpoint.")

    scene.model_path = dataset.model_path
    initial_snapshot = snapshot_frozen_mesh(model)
    frozen_parameters = freeze_mesh_and_disable_vertex_appearance(model)
    reset_neural_field(model)
    torch.cuda.empty_cache()

    optimizer, grid_scheduler, mlp_scheduler = build_field_only_optimizer(
        model,
        optimization_args,
    )

    background_values = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(
        background_values,
        dtype=torch.float32,
        device="cuda",
    )
    zero_vertex_color = torch.zeros(
        (model.get_vertices.shape[0], 3),
        dtype=torch.float32,
        device="cuda",
    )
    cameras = scene.getTrainCameras().copy()
    progress = tqdm(
        range(1, optimization_args.iterations + 1),
        desc=f"Fixed-mesh absolute ({scene_name})",
    )
    exponential_moving_loss = 0.0
    training_start = time.perf_counter()

    for iteration in progress:
        if not cameras:
            cameras = scene.getTrainCameras().copy()
        camera = cameras.pop(randint(0, len(cameras) - 1))

        update_field_learning_rates(
            optimizer,
            iteration,
            grid_scheduler,
            mlp_scheduler,
        )
        if (
            optimization_args.texture_sh_unlock_steps > 0
            and iteration % optimization_args.texture_sh_unlock_steps == 0
        ):
            model.oneupTextureSHdegree()

        optimizer.zero_grad(set_to_none=True)
        render_pkg = render(
            camera,
            model,
            pipeline,
            background,
            override_color=zero_vertex_color,
            # Vertex SH is zeroed above, so the normal combined path now
            # supplies visibility/background but no learned base appearance.
            render_flag=RenderFlags.VisualizeBaseAndTexture,
            render_aux=False,
        )
        ground_truth = camera.original_image.cuda()
        absolute_image = compose_absolute_image(
            render_pkg,
            ground_truth.shape[-2:],
        )

        l1_value = l1_loss(absolute_image, ground_truth)
        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(
                absolute_image.unsqueeze(0),
                ground_truth.unsqueeze(0),
            )
        else:
            ssim_value = ssim(absolute_image, ground_truth)
        image_loss = (
            (1.0 - optimization_args.lambda_dssim) * l1_value
            + optimization_args.lambda_dssim * (1.0 - ssim_value)
        )

        grid_scales = (
            model.hash_grid_settings.scale_min
            * torch.pow(
                model.hash_grid_settings.scale_factor,
                torch.arange(
                    model.hash_grid_settings.num_levels,
                    device="cuda",
                    dtype=torch.float32,
                ),
            )
        )
        grid_loss = optimization_args.lambda_grid * torch.sum(
            model.grid**2 / grid_scales[:, None, None] ** 3
        )
        total_loss = image_loss + grid_loss
        if not torch.all(torch.isfinite(total_loss)).item():
            raise FloatingPointError(
                f"Non-finite fixed-mesh absolute loss at iteration {iteration}."
            )

        total_loss.backward()
        assert_no_frozen_gradients(frozen_parameters)
        optimizer.step()

        loss_value = float(total_loss.detach())
        exponential_moving_loss = (
            0.4 * loss_value + 0.6 * exponential_moving_loss
        )
        if iteration % 10 == 0:
            progress.set_postfix(loss=f"{exponential_moving_loss:.5f}")
        if tensorboard_writer is not None:
            tensorboard_writer.add_scalar("train/image_loss", image_loss.item(), iteration)
            tensorboard_writer.add_scalar("train/grid_loss", grid_loss.item(), iteration)
            tensorboard_writer.add_scalar("train/total_loss", loss_value, iteration)

        if iteration in save_iterations:
            current_snapshot = snapshot_frozen_mesh(model)
            assert_frozen_mesh_unchanged(initial_snapshot, current_snapshot)
            scene.save(iteration)

    total_seconds = time.perf_counter() - training_start
    final_snapshot = snapshot_frozen_mesh(model)
    assert_frozen_mesh_unchanged(initial_snapshot, final_snapshot)
    if optimization_args.iterations not in save_iterations:
        scene.save(optimization_args.iterations)

    summary_path = os.path.join(dataset.model_path, "training_time_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write(
            "[train_fixed_mesh_absolute.py] "
            f"total_wall_seconds={total_seconds:.6f}\n"
        )
        handle.write(
            f"avg_wall_seconds_per_iter="
            f"{total_seconds / optimization_args.iterations:.6f}\n"
        )
        handle.write(f"executed_iterations={optimization_args.iterations}\n")
        handle.write("frozen_mesh_invariant=passed\n")

    save_metadata(
        dataset.model_path,
        source_model_path,
        scene.loaded_iter,
        final_snapshot,
        optimization_args.iterations,
    )
    return scene.loaded_iter


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Train an absolute neural appearance field on a frozen BVI mesh."
    )
    model_params = ModelParams(parser)
    optimization_params = OptimizationParams(parser)
    pipeline_params = PipelineParams(parser)
    neural_texture_params = NeTxParams(parser)
    parser.add_argument("--source_model_path", required=True, type=str)
    parser.add_argument("--source_iteration", default=-1, type=int)
    parser.add_argument(
        "--save_iterations",
        nargs="+",
        type=int,
        default=[7_000, 30_000],
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--scene_name", default="scene", type=str)
    parser.add_argument("--indoor", action="store_true", default=False)

    cli_args = parser.parse_args(sys.argv[1:])
    cli_args.source_model_path = os.path.abspath(cli_args.source_model_path)
    cli_args.save_iterations = sorted(
        set(cli_args.save_iterations + [cli_args.iterations])
    )
    output_path, writer = prepare_output(cli_args)
    cli_args.model_path = output_path

    safe_state(cli_args.quiet)
    dataset_args = model_params.extract(cli_args)
    dataset_args.model_path = output_path
    optimization_args = optimization_params.extract(cli_args)
    if cli_args.indoor:
        optimization_args = update_indoor(optimization_args)
    pipeline_args = pipeline_params.extract(cli_args)
    neural_texture_args = neural_texture_params.extract(cli_args)

    print(f"Output folder: {output_path}")
    print(f"Frozen source: {cli_args.source_model_path}")
    print("Structural optimization: disabled")
    print("Vertex-SH appearance: disabled")
    print("Neural appearance target: absolute RGB")

    train_fixed_mesh_absolute(
        dataset_args,
        optimization_args,
        pipeline_args,
        neural_texture_args,
        cli_args.source_model_path,
        cli_args.source_iteration,
        cli_args.save_iterations,
        cli_args.scene_name,
        writer,
    )
    if writer is not None:
        writer.close()
    print("Fixed-mesh absolute training complete.")
