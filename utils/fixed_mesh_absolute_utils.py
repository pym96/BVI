import hashlib
from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from utils.general_utils import get_expon_lr_func


FROZEN_MESH_TENSORS = (
    "vertices",
    "_triangle_indices",
    "vertex_weight",
    "_sigma",
)

FROZEN_PARAMETER_TENSORS = (
    "vertices",
    "vertex_weight",
    "_sigma",
    "_features_dc",
    "_features_rest",
)


@dataclass(frozen=True)
class FrozenMeshSnapshot:
    digests: Dict[str, str]
    shapes: Dict[str, Tuple[int, ...]]


def compose_absolute_image(render_pkg, output_size):
    """Compose absolute neural color with the zero-color mesh visibility path."""
    full_resolution = render_pkg["out_no_texture"] + render_pkg["out_texture"]
    if full_resolution.shape[-2:] == tuple(output_size):
        return full_resolution
    return F.interpolate(
        full_resolution.unsqueeze(0),
        size=tuple(output_size),
        mode="area",
    ).squeeze(0)


def _tensor_digest(tensor):
    detached = tensor.detach().contiguous().cpu()
    digest = hashlib.sha256()
    digest.update(str(detached.dtype).encode("utf-8"))
    digest.update(str(tuple(detached.shape)).encode("utf-8"))
    digest.update(detached.numpy().tobytes(order="C"))
    return digest.hexdigest()


def snapshot_frozen_mesh(model):
    digests = {}
    shapes = {}
    for name in FROZEN_MESH_TENSORS:
        tensor = getattr(model, name)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Expected {name} to be a tensor, got {type(tensor)!r}")
        digests[name] = _tensor_digest(tensor)
        shapes[name] = tuple(tensor.shape)
    return FrozenMeshSnapshot(digests=digests, shapes=shapes)


def assert_frozen_mesh_unchanged(before, after):
    if before.shapes != after.shapes:
        raise RuntimeError(
            "Fixed-mesh invariant violated: tensor shapes changed "
            f"from {before.shapes} to {after.shapes}."
        )
    changed = [
        name
        for name, digest in before.digests.items()
        if after.digests.get(name) != digest
    ]
    if changed:
        raise RuntimeError(
            "Fixed-mesh invariant violated: tensor contents changed for "
            + ", ".join(changed)
        )


def freeze_mesh_and_disable_vertex_appearance(model):
    """Freeze all inherited mesh parameters and disable the vertex-SH base."""
    with torch.no_grad():
        model._features_dc.zero_()
        model._features_rest.zero_()
    model.active_sh_degree = 0

    frozen_parameters = []
    for name in FROZEN_PARAMETER_TENSORS:
        tensor = getattr(model, name)
        tensor.requires_grad_(False)
        frozen_parameters.append(tensor)

    return tuple(frozen_parameters)


def reset_neural_field(model):
    """Replace the loaded residual field with a fresh absolute-color field."""
    from scene.ntmesh_model import init_tcnn_mlp_weights

    expected_grid_shape = (
        model.hash_grid_settings.num_levels,
        model.hash_grid_settings.table_size,
        model.hash_grid_settings.num_features,
    )
    model.grid = nn.Parameter(
        0.01 * torch.ones(expected_grid_shape, dtype=torch.float32, device="cuda")
    )
    model.weights = nn.Parameter(init_tcnn_mlp_weights(model.mlp_settings))
    model.biases = nn.Parameter(
        torch.zeros(
            model.mlp_settings.num_layers * model.mlp_settings.hidden_dim
            + model.mlp_settings.output_dim,
            dtype=torch.float32,
            device="cuda",
        )
    )
    model.neural_texture_enabled = True
    model.active_texture_sh_degree = 0


def build_field_only_optimizer(model, optimization_args):
    optimizer = torch.optim.Adam(
        [
            {
                "params": [model.grid],
                "lr": optimization_args.lr_grid_init,
                "name": "hash_grid",
            },
            {
                "params": [model.weights, model.biases],
                "lr": optimization_args.lr_mlp_init,
                "name": "mlp",
            },
        ],
        lr=0.0,
        eps=1e-15,
    )
    grid_scheduler = get_expon_lr_func(
        lr_init=optimization_args.lr_grid_init,
        lr_final=optimization_args.lr_grid_final,
        lr_delay_mult=optimization_args.lr_grid_delay_mult,
        max_steps=optimization_args.lr_grid_max_steps,
    )
    mlp_scheduler = get_expon_lr_func(
        lr_init=optimization_args.lr_mlp_init,
        lr_final=optimization_args.lr_mlp_final,
        lr_delay_mult=optimization_args.lr_mlp_delay_mult,
        max_steps=optimization_args.lr_mlp_max_steps,
    )
    return optimizer, grid_scheduler, mlp_scheduler


def update_field_learning_rates(optimizer, iteration, grid_scheduler, mlp_scheduler):
    for group in optimizer.param_groups:
        if group["name"] == "hash_grid":
            group["lr"] = grid_scheduler(iteration)
        elif group["name"] == "mlp":
            group["lr"] = mlp_scheduler(iteration)


def assert_no_frozen_gradients(parameters: Iterable[torch.Tensor]):
    offenders = [
        index
        for index, parameter in enumerate(parameters)
        if parameter.grad is not None
    ]
    if offenders:
        raise RuntimeError(
            "Fixed-mesh invariant violated: frozen parameters received gradients "
            f"at indices {offenders}."
        )
