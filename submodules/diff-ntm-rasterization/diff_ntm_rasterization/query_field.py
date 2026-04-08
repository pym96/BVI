#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from typing import Callable, Optional, NamedTuple, Tuple, Any
import torch.nn as nn
import torch
from .utils import _make_lazy_cuda_func, cpu_deep_copy_tuple
import tinycudann as tcnn

def neural_texture(
    masks,
    inputs3d,
    thresholds,

    grid,

    bool_settings,
    hash_grid_settings,
):
    return _QueryGrid.apply(
        masks,
        inputs3d,
        thresholds,
        grid,
        bool_settings,
        hash_grid_settings,
    )

class _QueryGrid(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        masks,
        inputs3d,
        thresholds,
        grid,
        bool_settings,
        hash_grid_settings,
    ):
        num_queries = inputs3d.shape[0]

        assert inputs3d.shape == (num_queries, 3), inputs3d.shape
        assert grid.shape == (hash_grid_settings.num_levels, hash_grid_settings.table_size, hash_grid_settings.num_features), grid.shape

        # Restructure arguments the way that the C++ lib expects them
        args = (
            masks,
            inputs3d,
            thresholds,
            hash_grid_settings.num_levels,
            hash_grid_settings.table_size,
            hash_grid_settings.num_features,
            hash_grid_settings.prime0,
            hash_grid_settings.prime1,
            hash_grid_settings.prime2,
            hash_grid_settings.scale_min,
            hash_grid_settings.scale_factor,
            grid,
            bool_settings,
        )
                    
        # Invoke C++/CUDA rasterizer
        intermediate_outputs = _make_lazy_cuda_func("neural_texture")(*args)
    
        # Keep relevant tensors for backward
        ctx.bool_settings = bool_settings
        ctx.hash_grid_settings = hash_grid_settings

        ctx.save_for_backward(
            masks,
            inputs3d,
            thresholds,

            grid,
        )
        # Important! if we return fp16 here, autograd will convert the grad_intermediate_outputs to fp16, leading to underflow
        intermediate_outputs = intermediate_outputs.to(torch.float32)
        return intermediate_outputs

    @staticmethod
    def backward(ctx, grad_intermediate_outputs):

        # Restore necessary values from context
        bool_settings = ctx.bool_settings
        hash_grid_settings = ctx.hash_grid_settings
        (
            masks,
            inputs3d,
            thresholds,

            grid,
        ) = ctx.saved_tensors

        default_loss_scale = 128 # Same loss scale as in TCNN
        grad_intermediate_outputs = grad_intermediate_outputs * default_loss_scale
        grad_intermediate_outputs = grad_intermediate_outputs.to(torch.float16)
        # Restructure args as C++ method expects them
        args = (
                masks,
                inputs3d,
                thresholds,
                hash_grid_settings.num_levels,
                hash_grid_settings.table_size,
                hash_grid_settings.num_features,
                hash_grid_settings.prime0,
                hash_grid_settings.prime1,
                hash_grid_settings.prime2,
                hash_grid_settings.scale_min,
                hash_grid_settings.scale_factor,
                grid,
                bool_settings,
                grad_intermediate_outputs.contiguous(),
            )

        # Compute gradients for relevant tensors by invoking backward method
        outputs = _make_lazy_cuda_func("neural_texture_backward")(*args)
        (
            grad_inputs3d,
            grad_grid,
        ) = outputs

        grad_inputs3d = grad_inputs3d * (1/default_loss_scale)
        grad_grid = grad_grid * (1/default_loss_scale)

        grads = (
            None, # masks
            grad_inputs3d, # inputs3d
            None, # thresholds
            grad_grid, # grid
            None, # bool_settings
            None, # hash_grid_settings
        )

        return grads

class NexelHashGrid(nn.Module):
    def __init__(self, bool_settings, hash_grid_settings):
        super().__init__()
        self.bool_settings = bool_settings
        self.hash_grid_settings = hash_grid_settings

    def forward(
        self,
        masks,
        inputs3d,
        thresholds,

        grid,
    ):
        
        bool_settings = self.bool_settings
        hash_grid_settings = self.hash_grid_settings

        intermediate_outputs = neural_texture(
            masks.contiguous(),
            inputs3d.contiguous(),
            thresholds.contiguous(),

            grid.contiguous(),

            bool_settings,
            hash_grid_settings,
        )
        return intermediate_outputs    

def _torch_precision(tcnn_precision):
	if tcnn_precision == tcnn.modules._C.Precision.Fp16:
		return torch.half
	elif tcnn_precision == tcnn.modules._C.Precision.Fp32:
		return torch.float
	else:
		raise ValueError(f"Unknown precision {tcnn_precision}")

def TCNNWrapper(x, weights, mlp_settings):
    if not x.is_cuda:
        warnings.warn("input must be a CUDA tensor, but isn't. This indicates suboptimal performance.")
        x = x.cuda()
    
    x = x + mlp_settings.input_bias

    network_config = {
        "otype": "FullyFusedMLP",
        "activation": "ReLU",
        "output_activation": "None",
        "n_neurons": mlp_settings.hidden_dim,
        "n_hidden_layers": mlp_settings.num_layers,
    }

    native_tcnn_module = tcnn.modules._C.create_network(
        mlp_settings.input_dim, mlp_settings.output_dim, network_config)
    batch_size = x.shape[0]
    
    chunk_size = 8192  # 2^14

    loss_scale = tcnn.modules._C.default_loss_scale(native_tcnn_module.param_precision())
    tcnn_weights = weights.to(_torch_precision(native_tcnn_module.param_precision())).contiguous()
    batch_size_granularity = int(tcnn.modules._C.batch_size_granularity())
    
    if batch_size <= chunk_size:
        padded_batch_size = (batch_size + batch_size_granularity-1) // batch_size_granularity * batch_size_granularity
        x_padded = x if batch_size == padded_batch_size else torch.nn.functional.pad(x, [0, 0, 0, padded_batch_size - batch_size])
        output = tcnn.modules._module_function.apply(
            native_tcnn_module,
            x_padded.to(torch.float).contiguous(),
            tcnn_weights,
            loss_scale,
        )
        return output[:batch_size, :mlp_settings.output_dim]
    else:
        outputs = []
        for i in range(0, batch_size, chunk_size):
            chunk = x[i:i+chunk_size]
            c_batch_size = chunk.shape[0]
            padded_batch_size = (c_batch_size + batch_size_granularity-1) // batch_size_granularity * batch_size_granularity
            x_padded = chunk if c_batch_size == padded_batch_size else torch.nn.functional.pad(chunk, [0, 0, 0, padded_batch_size - c_batch_size])
            out = tcnn.modules._module_function.apply(
                native_tcnn_module,
                x_padded.to(torch.float).contiguous(),
                tcnn_weights,
                loss_scale,
            )
            outputs.append(out[:c_batch_size, :mlp_settings.output_dim])
        
        return torch.cat(outputs, dim=0)

class NTMeshField(nn.Module):
    def __init__(self, bool_settings, hash_grid_settings, mlp_settings):
        super().__init__()
        self.bool_settings = bool_settings
        self.hash_grid_settings = hash_grid_settings
        self.mlp_settings = mlp_settings

    def forward(
        self,
        masks,
        inputs3d,
        thresholds,

        grid,

        weights,
        biases,
    ):
        verbose = (self.bool_settings & (1<<30)) != 0

        bool_settings = self.bool_settings
        hash_grid_settings = self.hash_grid_settings
        mlp_settings = self.mlp_settings

        # Using custom hash grid implementation
        intermediate_outputs = neural_texture(
            masks.contiguous(),
            inputs3d.contiguous(),
            thresholds.contiguous(),

            grid.to(dtype=torch.float16).contiguous(),

            bool_settings,
            hash_grid_settings,
        )
        
        outputs = TCNNWrapper(intermediate_outputs, weights, mlp_settings)
        outputs = outputs.to(torch.float32)

        return outputs