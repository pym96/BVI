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
from .utils import _make_lazy_cuda_func

def spherical_harmonics(
    dirs,
    coeffs,
    degree,
    max_coeffs,
):
    return _SphericalHarmonics.apply(
        dirs.contiguous(),
        coeffs.contiguous(),
        degree,
        max_coeffs,
    )

class _SphericalHarmonics(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        dirs,
        coeffs,
        degree,
        max_coeffs,
    ):
        args = (
            dirs,
            coeffs,
            degree,
            max_coeffs,
        )
        # Invoke C++/CUDA rasterizer
        outputs = _make_lazy_cuda_func("spherical_harmonics")(*args)

        # Keep relevant tensors for backward
        ctx.degree = degree
        ctx.max_coeffs = max_coeffs

        ctx.save_for_backward(
            dirs,
            coeffs,
        )
        return outputs

    @staticmethod
    def backward(ctx, grad_outputs):
        # Restore necessary values from context
        degree = ctx.degree
        max_coeffs = ctx.max_coeffs
        (
            dirs,
            coeffs,
        ) = ctx.saved_tensors

        # Restructure args as C++ method expects them
        args = (
            dirs,
            coeffs,
            degree,
            max_coeffs,
            grad_outputs.contiguous(),
        )

        # Compute gradients for relevant tensors by invoking backward method
        grad_coeffs = _make_lazy_cuda_func("spherical_harmonics_backward")(*args)
        return (
            None,
            grad_coeffs,
            None,
            None,
        )