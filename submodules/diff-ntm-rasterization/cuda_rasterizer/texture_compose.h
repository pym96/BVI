#pragma once
#include <torch/extension.h>

namespace texture_compose {

torch::Tensor SparseSeparableComposeCUDA(
    const torch::Tensor& texture_ids,
    const torch::Tensor& texture_weights,
    const torch::Tensor& texture_barys,
    const torch::Tensor& triangle_to_unique,
    const torch::Tensor& coeffs,
    const torch::Tensor& vertices,
    const torch::Tensor& triangles_indices,
    const torch::Tensor& campos,
    const int spatial_basis_count,
    const int residual_sh_degree);

torch::Tensor SparseSeparableComposeBackwardCUDA(
    const torch::Tensor& texture_ids,
    const torch::Tensor& texture_weights,
    const torch::Tensor& texture_barys,
    const torch::Tensor& triangle_to_unique,
    const torch::Tensor& coeffs,
    const torch::Tensor& vertices,
    const torch::Tensor& triangles_indices,
    const torch::Tensor& campos,
    const int spatial_basis_count,
    const int residual_sh_degree,
    const torch::Tensor& dL_dout_texture);

}
