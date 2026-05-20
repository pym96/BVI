#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include "texture_compose.h"
#include "../include/auxiliary.h"
#include "../include/sh.h"

namespace texture_compose {

namespace cg = cooperative_groups;

constexpr int BLOCK_SIZE_COMPOSE = 256;
constexpr float PI_F = 3.14159265358979323846f;

__forceinline__ __device__ float sh_basis_value(const int l, const int degree, const float x, const float y, const float z)
{
    if (l == 0)
        return SH_C0;
    if (degree > 0) {
        if (l == 1)
            return -SH_C1 * y;
        if (l == 2)
            return SH_C1 * z;
        if (l == 3)
            return -SH_C1 * x;
    }
    if (degree > 1) {
        const float xx = x * x;
        const float yy = y * y;
        const float zz = z * z;
        const float xy = x * y;
        const float yz = y * z;
        const float xz = x * z;
        if (l == 4)
            return SH_C2[0] * xy;
        if (l == 5)
            return SH_C2[1] * yz;
        if (l == 6)
            return SH_C2[2] * (2.0f * zz - xx - yy);
        if (l == 7)
            return SH_C2[3] * xz;
        if (l == 8)
            return SH_C2[4] * (xx - yy);
    }
    if (degree > 2) {
        const float xx = x * x;
        const float yy = y * y;
        const float zz = z * z;
        const float xy = x * y;
        const float yz = y * z;
        const float xz = x * z;
        if (l == 9)
            return SH_C3[0] * y * (3.0f * xx - yy);
        if (l == 10)
            return SH_C3[1] * xy * z;
        if (l == 11)
            return SH_C3[2] * y * (4.0f * zz - xx - yy);
        if (l == 12)
            return SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
        if (l == 13)
            return SH_C3[4] * x * (4.0f * zz - xx - yy);
        if (l == 14)
            return SH_C3[5] * z * (xx - yy);
        if (l == 15)
            return SH_C3[6] * x * (xx - 3.0f * yy);
    }
    return 0.0f;
}

__forceinline__ __device__ float local_spatial_basis_value(const int k, const float b0, const float b1, const float b2)
{
    if (k == 0)
        return 1.0f;

    const int carrier_idx = k - 1;
    const float frequency = floorf(static_cast<float>(carrier_idx) / 3.0f) + 1.0f;
    const float orientation = static_cast<float>(carrier_idx % 3) * (PI_F / 3.0f);
    const float u = b1 - (1.0f / 3.0f);
    const float v = b2 - (1.0f / 3.0f);
    const float projected = u * cosf(orientation) + v * sinf(orientation);
    return sinf((2.0f * PI_F) * frequency * projected);
}

__forceinline__ __device__ int coeff_offset(
    const int unique_id,
    const int anchor,
    const int spatial_idx,
    const int angular_idx,
    const int channel,
    const int spatial_basis_count,
    const int angular_coeff_count)
{
    return (((unique_id * 4 + anchor) * spatial_basis_count + spatial_idx) * angular_coeff_count + angular_idx) * 3 + channel;
}

__global__ void sparse_separable_compose_forward_kernel(
    const int H,
    const int W,
    const int texture_limit,
    const int spatial_basis_count,
    const int residual_sh_degree,
    const int angular_coeff_count,
    const int* __restrict__ texture_ids,
    const float* __restrict__ texture_weights,
    const float* __restrict__ texture_barys,
    const int* __restrict__ triangle_to_unique,
    const float* __restrict__ coeffs,
    const float* __restrict__ vertices,
    const int* __restrict__ triangles_indices,
    const float* __restrict__ campos,
    float* __restrict__ out_texture)
{
    const int pix_id = cg::this_grid().thread_rank();
    const int num_pixels = H * W;
    if (pix_id >= num_pixels)
        return;

    float out_rgb[3] = {0.0f, 0.0f, 0.0f};

    for (int slot = 0; slot < texture_limit; ++slot) {
        const int flat_idx = slot * num_pixels + pix_id;
        const int tri_id = texture_ids[flat_idx];
        const float weight = texture_weights[flat_idx];
        if (tri_id < 0 || weight <= 0.1f)
            continue;

        const int unique_id = triangle_to_unique[tri_id];
        if (unique_id < 0)
            continue;

        float b0 = texture_barys[2 * flat_idx + 0];
        float b1 = texture_barys[2 * flat_idx + 1];
        b0 = fminf(fmaxf(b0, 0.0f), 1.0f);
        b1 = fminf(fmaxf(b1, 0.0f), 1.0f);
        const float b2 = fminf(fmaxf(1.0f - b0 - b1, 0.0f), 1.0f);
        const float bubble = fminf(fmaxf(27.0f * b0 * b1 * b2, 0.0f), 1.0f);
        const float anchor_weights[4] = {b0, b1, b2, bubble};

        const int tri_base = 3 * tri_id;
        const int v0_idx = triangles_indices[tri_base + 0];
        const int v1_idx = triangles_indices[tri_base + 1];
        const int v2_idx = triangles_indices[tri_base + 2];

        const float x = b0 * vertices[3 * v0_idx + 0] + b1 * vertices[3 * v1_idx + 0] + b2 * vertices[3 * v2_idx + 0];
        const float y = b0 * vertices[3 * v0_idx + 1] + b1 * vertices[3 * v1_idx + 1] + b2 * vertices[3 * v2_idx + 1];
        const float z = b0 * vertices[3 * v0_idx + 2] + b1 * vertices[3 * v1_idx + 2] + b2 * vertices[3 * v2_idx + 2];

        float dx = x - campos[0];
        float dy = y - campos[1];
        float dz = z - campos[2];
        const float inv_len = rsqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 1.0e-20f));
        dx *= inv_len;
        dy *= inv_len;
        dz *= inv_len;

        float slot_rgb[3] = {0.5f, 0.5f, 0.5f};
        for (int k = 0; k < spatial_basis_count; ++k) {
            const float spatial_basis = local_spatial_basis_value(k, b0, b1, b2);
            for (int l = 0; l < angular_coeff_count; ++l) {
                const float basis = spatial_basis * sh_basis_value(l, residual_sh_degree, dx, dy, dz);
                if (basis == 0.0f)
                    continue;

                for (int anchor = 0; anchor < 4; ++anchor) {
                    const float weighted_basis = basis * anchor_weights[anchor];
                    for (int ch = 0; ch < 3; ++ch) {
                        const int cidx = coeff_offset(unique_id, anchor, k, l, ch, spatial_basis_count, angular_coeff_count);
                        slot_rgb[ch] += weighted_basis * coeffs[cidx];
                    }
                }
            }
        }

        for (int ch = 0; ch < 3; ++ch)
            out_rgb[ch] += weight * slot_rgb[ch];
    }

    out_texture[pix_id] = out_rgb[0];
    out_texture[num_pixels + pix_id] = out_rgb[1];
    out_texture[2 * num_pixels + pix_id] = out_rgb[2];
}

__global__ void sparse_separable_compose_backward_kernel(
    const int H,
    const int W,
    const int texture_limit,
    const int spatial_basis_count,
    const int residual_sh_degree,
    const int angular_coeff_count,
    const int* __restrict__ texture_ids,
    const float* __restrict__ texture_weights,
    const float* __restrict__ texture_barys,
    const int* __restrict__ triangle_to_unique,
    const float* __restrict__ vertices,
    const int* __restrict__ triangles_indices,
    const float* __restrict__ campos,
    const float* __restrict__ dL_dout_texture,
    float* __restrict__ dL_dcoeffs)
{
    const int pix_id = cg::this_grid().thread_rank();
    const int num_pixels = H * W;
    if (pix_id >= num_pixels)
        return;

    const float grad_rgb[3] = {
        dL_dout_texture[pix_id],
        dL_dout_texture[num_pixels + pix_id],
        dL_dout_texture[2 * num_pixels + pix_id],
    };

    for (int slot = 0; slot < texture_limit; ++slot) {
        const int flat_idx = slot * num_pixels + pix_id;
        const int tri_id = texture_ids[flat_idx];
        const float weight = texture_weights[flat_idx];
        if (tri_id < 0 || weight <= 0.1f)
            continue;

        const int unique_id = triangle_to_unique[tri_id];
        if (unique_id < 0)
            continue;

        float b0 = texture_barys[2 * flat_idx + 0];
        float b1 = texture_barys[2 * flat_idx + 1];
        b0 = fminf(fmaxf(b0, 0.0f), 1.0f);
        b1 = fminf(fmaxf(b1, 0.0f), 1.0f);
        const float b2 = fminf(fmaxf(1.0f - b0 - b1, 0.0f), 1.0f);
        const float bubble = fminf(fmaxf(27.0f * b0 * b1 * b2, 0.0f), 1.0f);
        const float anchor_weights[4] = {b0, b1, b2, bubble};

        const int tri_base = 3 * tri_id;
        const int v0_idx = triangles_indices[tri_base + 0];
        const int v1_idx = triangles_indices[tri_base + 1];
        const int v2_idx = triangles_indices[tri_base + 2];

        const float x = b0 * vertices[3 * v0_idx + 0] + b1 * vertices[3 * v1_idx + 0] + b2 * vertices[3 * v2_idx + 0];
        const float y = b0 * vertices[3 * v0_idx + 1] + b1 * vertices[3 * v1_idx + 1] + b2 * vertices[3 * v2_idx + 1];
        const float z = b0 * vertices[3 * v0_idx + 2] + b1 * vertices[3 * v1_idx + 2] + b2 * vertices[3 * v2_idx + 2];

        float dx = x - campos[0];
        float dy = y - campos[1];
        float dz = z - campos[2];
        const float inv_len = rsqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 1.0e-20f));
        dx *= inv_len;
        dy *= inv_len;
        dz *= inv_len;

        for (int k = 0; k < spatial_basis_count; ++k) {
            const float spatial_basis = local_spatial_basis_value(k, b0, b1, b2);
            for (int l = 0; l < angular_coeff_count; ++l) {
                const float basis = spatial_basis * sh_basis_value(l, residual_sh_degree, dx, dy, dz) * weight;
                if (basis == 0.0f)
                    continue;

                for (int anchor = 0; anchor < 4; ++anchor) {
                    const float weighted_basis = basis * anchor_weights[anchor];
                    for (int ch = 0; ch < 3; ++ch) {
                        const int cidx = coeff_offset(unique_id, anchor, k, l, ch, spatial_basis_count, angular_coeff_count);
                        atomicAdd(dL_dcoeffs + cidx, weighted_basis * grad_rgb[ch]);
                    }
                }
            }
        }
    }
}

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
    const int residual_sh_degree)
{
    CHECK_INPUT(texture_ids);
    CHECK_INPUT(texture_weights);
    CHECK_INPUT(texture_barys);
    CHECK_INPUT(triangle_to_unique);
    CHECK_INPUT(coeffs);
    CHECK_INPUT(vertices);
    CHECK_INPUT(triangles_indices);
    CHECK_INPUT(campos);

    const int texture_limit = texture_ids.size(0);
    const int H = texture_ids.size(1);
    const int W = texture_ids.size(2);
    const int angular_coeff_count = (residual_sh_degree + 1) * (residual_sh_degree + 1);
    torch::Tensor out_texture = torch::zeros({3, H, W}, coeffs.options().dtype(torch::kFloat32));

    const int num_pixels = H * W;
    dim3 grid((num_pixels + BLOCK_SIZE_COMPOSE - 1) / BLOCK_SIZE_COMPOSE, 1, 1);
    dim3 block(BLOCK_SIZE_COMPOSE, 1, 1);

    sparse_separable_compose_forward_kernel<<<grid, block>>>(
        H,
        W,
        texture_limit,
        spatial_basis_count,
        residual_sh_degree,
        angular_coeff_count,
        texture_ids.data_ptr<int>(),
        texture_weights.data_ptr<float>(),
        texture_barys.data_ptr<float>(),
        triangle_to_unique.data_ptr<int>(),
        coeffs.data_ptr<float>(),
        vertices.data_ptr<float>(),
        triangles_indices.data_ptr<int>(),
        campos.data_ptr<float>(),
        out_texture.data_ptr<float>());
    CHECK_CUDA(, false);
    return out_texture;
}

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
    const torch::Tensor& dL_dout_texture)
{
    CHECK_INPUT(texture_ids);
    CHECK_INPUT(texture_weights);
    CHECK_INPUT(texture_barys);
    CHECK_INPUT(triangle_to_unique);
    CHECK_INPUT(coeffs);
    CHECK_INPUT(vertices);
    CHECK_INPUT(triangles_indices);
    CHECK_INPUT(campos);
    CHECK_INPUT(dL_dout_texture);

    const int texture_limit = texture_ids.size(0);
    const int H = texture_ids.size(1);
    const int W = texture_ids.size(2);
    const int angular_coeff_count = (residual_sh_degree + 1) * (residual_sh_degree + 1);
    torch::Tensor dL_dcoeffs = torch::zeros_like(coeffs);

    const int num_pixels = H * W;
    dim3 grid((num_pixels + BLOCK_SIZE_COMPOSE - 1) / BLOCK_SIZE_COMPOSE, 1, 1);
    dim3 block(BLOCK_SIZE_COMPOSE, 1, 1);

    sparse_separable_compose_backward_kernel<<<grid, block>>>(
        H,
        W,
        texture_limit,
        spatial_basis_count,
        residual_sh_degree,
        angular_coeff_count,
        texture_ids.data_ptr<int>(),
        texture_weights.data_ptr<float>(),
        texture_barys.data_ptr<float>(),
        triangle_to_unique.data_ptr<int>(),
        vertices.data_ptr<float>(),
        triangles_indices.data_ptr<int>(),
        campos.data_ptr<float>(),
        dL_dout_texture.data_ptr<float>(),
        dL_dcoeffs.data_ptr<float>());
    CHECK_CUDA(, false);
    return dL_dcoeffs;
}

}
