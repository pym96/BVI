import torch
import torch.nn.functional as F

from .query_field import NTMeshField
from .spherical import spherical_harmonics
from .utils import _make_lazy_cuda_func


class TextureQueryModes:
    Dense = 0
    SparseSeparable = 1
    Centroid = 2


def _query_ntm_field(query_xyz, grid, weights, biases, raster_settings, hash_grid_settings, mlp_settings):
    field = NTMeshField(raster_settings.render_flag, hash_grid_settings, mlp_settings)
    thresholds = torch.zeros(query_xyz.shape[0], device=query_xyz.device)
    return torch.clamp(
        field(
            torch.ones((query_xyz.shape[0],), dtype=torch.bool, device=query_xyz.device),
            query_xyz,
            thresholds,
            grid,
            weights,
            biases,
        ),
        min=-10.0,
        max=10.0,
    )


def sparse_separable_compose(
    texture_ids,
    texture_weights,
    texture_barys,
    triangle_to_unique,
    coeffs,
    vertices,
    triangles_indices,
    campos,
    spatial_basis_count,
    residual_sh_degree,
):
    return _SparseSeparableCompose.apply(
        texture_ids.contiguous(),
        texture_weights.contiguous(),
        texture_barys.contiguous(),
        triangle_to_unique.contiguous(),
        coeffs.contiguous(),
        vertices.contiguous(),
        triangles_indices.contiguous(),
        campos.contiguous(),
        spatial_basis_count,
        residual_sh_degree,
    )


class _SparseSeparableCompose(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        texture_ids,
        texture_weights,
        texture_barys,
        triangle_to_unique,
        coeffs,
        vertices,
        triangles_indices,
        campos,
        spatial_basis_count,
        residual_sh_degree,
    ):
        args = (
            texture_ids,
            texture_weights,
            texture_barys,
            triangle_to_unique,
            coeffs,
            vertices,
            triangles_indices,
            campos,
            spatial_basis_count,
            residual_sh_degree,
        )

        # Invoke C++/CUDA rasterizer
        out_texture = _make_lazy_cuda_func("sparse_separable_compose")(*args)
        ctx.spatial_basis_count = spatial_basis_count
        ctx.residual_sh_degree = residual_sh_degree
        ctx.save_for_backward(
            texture_ids,
            texture_weights,
            texture_barys,
            triangle_to_unique,
            coeffs,
            vertices,
            triangles_indices,
            campos,
        )
        return out_texture

    @staticmethod
    def backward(ctx, grad_out_texture):
        (
            texture_ids,
            texture_weights,
            texture_barys,
            triangle_to_unique,
            coeffs,
            vertices,
            triangles_indices,
            campos,
        ) = ctx.saved_tensors
        args = (
            texture_ids,
            texture_weights,
            texture_barys,
            triangle_to_unique,
            coeffs,
            vertices,
            triangles_indices,
            campos,
            ctx.spatial_basis_count,
            ctx.residual_sh_degree,
            grad_out_texture.contiguous(),
        )

        # Invoke C++/CUDA rasterizer
        grad_coeffs = _make_lazy_cuda_func("sparse_separable_compose_backward")(*args)
        return (
            None,
            None,
            None,
            None,
            grad_coeffs,
            None,
            None,
            None,
            None,
            None,
        )


def texture_mesh_dense(
    vertices,
    triangles_indices,
    grid,
    weights,
    biases,
    raster_settings,
    hash_grid_settings,
    mlp_settings,
    out_texture_ids,
    out_texture_weights,
    out_texture_barys,
):
    use_texture_clamp = (raster_settings.render_flag & (1 << 14)) != 0
    H = raster_settings.image_height
    W = raster_settings.image_width
    texture_limit = raster_settings.texture_limit
    device = out_texture_ids.device

    ids = out_texture_ids.reshape(-1).long()
    weights_flat = out_texture_weights.reshape(-1)
    bary_flat = out_texture_barys.reshape(-1, 2)

    weight_threshold = 0.1
    valid_mask = (ids != -1) & (weights_flat > weight_threshold)
    valid_ids = ids[valid_mask]

    if valid_ids.numel() == 0:
        return torch.zeros((3, H, W), dtype=torch.float32, device=device)

    b0 = bary_flat[valid_mask, 0].unsqueeze(-1)
    b1 = bary_flat[valid_mask, 1].unsqueeze(-1)
    b2 = 1.0 - b0 - b1

    valid_triangles = triangles_indices[valid_ids]
    v0 = vertices[valid_triangles[:, 0]]
    v1 = vertices[valid_triangles[:, 1]]
    v2 = vertices[valid_triangles[:, 2]]
    xyz = (b0 * v0 + b1 * v1 + b2 * v2).detach()

    dirs = F.normalize(xyz - raster_settings.campos.unsqueeze(0), dim=-1)
    mlp_vals = _query_ntm_field(
        xyz,
        grid,
        weights,
        biases,
        raster_settings,
        hash_grid_settings,
        mlp_settings,
    )

    max_coeffs = raster_settings.texture_max_coeff
    sh_vals = mlp_vals[..., :3*max_coeffs].reshape(-1, max_coeffs, 3)
    final_colors = spherical_harmonics(dirs, sh_vals, raster_settings.texture_sh_degree, max_coeffs)

    total_pixels = ids.shape[0]
    all_colors = torch.zeros((total_pixels, 3), dtype=torch.float32, device=device)
    all_colors[valid_mask] = final_colors
    all_colors = all_colors.reshape(texture_limit, H, W, 3)

    valid_weights = out_texture_weights.reshape(texture_limit, H, W) * (out_texture_ids != -1).float()
    out_texture = torch.sum(all_colors * valid_weights[..., None], dim=0).permute(2, 0, 1)

    if use_texture_clamp:
        out_texture = torch.clamp(out_texture, 0.0, 1.0)

    return out_texture


def texture_mesh_centroid(
    vertices,
    triangles_indices,
    grid,
    weights,
    biases,
    raster_settings,
    hash_grid_settings,
    mlp_settings,
    out_texture_ids,
    out_texture_weights,
    out_texture_barys,
):
    use_texture_clamp = (raster_settings.render_flag & (1 << 14)) != 0
    H = raster_settings.image_height
    W = raster_settings.image_width
    texture_limit = raster_settings.texture_limit
    device = out_texture_ids.device

    ids = out_texture_ids.reshape(-1).long()
    weights_flat = out_texture_weights.reshape(-1)

    weight_threshold = 0.1
    valid_mask = (ids != -1) & (weights_flat > weight_threshold)
    valid_ids = ids[valid_mask]

    if valid_ids.numel() == 0:
        return torch.zeros((3, H, W), dtype=torch.float32, device=device)

    unique_ids = torch.unique(valid_ids, sorted=False)
    unique_triangles = triangles_indices[unique_ids]
    v0 = vertices[unique_triangles[:, 0]]
    v1 = vertices[unique_triangles[:, 1]]
    v2 = vertices[unique_triangles[:, 2]]
    centroids = ((v0 + v1 + v2) / 3.0).detach()

    dirs = F.normalize(centroids - raster_settings.campos.unsqueeze(0), dim=-1)
    mlp_vals = _query_ntm_field(
        centroids,
        grid,
        weights,
        biases,
        raster_settings,
        hash_grid_settings,
        mlp_settings,
    )

    max_coeffs = raster_settings.texture_max_coeff
    sh_vals = mlp_vals[..., :3*max_coeffs].reshape(-1, max_coeffs, 3)
    unique_colors = spherical_harmonics(dirs, sh_vals, raster_settings.texture_sh_degree, max_coeffs)

    triangle_to_unique = torch.full(
        (triangles_indices.shape[0],),
        -1,
        dtype=torch.long,
        device=device,
    )
    triangle_to_unique[unique_ids] = torch.arange(unique_ids.shape[0], dtype=torch.long, device=device)
    valid_unique_idx = triangle_to_unique[valid_ids]
    final_colors = unique_colors[valid_unique_idx]

    total_pixels = ids.shape[0]
    all_colors = torch.zeros((total_pixels, 3), dtype=torch.float32, device=device)
    all_colors[valid_mask] = final_colors
    all_colors = all_colors.reshape(texture_limit, H, W, 3)

    valid_weights = out_texture_weights.reshape(texture_limit, H, W) * (out_texture_ids != -1).float()
    out_texture = torch.sum(all_colors * valid_weights[..., None], dim=0).permute(2, 0, 1)

    if use_texture_clamp:
        out_texture = torch.clamp(out_texture, 0.0, 1.0)

    return out_texture


def texture_mesh_sparse_separable(
    vertices,
    triangles_indices,
    grid,
    weights,
    biases,
    raster_settings,
    hash_grid_settings,
    mlp_settings,
    out_texture_ids,
    out_texture_weights,
    out_texture_barys,
):
    use_texture_clamp = (raster_settings.render_flag & (1 << 14)) != 0
    H = raster_settings.image_height
    W = raster_settings.image_width
    device = out_texture_ids.device

    ids = out_texture_ids.reshape(-1).long()
    weights_flat = out_texture_weights.reshape(-1)

    weight_threshold = 0.1
    valid_mask = (ids != -1) & (weights_flat > weight_threshold)
    valid_ids = ids[valid_mask]

    if valid_ids.numel() == 0:
        return torch.zeros((3, H, W), dtype=torch.float32, device=device)

    unique_ids = torch.unique(valid_ids, sorted=False)
    unique_triangles = triangles_indices[unique_ids]
    v0 = vertices[unique_triangles[:, 0]]
    v1 = vertices[unique_triangles[:, 1]]
    v2 = vertices[unique_triangles[:, 2]]
    centroid = (v0 + v1 + v2) / 3.0
    anchors = torch.stack((v0, v1, v2, centroid), dim=1).reshape(-1, 3).detach()

    coeffs = _query_ntm_field(
        anchors,
        grid,
        weights,
        biases,
        raster_settings,
        hash_grid_settings,
        mlp_settings,
    )

    spatial_basis_count = raster_settings.local_basis_count
    angular_coeff_count = (raster_settings.residual_sh_degree + 1) ** 2
    required_dim = spatial_basis_count * angular_coeff_count * 3
    if coeffs.shape[-1] < required_dim:
        raise RuntimeError(
            f"Sparse separable texture mode requires mlp_output_dim >= {required_dim}, got {coeffs.shape[-1]}."
        )

    coeffs = coeffs[..., :required_dim].reshape(
        unique_ids.shape[0],
        4,
        spatial_basis_count,
        angular_coeff_count,
        3,
    )
    triangle_to_unique = torch.full(
        (triangles_indices.shape[0],),
        -1,
        dtype=torch.int32,
        device=device,
    )
    triangle_to_unique[unique_ids] = torch.arange(unique_ids.shape[0], dtype=torch.int32, device=device)

    out_texture = sparse_separable_compose(
        out_texture_ids,
        out_texture_weights,
        out_texture_barys,
        triangle_to_unique,
        coeffs,
        vertices,
        triangles_indices,
        raster_settings.campos,
        spatial_basis_count,
        raster_settings.residual_sh_degree,
    )

    if use_texture_clamp:
        out_texture = torch.clamp(out_texture, 0.0, 1.0)

    return out_texture
