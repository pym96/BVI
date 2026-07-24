import torch
import torch.nn.functional as F

from .query_field import NTMeshField
from .spherical import spherical_harmonics


class TextureQueryModes:
    Dense = 0
    Centroid = 2
    SparseAnchor = 3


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


def texture_mesh_sparse_anchor(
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

    unique_ids = torch.unique(valid_ids, sorted=False)
    unique_triangles = triangles_indices[unique_ids]
    anchor_v0 = vertices[unique_triangles[:, 0]]
    anchor_v1 = vertices[unique_triangles[:, 1]]
    anchor_v2 = vertices[unique_triangles[:, 2]]
    anchor_centroid = (anchor_v0 + anchor_v1 + anchor_v2) / 3.0
    anchors = torch.stack((anchor_v0, anchor_v1, anchor_v2, anchor_centroid), dim=1).reshape(-1, 3).detach()

    mlp_vals = _query_ntm_field(
        anchors,
        grid,
        weights,
        biases,
        raster_settings,
        hash_grid_settings,
        mlp_settings,
    )

    max_coeffs = raster_settings.texture_max_coeff
    anchor_sh_vals = mlp_vals[..., :3*max_coeffs].reshape(unique_ids.shape[0], 4, max_coeffs, 3)

    triangle_to_unique = torch.full(
        (triangles_indices.shape[0],),
        -1,
        dtype=torch.long,
        device=device,
    )
    triangle_to_unique[unique_ids] = torch.arange(unique_ids.shape[0], dtype=torch.long, device=device)
    valid_unique_idx = triangle_to_unique[valid_ids]

    b0 = bary_flat[valid_mask, 0]
    b1 = bary_flat[valid_mask, 1]
    b2 = 1.0 - b0 - b1
    bary = torch.stack((b0, b1, b2), dim=1)
    min_bary = bary.min(dim=1, keepdim=True).values
    anchor_interp_weights = torch.cat((bary - min_bary, 3.0 * min_bary), dim=1)
    valid_anchor_sh_vals = anchor_sh_vals[valid_unique_idx]
    sh_vals = (valid_anchor_sh_vals * anchor_interp_weights[:, :, None, None]).sum(dim=1)

    valid_triangles = triangles_indices[valid_ids]
    v0 = vertices[valid_triangles[:, 0]]
    v1 = vertices[valid_triangles[:, 1]]
    v2 = vertices[valid_triangles[:, 2]]
    xyz = (b0.unsqueeze(-1) * v0 + b1.unsqueeze(-1) * v1 + b2.unsqueeze(-1) * v2).detach()
    dirs = F.normalize(xyz - raster_settings.campos.unsqueeze(0), dim=-1)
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
