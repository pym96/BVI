#!/usr/bin/env python3
import json
import math
import os
from argparse import ArgumentParser

import numpy as np
import torch
from PIL import Image

from arguments import ModelParams, NeTxParams, get_combined_args
from diff_ntm_rasterization import NTMeshField, TextureQueryModes, _local_spatial_basis_from_barycentric
from scene.ntmesh_model import NTMeshModel
from utils.system_utils import mkdir_p


SH_C0 = 0.28209479177387814


def save_png(path, image_float):
    image_u8 = np.clip(np.round(image_float * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(image_u8).save(path)


def save_mask(path, mask):
    mask_u8 = (mask.astype(np.uint8) * 255)
    Image.fromarray(mask_u8, mode="L").save(path)


def write_obj_with_uv(obj_path, mtl_name, verts, faces, uv_coords, uv_faces):
    with open(obj_path, "w", encoding="utf-8") as f:
        f.write(f"mtllib {mtl_name}\n")
        f.write("usemtl baked_combined\n")
        for v in verts:
            f.write(f"v {v[0]:.8f} {v[1]:.8f} {v[2]:.8f}\n")
        for vt in uv_coords:
            f.write(f"vt {vt[0]:.8f} {vt[1]:.8f}\n")
        for face, uv_face in zip(faces, uv_faces):
            f0, f1, f2 = face + 1
            t0, t1, t2 = uv_face + 1
            f.write(f"f {f0}/{t0} {f1}/{t1} {f2}/{t2}\n")


def write_mtl(mtl_path, texture_name):
    with open(mtl_path, "w", encoding="utf-8") as f:
        f.write("newmtl baked_combined\n")
        f.write("Ka 1.000000 1.000000 1.000000\n")
        f.write("Kd 1.000000 1.000000 1.000000\n")
        f.write("Ks 0.000000 0.000000 0.000000\n")
        f.write("d 1.0\n")
        f.write("illum 1\n")
        f.write(f"map_Kd {texture_name}\n")


def barycentric_coords(points, p0, p1, p2):
    v0 = p1 - p0
    v1 = p2 - p0
    v2 = points - p0[None, :]
    den = v0[0] * v1[1] - v1[0] * v0[1]
    b1 = (v2[:, 0] * v1[1] - v1[0] * v2[:, 1]) / den
    b2 = (v0[0] * v2[:, 1] - v2[:, 0] * v0[1]) / den
    b0 = 1.0 - b1 - b2
    return np.stack([b0, b1, b2], axis=1)


def build_tile_template(tile_size, padding):
    local_x, local_y = np.meshgrid(np.arange(tile_size), np.arange(tile_size), indexing="xy")
    pixel_centers = np.stack([local_x + 0.5, local_y + 0.5], axis=-1).reshape(-1, 2)
    p0 = np.array([padding, padding], dtype=np.float32)
    p1 = np.array([tile_size - padding, padding], dtype=np.float32)
    p2 = np.array([padding, tile_size - padding], dtype=np.float32)
    bary = barycentric_coords(pixel_centers, p0, p1, p2)
    valid = np.all(bary >= -1e-6, axis=1)
    return {
        "pixel_centers": pixel_centers,
        "bary": bary,
        "valid": valid,
        "p0": p0,
        "p1": p1,
        "p2": p2,
    }


def export_metadata(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


@torch.no_grad()
def main():
    parser = ArgumentParser(description="Bake NTM base/residual diffuse appearance into a triangle atlas asset.")
    model = ModelParams(parser, sentinel=False)
    next_params = NeTxParams(parser, sentinel=False)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--out_dir", default=None, type=str)
    parser.add_argument("--tile_size", default=16, type=int, help="Atlas tile resolution per triangle.")
    parser.add_argument("--padding", default=1, type=int, help="Padding in atlas texels inside each triangle tile.")
    parser.add_argument("--max_texture_size", default=16384, type=int, help="Abort if atlas would exceed this dimension.")
    parser.add_argument("--max_faces", default=0, type=int, help="Keep only the top-K faces by importance score. 0 means all faces.")
    parser.add_argument("--save_residual_sh_npz", action="store_true", help="Save raw residual SH coefficients for valid atlas texels.")
    args = get_combined_args(parser)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for neural residual baking.")

    if args.tile_size <= 2 * args.padding:
        raise ValueError("--tile_size must be greater than 2 * --padding.")

    device = "cuda"
    next_settings = next_params.extract(args)
    triangles = NTMeshModel(args.sh_degree, args.texture_sh_degree, next_settings)

    if args.iteration == -1:
        point_cloud_root = os.path.join(args.model_path, "point_cloud")
        candidates = [
            int(name.split("_")[-1])
            for name in os.listdir(point_cloud_root)
            if name.startswith("iteration_")
        ]
        if not candidates:
            raise FileNotFoundError(f"No iteration_* checkpoints found under {point_cloud_root}")
        args.iteration = max(candidates)

    checkpoint_dir = os.path.join(args.model_path, "point_cloud", f"iteration_{args.iteration}")
    triangles.load_parameters(checkpoint_dir, device=device)

    out_dir = args.out_dir or os.path.join(args.model_path, "baked_assets", f"iter_{args.iteration}")
    mkdir_p(out_dir)

    faces_all = triangles.get_triangle_indices.long()
    num_faces_total = int(faces_all.shape[0])
    importance_score = triangles.importance_score
    if isinstance(importance_score, torch.Tensor) and importance_score.numel() == num_faces_total:
        face_scores = importance_score.detach().float().cpu()
    else:
        face_scores = torch.zeros(num_faces_total, dtype=torch.float32)

    if args.max_faces > 0 and args.max_faces < num_faces_total:
        topk = torch.topk(face_scores, k=args.max_faces, largest=True).indices.sort().values
        selected_face_ids = topk
    else:
        selected_face_ids = torch.arange(num_faces_total, dtype=torch.long)

    num_faces = int(selected_face_ids.numel())
    tiles_per_row = int(math.ceil(math.sqrt(num_faces)))
    atlas_size = tiles_per_row * args.tile_size
    if atlas_size > args.max_texture_size:
        raise ValueError(
            f"Atlas would be {atlas_size}x{atlas_size} for {num_faces} faces at tile_size={args.tile_size}. "
            f"Use --max_faces, reduce --tile_size, or simplify/extract a smaller mesh first."
        )

    faces_selected = faces_all[selected_face_ids].to(device)
    used_vertices = torch.unique(faces_selected.reshape(-1), sorted=True)
    remap = torch.full((triangles.get_vertices.shape[0],), -1, dtype=torch.long, device=device)
    remap[used_vertices] = torch.arange(used_vertices.shape[0], device=device)
    faces_local = remap[faces_selected].cpu().numpy().astype(np.int32)
    verts_local = triangles.get_vertices[used_vertices].detach().cpu().numpy().astype(np.float32)

    features_dc = triangles._features_dc.detach()[used_vertices, 0, :]
    features_rest = triangles._features_rest.detach()[used_vertices]
    base_features = torch.cat([features_dc.unsqueeze(1), features_rest], dim=1)

    template = build_tile_template(args.tile_size, args.padding)
    local_pixels = template["pixel_centers"][template["valid"]]
    local_bary = template["bary"][template["valid"]]
    local_bary_torch = torch.from_numpy(local_bary.astype(np.float32)).to(device)

    atlas_base = np.zeros((atlas_size, atlas_size, 3), dtype=np.float32)
    atlas_residual = np.zeros((atlas_size, atlas_size, 3), dtype=np.float32)
    atlas_combined = np.zeros((atlas_size, atlas_size, 3), dtype=np.float32)
    atlas_mask = np.zeros((atlas_size, atlas_size), dtype=np.uint8)

    uv_coords = []
    uv_faces = []
    residual_sh_pixels = []
    residual_sh_values = []

    local_basis_count = triangles.local_basis_count
    angular_coeff_count = (triangles.residual_sh_degree + 1) ** 2
    field = NTMeshField(0, triangles.hash_grid_settings, triangles.mlp_settings)
    grid = triangles.grid.detach()
    weights = triangles.weights.detach()
    biases = triangles.biases.detach()
    anchor_thresholds = torch.zeros(4, device=device)
    anchor_mask = torch.ones(4, dtype=torch.bool, device=device)

    print(f"Baking {num_faces} faces into a {atlas_size}x{atlas_size} atlas...")

    for face_slot, face_id in enumerate(selected_face_ids.tolist()):
        tile_x = face_slot % tiles_per_row
        tile_y = face_slot // tiles_per_row
        x0 = tile_x * args.tile_size
        y0 = tile_y * args.tile_size

        tri = faces_all[face_id].long().to(device)
        tri_local = faces_local[face_slot]
        tri_verts = triangles.get_vertices[tri]
        tri_feats = base_features[remap[tri]]

        base_coeff = (
            local_bary_torch[:, 0:1, None] * tri_feats[0:1]
            + local_bary_torch[:, 1:2, None] * tri_feats[1:2]
            + local_bary_torch[:, 2:3, None] * tri_feats[2:3]
        )
        base_dc = base_coeff[:, 0, :]
        base_rgb = torch.clamp(SH_C0 * base_dc + 0.5, 0.0, 1.0)

        if triangles.texture_query_mode == TextureQueryModes.SparseSeparable:
            centroid = tri_verts.mean(dim=0, keepdim=True)
            anchors = torch.cat((tri_verts, centroid), dim=0).detach()
            mlp_vals = field(anchor_mask, anchors, anchor_thresholds, grid, weights, biases).to(torch.float32)
            mlp_vals = torch.clamp(mlp_vals, min=-10.0, max=10.0)
            required_dim = local_basis_count * angular_coeff_count * 3
            residual_coeff = mlp_vals[:, :required_dim].reshape(4, local_basis_count, angular_coeff_count, 3)

            b0 = local_bary_torch[:, 0:1, None, None]
            b1 = local_bary_torch[:, 1:2, None, None]
            b2 = local_bary_torch[:, 2:3, None, None]
            bubble = (27.0 * b0 * b1 * b2).clamp(0.0, 1.0)
            pixel_coeff = (
                b0 * residual_coeff[0:1]
                + b1 * residual_coeff[1:2]
                + b2 * residual_coeff[2:3]
                + bubble * residual_coeff[3:4]
            )
            basis = _local_spatial_basis_from_barycentric(
                local_bary_torch[:, 0],
                local_bary_torch[:, 1],
                local_basis_count,
            )
            sh_coeff = torch.sum(pixel_coeff * basis[:, :, None, None], dim=1)
            residual_rgb = SH_C0 * sh_coeff[:, 0, :]
        else:
            xyz = (
                local_bary_torch[:, 0:1] * tri_verts[0:1]
                + local_bary_torch[:, 1:2] * tri_verts[1:2]
                + local_bary_torch[:, 2:3] * tri_verts[2:3]
            ).detach()
            thresholds = torch.zeros(xyz.shape[0], device=device)
            masks = torch.ones(xyz.shape[0], dtype=torch.bool, device=device)
            mlp_vals = field(masks, xyz, thresholds, grid, weights, biases).to(torch.float32)
            residual_rgb = SH_C0 * mlp_vals[:, :3]
        combined_rgb = torch.clamp(base_rgb + residual_rgb, 0.0, 1.0)

        px = local_pixels[:, 0].astype(np.int32) + x0
        py = local_pixels[:, 1].astype(np.int32) + y0

        atlas_base[py, px] = base_rgb.detach().cpu().numpy()
        atlas_residual[py, px] = np.clip((residual_rgb.detach().cpu().numpy() + 0.5), 0.0, 1.0)
        atlas_combined[py, px] = combined_rgb.detach().cpu().numpy()
        atlas_mask[py, px] = 1

        if args.save_residual_sh_npz:
            pixel_rc = np.stack([py, px], axis=1)
            residual_sh_pixels.append(pixel_rc)
            residual_sh_values.append(residual_rgb.detach().cpu().to(torch.float16).numpy())

        uv0 = np.array([(x0 + args.padding) / atlas_size, 1.0 - (y0 + args.padding) / atlas_size], dtype=np.float32)
        uv1 = np.array([(x0 + args.tile_size - args.padding) / atlas_size, 1.0 - (y0 + args.padding) / atlas_size], dtype=np.float32)
        uv2 = np.array([(x0 + args.padding) / atlas_size, 1.0 - (y0 + args.tile_size - args.padding) / atlas_size], dtype=np.float32)
        uv_start = len(uv_coords)
        uv_coords.extend([uv0, uv1, uv2])
        uv_faces.append(np.array([uv_start, uv_start + 1, uv_start + 2], dtype=np.int32))

    save_png(os.path.join(out_dir, "base_diffuse.png"), atlas_base)
    save_png(os.path.join(out_dir, "residual_diffuse.png"), atlas_residual)
    save_png(os.path.join(out_dir, "combined_diffuse.png"), atlas_combined)
    save_mask(os.path.join(out_dir, "mask.png"), atlas_mask)

    obj_name = "mesh.obj"
    mtl_name = "mesh.mtl"
    write_obj_with_uv(
        os.path.join(out_dir, obj_name),
        mtl_name,
        verts_local,
        faces_local,
        np.asarray(uv_coords, dtype=np.float32),
        np.asarray(uv_faces, dtype=np.int32),
    )
    write_mtl(os.path.join(out_dir, mtl_name), "combined_diffuse.png")

    if args.save_residual_sh_npz:
        np.savez_compressed(
            os.path.join(out_dir, "residual_sh_coeffs.npz"),
            pixel_rc=np.concatenate(residual_sh_pixels, axis=0),
            coeffs=np.concatenate(residual_sh_values, axis=0),
            local_basis_count=local_basis_count,
            residual_sh_degree=triangles.residual_sh_degree,
        )

    export_metadata(
        os.path.join(out_dir, "metadata.json"),
        {
            "model_path": args.model_path,
            "iteration": args.iteration,
            "num_faces_total": num_faces_total,
            "num_faces_exported": num_faces,
            "tile_size": args.tile_size,
            "padding": args.padding,
            "atlas_size": atlas_size,
            "residual_bake_mode": "texture_query_mode",
            "texture_query_mode": int(triangles.texture_query_mode),
            "residual_image_encoding": "residual_diffuse.png stores residual_rgb + 0.5 for visualization/export convenience",
            "combined_image": "combined_diffuse.png",
        },
    )

    print(f"Saved baked asset to: {out_dir}")
    print(f"Atlas size: {atlas_size}x{atlas_size}")
    print("Files:")
    print("  mesh.obj / mesh.mtl")
    print("  base_diffuse.png")
    print("  residual_diffuse.png")
    print("  combined_diffuse.png")
    print("  mask.png")
    if args.save_residual_sh_npz:
        print("  residual_sh_coeffs.npz")


if __name__ == "__main__":
    main()
