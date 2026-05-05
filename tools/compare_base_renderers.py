#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torchvision


THIS_FILE = Path(__file__).resolve()
NTM_ROOT = THIS_FILE.parents[1]
WORKSPACE_ROOT = NTM_ROOT.parent
MESH_ROOT = WORKSPACE_ROOT / "mesh-splatting"


def make_model_args(source_path: str, model_path: str, eval_mode: bool) -> SimpleNamespace:
    return SimpleNamespace(
        source_path=os.path.abspath(source_path),
        model_path=model_path,
        images="images",
        depths="",
        resolution=-1,
        white_background=False,
        data_device="cuda",
        eval=eval_mode,
    )


def make_ntm_next_settings() -> SimpleNamespace:
    return SimpleNamespace(
        log_hash_table_size=21,
        texture_limit=1,
        num_levels=16,
        minres=16,
        maxres=1024,
        mlp_hidden_dim=64,
        mlp_output_dim=48,
        mlp_input_bias=0.0,
        num_layers=2,
        cap_max_init=200000,
        cap_max_final=400000,
    )


def make_ntm_pipeline(render_upsample_cap: int) -> SimpleNamespace:
    return SimpleNamespace(
        convert_SHs_python=False,
        compute_cov3D_python=False,
        depth_ratio=1.0,
        debug=False,
        render_upsample_cap=render_upsample_cap,
        grid_threshold_factor=1.0,
        no_texture_clamp=False,
        no_texture_antialiasing=False,
        texture_upsample_cap=0,
        bool_settings=0,
        override_settings=-1,
    )


def make_mesh_pipeline(render_upsample_cap: int) -> SimpleNamespace:
    return SimpleNamespace(
        convert_SHs_python=False,
        compute_cov3D_python=False,
        depth_ratio=1.0,
        debug=False,
        render_upsample_cap=render_upsample_cap,
    )


def backend_render_ntm(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(NTM_ROOT))

    from diff_ntm_rasterization import RenderFlags
    from ntm_renderer import render
    from scene import Scene
    from scene.ntmesh_model import NTMeshModel

    model_args = make_model_args(args.source_path, args.model_path, args.eval)
    next_settings = make_ntm_next_settings()
    pipeline = make_ntm_pipeline(args.render_upsample_cap)

    triangles = NTMeshModel(
        sh_degree=args.sh_degree,
        texture_sh_degree=args.texture_sh_degree,
        next_settings=next_settings,
        enable_neural_texture=False,
    )
    scene = Scene(
        args=model_args,
        triangles=triangles,
        init_opacity=None,
        set_sigma=None,
        load_iteration=args.iteration,
        shuffle=False,
    )
    triangles.scaling = 4

    cameras = scene.getTestCameras() if args.split == "test" else scene.getTrainCameras()
    view = cameras[args.camera_index]
    bg = torch.tensor(
        [1, 1, 1] if model_args.white_background else [0, 0, 0],
        dtype=torch.float32,
        device="cuda",
    )
    out = render(
        view,
        triangles,
        pipeline,
        bg,
        render_flag=RenderFlags.VisualizeBase,
    )
    render_img = out["render"].detach().cpu()
    torchvision.utils.save_image(render_img, args.output_png)
    payload = {
        "render": render_img,
        "full_image": out["full_image"].detach().cpu(),
        "scaling": out["scaling"].detach().cpu(),
        "max_blending": out["max_blending"].detach().cpu(),
        "triangle_was_rendered": out["triangle_was_rendered"].detach().cpu(),
        "vertex_depth_out": out["vertex_depth_out"].detach().cpu(),
        "image_2D": out["image_2D"].detach().cpu(),
    }
    torch.save(payload, args.output_pt)


def backend_render_mesh(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(MESH_ROOT))

    from scene import Scene
    from scene.triangle_model import TriangleModel
    from triangle_renderer import render

    model_args = make_model_args(args.source_path, args.model_path, args.eval)
    pipeline = make_mesh_pipeline(args.render_upsample_cap)

    triangles = TriangleModel(args.sh_degree)
    scene = Scene(
        args=model_args,
        triangles=triangles,
        init_opacity=None,
        set_sigma=None,
        load_iteration=args.iteration,
        shuffle=False,
    )
    triangles.scaling = 4

    cameras = scene.getTestCameras() if args.split == "test" else scene.getTrainCameras()
    view = cameras[args.camera_index]
    bg = torch.tensor(
        [1, 1, 1] if model_args.white_background else [0, 0, 0],
        dtype=torch.float32,
        device="cuda",
    )
    out = render(view, triangles, pipeline, bg)
    render_img = out["render"].detach().cpu()
    torchvision.utils.save_image(render_img, args.output_png)
    payload = {
        "render": render_img,
        "full_image": out["full_image"].detach().cpu(),
        "scaling": out["scaling"].detach().cpu(),
        "max_blending": out["max_blending"].detach().cpu(),
        "triangle_was_rendered": out["triangle_was_rendered"].detach().cpu(),
        "vertex_depth_out": out["vertex_depth_out"].detach().cpu(),
        "image_2D": out["image_2D"].detach().cpu(),
    }
    torch.save(payload, args.output_pt)


def compute_metrics(mesh_img: torch.Tensor, ntm_img: torch.Tensor) -> dict[str, float]:
    metrics: dict[str, float] = {}
    diff = ntm_img - mesh_img
    mse = torch.mean(diff ** 2).item()
    mae = torch.mean(torch.abs(diff)).item()
    rmse = mse ** 0.5
    psnr = float("inf") if mse == 0.0 else float(-10.0 * torch.log10(torch.tensor(mse)).item())
    metrics["mae"] = mae
    metrics["rmse"] = rmse
    metrics["psnr"] = psnr

    sys.path.insert(0, str(NTM_ROOT))
    try:
        from utils.loss_utils import ssim

        metrics["ssim"] = float(ssim(ntm_img, mesh_img).item())
    except Exception:
        metrics["ssim"] = float("nan")

    try:
        import lpips

        lpips_fn = lpips.LPIPS(net="vgg").to("cuda")
        with torch.no_grad():
            metrics["lpips"] = float(
                lpips_fn(ntm_img.unsqueeze(0).cuda(), mesh_img.unsqueeze(0).cuda()).mean().item()
            )
    except Exception:
        metrics["lpips"] = float("nan")

    return metrics


def compare_tensor_stats(mesh_tensor: torch.Tensor, ntm_tensor: torch.Tensor) -> dict[str, float]:
    mesh_tensor = mesh_tensor.float()
    ntm_tensor = ntm_tensor.float()
    diff = ntm_tensor - mesh_tensor
    mse = torch.mean(diff ** 2).item()
    mae = torch.mean(torch.abs(diff)).item()
    max_abs = torch.max(torch.abs(diff)).item()
    return {
        "mae": mae,
        "rmse": mse ** 0.5,
        "max_abs": max_abs,
    }


def compare_mode(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh_png = out_dir / "mesh.png"
    mesh_pt = out_dir / "mesh.pt"
    ntm_png = out_dir / "ntm_base_only.png"
    ntm_pt = out_dir / "ntm_base_only.pt"

    common = [
        sys.executable,
        str(THIS_FILE),
        "--mode",
        "backend",
        "--source_path",
        args.source_path,
        "--model_path",
        args.model_path,
        "--iteration",
        str(args.iteration),
        "--split",
        args.split,
        "--camera_index",
        str(args.camera_index),
        "--render_upsample_cap",
        str(args.render_upsample_cap),
        "--sh_degree",
        str(args.sh_degree),
        "--texture_sh_degree",
        str(args.texture_sh_degree),
    ]
    if args.eval:
        common.append("--eval")

    subprocess.run(
        common + ["--backend", "mesh", "--output_png", str(mesh_png), "--output_pt", str(mesh_pt)],
        check=True,
        cwd=NTM_ROOT,
    )
    subprocess.run(
        common + ["--backend", "ntm", "--output_png", str(ntm_png), "--output_pt", str(ntm_pt)],
        check=True,
        cwd=NTM_ROOT,
    )

    mesh_payload = torch.load(mesh_pt)
    ntm_payload = torch.load(ntm_pt)
    mesh_img = mesh_payload["render"].float()
    ntm_img = ntm_payload["render"].float()
    abs_diff = torch.abs(ntm_img - mesh_img)
    torchvision.utils.save_image(abs_diff / max(abs_diff.max().item(), 1e-8), out_dir / "abs_diff.png")

    full_abs_diff = torch.abs(ntm_payload["full_image"].float() - mesh_payload["full_image"].float())
    torchvision.utils.save_image(
        full_abs_diff / max(full_abs_diff.max().item(), 1e-8),
        out_dir / "abs_diff_full.png",
    )

    metrics = compute_metrics(mesh_img, ntm_img)
    tensor_comparisons = {
        "full_image": compare_tensor_stats(mesh_payload["full_image"], ntm_payload["full_image"]),
        "scaling": compare_tensor_stats(mesh_payload["scaling"], ntm_payload["scaling"]),
        "max_blending": compare_tensor_stats(mesh_payload["max_blending"], ntm_payload["max_blending"]),
        "triangle_was_rendered": compare_tensor_stats(mesh_payload["triangle_was_rendered"], ntm_payload["triangle_was_rendered"]),
        "vertex_depth_out": compare_tensor_stats(mesh_payload["vertex_depth_out"], ntm_payload["vertex_depth_out"]),
        "image_2D": compare_tensor_stats(mesh_payload["image_2D"], ntm_payload["image_2D"]),
    }
    summary = {
        "model_path": args.model_path,
        "source_path": os.path.abspath(args.source_path),
        "iteration": args.iteration,
        "split": args.split,
        "camera_index": args.camera_index,
        "render_upsample_cap": args.render_upsample_cap,
        "metrics_ntm_vs_mesh": metrics,
        "tensor_comparisons": tensor_comparisons,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"Saved comparison artifacts to {out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare mesh and NTM base-path forward renders on the same saved state.")
    parser.add_argument("--mode", choices=["compare", "backend"], default="compare")
    parser.add_argument("--backend", choices=["mesh", "ntm"], default=None)
    parser.add_argument("--source_path", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--camera_index", type=int, default=0)
    parser.add_argument("--render_upsample_cap", type=int, default=0)
    parser.add_argument("--sh_degree", type=int, default=3)
    parser.add_argument("--texture_sh_degree", type=int, default=3)
    parser.add_argument("--eval", action="store_true", default=True)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--output_png", default=None)
    parser.add_argument("--output_pt", default=None)
    args = parser.parse_args()

    if args.mode == "compare":
        if args.output_dir is None:
            model_name = Path(args.model_path).name
            args.output_dir = str(
                Path(tempfile.gettempdir()) / f"compare_base_renderers_{model_name}_{args.iteration}_{args.split}_{args.camera_index}"
            )
    else:
        if args.backend is None or args.output_png is None or args.output_pt is None:
            parser.error("--mode backend requires --backend, --output_png, and --output_pt.")

    return args


def main() -> None:
    args = parse_args()
    if args.mode == "backend":
        if args.backend == "mesh":
            backend_render_mesh(args)
        else:
            backend_render_ntm(args)
        return

    compare_mode(args)


if __name__ == "__main__":
    main()
