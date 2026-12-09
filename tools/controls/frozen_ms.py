"""One-scene frozen official MeshSplatting base + freshly trained BVI field.

Standalone diagnostic: no source/checkpoint/package edits, no geometry updates.
All configuration and baseline checks precede field-only training.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback


FROZEN_KEYS = {
    "vertices": "triangles_points", "_triangle_indices": "_triangle_indices",
    "vertex_weight": "vertex_weight", "_sigma": "sigma",
    "_features_dc": "features_dc", "_features_rest": "features_rest",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def load_module(name, path, package=False):
    options = {"submodule_search_locations": [str(path.parent)]} if package else {}
    spec = importlib.util.spec_from_file_location(name, path, **options)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bvi-repo", required=True)
    ap.add_argument("--ms-repo", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--source-path", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--expected", help="Optional historical checkpoint/camera fingerprint JSON")
    ap.add_argument("--iterations", type=int, default=30000)
    a = ap.parse_args()
    root, ms_root, source, output = (Path(p).resolve() for p in (a.bvi_repo, a.ms_repo, a.source, a.output))
    if output.exists():
        raise FileExistsError(output)
    if source.name != "bicycle":
        raise ValueError("This is the single-scene bicycle control.")
    if not 1 <= a.iterations <= 30000:
        raise ValueError("Invalid training length")
    output.mkdir(parents=True)
    manifest = {"status": "initializing", "pid": os.getpid(), "source": str(source),
                "output": str(output), "cli": vars(a), "started_unix": time.time(),
                 "iterations": a.iterations,
                "train_scale": 1, "eval_scale": 2, "seed": 0, "camera_sampling_seed": 0,
                "mlp_initialization_seed": 1337, "query": "dense K=1; max-alpha-transmittance; gate >0.1",
                "objective": "0.8 L1 + 0.2 D-SSIM + 0.01 grid regularization; no auxiliary residual loss",
                "scope": "new appearance-only diagnostic on a frozen official MeshSplatting checkpoint; base never co-adapted with this field",
                "gt_device": "cpu", "training_time_scope": "shared GPU; not an efficiency benchmark"}
    statefile = output / "manifest.json"
    dump(statefile, manifest)
    try:
        sys.path.insert(0, str(root))
        sys.path.insert(1, str(Path(__file__).resolve().parent))
        import torch
        import torch.nn.functional as functional
        import numpy as np
        from PIL import Image
        from torchvision.transforms.functional import to_tensor
        from torchvision.utils import save_image
        from runtime import verify_pc_runtime
        runtime = verify_pc_runtime()
        from arguments import ModelParams, OptimizationParams, PipelineParams, NeTxParams
        from scene import Scene, NTMeshModel
        from ntm_renderer import render
        from diff_ntm_rasterization import RenderFlags
        import diff_ntm_rasterization.query_field as query_field_module
        from utils.fixed_mesh_absolute_utils import (
            reset_neural_field, build_field_only_optimizer, update_field_learning_rates)
        from utils.loss_utils import l1_loss, ssim
        from utils.image_utils import psnr
        from lpipsPyTorch.modules.lpips import LPIPS
        try:
            from fused_ssim import fused_ssim
        except ImportError:
            fused_ssim = None

        torch.set_num_threads(4)
        torch.manual_seed(0)
        random.seed(0)
        np.random.seed(0)
        parser = argparse.ArgumentParser()
        mp, op, pp, nt = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser), NeTxParams(parser)
        config = parser.parse_args([])
        call = ast.parse((source / "cfg_args").read_text().strip(), mode="eval").body
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "Namespace":
            raise ValueError("Expected a literal Namespace configuration")
        for key in call.keywords:
            setattr(config, key.arg, ast.literal_eval(key.value))
        config.model_path = str(source)
        config.source_path = a.source_path
        config.data_device, config.eval = "cpu", True
        dataset, opt, pipe, net = mp.extract(config), op.extract(config), pp.extract(config), nt.extract(config)
        pipe.render_scale = 0
        expected = json.loads(Path(a.expected).read_text()) if a.expected else None
        checkpoint = source / "point_cloud/iteration_30000/point_cloud_state_dict.pt"
        source_sha = sha(checkpoint)
        if expected and source_sha != expected["checkpoint_sha256"]:
            raise RuntimeError("Official source differs from previously audited matched checkpoint")
        model = NTMeshModel(dataset.sh_degree, dataset.texture_sh_degree, net)
        model.scaling = 1
        scene = Scene(dataset, model, opt.set_weight, opt.set_sigma, load_iteration=30000, shuffle=False)
        # Official MS stores scalar log-sigma and uses math.exp. Preserve both
        # exactly in this process; do not convert it to a rounded float32 tensor.
        if not isinstance(model._sigma, torch.Tensor):
            model.exponential_activation = math.exp
        for name in FROZEN_KEYS:
            value = getattr(model, name)
            if isinstance(value, torch.Tensor):
                value.requires_grad_(False)
        if isinstance(model._opacity, torch.Tensor):
            model._opacity.requires_grad_(False)

        def digest(value):
            if not isinstance(value, torch.Tensor):
                return {"type": type(value).__name__, "value": value}
            t = value.detach().contiguous().cpu()
            h = hashlib.sha256(str(t.dtype).encode() + str(tuple(t.shape)).encode() + t.numpy().tobytes())
            return {"dtype": str(t.dtype), "shape": list(t.shape), "sha256": h.hexdigest()}

        def frozen_snapshot():
            return {name: digest(getattr(model, name)) for name in FROZEN_KEYS}

        original = frozen_snapshot()
        source_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert not any(key in source_state for key in ("grid", "weights", "biases"))
        assert all(digest(source_state[key]) == original[name] for name, key in FROZEN_KEYS.items())
        del source_state
        base_degree = model.active_sh_degree
        reset_neural_field(model)
        model.texture_limit, model.texture_query_mode = 1, 0
        trainable = {name: getattr(model, name) for name in ("grid", "weights", "biases")}
        field_count = sum(t.numel() for t in trainable.values())
        if field_count != 67118256:
            raise ValueError(("Unexpected field size", field_count))
        manifest.update(source_checkpoint_sha256=source_sha, source_cfg_sha256=sha(source / "cfg_args"),
                        frozen=original, source_active_sh_degree=base_degree, runtime=runtime,
                        field_parameters=field_count,
                        model_config=vars(dataset), pipeline_config=vars(pipe),
                        neural_config=vars(net), optimization_config=vars(opt),
                        initial_field={k: digest(v) for k, v in trainable.items()},
                        implementation_sha256={"training_script": sha(__file__),
                                               "pc_runtime": sha(Path(__file__).parent / "pc_runtime.py"),
                                               "query_field": sha(query_field_module.__file__),
                                               "ntm_renderer": sha(root / "ntm_renderer/__init__.py"),
                                               "ntmesh_model": sha(root / "scene/ntmesh_model.py"),
                                               "field_helpers": sha(root / "utils/fixed_mesh_absolute_utils.py")},
                        scalar_sigma_adapter="preserve source Python float and official math.exp" if isinstance(model._sigma, float) else "source tensor retained")
        manifest["query_field_source"] = query_field_module.__file__

        cameras = scene.getTestCameras()
        records = [{"name": c.image_name, "shape": list(c.original_image.shape),
                    "gt_sha256": hashlib.sha256(c.original_image.contiguous().cpu().numpy().tobytes()).hexdigest(),
                    "view_sha256": hashlib.sha256(c.world_view_transform.contiguous().cpu().numpy().tobytes()).hexdigest(),
                    "proj_sha256": hashlib.sha256(c.full_proj_transform.contiguous().cpu().numpy().tobytes()).hexdigest()}
                   for c in cameras]
        if expected and records != expected["camera_records"]:
            raise RuntimeError("GT or test-camera fingerprints differ from official matched evaluation")
        manifest.update(camera_records=records, train_views=len(scene.getTrainCameras()), test_views=len(cameras), status="checking_official_base")
        dump(statefile, manifest)

        import diff_triangle_rasterization as official_ext
        ext_path = Path(official_ext.__file__).parent
        ms_model_module = load_module("scene.triangle_model", ms_root / "scene/triangle_model.py")
        official_renderer = load_module("frozen_ms_official_renderer", ms_root / "triangle_renderer/__init__.py")
        native_model = ms_model_module.TriangleModel(dataset.sh_degree)
        native_model.load_parameters(str(checkpoint.parent))
        background = torch.tensor([1., 1., 1.] if dataset.white_background else [0., 0., 0.], device="cuda")
        for name in ("baseline", "combined", "gt"):
            (output / name).mkdir()
        comparisons = []
        with torch.no_grad():
            # One training view at native scale 1 checks the training renderer.
            for scale, views in ((1, scene.getTrainCameras()[:1]), (2, cameras)):
                model.scaling = native_model.scaling = scale
                for index, camera in enumerate(views):
                    reference = official_renderer.render(camera, native_model, pipe, background)["render"]
                    disabled = render(camera, model, pipe, background, render_flag=RenderFlags.VisualizeBase, render_aux=False)["render"]
                    package = render(camera, model, pipe, background, render_aux=False)
                    active_base = functional.interpolate(package["out_no_texture"][None], size=reference.shape[-2:], mode="area")[0]
                    error = max(float((reference - disabled).abs().max()), float((reference - active_base).abs().max()))
                    if not math.isfinite(error) or error >= 1e-6:
                        raise RuntimeError(("Original MS / BVI base RGB mismatch", scale, camera.image_name, error))
                    comparisons.append({"scale": scale, "name": camera.image_name, "max_rgb_error": error})
                    if scale == 2:
                        save_image(reference.clamp(0, 1), output / "baseline" / f"{index:05d}.png")
                        save_image(camera.original_image[:3], output / "gt" / f"{index:05d}.png")
                    del reference, disabled, active_base, package
        manifest.update(base_rgb_checks=comparisons,
                        official_extension_sha256=sha(next(ext_path.glob("_C*.so"))),
                        official_renderer_sha256=sha(ms_root / "triangle_renderer/__init__.py"), status="evaluating_baseline")
        dump(statefile, manifest)
        del native_model
        torch.cuda.empty_cache()

        def evaluate(folder):
            criterion = LPIPS(net_type="vgg").cuda().eval()
            per_view = {"PSNR": {}, "SSIM": {}, "LPIPS": {}}
            with torch.no_grad():
                for path in sorted(folder.glob("*.png")):
                    prediction = to_tensor(Image.open(path).convert("RGB"))[None].cuda()
                    target = to_tensor(Image.open(output / "gt" / path.name).convert("RGB"))[None].cuda()
                    per_view["PSNR"][path.name] = float(psnr(prediction, target).mean())
                    per_view["SSIM"][path.name] = float(ssim(prediction, target))
                    per_view["LPIPS"][path.name] = float(criterion(prediction, target).mean())
                    del prediction, target
            means = {key: sum(values.values()) / len(values) for key, values in per_view.items()}
            if any(len(values) != len(cameras) for values in per_view.values()):
                raise RuntimeError("Incomplete held-out evaluation")
            dump(output / (folder.name + "_per_view.json"), per_view)
            dump(output / (folder.name + "_results.json"), means)
            del criterion
            torch.cuda.empty_cache()
            return means

        baseline = evaluate(output / "baseline")
        manifest["baseline_metrics"] = baseline
        if expected:
            differences = {key: baseline[key] - expected["archived_baseline_metrics"][key] for key in baseline}
            manifest["baseline_vs_archived_differences"] = differences
            if abs(differences["PSNR"]) > .01 or abs(differences["SSIM"]) > .001 or abs(differences["LPIPS"]) > .001:
                raise RuntimeError(("Baseline quality differs from archived official MS", differences))
        model.scaling = 1
        optimizer, grid_schedule, mlp_schedule = build_field_only_optimizer(model, opt)
        assert {id(p) for g in optimizer.param_groups for p in g["params"]} == {id(p) for p in trainable.values()}
        scales = model.hash_grid_settings.scale_min * torch.pow(
            model.hash_grid_settings.scale_factor,
            torch.arange(model.hash_grid_settings.num_levels, dtype=torch.float32, device="cuda"))
        sampling, remaining = random.Random(0), []
        order = hashlib.sha256()
        started = time.perf_counter()
        manifest.update(status="training", completed_iterations=0, baseline_frozen_verified=frozen_snapshot() == original)
        dump(statefile, manifest)
        print("FROZEN_MS_BASELINE", json.dumps(baseline), flush=True)
        print("FROZEN_MS_TRAINING_STARTED", str(output), flush=True)
        for iteration in range(1, a.iterations + 1):
            if not remaining:
                remaining = scene.getTrainCameras().copy()
            camera = remaining.pop(sampling.randrange(len(remaining)))
            order.update(camera.image_name.encode() + b"\0")
            update_field_learning_rates(optimizer, iteration, grid_schedule, mlp_schedule)
            if iteration % opt.texture_sh_unlock_steps == 0:
                model.oneupTextureSHdegree()
            optimizer.zero_grad(set_to_none=True)
            image = render(camera, model, pipe, background, render_aux=False)["render"]
            target = camera.original_image[:3].cuda()
            l1 = l1_loss(image, target)
            score = fused_ssim(image[None], target[None]) if fused_ssim else ssim(image, target)
            grid_loss = opt.lambda_grid * torch.sum(model.grid ** 2 / scales[:, None, None] ** 3)
            loss = (1 - opt.lambda_dssim) * l1 + opt.lambda_dssim * (1 - score) + grid_loss
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError((iteration, float(loss)))
            loss.backward()
            for name in FROZEN_KEYS:
                tensor = getattr(model, name)
                assert not isinstance(tensor, torch.Tensor) or tensor.grad is None, name
            if iteration == 1:
                grad_checks = {name: {"has_gradient": tensor.grad is not None,
                                     "finite": bool(torch.isfinite(tensor.grad).all()) if tensor.grad is not None else None,
                                     "nonzero": bool((tensor.grad != 0).any()) if tensor.grad is not None else None}
                               for name, tensor in trainable.items()}
                manifest["first_step_field_gradients"] = grad_checks
                manifest["bias_scope"] = "Retained original parameter buffer; TCNNWrapper forward uses weights, not separate biases"
                dump(statefile, manifest)
                # The inherited TCNN path explicitly ignores the standalone
                # biases argument. Require actual grid/MLP-weight gradients,
                # rather than demanding a gradient for unused storage.
                assert all(grad_checks[name]["finite"] and grad_checks[name]["nonzero"]
                           for name in ("grid", "weights")), grad_checks
            optimizer.step()
            if iteration == 1 or iteration % 100 == 0:
                manifest.update(completed_iterations=iteration, last_loss=float(loss),
                                training_elapsed_seconds=time.perf_counter() - started,
                                camera_order_sha256=order.hexdigest())
                if iteration == 100:
                    assert frozen_snapshot() == original
                    manifest["first_100_steps_frozen_verified"] = True
                dump(statefile, manifest)
                print("FROZEN_MS_PROGRESS", iteration, float(loss), manifest["training_elapsed_seconds"], flush=True)
            del image, target, l1, score, grid_loss, loss
        torch.cuda.synchronize()
        assert frozen_snapshot() == original and model.active_sh_degree == base_degree
        assert sha(checkpoint) == source_sha
        manifest.update(status="saving", frozen_after_training=frozen_snapshot(),
                        source_unchanged=True, training_elapsed_seconds=time.perf_counter() - started)
        dump(statefile, manifest)
        checkpoint_dir = output / "point_cloud" / f"iteration_{a.iterations}"
        model.save_parameters(str(checkpoint_dir))
        saved = torch.load(checkpoint_dir / "point_cloud_state_dict.pt", map_location="cpu", weights_only=True)
        saved_frozen = {name: digest(saved[key]) for name, key in FROZEN_KEYS.items()}
        assert saved_frozen == original
        assert saved["neural_texture_enabled"] and saved["texture_query_mode"] == 0
        assert sum(saved[key].numel() for key in ("grid", "weights", "biases")) == field_count
        assert all(bool(torch.isfinite(saved[key]).all()) for key in ("grid", "weights", "biases"))
        dump(output / "checkpoint_cpu_audit.json", {
            "status": "pass", "frozen_source_values_match": True,
            "frozen": saved_frozen, "field_parameters": field_count,
            "field_finite": True, "active_sh_degree": saved["active_sh_degree"],
            "active_texture_sh_degree": saved["active_texture_sh_degree"],
            "source_checkpoint_sha256": source_sha,
            "saved_checkpoint_sha256": sha(checkpoint_dir / "point_cloud_state_dict.pt"),
            "scope": "read actual serialized checkpoint with map_location=cpu"})
        del saved
        del optimizer
        torch.cuda.empty_cache()
        model.scaling = 2
        manifest["status"] = "rendering_combined"
        dump(statefile, manifest)
        with torch.no_grad():
            for index, camera in enumerate(cameras):
                package = render(camera, model, pipe, background, render_aux=False)
                combined = package["render"]
                base = functional.interpolate(package["out_no_texture"][None], size=combined.shape[-2:], mode="area")[0]
                base_png = to_tensor(Image.open(output / "baseline" / f"{index:05d}.png").convert("RGB")).cuda()
                # Saved PNGs round to 8-bit. Compare within one quantization step.
                assert float((base.clamp(0, 1) - base_png).abs().max()) <= 1 / 255 + 1e-6
                save_image(combined.clamp(0, 1), output / "combined" / f"{index:05d}.png")
                del package, combined, base, base_png
        manifest["status"] = "evaluating_combined"
        dump(statefile, manifest)
        combined_metrics = evaluate(output / "combined")
        manifest.update(status="complete", combined_metrics=combined_metrics,
                        final_checkpoint_sha256=sha(checkpoint_dir / "point_cloud_state_dict.pt"),
                        ended_unix=time.time(), completed_iterations=a.iterations,
                        frozen_after=frozen_snapshot(), source_unchanged=sha(checkpoint) == source_sha)
        assert manifest["frozen_after"] == original and manifest["source_unchanged"]
        dump(statefile, manifest)
        print("FROZEN_MS_COMPLETE", json.dumps({"baseline": baseline, "combined": combined_metrics}), flush=True)
    except Exception:
        manifest.update(status="failed", error=traceback.format_exc(), ended_unix=time.time())
        dump(statefile, manifest)
        raise


if __name__ == "__main__":
    main()
