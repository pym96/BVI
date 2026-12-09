"""Warm-start vertex SH only; never executes geometry schedules or topology edits."""
import os
import sys
import time
import random
import tempfile
from pathlib import Path
from argparse import ArgumentParser, Namespace
from sh_protocol import FROZEN, SH, sha, write, fingerprint, configure_sh_only, require

from runtime import ROOT, require_variant
import torch
from torchvision.utils import save_image
RUNTIME = require_variant("perspective")
from arguments import ModelParams, OptimizationParams, PipelineParams, NeTxParams
from scene import Scene, NTMeshModel
from ntm_renderer import render
from diff_ntm_rasterization import RenderFlags
from utils.loss_utils import l1_loss, ssim
try:
    from fused_ssim import fused_ssim
except ImportError:
    fused_ssim = None


def main():
    parser = ArgumentParser()
    mp = ModelParams(parser); op = OptimizationParams(parser)
    pp = PipelineParams(parser); nt = NeTxParams(parser)
    parser.add_argument("--source_model_path", required=True)
    parser.add_argument("--control_parent", required=True)
    parser.add_argument("--seed", type=int, default=20261027)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    require(torch.cuda.device_count() == 1, "Unexpected visible GPU count")
    ds = mp.extract(args); opt = op.extract(args); pipe = pp.extract(args)
    source = Path(args.source_model_path).resolve()
    checkpoint = source / "point_cloud/iteration_30000/point_cloud_state_dict.pt"
    source_hash = sha(checkpoint)
    parent = Path(args.control_parent); parent.mkdir(parents=True, exist_ok=True)
    output = parent / source.name
    output.mkdir()
    manifest = {"status": "initializing", "source": str(source), "output": str(output),
                "source_checkpoint_sha256": source_hash, "iterations": args.iterations,
                "device": torch.cuda.get_device_name(), "pid": os.getpid(),
                "runtime": RUNTIME, "train_scale": 1, "eval_scale": 2,
                "initialization": "Warm start original BVI vertex SH; NOT random reinitialization",
                "scope": "Extra SH-only refit on co-adapted frozen BVI mesh; not equal-budget two-arm retraining",
                "objective": "0.8 L1 + 0.2 D-SSIM; no neural/auxiliary/geometry regularization",
                "cli": vars(args), "code_sha256": {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")}}
    write(output / "manifest.json", manifest)
    print("SH_REFIT_OUTPUT", output, flush=True)
    try:
        ds.model_path = str(source)
        model = NTMeshModel(ds.sh_degree, ds.texture_sh_degree, nt.extract(args),
                            enable_neural_texture=False)
        scene = Scene(ds, model, opt.set_weight, opt.set_sigma, load_iteration=30000, shuffle=False)
        parameters = configure_sh_only(model)
        require(model.active_sh_degree == 3, "Expected source degree-3 base")
        model.texture_limit = 0
        frozen = fingerprint(model)
        initial_sh = fingerprint(model, SH)
        ds.model_path = str(output); scene.model_path = str(output)
        ds.render_mode = "base_only"
        (output / "cfg_args").write_text(str(Namespace(**vars(ds))))
        bg = torch.tensor([1., 1., 1.] if ds.white_background else [0., 0., 0.], device="cuda")
        manifest.update(frozen_before=frozen, initial_sh=initial_sh,
                        active_sh_degree=model.active_sh_degree,
                        trainable_parameters=sum(p.numel() for p in parameters),
                        optimizer_groups={"f_dc": opt.feature_lr, "f_rest": opt.feature_lr / 20},
                        test_views=len(scene.getTestCameras()),
                        train_views=len(scene.getTrainCameras()), training_started_unix=time.time())

        def image(camera, scale):
            model.scaling = scale
            pipe.render_upsample_cap = scale
            return render(camera, model, pipe, bg, render_flag=RenderFlags.VisualizeBase,
                          render_aux=False)["render"]

        def render_test(method):
            directory = output / "test" / method
            for name in ("renders", "gt"):
                (directory / name).mkdir(parents=True)
            with torch.no_grad():
                for index, camera in enumerate(scene.getTestCameras()):
                    save_image(image(camera, 2).clamp(0, 1), directory / "renders" / f"{index:05d}.png")
                    save_image(camera.original_image, directory / "gt" / f"{index:05d}.png")

        render_test("ours_initial_base")
        optimizer = torch.optim.Adam([{"params": [parameters[0]], "lr": opt.feature_lr, "name": "f_dc"},
                                     {"params": [parameters[1]], "lr": opt.feature_lr / 20, "name": "f_rest"}],
                                    lr=0, eps=1e-15)
        manifest["status"] = "training_sh_only"
        write(output / "manifest.json", manifest)
        schedule = random.Random(args.seed)
        cameras = []
        import hashlib
        order = hashlib.sha256()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for iteration in range(1, args.iterations + 1):
            if not cameras:
                cameras = scene.getTrainCameras().copy()
            camera = cameras.pop(schedule.randrange(len(cameras)))
            order.update(camera.image_name.encode() + b"\0")
            optimizer.zero_grad(set_to_none=True)
            prediction = image(camera, 1)
            target = camera.original_image.cuda()
            score = fused_ssim(prediction[None], target[None]) if fused_ssim else ssim(prediction, target)
            loss = (1 - opt.lambda_dssim) * l1_loss(prediction, target) + opt.lambda_dssim * (1 - score)
            require(bool(torch.isfinite(loss)), "Nonfinite SH-only loss")
            loss.backward()
            if iteration == 1:
                checks = {name: {"finite": bool(torch.isfinite(getattr(model, name).grad).all()),
                                 "max_abs": float(getattr(model, name).grad.abs().max())} for name in SH}
                require(all(v["finite"] and v["max_abs"] > 0 for v in checks.values()), "SH gradient failure")
                manifest["first_step_sh_gradients"] = checks
                write(output / "manifest.json", manifest)
            require(all(getattr(model, name).grad is None for name in FROZEN), "Frozen tensor received gradients")
            optimizer.step()
            if iteration == 1 or iteration % 100 == 0:
                print("SH_REFIT_PROGRESS", iteration, float(loss), time.perf_counter() - start, flush=True)
        torch.cuda.synchronize()
        manifest.update(train_seconds=time.perf_counter() - start,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        camera_order_sha256=order.hexdigest(), frozen_after=fingerprint(model),
                        final_sh=fingerprint(model, SH))
        require(manifest["frozen_after"] == frozen, "Geometry/visibility changed")
        require(manifest["final_sh"] != initial_sh, "Vertex SH did not change")
        saved = scene.save(args.iterations)
        manifest["saved_checkpoint"] = saved
        manifest["saved_checkpoint_sha256"] = sha(saved)
        render_test(f"ours_{args.iterations}_sh_refit")
        require(sha(checkpoint) == source_hash, "Source checkpoint changed")
        manifest.update(status="rendered_sh_refit", source_unchanged=True,
                        finished_unix=time.time(), neural_texture_enabled=False)
        write(output / "manifest.json", manifest)
        print("SH_REFIT_RENDERED", output, flush=True)
    except BaseException as error:
        manifest.update(status="failed", error=repr(error), finished_unix=time.time())
        write(output / "manifest.json", manifest)
        raise


if __name__ == "__main__":
    main()
