"""Plan or run post-training controls from existing per-scene checkpoints."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from run_experiment import DEFAULT_SCENES, REPO_ROOT, load_scenes, select_scenes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", choices=["fixed-pair", "sh-refit", "paths", "frozen-ms", "image-cost"])
    p.add_argument("--dataset-root", required=True, type=Path)
    p.add_argument("--source-run-root", required=True, type=Path)
    p.add_argument("--run-root", required=True, type=Path)
    p.add_argument("--scene", action="append")
    p.add_argument("--ms-repo", type=Path, help="MeshSplatting checkout for frozen-ms or MS image-cost")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.control == "frozen-ms" and (not a.ms_repo or (a.scene and a.scene != ["bicycle"])):
        p.error("frozen-ms requires --ms-repo and runs on bicycle only")
    selection = ["bicycle"] if a.control == "frozen-ms" else a.scene
    for scene in select_scenes(load_scenes(DEFAULT_SCENES), selection):
        model = a.source_run_root.resolve() / scene.name
        parent = a.run_root.resolve()
        dest = parent / scene.name
        if dest == model or dest in model.parents or model in dest.parents:
            p.error("Use a separate output root, outside the source checkpoint")
        dataset = (a.dataset_root / scene.source).resolve()
        scripts = REPO_ROOT / "tools/controls"
        common = ["--source_model_path", model, "--control_parent", parent, "-s", dataset, "--eval", "--data_device", "cpu"]
        metrics = REPO_ROOT / "metrics.py"
        if a.control == "fixed-pair":
            jobs = [[scripts / "fixed_pair.py", *common],
                    [metrics, "-m", dest / "residual", dest / "replacement"]]
        elif a.control == "sh-refit":
            jobs = [[scripts / "sh_refit.py", *common], [metrics, "-m", dest]]
        elif a.control == "paths":
            jobs = [[scripts / "camera_path.py", "--model", model, "--source-path", dataset, "--output", dest / label,
                     "--frames", count, "--span", span] for label, count, span in [("full",19,1),("local",33,.02)]]
        elif a.control == "frozen-ms":
            jobs = [[scripts / "frozen_ms.py", "--bvi-repo", REPO_ROOT, "--ms-repo", a.ms_repo.resolve(),
                     "--source", model, "--source-path", dataset, "--output", dest]]
        else:
            jobs = [[scripts / "image_cost.py", "--backend", "ms" if a.ms_repo else "bvi", "--model", model,
                     "--source-path", dataset, "--output", dest / "cost.json",
                     *(["--ms-repo", a.ms_repo.resolve()] if a.ms_repo else [])]]
        if not a.dry_run:
            ck = model / "point_cloud/iteration_30000/point_cloud_state_dict.pt"
            if not ck.is_file() or not dataset.is_dir():
                p.error(f"Missing source checkpoint {ck} or dataset {dataset}")
        for job in jobs:
            command = [sys.executable, *map(str, job)]
            print(shlex.join(command), flush=True)
            if not a.dry_run:
                subprocess.run(command, cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    main()
