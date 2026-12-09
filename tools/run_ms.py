"""MeshSplatting benchmarks; run with the Python interpreter from the MS environment."""
import argparse
import json
import time
from pathlib import Path
import shlex
import subprocess
import sys

from run_experiment import DEFAULT_SCENES, REPO_ROOT, load_scenes, select_scenes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ms-repo", type=Path, required=True)
    ap.add_argument("--dataset-root", type=Path, required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--budget", choices=[4, 5, 8, 10], type=int, default=4, help="Million vertices (configured maximum)")
    ap.add_argument("--protocol", choices=["1_1", "1_2", "4_4"], default="1_2")
    ap.add_argument("--scene", action="append")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    repo = args.ms_repo.resolve()
    train, render = args.protocol.split("_")
    for scene in select_scenes(load_scenes(DEFAULT_SCENES), args.scene):
        data = (args.dataset_root / scene.source).resolve()
        model = (args.run_root / scene.name).resolve()
        common = ["-s", str(data), "-m", str(model), "--eval", "--quiet"]
        commands = [
            ["train.py", *common, "--max_points", str(args.budget*1_000_000), "--upscaling_factor", train, *scene.train_args],
            ["render.py", *common, "--iteration", "30000", "--skip_train", "--render_scaling", render],
            [str(REPO_ROOT / "metrics.py"), "-m", str(model), "--method_filter", "ours_30000"],
        ]
        for cmd in commands:
            argv = [sys.executable, str(repo / cmd[0]), *cmd[1:]]
            print(shlex.join(argv), flush=True)
            if not args.dry_run:
                start = time.perf_counter()
                subprocess.run(argv, cwd=repo, check=True)
                if cmd[0] == "train.py":
                    (model / "training_wall_time.json").write_text(json.dumps({
                        "wall_seconds": time.perf_counter() - start, "includes_process_startup": True,
                        "protocol": args.protocol, "vertex_budget_millions": args.budget,
                    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
