#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys


def find_checkpoint(scene_dir: Path, iteration: int) -> Path | None:
    preferred = scene_dir / "point_cloud" / f"iteration_{iteration}" / "point_cloud_state_dict.pt"
    if preferred.exists():
        return preferred

    point_cloud_dir = scene_dir / "point_cloud" / f"iteration_{iteration}"
    if point_cloud_dir.exists():
        hits = sorted(point_cloud_dir.glob("*.pt")) + sorted(point_cloud_dir.glob("*.pth"))
        if hits:
            return max(hits, key=lambda path: path.stat().st_size)

    hits = sorted(scene_dir.glob("**/point_cloud_state_dict.pt"))
    if hits:
        return max(hits, key=lambda path: path.stat().st_size)
    return None


def scene_dirs(run_dir: Path) -> list[Path]:
    skip_names = {"test", "point_cloud", "__pycache__"}
    scenes = []
    for child in sorted(run_dir.iterdir()):
        if child.is_dir() and child.name not in skip_names and not child.name.startswith("."):
            scenes.append(child)
    return scenes


def summarize(run_dir: Path, iteration: int) -> list[dict[str, str]]:
    rows = []
    for scene_dir in scene_dirs(run_dir):
        checkpoint = find_checkpoint(scene_dir, iteration)
        if checkpoint is None:
            rows.append(
                {
                    "scene": scene_dir.name,
                    "checkpoint": "MISSING",
                    "size_bytes": "",
                    "size_mib": "",
                }
            )
            continue

        size_bytes = checkpoint.stat().st_size
        rows.append(
            {
                "scene": scene_dir.name,
                "checkpoint": str(checkpoint),
                "size_bytes": str(size_bytes),
                "size_mib": f"{size_bytes / 1024 / 1024:.3f}",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize checkpoint storage footprint for all scene folders in one run directory."
    )
    parser.add_argument("run_dir", type=Path, help="Run directory containing scene subdirectories.")
    parser.add_argument("--iteration", type=int, default=30000, help="Checkpoint iteration to prefer.")
    parser.add_argument("--output", type=Path, default=None, help="Optional CSV output path. Defaults to stdout.")
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise SystemExit(f"Run directory does not exist: {run_dir}")

    rows = summarize(run_dir, args.iteration)
    fieldnames = ["scene", "checkpoint", "size_bytes", "size_mib"]

    if args.output is None:
        writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    found = sum(1 for row in rows if row["checkpoint"] != "MISSING")
    missing = len(rows) - found
    print(
        f"[summarize_model_size.py] scenes={len(rows)} found={found} missing={missing}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
