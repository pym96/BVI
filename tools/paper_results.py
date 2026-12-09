"""Tabulate archived or freshly generated metrics; each scene has weight one."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("PSNR", "SSIM", "LPIPS")
SCENES = json.loads((ROOT / "configs/paper_scenes.json").read_text())["scenes"]
GROUPS = {"Mip-NeRF360": [s["name"] for s in SCENES if s["source"].startswith("360_v2/")],
          "Tanks and Temples": ["truck", "train"], "Deep Blending": ["drjohnson", "playroom"],
          "All scenes": [s["name"] for s in SCENES]}


def archived(name):
    rows = {}
    with (ROOT / "reference/scene_metrics.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["experiment"] == name:
                scene = row["scene"]
                if scene in rows:
                    raise ValueError(f"Duplicate {scene}")
                rows[scene] = row
    if set(rows) != set(GROUPS["All scenes"]):
        raise ValueError(f"Unknown or incomplete reference cohort: {name}")
    return rows


def summarize(rows, scenes):
    values = [[float(rows[s][k]) for s in scenes] for k in KEYS]
    if not all(math.isfinite(x) for column in values for x in column):
        raise ValueError("Nonfinite scene metric")
    return [mean(column) for column in values]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", nargs="?", default="bvi_main")
    p.add_argument("--run-root", type=Path, help="Compare fresh per-scene JSON against the reference")
    p.add_argument("--method", default="ours_30000")
    p.add_argument("--filename", default="results.json")
    p.add_argument("--scene", choices=sorted(GROUPS["All scenes"]), help="Report one scene instead of the full cohorts")
    a = p.parse_args()
    try:
        ref = archived(a.experiment)
        groups = {a.scene: [a.scene]} if a.scene else GROUPS
        rows = ref
        if a.run_root:
            rows = {s: json.loads((a.run_root / s / a.filename).read_text())[a.method]
                    for s in (groups[a.scene] if a.scene else GROUPS["All scenes"])}
        print("Scope                 N     PSNR    SSIM   LPIPS" + ("     delta vs archive (P/S/L)" if a.run_root else "   [archived]"))
        for label, scenes in groups.items():
            vals = summarize(rows, scenes)
            delta = [x-y for x,y in zip(vals,summarize(ref,scenes))]
            print(f"{label:20} {len(scenes):2d}  {vals[0]:7.3f}  {vals[1]:.3f}  {vals[2]:.3f}" +
                  ("     " + " / ".join(f"{d:+.4f}" for d in delta) if a.run_root else ""))
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"Cannot report metrics: {exc}\n")


if __name__ == "__main__":
    main()
