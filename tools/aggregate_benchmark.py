#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path


OUTDOOR_SCENES = {"bicycle", "garden", "stump"}
INDOOR_SCENES = {"room", "counter", "kitchen", "bonsai"}
TANDT_SCENES = {"train", "truck"}
DEEP_BLENDING_SCENES = {"drjohnson", "playroom"}


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload):
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def extract_primary_metrics(results_dict):
    if not results_dict:
        return None

    def method_key(name):
        if name.startswith("ours_"):
            try:
                return int(name.split("_", 1)[1])
            except ValueError:
                return -1
        return -1

    best_method = sorted(results_dict.keys(), key=method_key)[-1]
    return {"method": best_method, "metrics": results_dict[best_method]}


def average_metric(scene_entries, metric_name):
    values = [entry["metrics"][metric_name] for entry in scene_entries if metric_name in entry["metrics"]]
    if not values:
        return None
    return sum(values) / len(values)


def build_group_summary(group_name, scene_entries):
    summary = {
        "group": group_name,
        "num_scenes": len(scene_entries),
        "scene_names": [entry["scene_name"] for entry in scene_entries],
        "macro": {},
    }
    for metric in ("SSIM", "PSNR", "LPIPS", "MSE"):
        value = average_metric(scene_entries, metric)
        if value is not None:
            summary["macro"][metric] = value

    if "MSE" in summary["macro"] and summary["macro"]["MSE"] > 0:
        summary["macro"]["PSNR_from_mean_MSE"] = 20.0 * math.log10(1.0 / math.sqrt(summary["macro"]["MSE"]))
    return summary


def render_markdown(run_name, groups, scene_entries):
    lines = [
        f"# NTM Benchmark Aggregate: {run_name}",
        "",
        "## Group Averages",
        "",
    ]

    for group_name, group_summary in groups.items():
        macro = group_summary["macro"]
        lines.append(f"### {group_name}")
        lines.append("")
        lines.append(f"- Scenes: `{group_summary['num_scenes']}`")
        parts = []
        for metric in ("SSIM", "PSNR", "LPIPS", "MSE", "PSNR_from_mean_MSE"):
            if metric in macro:
                parts.append(f"{metric}={macro[metric]:.6f}")
        lines.append("- " + ", ".join(parts))
        lines.append("")

    lines.extend(["## Per-scene", ""])
    for entry in scene_entries:
        metrics = entry["metrics"]
        pieces = [
            f"SSIM={metrics.get('SSIM', float('nan')):.6f}",
            f"PSNR={metrics.get('PSNR', float('nan')):.6f}",
            f"LPIPS={metrics.get('LPIPS', float('nan')):.6f}",
        ]
        if "MSE" in metrics:
            pieces.append(f"MSE={metrics['MSE']:.6f}")
        lines.append(f"- `{entry['scene_name']}`: " + ", ".join(pieces))
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Aggregate ntm-splatting benchmark metrics.")
    parser.add_argument("--run_name", required=True, help="Run name under outputs/<run_name>/...")
    parser.add_argument("--suite", default="paper_main", help="Suite key from configs/benchmark_suites.json")
    parser.add_argument("--model_root", default="outputs", help="Root directory containing per-scene model folders")
    args = parser.parse_args()

    script_path = Path(__file__).resolve()
    repo_root = script_path.parents[1]
    suites = load_json(repo_root / "configs" / "benchmark_suites.json")
    if args.suite not in suites:
        raise SystemExit(f"Unknown suite: {args.suite}")

    suite_scenes = suites[args.suite]["scenes"]
    run_root = repo_root / args.model_root / args.run_name
    scene_entries = []

    for scene_name in suite_scenes:
        results_path = run_root / scene_name / "results.json"
        if not results_path.exists():
            continue
        primary = extract_primary_metrics(load_json(results_path))
        if not primary:
            continue
        scene_entries.append(
            {
                "scene_name": scene_name,
                "method": primary["method"],
                "metrics": primary["metrics"],
            }
        )

    if not scene_entries:
        raise SystemExit(f"No scene metrics found under {run_root}")

    tandt_entries = [entry for entry in scene_entries if entry["scene_name"] in TANDT_SCENES]
    db_entries = [entry for entry in scene_entries if entry["scene_name"] in DEEP_BLENDING_SCENES]
    outdoor_entries = [entry for entry in scene_entries if entry["scene_name"] in OUTDOOR_SCENES]
    indoor_entries = [entry for entry in scene_entries if entry["scene_name"] in INDOOR_SCENES]
    m360_entries = [entry for entry in scene_entries if entry["scene_name"] in OUTDOOR_SCENES | INDOOR_SCENES]

    groups = {
        "overall": build_group_summary("overall", scene_entries),
    }
    if tandt_entries:
        groups["tandt"] = build_group_summary("tandt", tandt_entries)
    if db_entries:
        groups["deep_blending"] = build_group_summary("deep_blending", db_entries)
    if outdoor_entries:
        groups["m360_outdoor"] = build_group_summary("m360_outdoor", outdoor_entries)
    if indoor_entries:
        groups["m360_indoor"] = build_group_summary("m360_indoor", indoor_entries)
    if m360_entries:
        groups["m360_all"] = build_group_summary("m360_all", m360_entries)

    payload = {
        "run_name": args.run_name,
        "suite": args.suite,
        "groups": groups,
        "per_scene": scene_entries,
    }

    write_json(run_root / "benchmark_summary.json", payload)
    (run_root / "benchmark_summary.md").write_text(
        render_markdown(args.run_name, groups, scene_entries),
        encoding="utf-8",
    )
    print(f"Wrote benchmark summary to {run_root / 'benchmark_summary.json'}")


if __name__ == "__main__":
    main()
