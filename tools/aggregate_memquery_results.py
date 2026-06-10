#!/usr/bin/env python3
import argparse
import csv
import json
import math
from pathlib import Path


SUMMARY_KEYS = [
    "texture_query_mode",
    "avg_render_ms_per_view",
    "fps",
    "avg_valid_sample_count_per_view",
    "avg_unique_triangle_count_per_view",
    "avg_dense_query_count_per_view",
    "avg_centroid_query_count_per_view",
    "avg_sparse_anchor_query_count_per_view",
    "avg_executed_query_count_per_view",
    "centroid_to_dense_query_ratio",
    "sparse_anchor_to_dense_query_ratio",
    "executed_to_dense_query_ratio",
    "avg_hash_grid_activation_bytes_fp16_per_view",
    "avg_mlp_output_bytes_fp32_per_view",
]

TRAIN_KEYS = [
    "avg_wall_seconds_per_iter",
    "executed_iterations",
    "peak_allocated_mib",
    "peak_reserved_mib",
]

METRIC_KEYS = ["SSIM", "PSNR", "LPIPS"]


def parse_scalar(value):
    value = value.strip()
    if value == "":
        return value
    try:
        if any(ch in value for ch in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value


def parse_summary(path):
    data = {}
    if not path.is_file():
        return data
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        data[key.strip()] = parse_scalar(value)
    return data


def load_metrics(scene_dir, method_name):
    path = scene_dir / "results.json"
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if method_name in payload:
        return payload[method_name]
    if len(payload) == 1:
        return next(iter(payload.values()))
    return {}


def discover_rows(run_root):
    rows = []
    train_summaries = sorted(run_root.rglob("training_time_summary.txt"))
    for train_summary_path in train_summaries:
        scene_dir = train_summary_path.parent
        train_summary = parse_summary(train_summary_path)
        render_summaries = sorted((scene_dir / "test").glob("*/render_time_summary.txt"))
        if not render_summaries:
            rows.append(
                {
                    "run": run_root.name,
                    "scene": scene_dir.name,
                    "scene_dir": str(scene_dir),
                    **{key: train_summary.get(key, "") for key in TRAIN_KEYS},
                }
            )
            continue

        for render_summary_path in render_summaries:
            method_name = render_summary_path.parent.name
            render_summary = parse_summary(render_summary_path)
            metrics = load_metrics(scene_dir, method_name)
            row = {
                "run": run_root.name,
                "scene": scene_dir.name,
                "method": method_name,
                "scene_dir": str(scene_dir),
            }
            row.update({key: train_summary.get(key, "") for key in TRAIN_KEYS})
            row.update({key: render_summary.get(key, "") for key in SUMMARY_KEYS})
            row.update({key: metrics.get(key, "") for key in METRIC_KEYS})
            rows.append(row)
    return rows


def numeric_values(rows, key):
    values = []
    for row in rows:
        value = row.get(key, "")
        if isinstance(value, (int, float)) and not math.isnan(float(value)):
            values.append(float(value))
    return values


def average(values):
    return sum(values) / len(values) if values else ""


def build_average_rows(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["run"], []).append(row)

    avg_keys = TRAIN_KEYS + SUMMARY_KEYS[1:] + METRIC_KEYS
    avg_rows = []
    for run, run_rows in sorted(grouped.items()):
        row = {"run": run, "scene": "AVERAGE", "method": ""}
        modes = sorted({str(r.get("texture_query_mode", "")) for r in run_rows if r.get("texture_query_mode", "") != ""})
        row["texture_query_mode"] = ",".join(modes)
        for key in avg_keys:
            row[key] = average(numeric_values(run_rows, key))
        avg_rows.append(row)
    return avg_rows


def format_value(value):
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def write_csv(rows, path):
    fieldnames = [
        "run",
        "scene",
        "method",
        "texture_query_mode",
        *METRIC_KEYS,
        *TRAIN_KEYS,
        *[key for key in SUMMARY_KEYS if key != "texture_query_mode"],
        "scene_dir",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def print_markdown(rows):
    columns = [
        "run",
        "scene",
        "texture_query_mode",
        "SSIM",
        "PSNR",
        "LPIPS",
        "peak_allocated_mib",
        "peak_reserved_mib",
        "avg_executed_query_count_per_view",
        "executed_to_dense_query_ratio",
        "fps",
    ]
    print("| " + " | ".join(columns) + " |")
    print("| " + " | ".join(["---"] * len(columns)) + " |")
    for row in rows:
        print("| " + " | ".join(format_value(row.get(col, "")) for col in columns) + " |")


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate dense/sparse residual query, memory, render, and metric summaries."
    )
    parser.add_argument("run_roots", nargs="+", type=Path)
    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV output path.")
    parser.add_argument("--averages", action="store_true", help="Print average rows instead of per-scene rows.")
    args = parser.parse_args()

    rows = []
    for run_root in args.run_roots:
        rows.extend(discover_rows(run_root))

    output_rows = build_average_rows(rows) if args.averages else rows
    print_markdown(output_rows)

    if args.csv is not None:
        write_csv(rows, args.csv)
        avg_path = args.csv.with_name(args.csv.stem + "_averages" + args.csv.suffix)
        write_csv(build_average_rows(rows), avg_path)
        print(f"\nWrote per-scene CSV: {args.csv}")
        print(f"Wrote average CSV: {avg_path}")


if __name__ == "__main__":
    main()
