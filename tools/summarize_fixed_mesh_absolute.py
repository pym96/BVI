#!/usr/bin/env python3

import argparse
import json
import statistics
from pathlib import Path


METRICS = ("PSNR", "SSIM", "LPIPS")


def find_absolute_metrics(run_root):
    rows = []
    for result_path in sorted(run_root.glob("*/results.json")):
        with result_path.open("r", encoding="utf-8") as handle:
            result = json.load(handle)
        matching_methods = [
            (name, values)
            for name, values in result.items()
            if "fixed_mesh_absolute" in name
        ]
        if not matching_methods:
            continue
        method, values = matching_methods[-1]
        rows.append(
            {
                "scene": result_path.parent.name,
                "method": method,
                **{metric: float(values[metric]) for metric in METRICS},
            }
        )
    return rows


def load_reference_metrics(reference_root, scene, method):
    result_path = reference_root / scene / "results.json"
    if not result_path.exists():
        return None
    with result_path.open("r", encoding="utf-8") as handle:
        result = json.load(handle)
    if method not in result:
        return None
    return {metric: float(result[method][metric]) for metric in METRICS}


def main():
    parser = argparse.ArgumentParser(
        description="Print the running fixed-mesh absolute-field benchmark mean."
    )
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--reference-method", default="ours_30000")
    args = parser.parse_args()

    rows = find_absolute_metrics(args.run_root)
    if not rows:
        print(f"[fixed-mesh-absolute] no completed metrics under {args.run_root}")
        return

    print("scene\tPSNR\tSSIM\tLPIPS")
    for row in rows:
        print(
            f"{row['scene']}\t{row['PSNR']:.3f}\t"
            f"{row['SSIM']:.3f}\t{row['LPIPS']:.3f}"
        )
    means = {
        metric: statistics.fmean(row[metric] for row in rows)
        for metric in METRICS
    }
    print(
        f"MEAN ({len(rows)} scenes)\t{means['PSNR']:.3f}\t"
        f"{means['SSIM']:.3f}\t{means['LPIPS']:.3f}"
    )

    if args.reference_root is None:
        return
    paired = []
    for row in rows:
        reference = load_reference_metrics(
            args.reference_root,
            row["scene"],
            args.reference_method,
        )
        if reference is not None:
            paired.append((row, reference))
    if not paired:
        print(
            "[fixed-mesh-absolute] no paired BVI metrics found under "
            f"{args.reference_root} for method {args.reference_method}"
        )
        return

    absolute_means = {
        metric: statistics.fmean(row[metric] for row, _ in paired)
        for metric in METRICS
    }
    reference_means = {
        metric: statistics.fmean(reference[metric] for _, reference in paired)
        for metric in METRICS
    }
    print(
        f"PAIRED BVI ({len(paired)} scenes)\t"
        f"{reference_means['PSNR']:.3f}\t"
        f"{reference_means['SSIM']:.3f}\t"
        f"{reference_means['LPIPS']:.3f}"
    )
    print(
        "ABS-BVI DELTA\t"
        f"{absolute_means['PSNR'] - reference_means['PSNR']:+.3f}\t"
        f"{absolute_means['SSIM'] - reference_means['SSIM']:+.3f}\t"
        f"{absolute_means['LPIPS'] - reference_means['LPIPS']:+.3f}"
    )


if __name__ == "__main__":
    main()
