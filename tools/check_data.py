"""Check the paper's COLMAP scene layout without importing PyTorch."""
import argparse
from pathlib import Path
from run_experiment import DEFAULT_SCENES, load_scenes, select_scenes


def inspect(root):
    sparse = root / "sparse/0"
    missing = []
    if not any(p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"} for p in (root / "images").glob("*")):
        missing.append("images/ (no RGB images)")
    if not any(all((sparse / (name + suffix)).is_file() for name in ("cameras", "images"))
               for suffix in (".bin", ".txt")):
        missing.append("sparse/0/{cameras,images}.bin or .txt")
    if not any((sparse / ("points3D" + ext)).is_file() for ext in (".ply", ".bin", ".txt")):
        missing.append("sparse/0/points3D.{ply,bin,txt}")
    optional = [s for s in ("depth", "normals", "sparse/0/depth_params.json") if not (root / s).exists()]
    return missing, optional


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", required=True, type=Path)
    p.add_argument("--scene", action="append")
    a = p.parse_args()
    failed = False
    for scene in select_scenes(load_scenes(DEFAULT_SCENES), a.scene):
        missing, optional = inspect(a.dataset_root / scene.source)
        failed |= bool(missing)
        print(f"{scene.name}: " + ("missing " + ", ".join(missing) if missing else "RGB/COLMAP present"))
        if optional:
            print("  Missing optional supervision inputs: " + ", ".join(optional))
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
