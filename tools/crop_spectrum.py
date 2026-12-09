"""Fig. 1 diagnostic: radial power of signed, area-resolved RGB components."""
import argparse
from pathlib import Path
import numpy as np


def radial_power(rgb, x, y, n):
    if rgb.ndim != 3 or rgb.shape[0] != 3 or min(x, y) < 0 or n < 4 or x+n > rgb.shape[2] or y+n > rgb.shape[1]:
        raise ValueError("Expected CHW RGB and a square crop entirely within the frame")
    lum = np.einsum("c,chw->hw", [0.2126, 0.7152, 0.0722], rgb[:, y:y+n, x:x+n])
    window = np.hanning(n)
    power = np.abs(np.fft.fft2((lum - lum.mean()) * window[:, None] * window[None, :]))**2
    f = np.fft.fftfreq(n) * n
    rings = np.rint(np.hypot(f[:, None], f[None, :])).astype(int)
    count = n // 2 + 1
    mean = np.bincount(rings.ravel(), weights=power.ravel())[:count] / np.bincount(rings.ravel())[:count]
    if not np.isfinite(mean).all() or mean.sum() <= 0:
        raise ValueError("No finite nonzero spectral energy in this crop")
    return mean / mean.sum()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("components", type=Path)
    p.add_argument("--crop", type=int, nargs=3, required=True, metavar=("X", "Y", "SIZE"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with np.load(a.components, allow_pickle=False) as arrays:
        base, residual = [radial_power(arrays[k], *a.crop) for k in ("base", "residual")]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(a.output, np.column_stack((np.arange(len(base)) / a.crop[-1], base, residual)),
               delimiter=",", header="cycles_per_pixel,base,residual", comments="")


if __name__ == "__main__":
    main()
