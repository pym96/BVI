"""CPU diagnostic for the L1 field gradients of the composed and branch losses."""
import torch
from torch.nn import functional as F


def gradients(scale, mode):
    rng = torch.Generator().manual_seed(7)
    base, field = (torch.randn(1, 3, 6*scale, 8*scale, generator=rng, dtype=torch.float64) for _ in range(2))
    field.requires_grad_()
    gt = torch.randn(1, 3, 6, 8, generator=rng, dtype=torch.float64)
    def down(x, method):
        return F.interpolate(x, size=(6, 8), mode=method, **({"align_corners": False} if method == "bilinear" else {}))
    shared = (down(base + field, "area") - gt).abs().mean()
    branch = (down(field, mode) - (gt - down(base, mode).detach())).abs().mean()
    return (torch.autograd.grad(shared, field)[0] - torch.autograd.grad(branch, field)[0]).abs().max().item()


if __name__ == "__main__":
    for scale in (2, 3, 4):
        same, mixed = gradients(scale, "area"), gradients(scale, "bilinear")
        print(f"{scale}x max gradient difference: area/area={same:.3g}, area/bilinear={mixed:.3g}")
        if same > 1e-12 or (scale == 2 and mixed > 1e-12) or (scale > 2 and mixed <= 1e-12):
            raise SystemExit("Unexpected gradient relationship")
