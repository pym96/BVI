#
# The original code is under the following copyright:
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE_GS.md file.
#
# For inquiries contact george.drettakis@inria.fr
#
# The modifications of the code are under the following copyright:
# Copyright (C) 2025, University of Liege
# TELIM research group, http://www.telecom.ulg.ac.be/
# All rights reserved.
# The modifications are under the LICENSE.md file.
#
# For inquiries contact jan.held@uliege.be
#

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch
import torchvision.transforms.functional as tf
from tqdm import tqdm

from lpipsPyTorch.modules.lpips import LPIPS
from utils.image_utils import psnr
from utils.loss_utils import ssim


def image_tensor(path):
    with Image.open(path) as image:
        return tf.to_tensor(image.convert("RGB")).unsqueeze(0).cuda()


@torch.inference_mode()
def evaluate(model_paths, method_filter=None, results_name="results.json", per_view_name="per_view.json"):
    distance = LPIPS(net_type="vgg").cuda().eval()
    for root in map(Path, model_paths):
        test = root / "test"
        methods = sorted(set(method_filter or (p.name for p in test.iterdir() if p.is_dir())))
        if not methods:
            raise ValueError(f"No render methods found in {test}")
        means, views = {}, {}
        for method in methods:
            renders, gt = test / method / "renders", test / method / "gt"
            names = sorted(p.name for p in renders.glob("*.png"))
            if not names or set(names) != {p.name for p in gt.glob("*.png")}:
                raise ValueError(f"Expected matching, nonempty rendered/reference PNG sets in {test / method}")
            scores = {k: {} for k in ("PSNR", "SSIM", "LPIPS")}
            for name in tqdm(names, desc=f"{root.name}/{method}"):
                x, y = image_tensor(renders / name), image_tensor(gt / name)
                if x.shape != y.shape:
                    raise ValueError(f"Image size mismatch for {name}: {x.shape} vs {y.shape}")
                for k, value in (("PSNR", psnr(x,y)), ("SSIM", ssim(x,y)), ("LPIPS", distance(x,y))):
                    scores[k][name] = value.item()
            views[method] = scores
            means[method] = {k: sum(v.values()) / len(names) for k, v in scores.items()}
            print(method, means[method])
        for name, values in ((results_name, means), (per_view_name, views)):
            (root / name).write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Evaluate saved render/reference PNG pairs")
    parser.add_argument('--model_paths', '-m', required=True, nargs="+", type=str, default=[])
    parser.add_argument(
        "--method_filter",
        nargs="+",
        default=None,
        help="Optional exact method folder names to evaluate, e.g. ours_30000_base_only_r2.",
    )
    parser.add_argument("--results_name", default="results.json", type=str)
    parser.add_argument("--per_view_name", default="per_view.json", type=str)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    evaluate(args.model_paths, args.method_filter, args.results_name, args.per_view_name)
