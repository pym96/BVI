# Ntm-Splatting

If no micromamba
```bash
 "${SHELL}" <(curl -L micro.mamba.pm/install.sh)
```

```bash
git clone https://github.com/pym96/ntm_splatting.git --recursive
cd ntm_splatting
```

```bash
micromamba create -n ntm_splatting python=3.11
micromamba activate ntm_splatting
micromamba install -c nvidia cuda-toolkit=12.6.0

pip install torch==2.7.1 torchvision==0.22.1
pip install -r requirements.txt
pip install --no-build-isolation git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch
'2.7.1+cu126'
```


```bash
bash compile.sh
cd submodules/simple-knn
pip install . --no-build-isolation
cd submodules/effrdel
pip install -e .
```

```bash
pip install --no-build-isolation git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch
```

[Optional] We integrated the drop-in replacements from [Taming-3dgs](https://humansensinglab.github.io/taming-3dgs/)<sup>1</sup> with [fused ssim](https://github.com/rahul-goel/fused-ssim/tree/main) into the original codebase to speed up training times. To install fused_ssim. you just have to install:
```
# Install from GitHub (recommended)
pip install git+https://github.com/rahul-goel/fused-ssim/ --no-build-isolation

# Or clone and install locally
git clone https://github.com/rahul-goel/fused-ssim.git
cd fused-ssim
pip install . --no-build-isolation
```
The codebase will automatically switch to fused_ssim after installation.

## Minimal Usage

Train the full method:

```bash
python train.py -s <dataset> -m <output> --render_mode combined --eval
```

Render-mode controls:

```bash
python train.py -s <dataset> -m <output> --render_mode base_only --eval
python train.py -s <dataset> -m <output> --render_mode combined --eval
```

Residual visualization from a trained combined checkpoint:

```bash
python render.py -m <output> --render_mode residual_only --skip_train
```

Notes:

- `residual_only` is primarily a visualization/analysis mode for a trained `combined` checkpoint.
- Training from scratch with `--render_mode residual_only` is not the recommended paper setting, because the branch no longer behaves as a strict residual on top of the base path.
- `combined` is the full method; `base_only` and `residual_only` are analysis/control modes.
