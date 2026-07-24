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
python render.py -s <dataset> -m <output> --render_scale 2
```

Notes:

- `combined` is the full BVI method.
- `base_only` disables the neural texture branch for controlled mesh-only comparisons.
- `--render_scale <n>` directly sets the render resolution multiplier. The default
  value `0` follows the model's internal training/render scale.
- Runtime summary files are disabled by default. Pass `--log_runtime_summary`
  when collecting training time, render FPS, memory, or query-footprint numbers.

## Create A Video From A Checkpoint

Render an elliptical camera path from the latest existing checkpoint without
running training:

```bash
python create_video.py -m <output> --iteration -1 --save_as output_video.mp4
```

The dataset path is normally recovered from `<output>/cfg_args`. Pass
`-s <dataset>` if that saved path is unavailable. Useful video controls include
`--num_frames`, `--fps`, `--render_scale`, `--render_mode`, and
`--trajectory ellipse|zoom`. Rendered frames are kept under `<output>/traj/renders`.

## Paper Reproduction

The canonical runner reads scene paths and experiment parameters from JSON
instead of embedding workstation-specific rules in shell scripts. The main
method trains at renderer scale 1 and evaluates at scale 2 over the 13 reported
scenes:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_experiment.py bvi_main \
  --dataset-root <dataset_root> \
  --run-root outputs/bvi_main_1_2
```

See `CLI.md` for the candidate-selection and query-granularity ablations, the
fixed-mesh absolute-appearance control, custom scene manifests, stage selection,
and opt-in cost reporting.
