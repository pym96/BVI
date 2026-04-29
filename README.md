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
