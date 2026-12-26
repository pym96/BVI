# Beyond Vertex Interpolation: Mesh-Coupled Residual Appearance for Novel View Synthesis

**AAAI-27** | Jiaxiang Pan, Ting Wu, Jianan Fu, Xin Ai, Rui Yang, Xiaomao Li

[Paper + appendix](https://arxiv.org/abs/2612.14535) · [AAAI-27 poster (PDF)](docs/bvi-aaai27-poster.pdf) · [Poster preview](#aaai-27-poster) · [Benchmark results](#check-the-paper-numbers-first) · [Train on one scene](#train-and-evaluate-one-scene) · [BibTeX](#citation)

Given a connected triangle mesh and a camera pose, the mesh renderer produces a base image from vertex colors. **BVI adds detail between vertices:** at each eligible sample, it locates a point on the triangle with the largest compositing weight. A neural field predicts a color correction there for the current viewing direction. BVI weights that correction and adds it to the base image; the mesh still determines visibility.

![Figure 3: The mesh supplies the base image. Barycentric coordinates on the selected triangle locate a surface point; a hash encoder and MLP predict spherical harmonic coefficients there. Evaluating them for the viewing direction gives the residual used in the final image.](docs/bvi-pipeline.png)

## Check the paper numbers first

Across 13 scenes, BVI reduces mean VGG-LPIPS from **0.329 to 0.260** relative to MeshSplatting at the same train/test rendering scales. To inspect the numbers, all you need is Git and Python 3.10+. The commands below read the [released per-scene scores](reference/scene_metrics.csv); they do not train, render, or recompute metrics from images.

```bash
git clone https://github.com/pym96/BVI.git
cd BVI
for method in ms_4m_1_2 replacement bvi_main; do
  python3 tools/paper_results.py "$method"
done
python3 tools/paper_results.py bvi_main --scene bicycle
```

| Method, matched training/test scales (1 to 2) | PSNR ↑ | SSIM ↑ | VGG-LPIPS ↓ |
| --- | ---: | ---: | ---: |
| MeshSplatting, 4M vertex budget | 24.28 | 0.741 | 0.329 |
| Replacement | 24.16 | 0.771 | 0.267 |
| BVI | 24.76 | 0.776 | 0.260 |

Each row averages held-out views within each scene, then weights the 13 scenes equally. The command also prints the three dataset means used in main Table 1: Mip-NeRF 360 (9 scenes), Tanks and Temples (2), and Deep Blending (2). The single-scene example prints `bicycle  1  23.329  0.665  0.303` for BVI.

![Held-out views with magnified details, arranged left to right as ground truth, MiLo, MeshSplatting and BVI.](docs/bvi-comparison.jpg)

*Figure 4 from the paper.* Compare the pavement and foliage in the bottom two rows: MeshSplatting and BVI use the same evaluation protocol. MiLo is shown for reference.

## AAAI-27 poster

The poster compares the same Garden view from MeshSplatting and BVI, then separates the mesh base, RGB residual magnitude and final rendering. The inset shows the brickwork and leaf edges at twice the display scale.

[Open the A0 PDF (21 MB)](docs/bvi-aaai27-poster.pdf) · [View the PNG](docs/bvi-aaai27-poster.png)

<a href="docs/bvi-aaai27-poster.pdf"><img src="docs/bvi-aaai27-poster.png" width="480" alt="AAAI-27 poster for Beyond Vertex Interpolation. Mean VGG-LPIPS falls from 0.329 to 0.260 across 13 scenes compared with MeshSplatting 4M."></a>

## Install for training

Use Linux, one NVIDIA GPU, a compatible NVIDIA driver, the CUDA toolkit (`nvcc`), a C++17 compiler, Git, and `patch`. Experiments used an A100 40 GB; this is a reference configuration, not a minimum VRAM claim. macOS and CPU-only hosts can check metrics and preview commands but cannot train or render. Do not launch training until the native import check passes.

```bash
git submodule update --init --recursive
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel ninja
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
nvcc --version
python -m pip install --no-build-isolation 'git+https://github.com/NVlabs/tiny-cuda-nn.git@749dd70c5afc5a9dadb85e5652ed65d55e0ba187#subdirectory=bindings/torch'
python -m pip install --no-build-isolation ./submodules/simple-knn
python -m pip install ./submodules/effrdel
bash compile.sh perspective
python -c 'import torch, tinycudann, simple_knn._C, rdel, tetutils; from diff_ntm_rasterization import _C; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(), _C.address_variant)'
```

If the compiler cannot find CUDA, set `CUDA_HOME` to the toolkit installation and put `$CUDA_HOME/bin` on `PATH`. The first VGG evaluation needs pretrained weights; allow downloads or populate the Torch cache beforehand. The training code auto-detects optional [fused SSIM](https://github.com/rahul-goel/fused-ssim); record whether it is installed when comparing runs.

## Prepare the data

For the quickstart, extract just `bicycle` from [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) to `data/360_v2/bicycle/`. For the full benchmark, download both parts of Mip-NeRF 360 and the [Tanks and Temples / Deep Blending COLMAP bundle](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip). Extract or symlink scenes into this layout:

```text
data/
  360_v2/{bicycle,flowers,garden,stump,treehill,room,counter,kitchen,bonsai}/
  colmap_tandt_db/tandt/{truck,train}/
  colmap_tandt_db/db/{drjohnson,playroom}/
```

Each scene needs RGB images and a COLMAP reconstruction under `sparse/0/`. Keep any prepared `normals/`, `depth/`, and `sparse/0/depth_params.json` alongside them: missing priors change the applicable training losses. On first use the loader may write `points3D.ply` next to the COLMAP files. The repository does not redistribute the datasets, supervision priors, or trained checkpoints.

For prepared priors, see the upstream [normal and depth preparation instructions](https://github.com/pym96/mesh-splatting/tree/aac785ed21c499a4140e5c572ed208fe936287b8#readme).

## Train and evaluate one scene

From the repository root, preview the training, rendering and evaluation commands for `bicycle`. This preview needs neither scene files nor CUDA:

```bash
export DATA="$PWD/data" OUT="$PWD/outputs" CUDA_VISIBLE_DEVICES=0
python3 tools/run_experiment.py bvi_main --scene bicycle --dataset-root "$DATA" --run-root "$OUT/bvi_main" --dry-run
```

To produce your own images, complete the [GPU installation](#install-for-training) and [data setup](#prepare-the-data). In the same shell, check the scene, train for 30,000 updates, render held-out views at scale 2, and compare the resulting metrics with the archive:

```bash
python tools/check_data.py --dataset-root "$DATA" --scene bicycle
python tools/run_experiment.py bvi_main --scene bicycle --dataset-root "$DATA" --run-root "$OUT/bvi_main"
python tools/paper_results.py bvi_main --scene bicycle --run-root "$OUT/bvi_main"
```

Under `$OUT/bvi_main/bicycle/`, compare the first held-out view with its reference:

| Path relative to the scene output | Contents |
| --- | --- |
| `test/ours_30000/renders/00000.png` | BVI rendering |
| `test/ours_30000/gt/00000.png` | Ground-truth image for the same camera |
| `per_view.json` | PSNR, SSIM and LPIPS keyed by image filename |
| `results.json` | Mean scores over held-out views |

The final command prints **fresh minus archived** scores. To train on all 13 scenes, omit `--scene bicycle` and use a fresh run root. If you already have per-scene checkpoints, use `--stages render metrics` to skip training.

## Citation

```bibtex
@misc{pan2026vertexinterpolationmeshcoupledresidual,
  title         = {Beyond Vertex Interpolation: Mesh-Coupled Residual Appearance for Novel View Synthesis},
  author        = {Jiaxiang Pan and Ting Wu and Jianan Fu and Xin Ai and Rui Yang and Xiaomao Li},
  year          = {2026},
  eprint        = {2612.14535},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.14535}
}
```

[BibTeX from arXiv](https://arxiv.org/bibtex/2612.14535)

## Beyond the quickstart

The [experiment guide](docs/reproduction.md) maps the main paper and appendix to runnable protocols: vertex-budget controls, loss targets, query density, carrier selection, fixed-mesh refits, camera paths and runtime. It distinguishes published baselines from local experiments and states where historical binaries or training settings are unknown. See the [CLI reference](CLI.md) for individual commands and flags.

Run `python3 -m unittest discover -s tests -v` for the CPU-side release checks. These are not substitutes for building CUDA extensions and rerunning training. For usage and redistribution terms, see [third-party notices](THIRD_PARTY.md), [LICENSE.md](LICENSE.md), and [LICENSE_GS.md](LICENSE_GS.md).
