# Beyond Vertex Interpolation: Mesh-Coupled Residual Appearance for Novel View Synthesis

**AAAI-27** | Jiaxiang Pan, Ting Wu, Jianan Fu, Xin Ai, Rui Yang, Xiaomao Li

[Paper and appendix (arXiv)](https://arxiv.org/abs/2612.14535) · [Citation](#citation)

BVI keeps the connected mesh and its visibility model. At each eligible rasterization sample, a small field predicts a view-dependent color correction on a visible triangle. The correction adds detail between vertices without adding vertices.

[One-scene quickstart](#train-and-evaluate-one-scene) · [Paper experiment recipes](docs/reproduction.md) · [Per-scene results](reference/scene_metrics.csv) · [CLI reference](CLI.md)

## Check the paper numbers first

No GPU, datasets, or Python packages needed for this step (Python 3.10+). These commands summarize **archived measurements**, not a new training run.

```bash
git clone --recursive https://github.com/pym96/BVI.git
cd BVI
python3 tools/paper_results.py bvi_main
python3 tools/paper_results.py bvi_main --scene bicycle
```

| Method, matched training/test scales (1 to 2) | PSNR ↑ | SSIM ↑ | VGG-LPIPS ↓ |
| --- | ---: | ---: | ---: |
| MeshSplatting, 4M vertex budget | 24.28 | 0.741 | 0.329 |
| Replacement | 24.16 | 0.771 | 0.267 |
| BVI | 24.76 | 0.776 | 0.260 |

Each of the 13 scenes has equal weight. Scores are averaged over held-out views **within** each scene first. For the nine/two/two scene breakdown used in main Table 1, run the same command with `ms_4m_1_2`, `replacement`, or `bvi_main`.

## Install for training

Use Linux, one NVIDIA GPU, a compatible NVIDIA driver, the CUDA toolkit (`nvcc`), a C++17 compiler, Git, and `patch`. Experiments used an A100 40 GB; this is a reference configuration, not a minimum VRAM claim. macOS and CPU-only hosts can check metrics and preview commands but cannot train or render. Do not launch training until the native import check passes.

```bash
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

Download both parts of [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) and the [Tanks and Temples / Deep Blending COLMAP bundle](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip). Extract or symlink the scene directories as follows. One scene is enough for the quickstart.

```text
data/
  360_v2/{bicycle,flowers,garden,stump,treehill,room,counter,kitchen,bonsai}/
  colmap_tandt_db/tandt/{truck,train}/
  colmap_tandt_db/db/{drjohnson,playroom}/
```

Each scene needs RGB images and a COLMAP reconstruction under `sparse/0/`. Keep any prepared `normals/`, `depth/`, and `sparse/0/depth_params.json` alongside them: missing priors change the applicable training losses. On first use the loader may write `points3D.ply` next to the COLMAP files. The repository does not redistribute the datasets, supervision priors, or trained checkpoints.

For prepared priors, see the upstream [normal and depth preparation instructions](https://github.com/pym96/mesh-splatting/tree/aac785ed21c499a4140e5c572ed208fe936287b8#readme).

## Train and evaluate one scene

Run these commands from the repository root. Omit `--dry-run` only on a configured GPU host. The real command trains for 30,000 updates, renders held-out views at scale 2, then evaluates paired images.

```bash
export DATA="$PWD/data" OUT="$PWD/outputs" CUDA_VISIBLE_DEVICES=0
python tools/check_data.py --dataset-root "$DATA" --scene bicycle
python tools/run_experiment.py bvi_main --scene bicycle --dataset-root "$DATA" --run-root "$OUT/bvi_main" --dry-run
python tools/run_experiment.py bvi_main --scene bicycle --dataset-root "$DATA" --run-root "$OUT/bvi_main"
python tools/paper_results.py bvi_main --scene bicycle --run-root "$OUT/bvi_main"
```

Look in `outputs/bvi_main/bicycle/test/ours_30000/{renders,gt}/` for the images, `results.json` for means, and `per_view.json` for individual views. The last command reports **fresh minus archived** values. It does not treat a rounded match as proof of identical training. To run the full benchmark, omit `--scene bicycle` and use a fresh run root. Use `--stages render metrics` to evaluate existing per-scene checkpoints without retraining.

## Citation

> Jiaxiang Pan, Ting Wu, Jianan Fu, Xin Ai, Rui Yang, and Xiaomao Li. Beyond Vertex Interpolation: Mesh-Coupled Residual Appearance for Novel View Synthesis. AAAI-27.

[BibTeX from arXiv](https://arxiv.org/bibtex/2612.14535)

## Beyond the quickstart

The [experiment guide](docs/reproduction.md) maps the main paper and appendix to runnable protocols: vertex-budget controls, loss targets, query density, carrier selection, fixed-mesh refits, camera paths and runtime. It distinguishes published baselines from local experiments and states where historical binaries or training settings are unknown.

Run `python3 -m unittest discover -s tests -v` for the CPU-side release checks. These are not substitutes for building CUDA extensions and rerunning training. For usage and redistribution terms, see [third-party notices](THIRD_PARTY.md), [LICENSE.md](LICENSE.md), and [LICENSE_GS.md](LICENSE_GS.md).
