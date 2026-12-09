# BVI experiment CLI

Start with the [one-scene quickstart](README.md) or the [paper-to-command map](docs/reproduction.md).

`tools/run_experiment.py` is the single orchestration interface for training,
rendering, and metrics. Dataset layout and experiment protocol are separate
inputs:

- `configs/paper_scenes.json` maps scene names to paths relative to a dataset
  root and records scene-specific training arguments such as `--indoor`.
- `configs/paper_experiments.json` defines the BVI main method, ablations,
  controls, scales, and stage-specific arguments.

The runner contains no workstation path, benchmark scene-name rule, or
train-versus-render flag heuristic.

## Main Method

The canonical paper protocol trains at renderer scale 1 and evaluates at scale
2 over the reported 13 scenes:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_experiment.py bvi_main \
  --dataset-root /path/to/datasets \
  --run-root outputs/bvi_main_1_2
```

Every model is stored at `<run-root>/<scene>`. The default lifecycle is:

```text
train.py -> render.py -> metrics.py
```

Use `--dry-run` to inspect the exact commands without checking paths or starting
a process:

```bash
python tools/run_experiment.py bvi_main \
  --dataset-root /path/to/datasets \
  --run-root outputs/bvi_main_1_2 \
  --scene garden \
  --dry-run
```

Repeat `--scene` for an ordered pilot subset. Override lifecycle stages when
resuming an existing run:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_experiment.py bvi_main \
  --dataset-root /path/to/datasets \
  --run-root outputs/bvi_main_1_2 \
  --stages render metrics
```

Missing datasets, source checkpoints, or render-only model roots fail a
preflight before any scene starts. `--allow-missing-scenes` opts into partial
runs explicitly.

## Experiment Catalog

The bundled catalog contains:

| Experiment | Purpose | Default stages |
| --- | --- | --- |
| `bvi_main` | Matched 1→2 full BVI method | train, render, metrics |
| `bvi_main_cost` | Main method with timing/query summaries | train, render, metrics |
| `base_only_control` | Internal base-only render-mode control | train, render, metrics |
| `ab1_centroid` | Primitive-constant centroid query | train, render, metrics |
| `ab1_sparse_anchor_render` | 3V+C inference diagnostic | render, metrics |
| `ab2_nearest_depth_k1` | Nearest-depth carrier | train, render, metrics |
| `ab2_max_alpha_k1` | Maximum-opacity carrier | train, render, metrics |
| `ab2_max_alpha_transmittance_k1` | Maximum-contribution carrier | train, render, metrics |
| `ab2_max_alpha_transmittance_k2` | Top-2 contribution carrier | train, render, metrics |
| `fixed_mesh_absolute` | Absolute neural appearance on a frozen BVI mesh | train, render, metrics |
| `shared_image`, `branch_gt` | Shared-only and direct branch-target controls | train, render, metrics |
| `replacement` | Joint local replacement, scene-specific affine build | train, render, metrics |
| `field_off`, `affine_on` | Evaluate stored checkpoint, leaving main scores untouched | render, metrics |

Run any trainable ablation by changing only the experiment name and run root:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_experiment.py ab2_nearest_depth_k1 \
  --dataset-root /path/to/datasets \
  --run-root outputs/ab2_nearest_depth_k1
```

The sparse-anchor diagnostic rerenders a completed sample-wise BVI run, so its
run root points to that checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_experiment.py ab1_sparse_anchor_render \
  --dataset-root /path/to/datasets \
  --run-root outputs/bvi_main_1_2
```

For the fixed-mesh absolute-appearance control, also provide the completed BVI
run whose per-scene geometry is frozen:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/run_experiment.py fixed_mesh_absolute \
  --dataset-root /path/to/datasets \
  --run-root outputs/fixed_mesh_absolute_1_2 \
  --source-run-root outputs/bvi_main_1_2
```

Aggregate that control after completion:

```bash
python tools/summarize_fixed_mesh_absolute.py \
  outputs/fixed_mesh_absolute_1_2 \
  --reference-root outputs/bvi_main_1_2
```

## Custom Datasets

Pass a different scene manifest with `--scenes-file`. Relative `source` values
are resolved under `--dataset-root`; absolute values are accepted for manifests
that span multiple roots.

```json
{
  "version": 1,
  "scenes": [
    {
      "name": "outdoor_scene",
      "source": "collection/outdoor_scene"
    },
    {
      "name": "indoor_scene",
      "source": "collection/indoor_scene",
      "train_args": ["--indoor"]
    }
  ]
}
```

Scene-level `train_args`, `render_args`, and `metrics_args` are passed only to
their named stage.

## Custom Experiments

Pass another catalog with `--catalog`. A profile contains shared protocol
settings; an experiment selects a profile and adds only its delta:

```json
{
  "version": 1,
  "profiles": {
    "residual_1_2": {
      "workflow": "bvi",
      "render_mode": "combined",
      "iteration": 30000,
      "train_scale": 1,
      "render_scale": 2,
      "stages": ["train", "render", "metrics"],
      "train_args": [
        "--texture_loss_target", "residual",
        "--image_loss_weight", "1"
      ]
    }
  },
  "experiments": {
    "my_variant": {
      "profile": "residual_1_2",
      "train_args": [
        "--texture_candidate_mode", "nearest_depth",
        "--texture_limit", "1"
      ]
    }
  }
}
```

Run it with:

```bash
python tools/run_experiment.py my_variant \
  --catalog /path/to/catalog.json \
  --scenes-file /path/to/scenes.json \
  --dataset-root /path/to/datasets \
  --run-root outputs/my_variant
```

The runner owns source/model paths, iteration, scale, render mode, render tag,
and lifecycle flags. Putting one of those flags in a manifest or catalog is a
configuration error. This prevents downstream arguments from silently
overriding the protocol.

## Cost Reporting

`bvi_main_cost` enables `--log_runtime_summary` for both training and rendering.
Training summaries are written under each model directory; render timing and
query-footprint summaries are written under the selected
`test/ours_<iteration>` method directory. Aggregate them with:

```bash
python tools/aggregate_memquery_results.py outputs/bvi_main_cost
```

The candidate selector is implemented in the CUDA rasterizer. Rebuild with
`bash compile.sh` before running candidate-selection ablations after CUDA source
changes.
