# NTM Splatting Experiment CLI

This document fixes the local training, rendering, and metrics protocol used for the residual appearance experiments.

## Rebuild After CUDA Changes

The candidate-triangle selector is implemented in the CUDA rasterizer. Rebuild before running ablation 2:

```bash
bash compile.sh
```

## Dataset Root

The all-scene scripts expect this layout:

```text
<dataset_root>/
  colmap_tandt_db/tandt/{truck,Caterpillar,Barn,Ignatius,Meetingroom,Courthouse}
  colmap_tandt_db/db/{drjohnson,playroom}
  360_v2/{bicycle,garden,stump,flowers,treehill,room,counter,kitchen,bonsai}
```

Use a bare run name by default. The output path is:

```text
outputs/<run_name>/<scene_name>
```

## Main Method

Main dense residual setting:

```bash
CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_dense_scale1_local.sh \
  rnac_main_dense_scale1 \
  /data/public/wrt/vision/pjx/dataset \
  --texture_candidate_mode max_alpha_transmittance \
  --texture_loss_target residual \
  --image_loss_weight 1
```

`run_all_dense_scale1_local.sh` sets:

```text
--texture_query_mode dense
--texture_limit 1
--texture_upsample_cap 1
```

Additional flags passed after the dataset root override these defaults if repeated.

## Ablation 1: Residual Sampling Density

Sample-wise residual query, the main method:

```bash
CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_dense_scale1_local.sh \
  ab1_samplewise \
  /data/public/wrt/vision/pjx/dataset \
  --texture_query_mode dense \
  --texture_limit 1 \
  --texture_candidate_mode max_alpha_transmittance
```

Primitive-constant centroid residual query:

```bash
CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_dense_scale1_local.sh \
  ab1_centroid \
  /data/public/wrt/vision/pjx/dataset \
  --texture_query_mode centroid \
  --texture_limit 1 \
  --texture_candidate_mode max_alpha_transmittance
```

MeshSplatting/base-only comparison should be reported from the aligned MeshSplatting baseline, not from a residual branch run with disabled texture unless explicitly stated.

## Ablation 2: Candidate Triangle Selection

This ablation tests which candidate triangle should receive residual compensation for a rasterization sample.

Nearest-depth selector:

```bash
CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_dense_scale1_local.sh \
  ab2_nearest_depth_k1 \
  /data/public/wrt/vision/pjx/dataset \
  --texture_candidate_mode nearest_depth \
  --texture_limit 1
```

Max-alpha selector:

```bash
CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_dense_scale1_local.sh \
  ab2_max_alpha_k1 \
  /data/public/wrt/vision/pjx/dataset \
  --texture_candidate_mode max_alpha \
  --texture_limit 1
```

Max alpha-transmittance selector, main method:

```bash
CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_dense_scale1_local.sh \
  ab2_max_alpha_transmittance_k1 \
  /data/public/wrt/vision/pjx/dataset \
  --texture_candidate_mode max_alpha_transmittance \
  --texture_limit 1
```

Top-2 alpha-transmittance selector, quality upper-bound / cost comparison:

```bash
CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_dense_scale1_local.sh \
  ab2_max_alpha_transmittance_k2 \
  /data/public/wrt/vision/pjx/dataset \
  --texture_candidate_mode max_alpha_transmittance \
  --texture_limit 2
```

For the paper table, compare quality metrics together with query footprint from `render_time_summary.txt`.

## Render-Only And Metrics

Training uses `--texture_upsample_cap 1`. For final reporting, rerender existing checkpoints with render scale 2:

```bash
RENDER_UPSAMPLE_CAP=2 CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_render_metrics_local.sh \
  ab2_max_alpha_transmittance_k1 \
  /data/public/wrt/vision/pjx/dataset \
  --texture_candidate_mode max_alpha_transmittance \
  --texture_limit 1
```

For the top-2 run, keep `--texture_limit 2` during rerender:

```bash
RENDER_UPSAMPLE_CAP=2 CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_render_metrics_local.sh \
  ab2_max_alpha_transmittance_k2 \
  /data/public/wrt/vision/pjx/dataset \
  --texture_candidate_mode max_alpha_transmittance \
  --texture_limit 2
```

Do not pass `--texture_upsample_cap` to the render-only script. Use `RENDER_UPSAMPLE_CAP=<n>` instead.

## Outputs To Collect

Metrics are written by `metrics.py` under each model root. Render timing and query-footprint summaries are written to:

```text
outputs/<run_name>/<scene_name>/test/ours_30000/render_time_summary.txt
```

Important fields for ablation 2:

```text
texture_candidate_mode
texture_query_mode
candidate_count
valid_sample_count
dense_query_count
executed_query_count
hash_grid_activation_elements
mlp_output_elements
fps
```

Interpretation:

```text
K=1 max_alpha_transmittance: dominant contributor residual compensation.
K=2 max_alpha_transmittance: multi-contributor residual upper bound with higher query cost.
nearest_depth: geometry-only selector.
max_alpha: opacity-only selector.
```
