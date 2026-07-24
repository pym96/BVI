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
  colmap_tandt_db/tandt/{truck,train}
  colmap_tandt_db/db/{drjohnson,playroom}
  360_v2/{bicycle,garden,stump,flowers,treehill,room,counter,kitchen,bonsai}
```

Use a bare run name by default. The output path is:

```text
outputs/<run_name>/<scene_name>
```

## Main Method

The canonical paper launcher trains and evaluates exactly the 13 reported
scenes. It uses renderer scale 1 during training and scale 2 for the final
test-set render and metrics:

```bash
CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_bvi_paper_1_2_local.sh \
  bvi_main_1_2 \
  /data/public/wrt/vision/pjx/dataset
```

`run_all_bvi_paper_1_2_local.sh` fixes the main BVI configuration:

```text
--texture_query_mode dense
--texture_limit 1
--texture_candidate_mode max_alpha_transmittance
--texture_loss_target residual
--image_loss_weight 1
TRAIN_RENDER_SCALE=1
RENDER_SCALE=2
```

The lower-level `run_selected_train1_render2_local.sh` launcher defaults to the
same 13 scenes and accepts scene-list environment overrides for pilot subsets.

## Ablation 1: Residual Sampling Density

Sample-wise residual query, the main method:

```bash
CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_selected_train1_render2_local.sh \
  combined \
  ab1_samplewise \
  /data/public/wrt/vision/pjx/dataset \
  --texture_query_mode dense \
  --texture_limit 1 \
  --texture_candidate_mode max_alpha_transmittance
```

Primitive-constant centroid residual query:

```bash
CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_selected_train1_render2_local.sh \
  combined \
  ab1_centroid \
  /data/public/wrt/vision/pjx/dataset \
  --texture_query_mode centroid \
  --texture_limit 1 \
  --texture_candidate_mode max_alpha_transmittance
```

Render-only 3V+C sparse-anchor diagnostic from an already trained full BVI checkpoint:

```bash
RENDER_SCALE=2 CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_render_metrics_local.sh \
  ab1_samplewise \
  /data/public/wrt/vision/pjx/dataset \
  --render_texture_query_mode_override sparse_anchor \
  --render_tag sparse_anchor_3vc \
  --texture_candidate_mode max_alpha_transmittance \
  --texture_limit 1
```

This is an inference-time approximation of the trained dense residual field. It queries residual SH coefficients at three vertices plus the face centroid, interpolates those coefficients within the centroid split of the triangle, and evaluates SH at the selected sample direction.

MeshSplatting/base-only comparison should be reported from the aligned MeshSplatting baseline, not from a residual branch run with disabled texture unless explicitly stated.

## Ablation 2: Candidate Triangle Selection

This ablation tests which candidate triangle should receive residual compensation for a rasterization sample.

Nearest-depth selector:

```bash
CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_selected_train1_render2_local.sh \
  combined \
  ab2_nearest_depth_k1 \
  /data/public/wrt/vision/pjx/dataset \
  --texture_candidate_mode nearest_depth \
  --texture_limit 1
```

Max-alpha selector:

```bash
CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_selected_train1_render2_local.sh \
  combined \
  ab2_max_alpha_k1 \
  /data/public/wrt/vision/pjx/dataset \
  --texture_candidate_mode max_alpha \
  --texture_limit 1
```

Max alpha-transmittance selector, main method:

```bash
CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_selected_train1_render2_local.sh \
  combined \
  ab2_max_alpha_transmittance_k1 \
  /data/public/wrt/vision/pjx/dataset \
  --texture_candidate_mode max_alpha_transmittance \
  --texture_limit 1
```

Top-2 alpha-transmittance selector, quality upper-bound / cost comparison:

```bash
CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_selected_train1_render2_local.sh \
  combined \
  ab2_max_alpha_transmittance_k2 \
  /data/public/wrt/vision/pjx/dataset \
  --texture_candidate_mode max_alpha_transmittance \
  --texture_limit 2
```

For the paper table, compare quality metrics together with query footprint from
`render_time_summary.txt`. Runtime summaries are opt-in; pass
`--log_runtime_summary` when collecting timing or query-footprint numbers.

## Render-Only And Metrics

Training uses `--render_scale 1`. For final reporting, rerender existing checkpoints with render scale 2:

```bash
RENDER_SCALE=2 CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_render_metrics_local.sh \
  ab2_max_alpha_transmittance_k1 \
  /data/public/wrt/vision/pjx/dataset \
  --texture_candidate_mode max_alpha_transmittance \
  --texture_limit 1 \
  --log_runtime_summary
```

For the top-2 run, keep `--texture_limit 2` during rerender:

```bash
RENDER_SCALE=2 CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_render_metrics_local.sh \
  ab2_max_alpha_transmittance_k2 \
  /data/public/wrt/vision/pjx/dataset \
  --texture_candidate_mode max_alpha_transmittance \
  --texture_limit 2 \
  --log_runtime_summary
```

Do not pass `--render_scale` to the render-only script. Use `RENDER_SCALE=<n>` instead.

## Fixed-Mesh Absolute-Appearance Control

This control loads a completed BVI checkpoint, freezes its geometry, topology,
opacity, and window parameters, disables vertex-SH appearance, reinitializes the
neural field, and trains that field to predict absolute appearance. It therefore
tests residual decomposition without changing the supporting mesh.

Run it over the same 13 scenes using the matched 1→2 protocol:

```bash
CUDA_VISIBLE_DEVICES=0 bash bash_scripts/run_all_fixed_mesh_absolute_1_2_local.sh \
  fixed_mesh_absolute_1_2 \
  outputs/bvi_main_1_2 \
  /data/public/wrt/vision/pjx/dataset
```

The output metadata records the source checkpoint and SHA-256 digests of the
frozen mesh tensors. Training checks those digests before saving. Aggregate the
completed results with:

```bash
python tools/summarize_fixed_mesh_absolute.py \
  outputs/fixed_mesh_absolute_1_2 \
  --reference-root outputs/bvi_main_1_2
```

## Outputs To Collect

Metrics are written by `metrics.py` under each model root. With
`--log_runtime_summary`, render timing and query-footprint summaries are written to:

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
