# Reference measurements

These machine-readable values come from the paper's per-scene experiment exports, not from rounding the printed tables or rerunning models for this release. Absolute paths, GPU identifiers and raw dataset images are not included.

- [scene_metrics.csv](scene_metrics.csv): 21 protocols, each containing the same 13 scenes once. PSNR and SSIM are higher-is-better; LPIPS uses the VGG backbone and is lower-is-better. The columns are scene means over matched held-out views. See [the experiment map](../docs/reproduction.md) for fit vs inference controls.
- [model_size.csv](model_size.csv): serialized iteration-30000 model-state file sizes in bytes, 13 entries each for the three main Table 2 rows. The MS 10M native-scale metrics and bytes both come from the archived `bench_mesh_4_4_10m_no_log` cohort. Divide by 1,048,576 before reporting MiB.
- [image_cost.csv](image_cost.csv): per-scene image-only throughput and allocated, reserved and sampled process peaks for matched MS and BVI. Average per-scene FPS; do not invert the average of per-scene frame times. Sampled process memory is not the same quantity as a Torch allocation peak.

Use `python tools/paper_results.py bvi_main` to check aggregation. A fresh results JSON must contain the requested render method, all three numerical metrics and every requested scene. Examples: `fixed_residual` and `fixed_replacement` denote the paired refits; `replacement` denotes a new joint fit; `initial_base`, `refitted_base`, and `original_combined` denote the geometry/fixed-color diagnostic, not the main benchmark. The top-two and original full-model references are retained even where full training provenance is unavailable.
