def bytes_to_mib(num_bytes):
    return num_bytes / (1024.0 * 1024.0)


def format_wall_clock_duration(total_seconds):
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = total_seconds - hours * 3600 - minutes * 60
    return f"{hours}h {minutes}m {seconds:.2f}s"


def write_key_value_summary(path, header, values):
    with open(path, "w", encoding="utf-8") as summary_file:
        if header:
            summary_file.write(str(header) + "\n")
        for key, value in values.items():
            summary_file.write(f"{key}={value}\n")


def write_training_runtime_summary(path, total_wall_seconds, executed_iterations, memory_stats):
    avg_wall_seconds = total_wall_seconds / executed_iterations if executed_iterations > 0 else 0.0
    summary_line = (
        f"[train.py] wall-clock training time: {format_wall_clock_duration(total_wall_seconds)} total, "
        f"{avg_wall_seconds:.4f}s/iter over {executed_iterations} iterations"
    )
    write_key_value_summary(
        path,
        summary_line,
        {
            "total_wall_seconds": f"{total_wall_seconds:.6f}",
            "avg_wall_seconds_per_iter": f"{avg_wall_seconds:.6f}",
            "executed_iterations": executed_iterations,
            "current_allocated_bytes": memory_stats["current_allocated_bytes"],
            "peak_allocated_bytes": memory_stats["peak_allocated_bytes"],
            "current_reserved_bytes": memory_stats["current_reserved_bytes"],
            "peak_reserved_bytes": memory_stats["peak_reserved_bytes"],
            "current_allocated_mib": f"{bytes_to_mib(memory_stats['current_allocated_bytes']):.3f}",
            "peak_allocated_mib": f"{bytes_to_mib(memory_stats['peak_allocated_bytes']):.3f}",
            "current_reserved_mib": f"{bytes_to_mib(memory_stats['current_reserved_bytes']):.3f}",
            "peak_reserved_mib": f"{bytes_to_mib(memory_stats['peak_reserved_bytes']):.3f}",
        },
    )
    return summary_line


def summarize_texture_queries(render_pkg):
    ids = render_pkg.get("texture_ids")
    weights = render_pkg.get("texture_weights")
    if ids is None or weights is None:
        return {
            "candidate_count": 0,
            "valid_sample_count": 0,
            "unique_triangle_count": 0,
        }

    valid_id_mask = ids != -1
    valid_sample_mask = valid_id_mask & (weights > 0.1)
    valid_sample_count = int(valid_sample_mask.sum().item())
    if valid_sample_count > 0:
        unique_triangle_count = int(ids[valid_sample_mask].long().unique().numel())
    else:
        unique_triangle_count = 0

    return {
        "candidate_count": int(valid_id_mask.sum().item()),
        "valid_sample_count": valid_sample_count,
        "unique_triangle_count": unique_triangle_count,
    }


def _safe_ratio(numerator, denominator):
    return float(numerator) / float(denominator) if denominator else 0.0


def _executed_query_count(texture_query_mode, query_modes, dense_count, centroid_count, sparse_anchor_count):
    if texture_query_mode == query_modes.Dense:
        return dense_count
    if texture_query_mode == query_modes.Centroid:
        return centroid_count
    if texture_query_mode == query_modes.SparseAnchor:
        return sparse_anchor_count
    return 0


def build_render_runtime_summary(
    split_name,
    num_views,
    render_scaling,
    total_render_ms,
    texture_query_mode,
    texture_query_mode_name,
    texture_candidate_mode,
    query_totals,
    hash_grid_settings,
    mlp_settings,
    query_modes,
):
    avg_render_ms = total_render_ms / num_views
    fps = 1000.0 / avg_render_ms
    dense_query_count = query_totals["valid_sample_count"]
    centroid_query_count = query_totals["unique_triangle_count"]
    sparse_anchor_query_count = 4 * query_totals["unique_triangle_count"]
    active_query_count = _executed_query_count(
        texture_query_mode,
        query_modes,
        dense_query_count,
        centroid_query_count,
        sparse_anchor_query_count,
    )
    hash_grid_activation_elements = (
        active_query_count
        * hash_grid_settings.num_levels
        * hash_grid_settings.num_features
    )
    mlp_output_elements = active_query_count * mlp_settings.output_dim
    query_input_bytes_fp32 = active_query_count * 3 * 4
    summary_line = f"[render.py] {split_name} split render-only timing: {avg_render_ms:.3f} ms/view, {fps:.2f} FPS"

    values = {
        "split": split_name,
        "num_views": num_views,
        "render_scaling": render_scaling,
        "total_render_ms": f"{total_render_ms:.6f}",
        "avg_render_ms_per_view": f"{avg_render_ms:.6f}",
        "fps": f"{fps:.6f}",
        "texture_query_mode": texture_query_mode_name,
        "texture_candidate_mode": texture_candidate_mode,
        "candidate_count": query_totals["candidate_count"],
        "avg_candidate_count_per_view": f"{query_totals['candidate_count'] / num_views:.6f}",
        "valid_sample_count": query_totals["valid_sample_count"],
        "avg_valid_sample_count_per_view": f"{query_totals['valid_sample_count'] / num_views:.6f}",
        "unique_triangle_count": query_totals["unique_triangle_count"],
        "avg_unique_triangle_count_per_view": f"{query_totals['unique_triangle_count'] / num_views:.6f}",
        "dense_query_count": dense_query_count,
        "avg_dense_query_count_per_view": f"{dense_query_count / num_views:.6f}",
        "centroid_query_count": centroid_query_count,
        "avg_centroid_query_count_per_view": f"{centroid_query_count / num_views:.6f}",
        "sparse_anchor_query_count": sparse_anchor_query_count,
        "avg_sparse_anchor_query_count_per_view": f"{sparse_anchor_query_count / num_views:.6f}",
        "executed_query_count": active_query_count,
        "avg_executed_query_count_per_view": f"{active_query_count / num_views:.6f}",
        "hash_grid_activation_elements": hash_grid_activation_elements,
        "avg_hash_grid_activation_elements_per_view": f"{hash_grid_activation_elements / num_views:.6f}",
        "hash_grid_activation_bytes_fp16": 2 * hash_grid_activation_elements,
        "avg_hash_grid_activation_bytes_fp16_per_view": f"{2 * hash_grid_activation_elements / num_views:.6f}",
        "mlp_output_elements": mlp_output_elements,
        "avg_mlp_output_elements_per_view": f"{mlp_output_elements / num_views:.6f}",
        "mlp_output_bytes_fp32": 4 * mlp_output_elements,
        "avg_mlp_output_bytes_fp32_per_view": f"{4 * mlp_output_elements / num_views:.6f}",
        "query_input_bytes_fp32": query_input_bytes_fp32,
        "avg_query_input_bytes_fp32_per_view": f"{query_input_bytes_fp32 / num_views:.6f}",
        "centroid_to_dense_query_ratio": f"{_safe_ratio(centroid_query_count, dense_query_count):.6f}",
        "sparse_anchor_to_dense_query_ratio": f"{_safe_ratio(sparse_anchor_query_count, dense_query_count):.6f}",
        "executed_to_dense_query_ratio": f"{_safe_ratio(active_query_count, dense_query_count):.6f}",
    }
    return summary_line, values


def write_render_runtime_summary(
    path,
    split_name,
    num_views,
    render_scaling,
    total_render_ms,
    texture_query_mode,
    texture_query_mode_name,
    texture_candidate_mode,
    query_totals,
    hash_grid_settings,
    mlp_settings,
    query_modes,
):
    summary_line, values = build_render_runtime_summary(
        split_name,
        num_views,
        render_scaling,
        total_render_ms,
        texture_query_mode,
        texture_query_mode_name,
        texture_candidate_mode,
        query_totals,
        hash_grid_settings,
        mlp_settings,
        query_modes,
    )
    write_key_value_summary(path, summary_line, values)
    return summary_line
