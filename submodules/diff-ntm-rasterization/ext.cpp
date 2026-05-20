#include <torch/extension.h>
#include <iostream>
#include "rasterize_points.h"
#include "cuda_rasterizer/query_grid.h"
#include "cuda_rasterizer/adam.h"
#include "cuda_rasterizer/forward.h"
#include "cuda_rasterizer/backward.h"
#include "cuda_rasterizer/rasterizer_impl.h"
#include "cuda_rasterizer/spherical_harmonics.h"
#include "cuda_rasterizer/texture_compose.h"

// Namespace settings
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // Rasterize forward
    m.def("rasterize_triangles", &triangle_rasterization::RasterizeTrianglesCUDA);
    // Rasterzie backward
    m.def("rasterize_triangles_backward", &triangle_rasterization::RasterizeTrianglesBackwardCUDA);
    // Marking visible
    m.def("mark_visible", &triangle_rasterization::markVisible);
    // Neural texture(hash grid) forward
    m.def("neural_texture", &neural_mesh::QueryGridCUDA);
    // Neural texture(hash grid) backward
    m.def("neural_texture_backward", &neural_mesh::QueryGridBackwardCUDA);
    // Computing relocation
    m.def("compute_relocation", &triangle_rasterization::ComputeRelocationCUDA);
    // Neural texture(hash grid) color alteration forward
    m.def("spherical_harmonics", &utils::SphericalHarmonicsCUDA);
    // Neural texture(hash grid) color alteration backward
    m.def("spherical_harmonics_backward", &utils::SphericalHarmonicsBackwardCUDA);    
    // Sparse separable residual composition
    m.def("sparse_separable_compose", &texture_compose::SparseSeparableComposeCUDA);
    m.def("sparse_separable_compose_backward", &texture_compose::SparseSeparableComposeBackwardCUDA);
    // Adam update
    m.def("adamUpdate", &adam::adamUpdate);
}
