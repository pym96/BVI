#pragma once
#include <torch/extension.h>
#include <cstdio>
#include <tuple>
#include <string>

#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

namespace neural_mesh {

    torch::Tensor QueryGridCUDA(
        const torch::Tensor &masks,
        const torch::Tensor &inputs3d,
        const torch::Tensor &thresholds,

        // HashGrid arguments
        const int hash_grid_levels,
        const int hash_grid_size,
        const int hash_grid_features,
        const int prime0, const int prime1, const int prime2,
        const float scale_min, const float scale_factor,
        const torch::Tensor &grid,

        const int settings
    );
    std::tuple<torch::Tensor, torch::Tensor>
    QueryGridBackwardCUDA(
        const torch::Tensor &masks,
        const torch::Tensor &inputs3d,
        const torch::Tensor &thresholds,

        // HashGrid arguments
        const int hash_grid_levels,
        const int hash_grid_size,
        const int hash_grid_features,
        const int prime0, const int prime1, const int prime2,
        const float scale_min, const float scale_factor,
        const torch::Tensor &grid,

        const int settings,

        const torch::Tensor &dL_dintermediate_outputs
    );

};