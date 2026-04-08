#pragma once
#include <torch/extension.h>
#include <cstdio>
#include <tuple>
#include <string>

#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

namespace utils {

    torch::Tensor SphericalHarmonicsCUDA(
        const torch::Tensor &dirs,
        const torch::Tensor &coeffs,
        const int degree,
        const int max_coeffs
    );

    torch::Tensor SphericalHarmonicsBackwardCUDA(
        const torch::Tensor &dirs,
        const torch::Tensor &coeffs,
        const int degree,
        const int max_coeffs,
        const torch::Tensor &dL_doutputs
    );
}