#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <cstdint>

#include "spherical_harmonics.h"
#include "../include/auxiliary.h"

#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include "../include/nexel.h"
#include "../include/sh.h"
#include "../include/timer.h"

#define BLOCK_SIZE_UTILS 256


namespace utils {

    namespace cg = cooperative_groups;

    __global__ void spherical_harmonics_forward_kernel(
        const int N,
        const float* __restrict__ dirs,
        const float* __restrict__ coeffs,
        const int degree,
        const int max_coeffs,
        float* __restrict__ outputs
    ) {
        auto idx = cg::this_grid().thread_rank();
	    auto block = cg::this_thread_block();
        cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
        const bool inside = 0 <= idx && idx < N;
        if (!inside)
            return;
        glm::vec3 dir = *(glm::vec3*)(dirs + 3*idx);
        int clamped = 0;
        glm::vec3 output = computeColorFromSHNexel(degree, max_coeffs, false, false, dir, coeffs + (3 * max_coeffs * idx), clamped);
        outputs[3*idx] = output[0];
        outputs[3*idx+1] = output[1];
        outputs[3*idx+2] = output[2];
    }

    __global__ void spherical_harmonics_backward_kernel(
        const int N,
        const float* __restrict__ dirs,
        const float* __restrict__ coeffs,
        const int degree,
        const int max_coeffs,
        const float* __restrict__ dL_doutputs,
        float* __restrict__ dL_dcoeffs
    ) {
        auto idx = cg::this_grid().thread_rank();
	    auto block = cg::this_thread_block();
        cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
        const bool inside = 0 <= idx && idx < N;
        if (!inside)
            return;
        glm::vec3 dir = *(glm::vec3*)(dirs + 3*idx);
        int clamped = 0;
        glm::vec3 dL_doutput = *(glm::vec3*)(dL_doutputs + 3*idx);
        computeColorFromSHNexelBackward(
            degree, max_coeffs, false, dir, 
            coeffs + (3 * max_coeffs * idx), 0,
            dL_doutput, dL_dcoeffs + (3 * max_coeffs * idx)
        );
    }

    torch::Tensor SphericalHarmonicsCUDA(
        const torch::Tensor &dirs,
        const torch::Tensor &coeffs,
        const int degree,
        const int max_coeffs
    ) {
        GPUTimer timer;
        timer.Start();
        const bool debug = false;
        const bool verbose = false;

        CHECK_INPUT(dirs);
        CHECK_INPUT(coeffs);

        const int N = dirs.size(0);

        auto float_opts = dirs.options().dtype(torch::kFloat32);

        torch::Tensor outputs = torch::zeros_like(dirs);

        dim3 tile_grid((N + BLOCK_SIZE_UTILS - 1) / BLOCK_SIZE_UTILS, 1, 1);
	    dim3 block(BLOCK_SIZE_UTILS, 1, 1);
        
        timer.Stop();
        if (verbose)
            printf("[TIME] sh_forward::init %.3f ms\n", timer.Elapsed());
        timer.Start();

        spherical_harmonics_forward_kernel<< <tile_grid, block >> >(
            N,
            dirs.contiguous().data_ptr<float>(),
            coeffs.contiguous().data_ptr<float>(),
            degree,
            max_coeffs,
            outputs.contiguous().data_ptr<float>()
        );
        CHECK_CUDA(, debug);
        timer.Stop();
        if (verbose)
            printf("[TIME] sh_forward::compute %.3f ms\n", timer.Elapsed());
        return outputs;
    }

    torch::Tensor SphericalHarmonicsBackwardCUDA(
        const torch::Tensor &dirs,
        const torch::Tensor &coeffs,
        const int degree,
        const int max_coeffs,

        const torch::Tensor &dL_doutputs
    ) {
        GPUTimer timer;
        timer.Start();
        const bool debug = false;
        const bool verbose = false;

        CHECK_INPUT(dirs);
        CHECK_INPUT(coeffs);
        CHECK_INPUT(dL_doutputs);

        const int N = dirs.size(0);

        auto float_opts = dirs.options().dtype(torch::kFloat32);

        torch::Tensor dL_dcoeffs = torch::zeros_like(coeffs);

        dim3 tile_grid((N + BLOCK_SIZE_UTILS - 1) / BLOCK_SIZE_UTILS, 1, 1);
	    dim3 block(BLOCK_SIZE_UTILS, 1, 1);
        
        timer.Stop();
        if (verbose)
            printf("[TIME] sh_backward::init %.3f ms\n", timer.Elapsed());
        timer.Start();

        spherical_harmonics_backward_kernel<< <tile_grid, block >> >(
            N,
            dirs.contiguous().data_ptr<float>(),
            coeffs.contiguous().data_ptr<float>(),
            degree,
            max_coeffs,
            dL_doutputs.contiguous().data_ptr<float>(),
            dL_dcoeffs.contiguous().data_ptr<float>()
        );
        CHECK_CUDA(, debug);
        timer.Stop();
        if (verbose)
            printf("[TIME] sh_backward::compute %.3f ms\n", timer.Elapsed());
        return dL_dcoeffs;
    }
}