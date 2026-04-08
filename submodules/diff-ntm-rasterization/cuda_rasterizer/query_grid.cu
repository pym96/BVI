#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <cstdint>

#include "query_grid.h"
#include "../include/auxiliary.h"

#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include "../include/hash_grid.h"
#include "../include/nexel.h"
#include "../include/timer.h"

#include <assert.h>

#define BLOCK_SIZE_UTILS 256

// TODO: Finish neural texture logic
namespace neural_mesh{

      template <uint32_t NUM_GRID_FEATURES>
    __global__ void query_hash_grid_forward_kernel(
        const int N,
        const bool* __restrict__ masks,
        const float* __restrict__ inputs3d,
        const float* __restrict__ thresholds,
        const int level,
        HashGrid<NUM_GRID_FEATURES> hash_grid,
        const int settings,
        data_type* __restrict__ outputs
    ) {

        auto idx = cg::this_grid().thread_rank();
	    auto block = cg::this_thread_block();
        cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
        const bool inside = 0 <= idx && idx < N;
        const int thread_idx = block.thread_rank();

        const bool use_antialiasing = settings & (1<<NEXEL_SETTINGS_GRID_ANTIALIASING);

        glm::vec3 input3d = glm::vec3(0.f, 0.f, 0.f);
        float threshold = 0.f;
        if (inside) {
            input3d = glm::vec3(
                inputs3d[3*idx],
                inputs3d[3*idx+1],
                inputs3d[3*idx+2]
            );
            if (use_antialiasing) {
                threshold = thresholds[idx];
            }
        }
        if (inside) {
            data_type hash_grid_buffer[NUM_GRID_FEATURES/DATA_TYPE_SPAN];
            hash_grid.forward_level(
                level, input3d, threshold, use_antialiasing, hash_grid_buffer
            );

            #pragma unroll
            for (int j = 0; j < NUM_GRID_FEATURES; j+=DATA_TYPE_SPAN) {
                outputs[(N * level * NUM_GRID_FEATURES + idx * NUM_GRID_FEATURES + j) / DATA_TYPE_SPAN] = hash_grid_buffer[j / DATA_TYPE_SPAN];
            }
        }
    }

    template <uint32_t NUM_GRID_FEATURES>
    __global__ void query_hash_grid_backward_kernel(
        const int N,
        const bool* __restrict__ masks,
        const float* __restrict__ inputs3d,
        const float* __restrict__ thresholds,
        const int level,
        HashGrid<NUM_GRID_FEATURES> hash_grid,
        const bool compute_backward_query,
        const int settings,
        const data_type* __restrict__ dL_doutputs,
        float* __restrict__ dL_dinputs3d
    ) {
        auto idx = cg::this_grid().thread_rank();

	    auto block = cg::this_thread_block();
        cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);

        const bool inside = 0 <= idx && idx < N;
        const int thread_idx = block.thread_rank();

        const bool use_antialiasing = settings & (1<<NEXEL_SETTINGS_GRID_ANTIALIASING);

        glm::vec3 input3d = glm::vec3(0.f, 0.f, 0.f);
        float threshold = 0.f;
        if (inside) {
            input3d = glm::vec3(
                inputs3d[3*idx],
                inputs3d[3*idx+1],
                inputs3d[3*idx+2]
            );
            if (use_antialiasing) {
                threshold = thresholds[idx];
            }
        }
        if (compute_backward_query) {
            glm::vec3 dL_dinput3d = {0.f, 0.f, 0.f};
            if (inside) {
                for (int i = 0; i < hash_grid.num_levels; i++) {
                    hash_grid.backward_level_query(
                        N, i, idx, input3d, threshold, use_antialiasing, dL_doutputs + (idx * hash_grid.num_levels * NUM_GRID_FEATURES / DATA_TYPE_SPAN), dL_dinput3d
                    );
                }
                dL_dinputs3d[3 * idx] = dL_dinput3d.x;
                dL_dinputs3d[3 * idx + 1] = dL_dinput3d.y;
                dL_dinputs3d[3 * idx + 2] = dL_dinput3d.z;
            }
        }
        else {
            if (inside) {
                hash_grid.backward_level_grid(N, level, idx, input3d, threshold, use_antialiasing, dL_doutputs + (idx * hash_grid.num_levels * NUM_GRID_FEATURES / DATA_TYPE_SPAN));
            }
        }
    }

    template <uint32_t NUM_GRID_FEATURES>
    torch::Tensor QueryGridWrapper(
        const torch::Tensor &masks,
        const torch::Tensor &inputs3d,
        const torch::Tensor &thresholds,

        // HashGrid arguments
        const int hash_grid_levels,
        const int hash_grid_size,
        const int prime0, const int prime1, const int prime2,
        const float scale_min,
        const float scale_factor,
        const torch::Tensor &grid,

        const int settings
    ) {
        if (inputs3d.ndimension() != 2 || inputs3d.size(1) != 3) {
            AT_ERROR("inputs3d must have dimensions (num_queries, 3)");
        }
        GPUTimer timer;
        timer.Start();
        const bool debug = settings & (1 << NEXEL_SETTINGS_DEBUG);
        const bool verbose = settings & (1 << NEXEL_SETTINGS_VERBOSE);

        CHECK_INPUT(masks);
        CHECK_INPUT(inputs3d);
        CHECK_INPUT(grid);

        const int N = inputs3d.size(0);

        auto int_opts = inputs3d.options().dtype(torch::kInt32);
        auto float_opts = inputs3d.options().dtype(torch::kFloat32);
        auto half_opts = inputs3d.options().dtype(torch::kHalf);

        HashGrid<NUM_GRID_FEATURES> hash_grid(
            hash_grid_levels,
            hash_grid_size,
            {prime0, prime1, prime2},
            scale_min, scale_factor,
            (__half2*)reinterpret_cast<__half*>(grid.contiguous().data_ptr<at::Half>()),
            nullptr
        );
        
        torch::Tensor intermediate_outputs_transpose = torch::full({hash_grid_levels, N, NUM_GRID_FEATURES}, 0.0, half_opts);
        
        at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();
        
        dim3 tile_grid((N + BLOCK_SIZE_UTILS - 1) / BLOCK_SIZE_UTILS, 1, 1);
	    dim3 block(BLOCK_SIZE_UTILS, 1, 1);
        
        timer.Stop();
        if (verbose)
            printf("[TIME] forward::init %.3f ms\n", timer.Elapsed());
        timer.Start();
        
        for (int i = 0; i < hash_grid.num_levels; i++) {
            query_hash_grid_forward_kernel<NUM_GRID_FEATURES><< <tile_grid, block>> >(
                N,
                masks.contiguous().data_ptr<bool>(),
                inputs3d.contiguous().data_ptr<float>(),
                thresholds.contiguous().data_ptr<float>(),
                i,
                hash_grid,
                settings,
                (__half2*)reinterpret_cast<__half*>(intermediate_outputs_transpose.contiguous().data_ptr<at::Half>())
            );
        }
        CHECK_CUDA(, debug);
        
        timer.Stop();
        if (verbose)
            printf("[TIME] forward::hash_grid %.3f ms\n", timer.Elapsed());
        timer.Start();
        torch::Tensor intermediate_outputs = intermediate_outputs_transpose.transpose(0, 1).reshape({N, hash_grid_levels * NUM_GRID_FEATURES}).contiguous();
        timer.Stop();
        if (verbose)
            printf("[TIME] forward::transpose %.3f ms\n", timer.Elapsed());
        return intermediate_outputs;
    }

    
   template <uint32_t NUM_GRID_FEATURES>
    std::tuple<torch::Tensor, torch::Tensor>
    QueryGridBackwardWrapper(
        const torch::Tensor &masks,
        const torch::Tensor &inputs3d,
        const torch::Tensor &thresholds,

        // HashGrid arguments
        const int hash_grid_levels,
        const int hash_grid_size,
        const int prime0, const int prime1, const int prime2,
        const float scale_min, const float scale_factor,
        const torch::Tensor &grid,

        const int settings,

        const torch::Tensor &dL_dintermediate_outputs
    ) {
        if (inputs3d.ndimension() != 2 || inputs3d.size(1) != 3) {
            AT_ERROR("inputs3d must have dimensions (num_queries, 3)");
        }
        GPUTimer timer;
        timer.Start();
        const bool debug = settings & (1 << NEXEL_SETTINGS_DEBUG);
        const bool verbose = settings & (1 << NEXEL_SETTINGS_VERBOSE);

        
        CHECK_INPUT(masks);
        CHECK_INPUT(inputs3d);
        CHECK_INPUT(grid);
        CHECK_INPUT(dL_dintermediate_outputs);

        const int N = inputs3d.size(0);

        auto int_opts = inputs3d.options().dtype(torch::kInt32);
        auto float_opts = inputs3d.options().dtype(torch::kFloat32);
        auto half_opts = inputs3d.options().dtype(torch::kHalf);

        torch::Tensor dL_dinputs3d = torch::zeros_like(inputs3d);
        torch::Tensor dL_dgrid = torch::zeros_like(grid);

        HashGrid<NUM_GRID_FEATURES> hash_grid(
            hash_grid_levels,
            hash_grid_size,
            {prime0, prime1, prime2},
            scale_min, scale_factor,
            (__half2*)reinterpret_cast<__half*>(grid.contiguous().data_ptr<at::Half>()),
	        (__half2*)reinterpret_cast<__half*>(dL_dgrid.contiguous().data_ptr<at::Half>())
        );
        
        at::cuda::CUDAStream stream = at::cuda::getCurrentCUDAStream();

        dim3 tile_grid((N + BLOCK_SIZE_UTILS - 1) / BLOCK_SIZE_UTILS, 1, 1);
	    dim3 block(BLOCK_SIZE_UTILS, 1, 1);
        
        timer.Stop();
        if (verbose)
            printf("[TIME] backward::init %.3f ms\n", timer.Elapsed());
        timer.Start();
        
        for (int i = 0; i < hash_grid.num_levels; i++) {
            query_hash_grid_backward_kernel<NUM_GRID_FEATURES><< <tile_grid, block >> >(
                N,
                masks.contiguous().data_ptr<bool>(),
                inputs3d.contiguous().data_ptr<float>(),
                thresholds.contiguous().data_ptr<float>(),
                i,
                hash_grid,
                false,
                settings,
                (__half2*)reinterpret_cast<__half*>(dL_dintermediate_outputs.contiguous().data_ptr<at::Half>()),
                dL_dinputs3d.contiguous().data_ptr<float>()
            );
        }
        CHECK_CUDA(, debug);
        timer.Stop();
        if (verbose)
            printf("[TIME] backward::hash_grid_grid %.3f ms\n", timer.Elapsed());
        timer.Start();
        
        query_hash_grid_backward_kernel<NUM_GRID_FEATURES><< <tile_grid, block>> >(
            N,
            masks.contiguous().data_ptr<bool>(),
            inputs3d.contiguous().data_ptr<float>(),
            thresholds.contiguous().data_ptr<float>(),
            -1,
            hash_grid,
            true,
            settings,
            (__half2*)reinterpret_cast<__half*>(dL_dintermediate_outputs.contiguous().data_ptr<at::Half>()),
            dL_dinputs3d.contiguous().data_ptr<float>()
        );
        
        CHECK_CUDA(, debug);
        timer.Stop();
        if (verbose)
            printf("[TIME] backward::hash_grid_query %.3f ms\n", timer.Elapsed());
        
        return std::make_tuple(
            dL_dinputs3d, dL_dgrid
        );
    }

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
    )
    {
       if (hash_grid_features == 2) {
            return QueryGridWrapper<2>(
                masks,
                inputs3d,
                thresholds,
                hash_grid_levels,
                hash_grid_size,
                prime0, prime1, prime2,
                scale_min, scale_factor,
                grid,
                settings
            );
        }
        assert(false);
        return QueryGridWrapper<2>(
            masks,
            inputs3d,
            thresholds,
            hash_grid_levels,
            hash_grid_size,
            prime0, prime1, prime2,
            scale_min, scale_factor,
            grid,
            settings
        );
    }
    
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
    )
    {
             if (hash_grid_features == 2) {
            return QueryGridBackwardWrapper<2>(
                masks,
                inputs3d,
                thresholds,
                hash_grid_levels,
                hash_grid_size,
                prime0, prime1, prime2,
                scale_min, scale_factor,
                grid,
                settings,
                dL_dintermediate_outputs
            );
        }
        assert(false);
        return QueryGridBackwardWrapper<2>(
            masks,
            inputs3d,
            thresholds,
            hash_grid_levels,
            hash_grid_size,
            prime0, prime1, prime2,
            scale_min, scale_factor,
            grid,
            settings,
            dL_dintermediate_outputs
        );
    }
    
}