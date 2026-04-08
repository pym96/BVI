#ifndef CSRC_INCLUDE_HASH_GRID_H_INCLUDED
#define CSRC_INCLUDE_HASH_GRID_H_INCLUDED

#include <math.h>
#include "config.h"
#include "stdio.h"
#include "warp.h"
#include <glm/glm.hpp>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include <ATen/Dispatch.h>
#include <ATen/cuda/Atomic.cuh>

#include <assert.h>
#include <cuda_fp16.h>
#define USE_HASH_GRID_HALF

#define DATA_TYPE_SPAN 2
typedef __half2 data_type;

__forceinline__ __device__ int map_neg(const int x) {
    if (x < 0)
        return -2*x;
    return 2*x+1;
}

__forceinline__ __device__ int hash_index(const int hash_table_size, const glm::ivec3 ps, 
    const int xi, const int yi, const int zi) {
    int hsh = (ps.x * map_neg(xi)) ^ (ps.y * map_neg(yi)) ^ (ps.z * map_neg(zi));
    hsh = hsh & (hash_table_size - 1);
    // hsh = ((hsh % hash_table_size) + hash_table_size) % hash_table_size;
    return hsh;
}

__forceinline__ __device__ float compute_downweight(const float threshold, const float scale) {
    float x = 0.70710678f / (threshold * scale);
    return 1.f - expf(-4.f * x * x / 3.1415926f);
}

__forceinline__ __device__ __half sum_components(__half2 val) {
    return __hadd(val.x ,val.y);
}

template <uint32_t NUM_GRID_FEATURES>
class HashGrid {
public:
    const int num_levels;
    const int hash_grid_size;
    const int3 primes;
    const float scale_min;
    const float scale_factor;
    const data_type* __restrict__ grid; // device memory
    data_type* __restrict__ dL_dgrid; // device memory, nullptr during forward pass

    HashGrid(const int hash_grid_levels, const int hash_grid_size,
            const int3 primes, const float scale_min, const float scale_factor,
            const data_type* __restrict__ grid, data_type* __restrict__ dL_dgrid):
            num_levels(hash_grid_levels), hash_grid_size(hash_grid_size), primes(primes),
            scale_min(scale_min), scale_factor(scale_factor),
            grid(grid), dL_dgrid(dL_dgrid) {}

    ~HashGrid() {
        
    }

    inline __device__ void get_weights_indices(
        const int cur_level, const glm::vec3 query,
        glm::vec4& wgt0, glm::vec4& wgt1, glm::ivec4& idx0, glm::ivec4& idx1
        // glm::ivec4& idx0, glm::ivec4& idx1
    ) {
        const float scale = this->scale_min * __powf(this->scale_factor, (float)cur_level);
        const glm::ivec3 ps = glm::ivec3(
            this->primes.x,
            this->primes.y,
            this->primes.z
        );
        const glm::vec3 coord = scale * query;
        const glm::ivec3 coord_f = glm::ivec3(
            (int)floor(coord.x),
            (int)floor(coord.y),
            (int)floor(coord.z)
        );
        const glm::ivec3 coord_c = glm::ivec3(
            coord_f.x + 1,
            coord_f.y + 1,
            coord_f.z + 1
        );

        const int offset = this->hash_grid_size * cur_level;
        idx0.x = offset + hash_index(this->hash_grid_size, ps, coord_f.x, coord_f.y, coord_f.z);
        idx0.y = offset + hash_index(this->hash_grid_size, ps, coord_f.x, coord_f.y, coord_c.z);
        idx0.z = offset + hash_index(this->hash_grid_size, ps, coord_f.x, coord_c.y, coord_f.z);
        idx0.w = offset + hash_index(this->hash_grid_size, ps, coord_f.x, coord_c.y, coord_c.z);

        idx1.x = offset + hash_index(this->hash_grid_size, ps, coord_c.x, coord_f.y, coord_f.z);
        idx1.y = offset + hash_index(this->hash_grid_size, ps, coord_c.x, coord_f.y, coord_c.z);
        idx1.z = offset + hash_index(this->hash_grid_size, ps, coord_c.x, coord_c.y, coord_f.z);
        idx1.w = offset + hash_index(this->hash_grid_size, ps, coord_c.x, coord_c.y, coord_c.z);

        glm::vec3 gap = glm::vec3(
            coord.x - (float)coord_f.x,
            coord.y - (float)coord_f.y,
            coord.z - (float)coord_f.z
        );
        wgt0 = glm::vec4(
            (1.f-gap.x)*(1.f-gap.y)*(1.f-gap.z),
            (1.f-gap.x)*(1.f-gap.y)*(gap.z),
            (1.f-gap.x)*(gap.y)*(1.f-gap.z),
            (1.f-gap.x)*(gap.y)*(gap.z)
        );
        wgt1 = glm::vec4(
            (gap.x)*(1.f-gap.y)*(1.f-gap.z),
            (gap.x)*(1.f-gap.y)*(gap.z),
            (gap.x)*(gap.y)*(1.f-gap.z),
            (gap.x)*(gap.y)*(gap.z)
        );
    }

    inline __device__ void forward_level(
        const int level, const glm::vec3 query,
        const float threshold, const bool antialiasing,
        data_type* __restrict__ output
    ) {
        const float scale = this->scale_min * __powf(this->scale_factor, (float)level);
        const float downweight = antialiasing ? compute_downweight(threshold, scale) : 1.f;
        glm::vec4 wgt0, wgt1;
        glm::ivec4 idx0, idx1;
        this->get_weights_indices(
            level, query, wgt0, wgt1, idx0, idx1
        );
        wgt0 = downweight * wgt0;
        wgt1 = downweight * wgt1;
        #pragma unroll
        // for (int j = 0; j < NUM_GRID_FEATURES; j+=DATA_TYPE_SPAN) {
        //     output[j>>1] = __float2half2_rn(wgt0.x) * this->grid[(NUM_GRID_FEATURES * idx0.x + j)>>1]
        //                 + __float2half2_rn(wgt0.y) * this->grid[(NUM_GRID_FEATURES * idx0.y + j)>>1]
        //                 + __float2half2_rn(wgt0.z) * this->grid[(NUM_GRID_FEATURES * idx0.z + j)>>1]
        //                 + __float2half2_rn(wgt0.w) * this->grid[(NUM_GRID_FEATURES * idx0.w + j)>>1]
        //                 + __float2half2_rn(wgt1.x) * this->grid[(NUM_GRID_FEATURES * idx1.x + j)>>1]
        //                 + __float2half2_rn(wgt1.y) * this->grid[(NUM_GRID_FEATURES * idx1.y + j)>>1]
        //                 + __float2half2_rn(wgt1.z) * this->grid[(NUM_GRID_FEATURES * idx1.z + j)>>1]
        //                 + __float2half2_rn(wgt1.w) * this->grid[(NUM_GRID_FEATURES * idx1.w + j)>>1];
        // }
        for (int j = 0; j < NUM_GRID_FEATURES; j+=DATA_TYPE_SPAN) {
         
            __half2 res = __hmul2(__float2half2_rn(wgt0.x), (__half2)(this->grid[(NUM_GRID_FEATURES * idx0.x + j)>>1]));
  
            res = __hfma2(__float2half2_rn(wgt0.y), (__half2)(this->grid[(NUM_GRID_FEATURES * idx0.y + j)>>1]), res);
            res = __hfma2(__float2half2_rn(wgt0.z), (__half2)(this->grid[(NUM_GRID_FEATURES * idx0.z + j)>>1]), res);
            res = __hfma2(__float2half2_rn(wgt0.w), (__half2)(this->grid[(NUM_GRID_FEATURES * idx0.w + j)>>1]), res);
            res = __hfma2(__float2half2_rn(wgt1.x), (__half2)(this->grid[(NUM_GRID_FEATURES * idx1.x + j)>>1]), res);
            res = __hfma2(__float2half2_rn(wgt1.y), (__half2)(this->grid[(NUM_GRID_FEATURES * idx1.y + j)>>1]), res);
            res = __hfma2(__float2half2_rn(wgt1.z), (__half2)(this->grid[(NUM_GRID_FEATURES * idx1.z + j)>>1]), res);
            res = __hfma2(__float2half2_rn(wgt1.w), (__half2)(this->grid[(NUM_GRID_FEATURES * idx1.w + j)>>1]), res);

            output[j>>1] = res;
        }
    }

    inline __device__ void forward(
        const glm::vec3 input3d, const float threshold,
        const bool antialiasing, const bool valid, data_type* output_buffer
    ) {
        if (valid) {
            for (int level = 0; level < this->num_levels; level++) {
                this->forward_level(
                    level, input3d, threshold, antialiasing, output_buffer + level * (NUM_GRID_FEATURES / DATA_TYPE_SPAN)
                );
            }
        }
    }

    inline __device__ void get_weights_indices_vjp(
        const int cur_level, const glm::vec3 query,
        const glm::vec4 dL_dwgt0, const glm::vec4 dL_dwgt1, glm::vec3& dL_dquery
    ) {
        const float scale = this->scale_min * __powf(this->scale_factor, (float)cur_level);

        const glm::vec3 coord = scale * query;
        const glm::ivec3 coord_f = glm::ivec3(
            (int)floor(coord.x),
            (int)floor(coord.y),
            (int)floor(coord.z)
        );
        const glm::ivec3 coord_c = glm::ivec3(
            coord_f.x + 1,
            coord_f.y + 1,
            coord_f.z + 1
        );

        glm::vec3 gap = glm::vec3(
            coord.x - (float)coord_f.x,
            coord.y - (float)coord_f.y,
            coord.z - (float)coord_f.z
        );
        glm::vec3 dL_dgap = {0.f, 0.f, 0.f};
        dL_dgap.x += dL_dwgt0.x * (-1.f)*(1.f-gap.y)*(1.f-gap.z);
        dL_dgap.x += dL_dwgt0.y * (-1.f)*(1.f-gap.y)*(gap.z);
        dL_dgap.x += dL_dwgt0.z * (-1.f)*(gap.y)*(1.f-gap.z);
        dL_dgap.x += dL_dwgt0.w * (-1.f)*(gap.y)*(gap.z);
        dL_dgap.x += dL_dwgt1.x * (1.f)*(1.f-gap.y)*(1.f-gap.z);
        dL_dgap.x += dL_dwgt1.y * (1.f)*(1.f-gap.y)*(gap.z);
        dL_dgap.x += dL_dwgt1.z * (1.f)*(gap.y)*(1.f-gap.z);
        dL_dgap.x += dL_dwgt1.w * (1.f)*(gap.y)*(gap.z);

        dL_dgap.y += dL_dwgt0.x * (1.f-gap.x)*(-1.f)*(1.f-gap.z);
        dL_dgap.y += dL_dwgt0.y * (1.f-gap.x)*(-1.f)*(gap.z);
        dL_dgap.y += dL_dwgt0.z * (1.f-gap.x)*(1.f)*(1.f-gap.z);
        dL_dgap.y += dL_dwgt0.w * (1.f-gap.x)*(1.f)*(gap.z);
        dL_dgap.y += dL_dwgt1.x * (gap.x)*(-1.f)*(1.f-gap.z);
        dL_dgap.y += dL_dwgt1.y * (gap.x)*(-1.f)*(gap.z);
        dL_dgap.y += dL_dwgt1.z * (gap.x)*(1.f)*(1.f-gap.z);
        dL_dgap.y += dL_dwgt1.w * (gap.x)*(1.f)*(gap.z);

        dL_dgap.z += dL_dwgt0.x * (1.f-gap.x)*(1.f-gap.y)*(-1.f);
        dL_dgap.z += dL_dwgt0.y * (1.f-gap.x)*(1.f-gap.y)*(1.f);
        dL_dgap.z += dL_dwgt0.z * (1.f-gap.x)*(gap.y)*(-1.f);
        dL_dgap.z += dL_dwgt0.w * (1.f-gap.x)*(gap.y)*(1.f);
        dL_dgap.z += dL_dwgt1.x * (gap.x)*(1.f-gap.y)*(-1.f);
        dL_dgap.z += dL_dwgt1.y * (gap.x)*(1.f-gap.y)*(1.f);
        dL_dgap.z += dL_dwgt1.z * (gap.x)*(gap.y)*(-1.f);
        dL_dgap.z += dL_dwgt1.w * (gap.x)*(gap.y)*(1.f);

        dL_dquery.x += dL_dgap.x * scale;
        dL_dquery.y += dL_dgap.y * scale;
        dL_dquery.z += dL_dgap.z * scale;
    }

    inline __device__ void backward_level_grid(
        const int N, const int level, const int query_idx,
        const glm::vec3 query, const float threshold, const bool antialiasing,
        const data_type *__restrict__ dL_doutput
    ) {
        const float scale = this->scale_min * __powf(this->scale_factor, (float)level);
        const float downweight = antialiasing ? compute_downweight(threshold, scale) : 1.f;

        glm::vec4 wgt0, wgt1;
        glm::ivec4 idx0, idx1;
        this->get_weights_indices(
            level, query, wgt0, wgt1, idx0, idx1
        );
        wgt0 = wgt0 * downweight;
        wgt1 = wgt1 * downweight;
        #pragma unroll
        for (int xi = 0; xi < 4; xi++) {
            #pragma unroll
            for (int j = 0; j < NUM_GRID_FEATURES; j+=DATA_TYPE_SPAN) {
                const uint32_t index = (NUM_GRID_FEATURES * idx0[xi] + j)>>1;
                const __half2 val = __hmul2(__float2half2_rn(wgt0[xi]), (__half2)dL_doutput[(level * NUM_GRID_FEATURES + j)>>1]);
                atomicAdd(dL_dgrid + index, val);
            }
        }
        #pragma unroll
        for (int xi = 0; xi < 4; xi++) {
            #pragma unroll
            for (int j = 0; j < NUM_GRID_FEATURES; j+=DATA_TYPE_SPAN) {
                const uint32_t index = (NUM_GRID_FEATURES * idx1[xi] + j)>>1;
                // const __half2 val = __float2half2_rn(wgt1[xi]) * dL_doutput[(level * NUM_GRID_FEATURES + j)>>1];
                const __half2 val = __hmul2(__float2half2_rn(wgt1[xi]), (__half2)(dL_doutput[(level * NUM_GRID_FEATURES + j)>>1]));
                atomicAdd(dL_dgrid + index, val);
            }
        }
    }

    inline __device__ void backward_level_query(
        const int N, const int level, const int query_idx,
        const glm::vec3 query, const float threshold, const bool antialiasing,
        const data_type *__restrict__ dL_doutput, glm::vec3 &dL_dquery
    ) {
        const float scale = this->scale_min * __powf(this->scale_factor, (float)level);
        float downweight = antialiasing ? compute_downweight(threshold, scale) : 1.f;

        glm::vec4 wgt0, wgt1;
        glm::ivec4 idx0, idx1;
        this->get_weights_indices(
            level, query, wgt0, wgt1, idx0, idx1
        );

        glm::vec4 dL_dwgt0 = {0.f, 0.f, 0.f, 0.f};
        glm::vec4 dL_dwgt1 = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int j = 0; j < NUM_GRID_FEATURES; j+=DATA_TYPE_SPAN) {
            __half2 grad_val = dL_doutput[(level * NUM_GRID_FEATURES + j)>>1];
            #pragma unroll
            for (int xi = 0; xi < 4; xi++) {
                dL_dwgt0[xi] += __half2float(sum_components(__hmul2(grad_val, (__half2)this->grid[(NUM_GRID_FEATURES * idx0[xi] + j)>>1])));
            }
            #pragma unroll
            for (int xi = 0; xi < 4; xi++) {
                // dL_dwgt1[xi] += __half2float(sum_components(grad_val * this->grid[(NUM_GRID_FEATURES * idx1[xi] + j)>>1]));
                dL_dwgt1[xi] += __half2float(sum_components(__hmul2(grad_val, (__half2)(this->grid[(NUM_GRID_FEATURES * idx1[xi] + j)>>1]))));
            }
        }
        dL_dwgt0 = downweight * dL_dwgt0;
        dL_dwgt1 = downweight * dL_dwgt1;
        this->get_weights_indices_vjp(level, query, dL_dwgt0, dL_dwgt1, dL_dquery);
    }
};

#endif