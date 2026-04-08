#ifndef CSRC_INCLUDE_WARP_H_INCLUDED
#define CSRC_INCLUDE_WARP_H_INCLUDED

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include <ATen/Dispatch.h>
#include <ATen/cuda/Atomic.cuh>

#include <glm/glm.hpp>

namespace cg = cooperative_groups;

inline __device__ void atomic_add_gmem_float(float* addr, float in) {
	int in_int = *((int*)&in);
	asm ("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(addr), "r"(in_int));
}

template <uint32_t DIM>
inline __device__ void warpSum(float *val, cg::thread_block_tile<32> &warp) {
    #pragma unroll
    for (uint32_t i = 0; i < DIM; i++) {
        val[i] = cg::reduce(warp, val[i], cg::plus<float>());
    }
}

inline __device__ void warpSum(float &val, cg::thread_block_tile<32> &warp) {
    val = cg::reduce(warp, val, cg::plus<float>());
}

inline __device__ void warpSum(float4 &val, cg::thread_block_tile<32> &warp) {
    val.x = cg::reduce(warp, val.x, cg::plus<float>());
    val.y = cg::reduce(warp, val.y, cg::plus<float>());
    val.z = cg::reduce(warp, val.z, cg::plus<float>());
    val.w = cg::reduce(warp, val.w, cg::plus<float>());
}

inline __device__ void warpSum(float3 &val, cg::thread_block_tile<32> &warp) {
    val.x = cg::reduce(warp, val.x, cg::plus<float>());
    val.y = cg::reduce(warp, val.y, cg::plus<float>());
    val.z = cg::reduce(warp, val.z, cg::plus<float>());
}

inline __device__ void warpSum(float2 &val, cg::thread_block_tile<32> &warp) {
    val.x = cg::reduce(warp, val.x, cg::plus<float>());
    val.y = cg::reduce(warp, val.y, cg::plus<float>());
}

inline __device__ void warpSum(glm::vec4 &val, cg::thread_block_tile<32> &warp) {
    val.x = cg::reduce(warp, val.x, cg::plus<float>());
    val.y = cg::reduce(warp, val.y, cg::plus<float>());
    val.z = cg::reduce(warp, val.z, cg::plus<float>());
    val.w = cg::reduce(warp, val.w, cg::plus<float>());
}

inline __device__ void warpSum(glm::vec3 &val, cg::thread_block_tile<32> &warp) {
    val.x = cg::reduce(warp, val.x, cg::plus<float>());
    val.y = cg::reduce(warp, val.y, cg::plus<float>());
    val.z = cg::reduce(warp, val.z, cg::plus<float>());
}

inline __device__ void warpSum(glm::mat4 &val, cg::thread_block_tile<32> &warp) {
    warpSum(val[0], warp);
    warpSum(val[1], warp);
    warpSum(val[2], warp);
    warpSum(val[3], warp);
}

inline __device__ void warpMax(float &val, cg::thread_block_tile<32> &warp) {
    val = cg::reduce(warp, val, cg::greater<float>());
}

inline __device__ void warpMin(float &val, cg::thread_block_tile<32> &warp) {
    val = cg::reduce(warp, val, cg::less<float>());
}

// https://stackoverflow.com/questions/17399119/how-do-i-use-atomicmax-on-floating-point-values-in-cuda
__device__ __forceinline__ float atomicMinFloat (float * addr, float value) {
    float old;
    old = (value >= 0) ? __int_as_float(atomicMin((int *)addr, __float_as_int(value))) :
            __uint_as_float(atomicMax((unsigned int *)addr, __float_as_uint(value)));
    return old;
}

__device__ __forceinline__ float atomicMaxFloat (float * addr, float value) {
    float old;
    old = (value >= 0) ? __int_as_float(atomicMax((int *)addr, __float_as_int(value))) :
            __uint_as_float(atomicMin((unsigned int *)addr, __float_as_uint(value)));
    return old;
}

#endif