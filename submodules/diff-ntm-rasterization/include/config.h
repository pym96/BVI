/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#ifndef CSRC_INCLUDE_CONFIG_H_INCLUDED
#define CSRC_INCLUDE_CONFIG_H_INCLUDED

#define NUM_CHANNELS 3 // Default 3, RGB
#define MAX_NB_POINTS 3
#define BLOCK_X 16
#define BLOCK_Y 16

#define NEAR_PLANE 0.01f
#define FAR_PLANE 1000.0f

#define CHECK_DEVICE(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x)                                                    \
    TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x)                                                         \
    CHECK_DEVICE(x);                                                             \
    CHECK_CONTIGUOUS(x)

#endif