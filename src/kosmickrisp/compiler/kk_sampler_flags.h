/*
 * Copyright 2026 David Andrews
 * SPDX-License-Identifier: MIT
 */

#pragma once

/* What shaders need to know of a sampler, from its descriptor */
#define KK_SAMPLER_MINMAX_MODE_MASK    0x3
#define KK_SAMPLER_MINMAX_MIN          0x1
#define KK_SAMPLER_MINMAX_MAX          0x2
#define KK_SAMPLER_MINMAX_MIN_LINEAR   0x4
#define KK_SAMPLER_MINMAX_MAG_LINEAR   0x8
#define KK_SAMPLER_MINMAX_MIP_LINEAR   0x10
#define KK_SAMPLER_MINMAX_UNNORMALIZED 0x20
#define KK_SAMPLER_COMPARE_OP_SHIFT    6
#define KK_SAMPLER_COMPARE_OP_MASK     0x7
#define KK_SAMPLER_NON_SEAMLESS_CUBE   0x200
/* The sampler has KK_LOD_STEP added to its LOD bias and its LOD clamps. The
 * clamps in the descriptor do not have it. */
#define KK_SAMPLER_ROUNDS_MIPS_UP 0x400
