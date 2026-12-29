/*
 * Copyright 2026 Alexander Theißen
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct nir_shader;

/* The values are those of MTLLanguageVersion. The newest is the one the driver
 * uses on this version of macOS. */
enum msl_language_version {
   MSL_VERSION_3_0 = 0x30000,
   MSL_VERSION_3_2 = 0x30002,
   MSL_VERSION_NEWEST = 0x7fffffff,
};

/* The version to compile the text with that nir_to_msl() makes of the shader */
enum msl_language_version
msl_shader_language_version(struct nir_shader *shader,
                            uint64_t disabled_workarounds);

#ifdef __cplusplus
}
#endif
