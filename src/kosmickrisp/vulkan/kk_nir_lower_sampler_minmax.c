/*
 * Copyright 2026 David Andrews
 * SPDX-License-Identifier: MIT
 */

#include "kk_shader.h"

#include "nir_builder.h"
#include "nir_builtin_builder.h"

static bool
lower_sampler_minmax(nir_builder *b, nir_tex_instr *tex, void *data)
{
   if (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
       tex->op != nir_texop_txl && tex->op != nir_texop_txd)
      return false;

   if (tex->is_shadow ||
       nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
      return false;

   if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_3D &&
       tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE)
      return false;

   if (nir_tex_instr_src_index(tex, nir_tex_src_texture_deref) < 0 ||
       nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref) < 0)
      return false;

   b->cursor = nir_before_instr(&tex->instr);
   nir_tex_instr_add_src(
      tex, nir_tex_src_minmax_kk,
      nir_build_texture_query(b, tex, nir_texop_sampler_minmax_kk, 3,
                              nir_type_uint32, false, false));
   return true;
}

/* Gives the samples whose sampler may have a min or max reduction the state
 * of that sampler. nir_to_msl() writes the emulation, as a function that all
 * samples of a kind share: in each sample, it is most of the shader, and
 * Metal takes many times longer to compile it. */
bool
kk_nir_lower_sampler_minmax(nir_shader *nir)
{
   return nir_shader_tex_pass(nir, lower_sampler_minmax,
                              nir_metadata_control_flow, NULL);
}
