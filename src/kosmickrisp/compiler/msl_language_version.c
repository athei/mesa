/*
 * Copyright 2026 Alexander Theißen
 * SPDX-License-Identifier: MIT
 */

#include "msl_language_version.h"
#include "nir.h"
#include "nir_to_msl.h"

/* Metal's compiler takes several times longer for each kind of texture the
 * newer the language version is, so shaders are compiled with an old one where
 * that cannot change them. The lists below are what the Metal Shading Language
 * Specification has since 3.0 and what has the same meaning in every version
 * since. Whatever they do not have gets the newest version, so that a missing
 * entry costs time only.
 *
 * Writes are at 3.2 because device coherence came with it, and the
 * specification does not say what a plain access meant before. Atomics are at
 * the newest because Metal treats them as volatile before 4.1.
 */
static enum msl_language_version
access_version(enum gl_access_qualifier access, uint64_t disabled_workarounds)
{
   if (access & ACCESS_ATOMIC)
      return MSL_VERSION_NEWEST;

   /* KK_WORKAROUND_6 makes every access coherent */
   if ((access & (ACCESS_COHERENT | ACCESS_VOLATILE)) ||
       !(disabled_workarounds & BITFIELD64_BIT(6)))
      return MSL_VERSION_3_2;

   return MSL_VERSION_3_0;
}

static enum msl_language_version
intrinsic_version(const nir_intrinsic_instr *instr,
                  uint64_t disabled_workarounds)
{
   switch (instr->intrinsic) {
   case nir_intrinsic_ballot:
   case nir_intrinsic_bindless_image_levels:
   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddx_fine:
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddy_fine:
   case nir_intrinsic_decl_reg:
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_elect:
   case nir_intrinsic_exclusive_scan:
   case nir_intrinsic_inclusive_scan:
   case nir_intrinsic_is_helper_invocation:
   case nir_intrinsic_is_sparse_texels_resident:
   case nir_intrinsic_load_amplification_id_kk:
   case nir_intrinsic_load_barycentric_at_offset:
   case nir_intrinsic_load_barycentric_at_sample:
   case nir_intrinsic_load_barycentric_centroid:
   case nir_intrinsic_load_barycentric_coord_pixel:
   case nir_intrinsic_load_barycentric_pixel:
   case nir_intrinsic_load_barycentric_sample:
   case nir_intrinsic_load_buffer_ptr_kk:
   case nir_intrinsic_load_constant:
   case nir_intrinsic_load_constant_agx:
   case nir_intrinsic_load_depth_texture_kk:
   case nir_intrinsic_load_frag_coord:
   case nir_intrinsic_load_front_face:
   case nir_intrinsic_load_global_constant:
   case nir_intrinsic_load_global_constant_bounded:
   case nir_intrinsic_load_global_constant_offset:
   case nir_intrinsic_load_global_invocation_id:
   case nir_intrinsic_load_helper_invocation:
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input:
   case nir_intrinsic_load_layer_id:
   case nir_intrinsic_load_local_invocation_id:
   case nir_intrinsic_load_local_invocation_index:
   case nir_intrinsic_load_num_subgroups:
   case nir_intrinsic_load_num_workgroups:
   case nir_intrinsic_load_output:
   case nir_intrinsic_load_per_draw_ptr_kk:
   case nir_intrinsic_load_point_coord:
   case nir_intrinsic_load_primitive_id:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_reg:
   case nir_intrinsic_load_sample_id:
   case nir_intrinsic_load_sample_mask_in:
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_pos_from_id:
   case nir_intrinsic_load_sampler_handle_kk:
   case nir_intrinsic_load_scratch:
   case nir_intrinsic_load_shared:
   case nir_intrinsic_load_subgroup_id:
   case nir_intrinsic_load_subgroup_invocation:
   case nir_intrinsic_load_subgroup_size:
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_quad_swap_diagonal:
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_vote_all:
   case nir_intrinsic_quad_vote_any:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_reduce:
   case nir_intrinsic_rotate:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_xor:
   case nir_intrinsic_sparse_residency_code_and:
   case nir_intrinsic_store_output:
   case nir_intrinsic_store_reg:
   case nir_intrinsic_store_scratch:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
   case nir_intrinsic_vote_all:
   case nir_intrinsic_vote_any:
      return MSL_VERSION_3_0;

   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_sparse_load:
      return nir_intrinsic_access(instr) & ACCESS_ATOMIC ? MSL_VERSION_NEWEST
                                                         : MSL_VERSION_3_0;

   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_bounded:
      return access_version(nir_intrinsic_access(instr), disabled_workarounds);

   case nir_intrinsic_load_texture_handle_kk: {
      /* Textures of 64-bit integers came with 3.1, cubes of them with 4.0 */
      if (nir_alu_type_get_type_size(nir_intrinsic_dest_type(instr)) == 64)
         return MSL_VERSION_NEWEST;

      const unsigned flags = nir_intrinsic_flags(instr);
      const bool reads = flags == MSL_ACCESS_SAMPLE || flags == MSL_ACCESS_READ;
      return reads && !(nir_intrinsic_access(instr) & ACCESS_COHERENT)
                ? MSL_VERSION_3_0
                : MSL_VERSION_3_2;
   }

   case nir_intrinsic_bindless_image_fence_kk:
   case nir_intrinsic_store_shared:
      return MSL_VERSION_3_2;

   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_store_global:
      return MAX2(
         access_version(nir_intrinsic_access(instr), disabled_workarounds),
         MSL_VERSION_3_2);

   case nir_intrinsic_barrier: {
      /* A barrier that waits has a scope, which is new in 4.1, when it orders
       * more than the memory of the threadgroup. */
      const mesa_scope execution = nir_intrinsic_execution_scope(instr);
      const nir_variable_mode shared = nir_var_mem_shared;
      const bool threadgroup = execution == SCOPE_WORKGROUP &&
                               !(nir_intrinsic_memory_modes(instr) & ~shared);
      return execution == SCOPE_NONE || threadgroup ? MSL_VERSION_3_2
                                                    : MSL_VERSION_NEWEST;
   }

   default:
      return MSL_VERSION_NEWEST;
   }
}

static enum msl_language_version
tex_version(const nir_tex_instr *tex)
{
   switch (tex->op) {
   case nir_texop_lod:
   case nir_texop_query_levels:
   case nir_texop_tex:
   case nir_texop_texture_samples:
   case nir_texop_tg4:
   case nir_texop_txb:
   case nir_texop_txd:
   case nir_texop_txf:
   case nir_texop_txf_ms:
   case nir_texop_txl:
   case nir_texop_txs:
      return MSL_VERSION_3_0;
   default:
      return MSL_VERSION_NEWEST;
   }
}

enum msl_language_version
msl_shader_language_version(nir_shader *shader, uint64_t disabled_workarounds)
{
   /* Every shader that Metal runs as a vertex shader has an invariant position,
    * which has to be the same in two pipelines whatever else their shaders do.
    * One version for all of them leaves nothing to chance, and few have the
    * textures that make the newest one slow. */
   if (shader->info.stage != MESA_SHADER_FRAGMENT &&
       shader->info.stage != MESA_SHADER_COMPUTE)
      return MSL_VERSION_NEWEST;

   /* KK_WORKAROUND_19 writes to a buffer behind a barrier */
   enum msl_language_version version = disabled_workarounds & BITFIELD64_BIT(19)
                                          ? MSL_VERSION_3_0
                                          : MSL_VERSION_3_2;

   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            enum msl_language_version needed = MSL_VERSION_3_0;
            /* nir_to_msl() writes nothing newer than 3.0 for the other types */
            if (instr->type == nir_instr_type_intrinsic) {
               needed = intrinsic_version(nir_instr_as_intrinsic(instr),
                                          disabled_workarounds);
            } else if (instr->type == nir_instr_type_tex) {
               needed = tex_version(nir_instr_as_tex(instr));
            }
            version = MAX2(version, needed);
         }
      }
   }

   return version;
}
