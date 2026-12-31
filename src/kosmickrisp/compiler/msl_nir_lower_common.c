/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */
#include "msl_private.h"
#include "nir_to_msl.h"

#include "nir.h"
#include "nir_builder.h"
#include "nir_builtin_builder.h"

#include "util/format/u_format.h"

bool
msl_nir_vs_remove_point_size_write(nir_builder *b, nir_intrinsic_instr *intrin,
                                   void *data)
{
   if (intrin->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics io = nir_intrinsic_io_semantics(intrin);
   if (io.location == VARYING_SLOT_PSIZ) {
      return nir_remove_sysval_output(intrin, MESA_SHADER_FRAGMENT);
   }

   return false;
}

static bool
fs_remove_depth_write(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   if (intrin->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics io = nir_intrinsic_io_semantics(intrin);
   if (io.location == FRAG_RESULT_DEPTH) {
      return nir_remove_sysval_output(intrin, MESA_SHADER_FRAGMENT);
   }

   return false;
}

bool
msl_nir_fs_remove_depth_write(nir_shader *s)
{
   bool progress = nir_shader_intrinsics_pass(s, fs_remove_depth_write,
                                              nir_metadata_control_flow, NULL);
   s->info.outputs_written &= ~BITFIELD64_BIT(FRAG_RESULT_DEPTH);
   return progress;
}

static bool
fs_force_output_type(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   if (intrin->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics io = nir_intrinsic_io_semantics(intrin);
   if (io.location < FRAG_RESULT_DATA0 || FRAG_RESULT_DATA7 < io.location)
      return false;

   enum pipe_format *render_target_formats = (enum pipe_format *)data;
   enum pipe_format format =
      render_target_formats[io.location - FRAG_RESULT_DATA0];
   /* No attachment takes it. A render pass may have one there whose type
    * differs, see kk_shader_get_render_variant. */
   if (format == PIPE_FORMAT_NONE) {
      nir_instr_remove(&intrin->instr);
      return true;
   }

   nir_alu_type type = nir_intrinsic_src_type(intrin);
   nir_alu_type base;
   if (util_format_is_float(format) || util_format_is_unorm(format) ||
       util_format_is_snorm(format))
      base = nir_type_float;
   else if (util_format_is_pure_sint(format))
      base = nir_type_int;
   else if (util_format_is_pure_uint(format))
      base = nir_type_uint;
   else
      return false;

   if (nir_alu_type_get_base_type(type) == base)
      return false;

   nir_intrinsic_set_src_type(intrin, base | nir_alu_type_get_type_size(type));
   return true;
}

bool
msl_nir_fs_force_output_signedness(
   nir_shader *nir, enum pipe_format render_target_formats[MAX_DRAW_BUFFERS])
{
   for (uint32_t i = 0; i < MAX_DRAW_BUFFERS; i++) {
      if (render_target_formats[i] == PIPE_FORMAT_NONE)
         nir->info.outputs_written &= ~BITFIELD64_BIT(FRAG_RESULT_DATA0 + i);
   }
   return nir_shader_intrinsics_pass(nir, fs_force_output_type,
                                     nir_metadata_control_flow,
                                     render_target_formats);
}

/* Used to weed out instructions where the lod is known to be 0.
 * This is an optimization and avoids trying to instrument
 * texel buffers, which won't work with the generated Metal code
 * for the OOB lod workaround */
static bool
kk_src_is_const_zero(nir_src *src)
{
   return nir_src_is_const(*src) && (nir_src_as_uint(*src) == 0);
}

static void
kk_lod_oob_fixup(nir_builder *b, nir_src *coord, nir_src *lod, nir_def *levels)
{
   /* For chips (M5) that don't handle OOB LOD correctly, transform it into
    * a coordinate OOB, which is handled correctly */
   nir_def *oob = nir_uge(b, lod->ssa, levels);
   nir_def *def = nir_bcsel(b, oob, nir_imm_int(b, -1), coord->ssa);

   nir_src_rewrite(coord, def);
}

static bool
kk_lower_robustness2_textures(nir_builder *b, nir_instr *instr,
                              UNUSED void *data)
{
   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF)
      return false;
   if ((tex->op != nir_texop_txf) && (tex->op != nir_texop_txf_ms))
      return false;

   int coord_index = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   if (coord_index < 0)
      return false;

   int lod_index = nir_tex_instr_src_index(tex, nir_tex_src_lod);
   if (lod_index < 0)
      return false;

   nir_src *lod = &tex->src[lod_index].src;
   if (!lod || kk_src_is_const_zero(lod))
      return false;

   b->cursor = nir_before_instr(instr);
   nir_def *levels = nir_build_texture_query(b, tex, nir_texop_query_levels, 1,
                                             nir_type_uint32, false, false);

   kk_lod_oob_fixup(b, &tex->src[coord_index].src, lod, levels);

   return true;
}

static bool
kk_lower_robustness2_intrinsics(nir_builder *b, nir_intrinsic_instr *intr,
                                UNUSED void *data)
{
   /* So far it doesn't seem like we need to fix up
    * nir_intrinsic_bindless_image_store, even though it could have an OOB lod. */
   if (intr->intrinsic != nir_intrinsic_bindless_image_load &&
       intr->intrinsic != nir_intrinsic_bindless_image_sparse_load)
      return false;

   nir_src *lod = &intr->src[3];
   if (!lod || kk_src_is_const_zero(lod))
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   nir_intrinsic_instr *levels_instr = nir_intrinsic_instr_create(
      b->shader, nir_intrinsic_bindless_image_levels);
   levels_instr->src[0] = intr->src[0];
   nir_def_init(&levels_instr->instr, &levels_instr->def, 1, 32);
   nir_builder_instr_insert(b, &levels_instr->instr);

   kk_lod_oob_fixup(b, &intr->src[1], lod, &levels_instr->def);

   return true;
}

bool
msl_lower_robustness2_images(nir_shader *nir)
{
   bool progress = false;

   progress |= nir_shader_intrinsics_pass(nir, kk_lower_robustness2_intrinsics,
                                          nir_metadata_control_flow, NULL);

   progress |= nir_shader_instructions_pass(nir, kk_lower_robustness2_textures,
                                            nir_metadata_control_flow, NULL);

   return progress;
}

static bool
is_in_loop(const nir_instr *instr)
{
   for (const nir_cf_node *node = instr->block->cf_node.parent; node;
        node = node->parent) {
      if (node->type == nir_cf_node_loop)
         return true;
   }
   return false;
}

static bool
is_same_scalar(nir_scalar a, nir_scalar b)
{
   if (nir_scalar_is_const(a) && nir_scalar_is_const(b))
      return nir_scalar_as_uint(a) == nir_scalar_as_uint(b);
   return nir_scalar_equal(a, b);
}

/* Whether the addresses of two descriptors are known to differ. Both are the
 * address of a set plus the offset of a binding or of an element of an array.
 * An index out of the array's bounds, where the clamp makes two equal, does not
 * count. */
static bool
is_other_address(nir_scalar a, nir_scalar b)
{
   uint64_t offsets[2] = {0, 0};
   nir_scalar *const sides[2] = {&a, &b};
   for (unsigned i = 0; i < 2; i++) {
      while (nir_scalar_is_alu(*sides[i]) &&
             nir_scalar_alu_op(*sides[i]) == nir_op_iadd) {
         const nir_scalar x = nir_scalar_chase_alu_src(*sides[i], 0);
         const nir_scalar y = nir_scalar_chase_alu_src(*sides[i], 1);
         if (!nir_scalar_is_const(x) && !nir_scalar_is_const(y))
            break;
         offsets[i] += nir_scalar_as_uint(nir_scalar_is_const(x) ? x : y);
         *sides[i] = nir_scalar_is_const(x) ? y : x;
      }
   }
   const uint64_t apart = (offsets[0] - offsets[1]) &
                          BITFIELD64_MASK(a.def->bit_size);
   if (is_same_scalar(a, b))
      return apart != 0;
   if (apart != 0)
      return false;
   if (nir_scalar_is_const(a) && nir_scalar_is_const(b))
      return true;
   if (!nir_scalar_is_alu(a) || !nir_scalar_is_alu(b) ||
       nir_scalar_alu_op(a) != nir_scalar_alu_op(b))
      return false;

   const nir_scalar a0 = nir_scalar_chase_alu_src(a, 0);
   const nir_scalar b0 = nir_scalar_chase_alu_src(b, 0);
   switch (nir_scalar_alu_op(a)) {
   case nir_op_u2u64:
      return a0.def->bit_size == b0.def->bit_size && is_other_address(a0, b0);
   case nir_op_ishl:
   case nir_op_imul:
   case nir_op_umin:
   case nir_op_iadd: {
      const nir_scalar a1 = nir_scalar_chase_alu_src(a, 1);
      const nir_scalar b1 = nir_scalar_chase_alu_src(b, 1);
      return (is_same_scalar(a1, b1) && is_other_address(a0, b0)) ||
             (is_same_scalar(a0, b0) && is_other_address(a1, b1));
   }
   default:
      return false;
   }
}

/* A sparse load takes its handle from a field of the descriptor that no write
 * uses, so its address says nothing. */
static bool
may_be_same_image(const nir_intrinsic_instr *load,
                  const nir_intrinsic_instr *write)
{
   const nir_intrinsic_instr *x = nir_src_as_intrinsic(load->src[0]);
   const nir_intrinsic_instr *y = nir_src_as_intrinsic(write->src[0]);
   return load->intrinsic == nir_intrinsic_bindless_image_sparse_load || !x ||
          x->intrinsic != nir_intrinsic_load_texture_handle_kk || !y ||
          y->intrinsic != nir_intrinsic_load_texture_handle_kk ||
          !is_other_address(nir_get_scalar(x->src[0].ssa, 0),
                            nir_get_scalar(y->src[0].ssa, 0));
}

static bool
is_fence_of(const nir_instr *instr, const nir_def *handle)
{
   if (!instr || instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
   return intrin->intrinsic == nir_intrinsic_bindless_image_fence_kk &&
          intrin->src[0].ssa == handle;
}

/* Whether the load may have to see what is in memory after the other one. A
 * load that is not coherent only has to see the writes of its own thread. */
static bool
orders_load(const nir_intrinsic_instr *load, const nir_intrinsic_instr *other)
{
   if (nir_intrinsic_access(load) & ACCESS_COHERENT)
      return other->intrinsic == nir_intrinsic_barrier ||
             nir_intrinsic_writes_external_memory(other);
   return (other->intrinsic == nir_intrinsic_bindless_image_store ||
           other->intrinsic == nir_intrinsic_bindless_image_atomic ||
           other->intrinsic == nir_intrinsic_bindless_image_atomic_swap) &&
          may_be_same_image(load, other);
}

/* What can run before the load is all that is ahead of it, and all that is in a
 * loop around it. */
static bool
can_follow_write(nir_intrinsic_instr *load)
{
   nir_block *const own = load->instr.block;
   nir_cf_node *loop = NULL;
   for (nir_cf_node *node = own->cf_node.parent; node; node = node->parent) {
      if (node->type == nir_cf_node_loop)
         loop = node;
   }

   const nir_block *last = loop ? nir_cf_node_cf_tree_last(loop) : own;
   nir_foreach_block(block, nir_cf_node_get_function(&own->cf_node)) {
      nir_foreach_instr(instr, block) {
         if (!loop && instr == &load->instr)
            return false;
         if (instr->type == nir_instr_type_intrinsic &&
             orders_load(load, nir_instr_as_intrinsic(instr)))
            return true;
      }
      if (block == last)
         return false;
   }
   return false;
}

/* Metal runs a fragment function once per sample if it uses the sample, and
 * also if it writes memory. */
static bool
runs_per_sample(const nir_shader *nir, bool multisampled)
{
   return multisampled && nir->info.stage == MESA_SHADER_FRAGMENT &&
          (nir->info.fs.uses_sample_shading || nir->info.writes_memory);
}

/* Metal takes a texture load out of the loop over the samples, with its fence
 * and ahead of the function's own writes, if the coordinate is the same for all
 * of them. The sample id is below 256, so this adds 0. */
static void
keep_load_per_sample(nir_builder *b, nir_intrinsic_instr *intrin)
{
   b->cursor = nir_before_instr(&intrin->instr);
   nir_def *coord = intrin->src[1].ssa;
   nir_def *zero = nir_ushr_imm(b, nir_load_sample_id(b), 8);
   nir_def *x = nir_iadd(b, nir_channel(b, coord, 0), zero);
   nir_src_rewrite(&intrin->src[1], nir_vector_insert_imm(b, coord, x, 0));
}

/* Metal aborts a vertex function that runs for more than about 20 ms, which a
 * fence in each turn of a long loop can take it over. The stages that run as
 * kernels are MESA_SHADER_COMPUTE here. */
bool
msl_nir_fences_coherent_load(const nir_shader *nir,
                             const nir_intrinsic_instr *load)
{
   return nir->info.stage != MESA_SHADER_VERTEX &&
          nir->info.stage != MESA_SHADER_TESS_EVAL && is_in_loop(&load->instr);
}

/* Only a read_write texture has fence(). */
static bool
needs_fence(const nir_shader *nir, const nir_intrinsic_instr *load)
{
   const nir_intrinsic_instr *handle = nir_src_as_intrinsic(load->src[0]);
   return (nir_intrinsic_access(load) & ACCESS_COHERENT) && handle &&
          handle->intrinsic == nir_intrinsic_load_texture_handle_kk &&
          nir_intrinsic_flags(handle) == MSL_ACCESS_READ_WRITE &&
          msl_nir_fences_coherent_load(nir, load);
}

/* A load that nothing orders stays out of the loop over the samples: Metal does
 * it once for the pixel, which is a lot faster. */
static bool
lower_image_load(nir_builder *b, nir_intrinsic_instr *intrin,
                 bool multisampled)
{
   const bool fence = needs_fence(b->shader, intrin);
   const bool per_sample = runs_per_sample(b->shader, multisampled) &&
                           (fence || can_follow_write(intrin));
   const bool fenced =
      is_fence_of(nir_instr_prev(&intrin->instr), intrin->src[0].ssa);

   if (fence && !fenced) {
      b->cursor = nir_before_instr(&intrin->instr);
      nir_bindless_image_fence_kk(b, intrin->src[0].ssa);
   }
   if (per_sample)
      keep_load_per_sample(b, intrin);
   return per_sample || (fence && !fenced);
}

static bool
lower_coherent_access(nir_builder *b, nir_intrinsic_instr *intrin,
                      void *data)
{
   if (intrin->intrinsic == nir_intrinsic_bindless_image_load ||
       intrin->intrinsic == nir_intrinsic_bindless_image_sparse_load)
      return lower_image_load(b, intrin, *(const bool *)data);

   const bool store = intrin->intrinsic == nir_intrinsic_store_global;
   const bool bounded = intrin->intrinsic == nir_intrinsic_load_global_bounded;
   if (!store && !bounded && intrin->intrinsic != nir_intrinsic_load_global)
      return false;

   const enum gl_access_qualifier access = nir_intrinsic_access(intrin);
   nir_def *value = store ? intrin->src[0].ssa : &intrin->def;
   if (!(access & ACCESS_COHERENT) || (access & ACCESS_ATOMIC) ||
       value->bit_size != 32 || nir_intrinsic_align(intrin) < 4)
      return false;

   /* nir_to_msl prints a bounded vector load as one check of the whole access
    * and an atomic load per component. */
   if (bounded) {
      nir_intrinsic_set_access(intrin, access | ACCESS_ATOMIC);
      return true;
   }

   b->cursor = nir_before_instr(&intrin->instr);

   const unsigned align_mul = nir_intrinsic_align_mul(intrin);
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < value->num_components; i++) {
      const unsigned align_offset =
         (nir_intrinsic_align_offset(intrin) + i * 4) % align_mul;

      if (store) {
         if (nir_intrinsic_write_mask(intrin) & BITFIELD_BIT(i))
            nir_build_store_global(
               b, nir_channel(b, value, i),
               nir_iadd_imm(b, intrin->src[1].ssa, i * 4),
               .align_mul = align_mul, .align_offset = align_offset,
               .access = access | ACCESS_ATOMIC);
      } else {
         comps[i] = nir_build_load_global(
            b, 1, 32, nir_iadd_imm(b, intrin->src[0].ssa, i * 4),
            .align_mul = align_mul, .align_offset = align_offset,
            .access = access | ACCESS_ATOMIC);
      }
   }

   if (store)
      nir_instr_remove(&intrin->instr);
   else
      nir_def_replace(&intrin->def,
                      nir_vec(b, comps, intrin->def.num_components));
   return true;
}

/* KK_WORKAROUND_23 */
bool
msl_nir_lower_coherent_access(nir_shader *nir, bool multisampled)
{
   return nir_shader_intrinsics_pass(nir, lower_coherent_access,
                                     nir_metadata_control_flow, &multisampled);
}

bool
msl_lower_textures(nir_shader *nir, bool lower_lod_bias)
{
   bool progress = false;
   nir_lower_tex_options lower_tex_options = {
      .lower_txp = ~0u,
      .lower_sampler_lod_bias = lower_lod_bias,
      .sampler_lod_bias_32bit = true,

      /* We don't use 1D textures because they are really limited in Metal */
      .lower_1d = true,

      /* Metal does not support tg4 with individual offsets for each sample */
      .lower_tg4_offsets = true,

      /* Metal does not natively support offsets for texture.read operations */
      .lower_txf_offset = true,
      .lower_txd_cube_map = true,
   };

   NIR_PASS(progress, nir, nir_lower_tex, &lower_tex_options);
   return progress;
}

static bool
replace_sample_id_for_sample_mask(nir_builder *b, nir_intrinsic_instr *intrin,
                                  void *data)
{
   if (intrin->intrinsic != nir_intrinsic_load_sample_mask_in)
      return false;

   nir_def_replace(nir_instr_def(&intrin->instr), (nir_def *)data);
   return true;
}

static bool
msl_replace_load_sample_mask_in_for_static_sample_mask(
   nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_sample_mask_in)
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *static_sample_mask = (nir_def *)data;
   nir_def *sample_mask = nir_iand(b, &intr->def, static_sample_mask);
   nir_def_rewrite_uses_after(&intr->def, sample_mask);
   return true;
}

static bool
mask_sample_mask_output(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != FRAG_RESULT_SAMPLE_MASK)
      return false;

   const uint32_t sample_mask = *(const uint32_t *)data;
   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(&intr->src[0],
                   nir_iand_imm(b, intr->src[0].ssa, sample_mask));
   return true;
}

bool
msl_lower_static_sample_mask(nir_shader *nir, uint32_t sample_mask)
{
   /* Only support vertex for now */
   assert(nir->info.stage == MESA_SHADER_FRAGMENT);

   /* A store of the shader replaces the one below */
   nir_shader_intrinsics_pass(nir, mask_sample_mask_output,
                              nir_metadata_control_flow, &sample_mask);

   /* Embed sample mask */
   nir_function_impl *entrypoint = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(entrypoint));

   struct nir_io_semantics io_semantics = {
      .location = FRAG_RESULT_SAMPLE_MASK,
      .num_slots = 1u,
   };
   nir_def *static_sample_mask = nir_imm_int(&b, sample_mask);
   nir_store_output(&b, nir_load_sample_mask_in(&b), nir_imm_int(&b, 0u),
                    .base = 0u, .range = 1u, .write_mask = 0x1, .component = 0u,
                    .src_type = nir_type_uint32, .io_semantics = io_semantics);
   BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN);

   nir_shader_intrinsics_pass(
      nir, msl_replace_load_sample_mask_in_for_static_sample_mask,
      nir_metadata_control_flow, static_sample_mask);

   return true;
}

/* The first covered sample that is in the mask, or the mask's first. */
static nir_def *
load_centroid_sample(nir_builder *b, uint32_t mask)
{
   nir_def *covered = nir_iand_imm(b, nir_load_sample_mask_in(b), mask);
   nir_def *left = nir_bcsel(b, nir_ieq_imm(b, covered, 0),
                             nir_imm_int(b, mask), covered);
   return nir_find_lsb(b, left);
}

static bool
lower_masked_centroid(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_barycentric_centroid)
      return false;

   const uint32_t mask = *(const uint32_t *)data;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   nir_load_barycentric_at_sample(
                      b, intr->def.bit_size, load_centroid_sample(b, mask),
                      .interp_mode = nir_intrinsic_interp_mode(intr)));
   return true;
}

/* Metal computes a centroid from the primitive's coverage alone. Direct3D takes
 * the first covered sample that is in the sample mask, and the first sample of
 * the mask if none is, as in a helper thread. WARP does not go back to the
 * center for a pixel that is covered whole. <sample_mask> has some of the
 * target's samples, not all.
 *
 * Run after the passes that change what the shader reads as its coverage: a
 * shader that runs per sample has the same centroid in each run. */
bool
msl_nir_lower_masked_centroid(nir_shader *nir, uint32_t sample_mask)
{
   assert(nir->info.stage == MESA_SHADER_FRAGMENT && sample_mask);

   if (!nir_shader_intrinsics_pass(nir, lower_masked_centroid,
                                   nir_metadata_control_flow, &sample_mask))
      return false;
   BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN);
   return true;
}

static bool
is_color_output(const nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   const unsigned location = nir_intrinsic_io_semantics(intr).location;
   return location == FRAG_RESULT_COLOR ||
          (location >= FRAG_RESULT_DATA0 && location <= FRAG_RESULT_DATA7);
}

/* See issue: https://github.com/KhronosGroup/Vulkan-Portability/issues/54
 * Writing sample mask is more expensive than using barycentric coordinates.
 * Find a color store and "rewrite" store value to be a bcsel based on a false
 * value using barycentric coordinates so the MSL compiler does not optimise it.
 * Use sample mask write as a fallback when no color is present.
 */
bool
msl_disable_triangle_merge(nir_shader *nir)
{
   assert(nir->info.stage == MESA_SHADER_FRAGMENT);

   nir_function_impl *entrypoint = nir_shader_get_entrypoint(nir);

   nir_intrinsic_instr *store = NULL;
   nir_foreach_block(block, entrypoint) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (is_color_output(intr)) {
            store = intr;
            break;
         }
      }
      if (store)
         break;
   }

   if (store == NULL)
      return msl_lower_static_sample_mask(nir, 0xFFFFFFFF);

   nir_builder b = nir_builder_at(nir_before_impl(entrypoint));

   nir_def *barycentric = nir_load_barycentric_coord_pixel(
      &b, 32u, .interp_mode = INTERP_MODE_SMOOTH);
   BITSET_SET(nir->info.system_values_read,
              SYSTEM_VALUE_BARYCENTRIC_PERSP_COORD);

   nir_def *all_negative =
      nir_flt_imm(&b, nir_channel(&b, barycentric, 0u), 0.0);
   for (unsigned i = 1u; i < 3u; ++i) {
      nir_def *weight = nir_channel(&b, barycentric, i);
      all_negative = nir_iand(&b, all_negative, nir_flt_imm(&b, weight, 0.0));
   }

   b.cursor = nir_before_instr(&store->instr);
   nir_def *value = store->src[0u].ssa;
   nir_def *unchanged = nir_bcsel(
      &b, all_negative,
      nir_imm_zero(&b, value->num_components, value->bit_size), value);
   nir_src_rewrite(&store->src[0u], unchanged);

   return nir_progress(true, entrypoint, nir_metadata_control_flow);
}

bool
msl_ensure_depth_write(nir_shader *nir)
{
   assert(nir->info.stage == MESA_SHADER_FRAGMENT);

   bool has_depth_write =
      nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH);
   if (!has_depth_write) {
      nir_variable *depth_var = nir_create_variable_with_location(
         nir, nir_var_shader_out, FRAG_RESULT_DEPTH, glsl_float_type());

      /* Write to depth at the very beginning */
      nir_function_impl *entrypoint = nir_shader_get_entrypoint(nir);
      nir_builder b = nir_builder_at(nir_before_impl(entrypoint));

      nir_deref_instr *depth_deref = nir_build_deref_var(&b, depth_var);
      nir_def *position = nir_build_frag_coord(&b, 3);
      nir_store_deref(&b, depth_deref, nir_channel(&b, position, 2u),
                      0xFFFFFFFF);

      nir->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DEPTH);
      nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;
      return nir_progress(true, entrypoint, nir_metadata_control_flow);
   }
   return false;
}

bool
msl_ensure_vertex_position_output(nir_shader *nir)
{
   assert(nir->info.stage == MESA_SHADER_VERTEX ||
          nir->info.stage == MESA_SHADER_TESS_EVAL);

   bool has_position_write =
      nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_POS);
   if (!has_position_write) {
      /* Write to position at the very end, consistent with sunk stores */
      nir_function_impl *entrypoint = nir_shader_get_entrypoint(nir);
      nir_builder b = nir_builder_at(nir_after_impl(entrypoint));

      struct nir_io_semantics io_semantics = {
         .location = VARYING_SLOT_POS,
         .num_slots = 4u,
      };
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_store_output(
         &b, nir_vec4(&b, zero, zero, zero, zero), nir_imm_int(&b, 0u),
         .base = 0u, .range = 4u, .write_mask = 0xf, .component = 0u,
         .src_type = nir_type_float32, .io_semantics = io_semantics);

      nir->info.outputs_written |= BITFIELD64_BIT(VARYING_SLOT_POS);
      return nir_progress(true, entrypoint, nir_metadata_control_flow);
   }
   return false;
}

bool
msl_ensure_vertex_point_size_output(nir_shader *nir)
{
   assert(nir->info.stage == MESA_SHADER_VERTEX ||
          nir->info.stage == MESA_SHADER_TESS_EVAL);

   bool has_point_size_write =
      nir->info.outputs_written & BITFIELD64_BIT(VARYING_SLOT_PSIZ);
   if (!has_point_size_write) {
      /* Write to point size at the very end, consistent with sunk stores */
      nir_function_impl *entrypoint = nir_shader_get_entrypoint(nir);
      nir_builder b = nir_builder_at(nir_after_impl(entrypoint));

      struct nir_io_semantics io_semantics = {
         .location = VARYING_SLOT_PSIZ,
         .num_slots = 1u,
      };
      nir_store_output(&b, nir_imm_float(&b, 1.0f), nir_imm_int(&b, 0u),
                       .base = 0u, .range = 1u, .write_mask = 0x1,
                       .component = 0u, .src_type = nir_type_float32,
                       .io_semantics = io_semantics);
      nir->info.outputs_written |= BITFIELD64_BIT(VARYING_SLOT_PSIZ);
      return nir_progress(true, entrypoint, nir_metadata_control_flow);
   }
   return false;
}

static bool
msl_fs_io_types(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic == nir_intrinsic_load_input) {
      struct nir_io_semantics io = nir_intrinsic_io_semantics(intr);
      if (io.location == VARYING_SLOT_VIEWPORT) {
         nir_intrinsic_set_dest_type(intr, nir_type_uint32);
         return true;
      }
   }

   if (intr->intrinsic == nir_intrinsic_store_output) {
      struct nir_io_semantics io = nir_intrinsic_io_semantics(intr);
      if (io.location == FRAG_RESULT_SAMPLE_MASK) {
         nir_intrinsic_set_src_type(intr, nir_type_uint32);
         return true;
      } else if (io.location == FRAG_RESULT_STENCIL) {
         nir_alu_type type = nir_intrinsic_src_type(intr);
         nir_intrinsic_set_src_type(
            intr, nir_type_uint | nir_alu_type_get_type_size(type));
         return true;
      }
   }

   if (intr->intrinsic == nir_intrinsic_load_output) {
      struct nir_io_semantics io = nir_intrinsic_io_semantics(intr);
      if (io.location == FRAG_RESULT_STENCIL) {
         nir_alu_type type = nir_intrinsic_dest_type(intr);
         nir_intrinsic_set_dest_type(
            intr, nir_type_uint | nir_alu_type_get_type_size(type));
         return true;
      }
   }

   return false;
}

bool
msl_nir_fs_io_types(nir_shader *nir)
{
   assert(nir->info.stage == MESA_SHADER_FRAGMENT);
   return nir_shader_intrinsics_pass(nir, msl_fs_io_types, nir_metadata_all,
                                     NULL);
}

static bool
msl_vs_io_types(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic == nir_intrinsic_store_output) {
      struct nir_io_semantics io = nir_intrinsic_io_semantics(intr);
      if (io.location == VARYING_SLOT_LAYER ||
          io.location == VARYING_SLOT_VIEWPORT) {
         nir_intrinsic_set_src_type(intr, nir_type_uint32);
         return true;
      }
   }

   return false;
}

bool
msl_nir_vs_io_types(nir_shader *nir)
{
   assert(nir->info.stage == MESA_SHADER_VERTEX ||
          nir->info.stage == MESA_SHADER_TESS_EVAL);
   return nir_shader_intrinsics_pass(nir, msl_vs_io_types, nir_metadata_all,
                                     NULL);
}

static bool
fake_guard_for_discards(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   if (intrin->intrinsic != nir_intrinsic_demote)
      return false;

   b->cursor = nir_before_instr(&intrin->instr);
   nir_def *helper = nir_is_helper_invocation(b, 1);
   nir_demote_if(b, nir_inot(b, helper));
   nir_instr_remove(&intrin->instr);
   return true;
}

bool
msl_nir_fake_guard_for_discards(struct nir_shader *nir)
{
   assert(nir->info.stage == MESA_SHADER_FRAGMENT);

   /* No side effects, no lowering needed */
   if (!nir->info.writes_memory)
      return false;

   return nir_shader_intrinsics_pass(nir, fake_guard_for_discards,
                                     nir_metadata_control_flow, NULL);
}

struct lower_sample_shading_state {
   bool uses_interpolant[NUM_TOTAL_VARYING_SLOTS];
   /* msl_nir_lower_masked_centroid() will make the centroids interpolants */
   bool masks_centroid;
   /* the coverage keeps the samples of the other runs */
   bool whole_coverage;
   /* the load that takes the fragment coordinate at the sample */
   nir_intrinsic_op frag_coord_op;
   /* the fragment coordinate at the sample, computed at the top of the shader,
    * and the load it is computed from */
   nir_def *frag_coord;
   nir_def *sample_frag_coord;
};

/* Returns true if gl_SampleID is required. */
static bool
gather_fs_input_interpolant_usage(nir_builder *b, nir_intrinsic_instr *intr,
                                  void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_interpolated_input)
      return false;

   struct lower_sample_shading_state *state = data;
   struct nir_io_semantics io = nir_intrinsic_io_semantics(intr);
   nir_intrinsic_instr *interpolation = nir_src_as_intrinsic(intr->src[0]);
   bool at_sample =
      interpolation->intrinsic == nir_intrinsic_load_barycentric_at_sample;
   state->uses_interpolant[io.location] |=
      at_sample ||
      interpolation->intrinsic == nir_intrinsic_load_barycentric_at_offset ||
      (state->masks_centroid &&
       interpolation->intrinsic == nir_intrinsic_load_barycentric_centroid);
   return at_sample;
}

struct frag_coord_reads {
   nir_intrinsic_op op;
   nir_component_mask_t components;
};

/* which components of the fragment coordinate the shader reads */
static bool
gather_frag_coord_reads(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct frag_coord_reads *reads = data;
   if (intr->intrinsic == reads->op)
      reads->components |= nir_def_components_read(&intr->def);
   return false;
}

/* Metal's [[position]] is the pixel centre also when the fragment shader runs
 * per sample. x and y move to a sample by its offset from the centre, and the
 * components in <planar>, of z and w, by their derivatives over that offset.
 * For a primitive's planar depth that is the depth interpolated at the sample,
 * and w is 1 / w of the vertices, which is planar too. The derivatives are
 * taken at the top of the shader, where control flow is uniform. */
static nir_def *
load_frag_coord_at_sample(nir_builder *b, nir_def *frag_coord, nir_def *sample,
                          nir_component_mask_t planar)
{
   nir_def *offset = nir_fadd(b, nir_load_sample_pos_from_id(b, 32u, sample),
                              nir_imm_vec2(b, -0.5f, -0.5f));
   nir_def *sample_position =
      nir_fadd(b, frag_coord, nir_pad_vector_imm_int(b, offset, 0u, 4u));
   u_foreach_bit(i, planar) {
      nir_def *z = nir_channel(b, frag_coord, i);
      nir_def *sample_z =
         nir_ffma(b, nir_ddy(b, z), nir_channel(b, offset, 1),
                  nir_ffma(b, nir_ddx(b, z), nir_channel(b, offset, 0), z));
      sample_position = nir_vector_insert_imm(b, sample_position, sample_z, i);
   }
   return sample_position;
}

static bool
lower_sample_shading(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_sample_shading_state *state = data;

   if (intr->intrinsic == state->frag_coord_op) {
      /* without one, no load of the shader is read */
      if (!state->sample_frag_coord || &intr->def == state->frag_coord)
         return false;
      nir_def_rewrite_uses(&intr->def, state->sample_frag_coord);
      nir_instr_remove(&intr->instr);
      return true;
   }

   if (intr->intrinsic == nir_intrinsic_load_sample_mask_in) {
      if (state->whole_coverage)
         return false;
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *sample_id = nir_load_sample_id(b);
      nir_def *sample_bit = nir_ishl(b, nir_imm_int(b, 1), sample_id);
      nir_def *sample_mask_bit = nir_iand(b, &intr->def, sample_bit);
      nir_def_rewrite_uses_after(&intr->def, sample_mask_bit);
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_load_interpolated_input)
      return false;

   struct nir_io_semantics io = nir_intrinsic_io_semantics(intr);
   nir_intrinsic_instr *interpolation = nir_src_as_intrinsic(intr->src[0]);
   if (!state->uses_interpolant[io.location] ||
       interpolation->intrinsic != nir_intrinsic_load_barycentric_sample)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *def = nir_load_barycentric_at_sample(
      b, intr->def.bit_size, nir_load_sample_id(b),
      .interp_mode = nir_intrinsic_interp_mode(interpolation));
   nir_def_rewrite_uses_after(&interpolation->def, def);
   nir_instr_remove(&interpolation->instr);
   return false;
}

bool
msl_nir_lower_sample_shading(nir_shader *nir, bool masks_centroid,
                             bool d3d_inputs)
{
   assert(nir->info.stage == MESA_SHADER_FRAGMENT);

   struct lower_sample_shading_state state = {
      .masks_centroid = masks_centroid,
      .whole_coverage = d3d_inputs,
      .frag_coord_op = d3d_inputs ? nir_intrinsic_load_sample_frag_coord_kk
                                  : nir_intrinsic_load_frag_coord,
   };

   if (nir_shader_intrinsics_pass(nir, gather_fs_input_interpolant_usage,
                                  nir_metadata_all, &state))
      BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_ID);

   struct frag_coord_reads reads = {.op = state.frag_coord_op};
   nir_shader_intrinsics_pass(nir, gather_frag_coord_reads, nir_metadata_all,
                              &reads);
   bool progress = false;
   if (reads.components) {
      nir_builder b =
         nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(nir)));
      state.frag_coord = nir_load_frag_coord(&b);
      state.sample_frag_coord =
         load_frag_coord_at_sample(&b, state.frag_coord, nir_load_sample_id(&b),
                                   reads.components & BITFIELD_RANGE(2, 2));
      BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_FRAG_COORD);
      BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_ID);
      progress = true;
   }

   return nir_shader_intrinsics_pass(nir, lower_sample_shading,
                                     nir_metadata_control_flow, &state) ||
          progress;
}

static bool
gather_d3d_frag_coord(nir_builder *b, nir_intrinsic_instr *intr,
                      UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_deref)
      return false;
   const nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   const nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var || var->data.mode != nir_var_system_value ||
       var->data.location != SYSTEM_VALUE_FRAG_COORD ||
       !(var->data.centroid || var->data.sample))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *position = var->data.sample ? nir_load_sample_frag_coord_kk(b)
                                        : nir_load_centroid_frag_coord_kk(b);
   if (deref->deref_type == nir_deref_type_array)
      position = nir_vector_extract(b, position, deref->arr.index.ssa);
   nir_def_replace(&intr->def, position);
   return true;
}

/* nir_lower_system_values() drops the qualifiers. Vulkan ignores centroid on
 * FragCoord and has it at the sample in every shader that runs per sample.
 * Direct3D's SV_Position is at the centroid or the sample with the qualifier,
 * and without one always at the centre. */
bool
msl_nir_gather_d3d_frag_coord(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, gather_d3d_frag_coord,
                                     nir_metadata_control_flow, NULL);
}

struct centroid_frag_coord_state {
   uint32_t samples;
   uint32_t mask;
};

static bool
lower_centroid_frag_coord(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_centroid_frag_coord_kk)
      return false;

   const struct centroid_frag_coord_state *state = data;
   b->cursor = nir_before_impl(b->impl);
   nir_def *center = nir_load_frag_coord(b);
   if (state->samples == 1) {
      nir_def_replace(&intr->def, center);
      return true;
   }

   nir_def *position = load_frag_coord_at_sample(
      b, center, load_centroid_sample(b, state->mask),
      nir_def_components_read(&intr->def) & BITFIELD_RANGE(2, 2));
   if (state->mask == state->samples) {
      nir_def *covered = nir_load_sample_mask_in(b);
      nir_def *whole = nir_ieq_imm(b, covered, state->samples);
      position = nir_bcsel(b, nir_ior(b, whole, nir_ieq_imm(b, covered, 0)),
                           center, position);
   }
   nir_def_replace(&intr->def, position);
   return true;
}

/* Metal takes no centroid qualifier on [[position]]. The place is the one of
 * the other centroids: with some of the target's samples in <sample_mask> that
 * of msl_nir_lower_masked_centroid(), and with 0 for all of them Metal's own,
 * the centre of a pixel that is covered whole or not at all, or else the first
 * covered sample. */
bool
msl_nir_lower_centroid_frag_coord(nir_shader *nir, unsigned samples,
                                  uint32_t sample_mask)
{
   assert(nir->info.stage == MESA_SHADER_FRAGMENT);

   struct centroid_frag_coord_state state = {.samples = BITFIELD_MASK(samples)};
   state.mask = sample_mask ? sample_mask : state.samples;
   if (!nir_shader_intrinsics_pass(nir, lower_centroid_frag_coord,
                                   nir_metadata_control_flow, &state))
      return false;
   BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_FRAG_COORD);
   BITSET_SET(nir->info.system_values_read, SYSTEM_VALUE_SAMPLE_MASK_IN);
   return true;
}

static bool
lower_clip_cull_distance_write(nir_builder *b, nir_intrinsic_instr *intr,
                               UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_CLIP_DIST0 &&
       sem.location != VARYING_SLOT_CLIP_DIST1 &&
       sem.location != VARYING_SLOT_CULL_DIST0 &&
       sem.location != VARYING_SLOT_CULL_DIST1)
      return false;

   assert(nir_src_num_components(intr->src[0]) == 1 && "must be scalarized");

   signed location = sem.location + nir_src_as_uint(intr->src[1]);

   if (sem.location == VARYING_SLOT_CLIP_DIST0 ||
       sem.location == VARYING_SLOT_CLIP_DIST1) {
      /* Clip distance, add write to MSL clip_distance output */
      unsigned component = (location - VARYING_SLOT_CLIP_DIST0) * 4 +
                           nir_intrinsic_component(intr);

      b->cursor = nir_after_instr(&intr->instr);
      nir_store_clip_distance_kk(b, intr->src[0].ssa, .base = component);
      return true;
   }

   if (sem.location == VARYING_SLOT_CULL_DIST0 ||
       sem.location == VARYING_SLOT_CULL_DIST1) {
      /* Cull distance, add write to cull primitive output */
      unsigned component = (location - VARYING_SLOT_CULL_DIST0) * 4 +
                           nir_intrinsic_component(intr);

      b->cursor = nir_before_instr(&intr->instr);
      nir_def *offs = nir_imm_int(b, component / 4);
      nir_def *v = nir_b2f32(b, nir_fge_imm(b, intr->src[0].ssa, 0.0));

      nir_store_output(b, v, offs, .component = component % 4,
                       .src_type = nir_type_float32,
                       .io_semantics.location = VARYING_SLOT_CULL_PRIMITIVE,
                       .io_semantics.num_slots = 2);
      return true;
   }

   return false;
}

static bool
msl_nir_lower_clip_cull_distance_vs(nir_shader *s)
{
   if (s->info.clip_distance_array_size == 0 &&
       s->info.cull_distance_array_size == 0)
      return false;

   nir_shader_intrinsics_pass(s, lower_clip_cull_distance_write,
                              nir_metadata_control_flow, NULL);

   if (s->info.cull_distance_array_size > 0)
      s->info.outputs_written |=
         BITFIELD64_RANGE(VARYING_SLOT_CULL_PRIMITIVE,
                          DIV_ROUND_UP(s->info.cull_distance_array_size, 4));

   return true;
}

static bool
msl_nir_lower_cull_distance_fs(nir_shader *s, unsigned nr_distances)
{
   assert(s->info.stage == MESA_SHADER_FRAGMENT);

   if (nr_distances == 0)
      return false;

   nir_builder b_ =
      nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(s)));
   nir_builder *b = &b_;

   /* Test each half-space */
   nir_def *culled = nir_imm_false(b);

   for (unsigned i = 0; i < nr_distances; ++i) {
      /* Load the cull primitive input for this cull distance */
      nir_def *baryc = nir_load_barycentric_pixel(
         b, 32, .interp_mode = INTERP_MODE_NOPERSPECTIVE);
      nir_def *cull = nir_load_interpolated_input(
         b, 1, 32, baryc, nir_imm_int(b, 0), .component = i & 3,
         .io_semantics.location = VARYING_SLOT_CULL_PRIMITIVE + (i / 4),
         .io_semantics.num_slots = nr_distances / 4);

      /* When the cull distance is negative in the vertex shader, the resulting
       * cull primitive output is zero, otherwise it is one. Thus, the
       * interpolated value will be zero only if all of its vertices had
       * negative cull distances, indicating the primitive should be called.
       * Note that, since the value is interpolated at the pixel center, we
       * don't have to worry about corner values. */
      culled = nir_ior(b, culled, nir_ball(b, nir_feq_imm(b, cull, 0)));
   }

   /* Emulate primitive culling by discarding fragments */
   nir_demote_if(b, culled);

   s->info.inputs_read |= BITFIELD64_RANGE(VARYING_SLOT_CULL_PRIMITIVE,
                                           DIV_ROUND_UP(nr_distances, 4));

   s->info.fs.uses_discard = true;
   return nir_progress(true, b->impl, nir_metadata_control_flow);
}

/* Scalarize stores to CLIP_DIST* varyings */
static bool
scalarize_clip_cull_distance_filter(const nir_intrinsic_instr *intrin,
                                    const void *data)
{
   if (!nir_intrinsic_has_io_semantics(intrin))
      return false;
   nir_io_semantics semantics = nir_intrinsic_io_semantics(intrin);
   if (semantics.location == VARYING_SLOT_CLIP_DIST0 ||
       semantics.location == VARYING_SLOT_CLIP_DIST1 ||
       semantics.location == VARYING_SLOT_CULL_DIST0 ||
       semantics.location == VARYING_SLOT_CULL_DIST1)
      return true;

   if (semantics.location < VARYING_SLOT_VAR0 ||
       semantics.location > VARYING_SLOT_VAR31)
      return false;

   const nir_shader *nir = data;
   switch (intrin->intrinsic) {
   case nir_intrinsic_store_output:
      return (nir->info.stage == MESA_SHADER_VERTEX ||
              nir->info.stage == MESA_SHADER_TESS_EVAL) &&
             nir->info.next_stage != MESA_SHADER_TESS_CTRL &&
             nir->info.next_stage != MESA_SHADER_GEOMETRY;
   case nir_intrinsic_load_input:
   case nir_intrinsic_load_interpolated_input:
      return nir->info.stage == MESA_SHADER_FRAGMENT;
   default:
      return false;
   }
}

void
msl_nir_lower_clip_cull_distance(nir_shader *nir, unsigned num_cull_distances)
{
   nir_variable_mode modes = nir_var_shader_out;
   if (nir->info.stage != MESA_SHADER_VERTEX)
      modes |= nir_var_shader_in;
   NIR_PASS(_, nir, nir_lower_io_to_scalar, modes,
            scalarize_clip_cull_distance_filter, nir);
   NIR_PASS(_, nir, nir_separate_merged_clip_cull_io);
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, msl_nir_lower_cull_distance_fs, num_cull_distances);
   else
      NIR_PASS(_, nir, msl_nir_lower_clip_cull_distance_vs);
}

static bool
lower_instance_id(nir_builder *b, nir_intrinsic_instr *intr, UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_instance_id)
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *base_instance = nir_load_base_instance(b);
   nir_def *instance_id = nir_isub(b, &intr->def, base_instance);
   nir_def_rewrite_uses_after(&intr->def, instance_id);
   BITSET_SET(b->shader->info.system_values_read, SYSTEM_VALUE_BASE_INSTANCE);

   return true;
}

bool
msl_nir_lower_instance_id(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, lower_instance_id,
                                     nir_metadata_control_flow, NULL);
}

static void
collect_viewport_z_transform_data(nir_shader *s,
                                  nir_intrinsic_instr **pos_store,
                                  nir_intrinsic_instr **viewport_idx_store)
{
   /* Fetch necessary stores from the last block */
   nir_foreach_instr(instr, nir_impl_last_block(nir_shader_get_entrypoint(s))) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;

      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic != nir_intrinsic_store_output)
         continue;

      switch (nir_intrinsic_io_semantics(intr).location) {
      case VARYING_SLOT_POS:
         *pos_store = intr;
         break;
      case VARYING_SLOT_VIEWPORT:
         *viewport_idx_store = intr;
         break;
      default:
         break;
      }
   }
}

/* Adds the constant part of the depth bias to the position, for draws where the
 * hardware viewport Z range cannot take it. The offset is 0 in other draws.
 *
 * Expects I/O to be sunk to the last block, and comes before the emulated
 * viewport Z transform, which scales the offset with the depth.
 */
bool
msl_nir_lower_vs_depth_bias(nir_shader *s)
{
   nir_intrinsic_instr *pos_store = NULL;
   nir_intrinsic_instr *viewport_idx_store = NULL;
   collect_viewport_z_transform_data(s, &pos_store, &viewport_idx_store);
   assert(pos_store && "missing vs pos store");

   nir_builder b_ =
      nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
   nir_builder *b = &b_;

   nir_def *viewport_idx = viewport_idx_store ? viewport_idx_store->src[0].ssa
                                              : nir_imm_int(b, 0u);
   nir_def *offset = nir_load_depth_bias_offset_kk(b, 1, 32, viewport_idx);

   nir_def *pos = pos_store->src[0].ssa;
   nir_def *z = nir_fadd(b, nir_channel(b, pos, 2),
                         nir_fmul(b, nir_channel(b, pos, 3), offset));

   nir_store_output(b, nir_vector_insert_imm(b, pos, z, 2), nir_imm_int(b, 0),
                    .io_semantics.location = VARYING_SLOT_POS,
                    .src_type = nir_type_float32);
   nir_instr_remove(&pos_store->instr);

   return nir_progress(true, b->impl, nir_metadata_control_flow);
}

/* Inserts manual viewport Z transform into the vertex stage to aid in
 * supporting disabling both depth clamp and depth clip simultaneously,
 * by configuring the hardware viewport Z range to [0, 1].
 *
 * Expects I/O to be sunk to the last block and phis to be lowered after.
 */
bool
msl_nir_lower_vs_disabled_depth_clamp_clip(nir_shader *s)
{
   /* Hardware vertex stage */
   assert(s->info.stage == MESA_SHADER_VERTEX ||
          s->info.stage == MESA_SHADER_GEOMETRY ||
          s->info.stage == MESA_SHADER_TESS_EVAL);

   /* Collect outputs from shader to use in transform */
   nir_intrinsic_instr *pos_store = NULL;
   nir_intrinsic_instr *viewport_idx_store = NULL;
   collect_viewport_z_transform_data(s, &pos_store, &viewport_idx_store);
   assert(pos_store && "missing vs pos store");

   /* End of entrypoint to be after both position and viewport index stores */
   nir_builder b_ =
      nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(s)));
   nir_builder *b = &b_;

   nir_def *pos = pos_store->src[0].ssa;
   nir_def *pos_emulated = NULL;

   nir_def *emulated = nir_load_is_viewport_z_transform_emulated_kk(b);
   nir_if *transform_if = nir_push_if(b, emulated);
   {
      /* Load the viewport index if applicable */
      nir_def *viewport_idx = viewport_idx_store
                                 ? viewport_idx_store->src[0].ssa
                                 : nir_imm_int(b, 0u);

      /* Load the correct depth clamp range */
      nir_def *zrange = nir_load_viewport_z_range_kk(b, 2, 32, viewport_idx);
      nir_def *zmin = nir_channel(b, zrange, 0);
      nir_def *zmax = nir_channel(b, zrange, 1);
      nir_def *zscale = nir_fsub(b, zmax, zmin);

      /* Manually perform viewport Z transform. This is safe to do since this
       * emulation assumes clip is disabled.
       *
       * `z * zscale + w * zmin`, when translated to NDC coordinates after the
       * vertex stage, will result in the intended `(z / w) * zscale + zmin`.
       */
      nir_def *z = nir_channel(b, pos, 2);
      nir_def *w = nir_channel(b, pos, 3);
      nir_def *transformed =
         nir_fadd(b, nir_fmul(b, z, zscale), nir_fmul(b, w, zmin));

      pos_emulated = nir_vector_insert_imm(b, pos, transformed, 2);
   }
   nir_pop_if(b, transform_if);

   /* Construct a phi with the emulated result and replace the store. We can't
    * use nir_def_rewrite_uses_after on phis */
   nir_def *phi = nir_if_phi(b, pos_emulated, pos);
   nir_store_output(b, phi, nir_imm_int(b, 0),
                    .io_semantics.location = VARYING_SLOT_POS,
                    .src_type = nir_type_float32);
   nir_instr_remove(&pos_store->instr);

   return nir_progress(true, b->impl, nir_metadata_none);
}

static void
collect_depth_clamp_data(nir_shader *s, nir_intrinsic_instr **depth_store)
{
   /* Fetch necessary stores. May not be in the last block, for example if a
    * missing depth write is inserted at the start */
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;

         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output ||
             nir_intrinsic_io_semantics(intr).location != FRAG_RESULT_DEPTH)
            continue;

         *depth_store = intr;
         break;
      }
   }
}

/* Inserts manual depth clamping into the fragment stage to aid in supporting
 * enabling both depth clamp and depth clip simultaneously, using hardware
 * to perform clipping.
 *
 * Expects only a single depth write and phis to be lowered after.
 */
bool
msl_nir_lower_fs_combined_depth_clamp_clip(nir_shader *s)
{
   assert(s->info.stage == MESA_SHADER_FRAGMENT);

   /* If the shader does not write depth, there is nothing to clamp, since we
    * only apply it on top of native depth clipping. Anything outside the range
    * [0, w] would be clipped, and anything inside would come out of the
    * viewport transform in the range [z_min, z_max], making clamping a no-op.
    * Thus, clamping only matters for fragment depth writes.
    *
    * This also ensures the emulation does not conflict with forced early
    * fragment tests, which disallows depth writes. */
   if (!(s->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_DEPTH)))
      return false;

   /* Collect outputs from shader to use in transform */
   nir_intrinsic_instr *depth_store = NULL;
   collect_depth_clamp_data(s, &depth_store);
   assert(depth_store && "missing fs depth store");

   nir_builder b_ = nir_builder_at(nir_before_instr(&depth_store->instr));
   nir_builder *b = &b_;

   nir_def *depth = depth_store->src[0].ssa;
   nir_def *depth_emulated = NULL;

   nir_def *emulated = nir_load_is_depth_clamp_emulated_kk(b);
   nir_if *clamp_if = nir_push_if(b, emulated);
   {
      /* Load the depth clamp range for the correct viewport */
      nir_def *viewport_idx = nir_load_input(
         b, 1, 32, nir_imm_int(b, 0), .dest_type = nir_type_uint32,
         .io_semantics.location = VARYING_SLOT_VIEWPORT);
      nir_def *zrange = nir_load_viewport_z_range_kk(b, 2, 32, viewport_idx);
      nir_def *zmin = nir_channel(b, zrange, 0);
      nir_def *zmax = nir_channel(b, zrange, 1);

      /* Manually clamp the output depth to the provided range */
      depth_emulated = nir_fclamp(b, depth, zmin, zmax);
   }
   nir_pop_if(b, clamp_if);

   /* Construct a phi with the emulated result and replace the store. We can't
    * use nir_def_rewrite_uses_after on phis */
   nir_def *phi = nir_if_phi(b, depth_emulated, depth);
   nir_store_output(b, phi, nir_imm_int(b, 0),
                    .io_semantics.location = FRAG_RESULT_DEPTH,
                    .src_type = nir_type_float32);
   nir_instr_remove(&depth_store->instr);

   return nir_progress(true, b->impl, nir_metadata_none);
}

static bool lower_demote_samples(nir_builder *b, nir_intrinsic_instr *intr,
                                 UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_demote_samples)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   /* Determine if the current sample is masked out after this op */
   nir_def *to_keep = nir_u2u32(b, nir_inot(b, intr->src[0].ssa));
   nir_def *mask = nir_ishl(b, nir_imm_int(b, 1), nir_load_sample_id(b));
   mask = nir_iand(b, mask, nir_load_sample_mask_in(b));
   mask = nir_iand(b, mask, to_keep);

   /* Demote if the current sample has been discarded */
   nir_demote_if(b, nir_ieq_imm(b, mask, 0));

   nir_instr_remove(&intr->instr);

   return true;
}

/* TODO_KOSMICKRISP: Support dynamic state. nir_lower_alpha_to_coverage
 * already has inputs for this, nir_lower_alpha_to_one does not. */
bool
msl_nir_lower_multisample_alpha(nir_shader *s, bool alpha_to_coverage,
                                bool alpha_to_one)
{
   bool progress = false;

   if (alpha_to_coverage) {
      NIR_PASS(progress, s, nir_lower_alpha_to_coverage, false,
               NULL);

      /* Lower the resulting demote samples intrinsics */
      NIR_PASS(progress, s, nir_shader_intrinsics_pass, lower_demote_samples,
               nir_metadata_control_flow, NULL);
   }

   if (alpha_to_one)
      NIR_PASS(progress, s, nir_lower_alpha_to_one);

   return progress;
}
