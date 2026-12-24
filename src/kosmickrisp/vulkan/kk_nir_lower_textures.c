/*
 * Copyright 2023 Valve Corporation
 * Copyright 2021 Alyssa Rosenzweig
 * Copyright 2020 Collabora Ltd.
 * Copyright 2016 Broadcom
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */
#include "kk_private.h"

#include "kk_descriptor_types.h"
#include "kk_shader.h"

#include "nir.h"
#include "nir_builder.h"
#include "nir_deref.h"

#include "stdbool.h"

static bool
lower_texture_buffer_tex_instr(nir_builder *b, nir_tex_instr *tex)
{
   if (tex->sampler_dim != GLSL_SAMPLER_DIM_BUF)
      return false;

   nir_steal_tex_src(tex, nir_tex_src_lod);
   return true;
}

static void
lower_1d_image_intrin(nir_builder *b, nir_intrinsic_instr *intrin)
{
   nir_def *coord = intrin->src[1].ssa;
   bool is_array = nir_intrinsic_image_array(intrin);
   nir_def *zero = nir_imm_intN_t(b, 0, coord->bit_size);

   if (is_array) {
      assert(coord->num_components >= 2);
      coord =
         nir_vec3(b, nir_channel(b, coord, 0), zero, nir_channel(b, coord, 1));
   } else {
      assert(coord->num_components >= 1);
      coord = nir_vec2(b, coord, zero);
   }

   nir_src_rewrite(&intrin->src[1], nir_pad_vector(b, coord, 4));
   nir_intrinsic_set_image_dim(intrin, GLSL_SAMPLER_DIM_2D);
}

static nir_def *
txs_for_image(nir_builder *b, nir_intrinsic_instr *intr,
              unsigned num_components, unsigned bit_size, bool query_samples)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, query_samples ? 1 : 2);
   tex->op = query_samples ? nir_texop_texture_samples : nir_texop_txs;
   tex->is_array = nir_intrinsic_image_array(intr);
   tex->dest_type = nir_type_uint32;
   tex->sampler_dim = nir_intrinsic_image_dim(intr);

   tex->src[0] =
      nir_tex_src_for_ssa(nir_tex_src_texture_handle, intr->src[0].ssa);

   if (!query_samples)
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, intr->src[1].ssa);

   nir_def_init(&tex->instr, &tex->def, num_components, bit_size);
   nir_builder_instr_insert(b, &tex->instr);
   nir_def *res = &tex->def;

   /* Cube images are implemented as 2D arrays, so we need to divide here. */
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE && res->num_components > 2 &&
       !query_samples) {
      nir_def *divided = nir_udiv_imm(b, nir_channel(b, res, 2), 6);
      res = nir_vector_insert_imm(b, res, divided, 2);
   }

   return res;
}

/* Cube textures need to be loaded as cube textures for sampling, but for
 * storage we need to load them as 2d array since Metal does not support atomics
 * on cube images. However, we don't know how the texture will be used when we
 * load the handle so we need to do it when we actually use it. */
static void
lower_cube_load_handle_to_2d_array(nir_def *handle)
{
   nir_instr *handle_parent = nir_def_instr(handle);
   assert(handle_parent->type == nir_instr_type_intrinsic);
   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(handle_parent);
   assert(intrin->intrinsic == nir_intrinsic_load_texture_handle_kk);
   assert(nir_intrinsic_image_dim(intrin) == GLSL_SAMPLER_DIM_CUBE);
   nir_intrinsic_set_image_dim(intrin, GLSL_SAMPLER_DIM_2D);
   nir_intrinsic_set_image_array(intrin, true);
}

static void
lower_cube_image_type(nir_intrinsic_instr *intrin)
{
   assert(nir_intrinsic_image_dim(intrin) == GLSL_SAMPLER_DIM_CUBE);
   nir_intrinsic_set_image_dim(intrin, GLSL_SAMPLER_DIM_2D);
   nir_intrinsic_set_image_array(intrin, true);
   lower_cube_load_handle_to_2d_array(intrin->src[0].ssa);
}

static void
lower_cube_image_intrin(nir_builder *b, nir_intrinsic_instr *intrin)
{
   nir_def *coord = intrin->src[1].ssa;
   if (nir_intrinsic_image_array(intrin)) {
      assert(coord->num_components >= 4);
      nir_def *layer_index =
         nir_iadd(b, nir_channel(b, coord, 2),
                  nir_imul_imm(b, nir_channel(b, coord, 3), 6));
      coord = nir_vec4(b, nir_channel(b, coord, 0), nir_channel(b, coord, 1),
                       layer_index, nir_imm_intN_t(b, 0, coord->bit_size));
   }
   nir_src_rewrite(&intrin->src[1], nir_pad_vector(b, coord, 4));
   lower_cube_image_type(intrin);
}

static bool
fix_image_store_components(nir_builder *b, nir_intrinsic_instr *intrin)
{
   if (intrin->intrinsic != nir_intrinsic_bindless_image_store)
      return false;

   nir_src *src = &intrin->src[3];
   nir_def *val = src->ssa;

   /* Metal image write always requires 4 components for the value */
   nir_def *padded = nir_pad_vec4(b, val);
   if (padded == val)
      return false;

   nir_src_rewrite(src, padded);
   return true;
}

static bool
lower_image_load_store(nir_builder *b, nir_intrinsic_instr *intrin)
{
   b->cursor = nir_before_instr(&intrin->instr);
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_texture_handle_kk:
      switch (nir_intrinsic_image_dim(intrin)) {
      case GLSL_SAMPLER_DIM_1D:
         nir_intrinsic_set_image_dim(intrin, GLSL_SAMPLER_DIM_2D);
         return true;
      default:
         return false;
      }
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_sparse_load:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap: {
      bool progress = false;
      switch (nir_intrinsic_image_dim(intrin)) {
      case GLSL_SAMPLER_DIM_1D:
         lower_1d_image_intrin(b, intrin);
         progress = true;
         break;
      case GLSL_SAMPLER_DIM_CUBE:
         lower_cube_image_intrin(b, intrin);
         progress = true;
         break;
      default:
         break;
      }
      progress |= fix_image_store_components(b, intrin);
      return progress;
   }
   case nir_intrinsic_bindless_image_fence_kk:
      /* From fence_after_loop(), with a handle of its own. */
      if (nir_intrinsic_image_dim(intrin) != GLSL_SAMPLER_DIM_CUBE)
         return false;
      lower_cube_image_type(intrin);
      return true;
   case nir_intrinsic_bindless_image_size:
   case nir_intrinsic_bindless_image_samples:
      nir_def_rewrite_uses(
         &intrin->def,
         txs_for_image(
            b, intrin, intrin->def.num_components, intrin->def.bit_size,
            intrin->intrinsic == nir_intrinsic_bindless_image_samples));
      return true;
   default:
      return false;
   }
}

static bool
lower_image(nir_builder *b, nir_instr *instr)
{
   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      return lower_texture_buffer_tex_instr(b, tex);
   } else if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
      return lower_image_load_store(b, intrin);
   }

   return false;
}

/* Whether an invocation can run b after a: later in the shader and not on the
 * other side of an if, or again in a loop that has both. */
static bool
can_follow(const nir_instr *a, const nir_instr *b)
{
   bool apart = false;
   for (nir_cf_node *node = a->block->cf_node.parent; node;
        node = node->parent) {
      if (b->block->index < nir_cf_node_cf_tree_first(node)->index ||
          b->block->index > nir_cf_node_cf_tree_last(node)->index)
         continue;
      if (node->type == nir_cf_node_loop)
         return true;
      if (node->type == nir_cf_node_if) {
         uint32_t other =
            nir_if_first_else_block(nir_cf_node_as_if(node))->index;
         apart |= (a->block->index < other) != (b->block->index < other);
      }
   }
   return !apart && a->index < b->index;
}

/* Whether the 32-bit value has none of the bits, as far as shifts to the left
 * and masks tell. */
static bool
bits_clear(nir_scalar s, uint32_t bits)
{
   if (nir_scalar_is_const(s))
      return !(nir_scalar_as_uint(s) & bits);
   nir_op op = nir_scalar_is_alu(s) ? nir_scalar_alu_op(s) : nir_op_mov;
   if (op != nir_op_ior && op != nir_op_iand && op != nir_op_ishl)
      return !bits;

   nir_scalar x = nir_scalar_chase_alu_src(s, 0);
   nir_scalar y = nir_scalar_chase_alu_src(s, 1);
   if (op == nir_op_ior)
      return bits_clear(x, bits) && bits_clear(y, bits);
   if (op == nir_op_iand)
      return bits_clear(x, bits) || bits_clear(y, bits);
   return nir_scalar_is_const(y) &&
          bits_clear(x, bits >> (nir_scalar_as_uint(y) & 31));
}

/* Splits a 32-bit sum into its constant part and the rest, which has no def if
 * the whole value is constant. Compilers write a sum without a carry as an
 * ior. */
static nir_scalar
chase_offset(nir_scalar s, uint32_t *offset)
{
   *offset = 0;
   while (nir_scalar_is_alu(s) && (nir_scalar_alu_op(s) == nir_op_iadd ||
                                   nir_scalar_alu_op(s) == nir_op_ior)) {
      nir_scalar x = nir_scalar_chase_alu_src(s, 0);
      nir_scalar y = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(x))
         SWAP(x, y);
      if (!nir_scalar_is_const(y) ||
          (nir_scalar_alu_op(s) == nir_op_ior &&
           !bits_clear(x, nir_scalar_as_uint(y))))
         return s;
      *offset += nir_scalar_as_uint(y);
      s = x;
   }
   if (!nir_scalar_is_const(s))
      return s;
   *offset += nir_scalar_as_uint(s);
   return (nir_scalar){0};
}

static nir_loop *
outermost_loop(const nir_instr *instr)
{
   nir_loop *loop = NULL;
   for (nir_cf_node *node = instr->block->cf_node.parent; node;
        node = node->parent) {
      if (node->type == nir_cf_node_loop)
         loop = nir_cf_node_as_loop(node);
   }
   return loop;
}

struct fixed_state {
   nir_loop *loop;
   /* Values left to look at. A value can be reached in many ways. */
   unsigned budget;
};

/* Whether the value is the same in every turn of the loop: it is from before
 * the loop, or made of such values, constants and memory that does not
 * change. */
static bool
src_is_fixed(nir_src *src, void *data)
{
   struct fixed_state *state = data;
   nir_instr *instr = nir_def_instr(src->ssa);
   if (instr->block->index < nir_loop_first_block(state->loop)->index)
      return true;
   if (!state->budget)
      return false;
   state->budget--;
   switch (instr->type) {
   case nir_instr_type_load_const:
      return true;
   case nir_instr_type_intrinsic:
      if (!nir_intrinsic_can_reorder(nir_instr_as_intrinsic(instr)))
         return false;
      FALLTHROUGH;
   case nir_instr_type_alu:
   case nir_instr_type_deref:
      return nir_foreach_src(instr, src_is_fixed, state);
   default:
      return false;
   }
}

/* Whether the values are a constant apart, a in any turn of the loop, if there
 * is one, and b in any later turn or behind the loop. What they have in common
 * has to be the same in all of them. */
static bool
always_differ(nir_def *a, nir_def *b, unsigned comp, nir_loop *loop)
{
   uint32_t offset_a, offset_b;
   nir_scalar rest_a = chase_offset(nir_scalar_resolved(a, comp), &offset_a);
   nir_scalar rest_b = chase_offset(nir_scalar_resolved(b, comp), &offset_b);
   if (a->bit_size != 32 || b->bit_size != 32 ||
       !nir_scalar_equal(rest_a, rest_b) || offset_a == offset_b)
      return false;
   if (!loop || !rest_a.def)
      return true;

   struct fixed_state state = {loop, 64};
   nir_src rest = nir_src_for_ssa(rest_a.def);
   return src_is_fixed(&rest, &state);
}

/* Whether b, which can follow a, may be to the same texel of the same image, as
 * far as the shader says. Two descriptors are taken for two images: the order
 * of stores to one image through both is not kept. Descriptors differ if their
 * variables do, unless both are Aliased, or if their indices into one variable
 * do. */
static bool
may_be_same_texel(nir_intrinsic_instr *a, nir_intrinsic_instr *b)
{
   nir_variable *var_a = nir_intrinsic_get_var(a, 0);
   nir_variable *var_b = nir_intrinsic_get_var(b, 0);
   if (var_a != var_b &&
       ((var_a->data.access | var_b->data.access) & ACCESS_RESTRICT))
      return false;

   nir_loop *loop = outermost_loop(&a->instr);
   nir_deref_instr *deref_a = nir_src_as_deref(a->src[0]);
   nir_deref_instr *deref_b = nir_src_as_deref(b->src[0]);
   if (var_a == var_b && deref_a->deref_type == nir_deref_type_array &&
       always_differ(deref_a->arr.index.ssa, deref_b->arr.index.ssa, 0, loop))
      return false;

   unsigned comps = MIN2(nir_image_intrinsic_coord_components(a),
                         nir_image_intrinsic_coord_components(b));
   /* Two views of one image may start at different layers, and two of one
    * buffer at different texels. */
   struct fixed_state state = {loop, 64};
   if (!(nir_compare_derefs(deref_a, deref_b) & nir_derefs_equal_bit) ||
       (loop && !src_is_fixed(&a->src[0], &state))) {
      const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(a);
      const unsigned shared =
         dim == GLSL_SAMPLER_DIM_BUF
            ? 0
            : MIN2(glsl_get_sampler_dim_coordinate_components(dim), 2);
      comps = MIN2(comps, shared);
   }
   for (unsigned i = 0; i < comps; i++)
      if (always_differ(a->src[1].ssa, b->src[1].ssa, i, loop))
         return false;
   return true;
}

static void
collect_image_stores(nir_function_impl *impl, struct util_dynarray *stores)
{
   util_dynarray_clear(stores);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_image_deref_store &&
             nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_BUF)
            util_dynarray_append(stores, intr);
      }
   }
}

/* Whether both stores write one value through one descriptor each time they
 * run, as in a loop that clears a list of texels. It does not matter which of
 * them Metal keeps. Two descriptors can have formats that make other bits of
 * the value. */
static bool
same_value(nir_intrinsic_instr *a, nir_intrinsic_instr *b)
{
   if (nir_src_bit_size(a->src[3]) != nir_src_bit_size(b->src[3]) ||
       nir_src_num_components(a->src[3]) != nir_src_num_components(b->src[3]) ||
       !(nir_compare_derefs(nir_src_as_deref(a->src[0]),
                            nir_src_as_deref(b->src[0])) &
         nir_derefs_equal_bit))
      return false;
   for (unsigned i = 0; i < a->src[3].ssa->num_components; i++) {
      nir_scalar x = nir_scalar_resolved(a->src[3].ssa, i);
      nir_scalar y = nir_scalar_resolved(b->src[3].ssa, i);
      if (nir_scalar_is_const(x) && nir_scalar_is_const(y)
             ? nir_scalar_as_uint(x) != nir_scalar_as_uint(y)
             : !nir_scalar_equal(x, y))
         return false;
   }

   struct fixed_state state = {outermost_loop(&a->instr), 64};
   return !state.loop || (src_is_fixed(&a->src[0], &state) &&
                          src_is_fixed(&a->src[3], &state));
}

/* Fences the image of a store in the loop where the outermost loop ends. Only
 * if the store ran: else the descriptor may not be there. The index of an array
 * element comes out of the loop with the store, wherever the loop gets it. If
 * it changes in the loop, only the element stored to last is fenced. */
static void
fence_after_loop(nir_intrinsic_instr *store)
{
   nir_loop *loop = outermost_loop(&store->instr);
   nir_function_impl *impl = nir_cf_node_get_function(&loop->cf_node);
   nir_deref_instr *deref = nir_src_as_deref(store->src[0]);
   nir_variable *stored =
      nir_local_variable_create(impl, glsl_bool_type(), "stored");
   nir_variable *index = NULL;

   nir_builder b = nir_builder_at(nir_before_cf_node(&loop->cf_node));
   nir_store_var(&b, stored, nir_imm_false(&b), 1);
   b.cursor = nir_after_instr(&store->instr);
   nir_store_var(&b, stored, nir_imm_true(&b), 1);
   if (deref->deref_type == nir_deref_type_array) {
      nir_def *element = deref->arr.index.ssa;
      index = nir_local_variable_create(
         impl, glsl_uintN_t_type(element->bit_size), "stored_index");
      nir_store_var(&b, index, element, 1);
   }

   b.cursor = nir_after_cf_node_and_phis(&loop->cf_node);
   nir_push_if(&b, nir_load_var(&b, stored));
   nir_deref_instr *image =
      nir_build_deref_var(&b, nir_intrinsic_get_var(store, 0));
   if (index)
      image = nir_build_deref_array(&b, image, nir_load_var(&b, index));
   nir_image_deref_fence_kk(&b, &image->def,
                            .image_dim = nir_intrinsic_image_dim(store),
                            .image_array = nir_intrinsic_image_array(store),
                            .src_type = nir_intrinsic_src_type(store));
   nir_pop_if(&b, NULL);
}

/* Metal can keep the first of two stores an invocation makes to a texel unless
 * a texture fence is between them. Vulkan orders them by program order. Only a
 * read_write texture can be fenced, so an image whose store another one can
 * follow is no longer write-only, nor is that store: fence_image() fences it.
 * Images the shader reads are fenced after every store already. Stores of one
 * value through one descriptor need no fence. Texel buffers are left alone,
 * though Metal can keep the first store there too. Run after nir_opt_access
 * and before descriptors are lowered, while stores name their variable, and
 * after push constants are lowered: each store loads the base of its
 * descriptor's index on its own, often from one, and nir_opt_cse() merges only
 * lowered loads.
 *
 * Without fence_in_loops a turn of a loop has no fence for a write-only image:
 * a store in a loop is fenced once, where the outermost loop ends, and its
 * order with the stores of that loop is not kept. An image the shader reads
 * still has one after every store. */
bool
kk_nir_order_image_stores(nir_shader *nir, bool fence_in_loops)
{
   struct util_dynarray stores = UTIL_DYNARRAY_INIT;
   struct util_dynarray in_loops = UTIL_DYNARRAY_INIT;
   collect_image_stores(nir_shader_get_entrypoint(nir), &stores);
   bool progress = false;
   if (util_dynarray_num_elements(&stores, nir_intrinsic_instr *) > 1)
      NIR_PASS(progress, nir, nir_opt_cse);

   /* The pass may have replaced the shader's instructions. */
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   collect_image_stores(impl, &stores);
   nir_metadata_require(impl,
                        nir_metadata_block_index | nir_metadata_instr_index);
   util_dynarray_foreach(&stores, nir_intrinsic_instr *, first) {
      nir_loop *loop = fence_in_loops ? NULL : outermost_loop(&(*first)->instr);
      if (loop && !(nir_intrinsic_access(*first) & ACCESS_NON_READABLE))
         continue;
      util_dynarray_foreach(&stores, nir_intrinsic_instr *, next) {
         if ((loop && outermost_loop(&(*next)->instr) == loop) ||
             !can_follow(&(*first)->instr, &(*next)->instr) ||
             !may_be_same_texel(*first, *next) ||
             same_value(*first, *next))
            continue;
         nir_intrinsic_get_var(*first, 0)->data.access &= ~ACCESS_NON_READABLE;
         if (loop)
            util_dynarray_append(&in_loops, *first);
         else
            nir_intrinsic_set_access(
               *first, nir_intrinsic_access(*first) & ~ACCESS_NON_READABLE);
         progress = true;
         break;
      }
   }
   util_dynarray_fini(&stores);
   nir_progress(progress, impl, nir_metadata_control_flow);

   /* Changes the blocks the loops above go by. */
   util_dynarray_foreach(&in_loops, nir_intrinsic_instr *, store)
      fence_after_loop(*store);
   if (util_dynarray_num_elements(&in_loops, nir_intrinsic_instr *)) {
      nir_progress(true, impl, nir_metadata_none);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   }
   util_dynarray_fini(&in_loops);
   return progress;
}

static bool
fence_image(struct nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_after_instr(&intr->instr);

   /* A store to a write-only image needs a fence only for a later store,
    * see kk_nir_order_image_stores(). */
   if (nir_intrinsic_has_access(intr) &&
       (nir_intrinsic_access(intr) & ACCESS_NON_READABLE)) {
      return false;
   }

   switch (intr->intrinsic) {
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
      nir_bindless_image_fence_kk(b, intr->src[0].ssa);
      return true;

   default:
      return false;
   }
}

/* Must go after descriptor lowering to ensure the instr we introduce are also
 * lowered */
bool
kk_nir_lower_textures(nir_shader *nir)
{
   bool progress = false;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block_safe(block, impl) {
         nir_builder b = nir_builder_create(impl);
         bool progress_impl = false;
         nir_foreach_instr_safe(instr, block) {
            progress_impl |= lower_image(&b, instr);
         }
         progress |=
            nir_progress(progress_impl, impl, nir_metadata_control_flow);
      }
   }

   NIR_PASS(progress, nir, nir_shader_intrinsics_pass, fence_image,
            nir_metadata_control_flow, NULL);

   return progress;
}
