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

/* The innermost loop around the node. */
static nir_loop *
loop_around(const nir_cf_node *node)
{
   for (node = node->parent; node; node = node->parent) {
      if (node->type == nir_cf_node_loop)
         return nir_cf_node_as_loop(node);
   }
   return NULL;
}

/* The outermost loop around a that is not around b. Without b, around a. */
static nir_loop *
outermost_loop(const nir_instr *a, const nir_instr *b)
{
   nir_loop *outermost = NULL;
   for (nir_loop *loop = loop_around(&a->block->cf_node); loop;
        loop = loop_around(&loop->cf_node)) {
      if (b && b->block->index >= nir_loop_first_block(loop)->index &&
          b->block->index <= nir_loop_last_block(loop)->index)
         break;
      outermost = loop;
   }
   return outermost;
}

struct fixed_state {
   nir_loop *loop;
   /* Values left to look at. A value can be reached in many ways. */
   unsigned budget;
};

/* Whether the value is the same in every invocation and turn: it is made of
 * constants and push constants. */
static bool
src_is_uniform(nir_src *src, void *data)
{
   struct fixed_state *state = data;
   nir_instr *instr = nir_def_instr(src->ssa);
   if (instr->type == nir_instr_type_load_const)
      return true;
   if (!state->budget ||
       (instr->type != nir_instr_type_alu &&
        (instr->type != nir_instr_type_intrinsic ||
         nir_instr_as_intrinsic(instr)->intrinsic !=
            nir_intrinsic_load_push_constant)))
      return false;
   state->budget--;
   return nir_foreach_src(instr, src_is_uniform, state);
}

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
      /* The first invocation can be another one in the next turn. */
      if (nir_instr_as_intrinsic(instr)->intrinsic ==
          nir_intrinsic_read_first_invocation)
         return nir_foreach_src(instr, src_is_uniform, state);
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

/* Whether the value is the same in every turn of the loop, if there is one. */
static bool
is_fixed(nir_def *def, nir_loop *loop)
{
   struct fixed_state state = {loop, 64};
   nir_src src = nir_src_for_ssa(def);
   return !loop || src_is_fixed(&src, &state);
}

/* A sum of 32-bit values with constant factors, and a constant. */
struct sum {
   nir_scalar values[8];
   uint32_t factors[8];
   unsigned count;
   uint32_t constant;
   /* Sums left to split. */
   unsigned budget;
   bool too_long;
};

static void
add_to_sum(struct sum *sum, nir_scalar s, uint32_t factor)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s)) {
      sum->constant += nir_scalar_as_uint(s) * factor;
      return;
   }
   nir_op op = nir_scalar_is_alu(s) ? nir_scalar_alu_op(s) : nir_op_mov;
   if (op == nir_op_ineg && sum->budget) {
      sum->budget--;
      add_to_sum(sum, nir_scalar_chase_alu_src(s, 0), -factor);
      return;
   }
   if ((op == nir_op_iadd || op == nir_op_isub || op == nir_op_ior ||
        op == nir_op_imul || op == nir_op_ishl) &&
       sum->budget) {
      sum->budget--;
      nir_scalar x = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
      nir_scalar y = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
      if (op == nir_op_isub) {
         add_to_sum(sum, x, factor);
         add_to_sum(sum, y, -factor);
         return;
      }
      if (nir_scalar_is_const(x) && op != nir_op_ishl)
         SWAP(x, y);
      const bool by_const = nir_scalar_is_const(y);
      const uint32_t c = by_const ? nir_scalar_as_uint(y) : 0;
      /* Compilers write a sum without a carry as an ior. */
      if (op == nir_op_iadd ||
          (op == nir_op_ior && by_const && bits_clear(x, c))) {
         add_to_sum(sum, x, factor);
         add_to_sum(sum, y, factor);
         return;
      }
      if (by_const && op != nir_op_ior) {
         add_to_sum(sum, x, op == nir_op_imul ? factor * c : factor << (c & 31));
         return;
      }
   }
   for (unsigned i = 0; i < sum->count; i++) {
      if (nir_scalar_equal(sum->values[i], s)) {
         sum->factors[i] += factor;
         return;
      }
   }
   if (sum->count == ARRAY_SIZE(sum->values)) {
      sum->too_long = true;
      return;
   }
   sum->values[sum->count] = s;
   sum->factors[sum->count++] = factor;
}

/* Whether the value, at the end of a turn, is phi plus a constant other than 0,
 * the same on every way through the turn. */
static bool
adds_constant(nir_scalar value, nir_scalar phi, uint32_t *added,
              unsigned *budget)
{
   value = nir_scalar_chase_movs(value);
   nir_instr *instr = nir_def_instr(value.def);
   if (instr->type == nir_instr_type_phi && value.def != phi.def &&
       instr->block->index > nir_def_block(phi.def)->index && *budget) {
      (*budget)--;
      nir_foreach_phi_src(src, nir_instr_as_phi(instr)) {
         if (!adds_constant(nir_get_scalar(src->src.ssa, value.comp), phi,
                            added, budget))
            return false;
      }
      return true;
   }
   struct sum sum = {.budget = 32};
   add_to_sum(&sum, value, 1);
   if (sum.count != 1 || !nir_scalar_equal(sum.values[0], phi) ||
       sum.factors[0] != 1 || !sum.constant ||
       (*added && *added != sum.constant))
      return false;
   *added = sum.constant;
   return true;
}

/* The constant that every turn of the loop adds to the value, else 0. */
static uint32_t
added_per_turn(nir_scalar s, nir_loop *loop)
{
   nir_instr *instr = nir_def_instr(s.def);
   nir_block *first = nir_loop_first_block(loop);
   if (instr->type != nir_instr_type_phi || instr->block != first)
      return 0;
   uint32_t added = 0;
   unsigned budget = 16;
   nir_foreach_phi_src(src, nir_instr_as_phi(instr)) {
      if (src->pred->index >= first->index &&
          !adds_constant(nir_get_scalar(src->src.ssa, s.comp), s, &added,
                         &budget))
         return 0;
   }
   return added;
}

/* Whether step times a number of turns plus apart is never 0, for less than
 * 2^23 turns: more would have to pass 2^32 to get there. */
static bool
turns_never_meet(uint32_t step, uint32_t apart)
{
   if (!step)
      return false;
   const uint32_t lowest_bit = step & -step;
   if (!apart)
      return lowest_bit <= 256;
   const uint32_t size = MIN2(step, -step);
   return (apart & (lowest_bit - 1)) ||
          (size <= 256 && (int32_t)apart % (int32_t)size);
}

/* Whether the values always differ, as far as constants tell. With turns, a is
 * from one turn of loop and b from another, else both are from one, and what
 * they have in common has to be the same in all turns of loop and other. */
static bool
always_differ(nir_scalar a, nir_scalar b, nir_loop *loop, nir_loop *other,
              bool turns)
{
   if (a.def->bit_size != 32 || b.def->bit_size != 32)
      return false;
   struct sum sum = {.budget = 32};
   add_to_sum(&sum, a, 1);
   struct sum apart = sum;
   apart.budget = 32;
   add_to_sum(&apart, b, -1);
   if (sum.too_long || apart.too_long)
      return false;
   for (unsigned i = 0; i < apart.count; i++)
      if (apart.factors[i])
         return false;

   uint32_t step = 0;
   for (unsigned i = 0; i < sum.count; i++) {
      const uint32_t added =
         turns ? added_per_turn(sum.values[i], loop) * sum.factors[i] : 0;
      step += added;
      if (sum.factors[i] && !added &&
          !(is_fixed(sum.values[i].def, loop) &&
            is_fixed(sum.values[i].def, other)))
         return false;
   }
   return turns ? turns_never_meet(step, apart.constant) : apart.constant != 0;
}

/* The index of a texel buffer without the bounds check of a layer that puts
 * many views into one buffer: it stores to ~0 instead, which is no texel. */
static nir_scalar
skip_bounds_check(nir_scalar s)
{
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_bcsel)
      return s;
   for (unsigned i = 1; i <= 2; i++) {
      nir_scalar other = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, i));
      if (nir_scalar_is_const(other) &&
          nir_scalar_as_uint(other) == UINT32_MAX)
         return nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 3 - i));
   }
   return s;
}

/* Whether the accesses are to different texels, or to different images. The
 * loops and turns are those of always_differ(). Two descriptors are taken for
 * two images: the order of accesses to one image through both is not kept.
 * Descriptors differ if their variables do, unless both are Aliased, or if
 * their indices into one variable do. */
static bool
are_apart(nir_intrinsic_instr *a, nir_intrinsic_instr *b, nir_loop *loop,
          nir_loop *other, bool turns)
{
   nir_deref_instr *deref_a = nir_src_as_deref(a->src[0]);
   nir_deref_instr *deref_b = nir_src_as_deref(b->src[0]);
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(a);
   bool same_view =
      nir_compare_derefs(deref_a, deref_b) & nir_derefs_equal_bit;
   if (nir_intrinsic_get_var(a, 0) == nir_intrinsic_get_var(b, 0) &&
       deref_a->deref_type == nir_deref_type_array) {
      if (always_differ(nir_get_scalar(deref_a->arr.index.ssa, 0),
                        nir_get_scalar(deref_b->arr.index.ssa, 0), loop, other,
                        false))
         return true;
      same_view &= is_fixed(deref_a->arr.index.ssa, loop) &&
                   is_fixed(deref_a->arr.index.ssa, other);
   }

   unsigned comps = MIN2(nir_image_intrinsic_coord_components(a),
                         nir_image_intrinsic_coord_components(b));
   /* Two views of one image may start at different layers, and two of one
    * buffer at different texels. */
   if (!same_view)
      comps = dim == GLSL_SAMPLER_DIM_BUF
                 ? 0
                 : MIN3(comps, glsl_get_sampler_dim_coordinate_components(dim),
                        2);
   for (unsigned i = 0; i < comps; i++) {
      nir_scalar x = nir_scalar_resolved(a->src[1].ssa, i);
      nir_scalar y = nir_scalar_resolved(b->src[1].ssa, i);
      if (dim == GLSL_SAMPLER_DIM_BUF) {
         x = skip_bounds_check(x);
         y = skip_bounds_check(y);
      }
      if (always_differ(x, y, loop, other, turns))
         return true;
   }
   return false;
}

/* Whether an invocation may access with b, later, the texel it accessed with
 * a, as far as the shader says. */
static bool
may_be_same_texel(nir_intrinsic_instr *a, nir_intrinsic_instr *b)
{
   nir_variable *var_a = nir_intrinsic_get_var(a, 0);
   nir_variable *var_b = nir_intrinsic_get_var(b, 0);
   if (var_a != var_b &&
       ((var_a->data.access | var_b->data.access) & ACCESS_RESTRICT))
      return false;

   nir_loop *only_a = outermost_loop(&a->instr, &b->instr);
   nir_loop *only_b = outermost_loop(&b->instr, &a->instr);
   if (a->instr.index < b->instr.index &&
       !are_apart(a, b, only_a, only_b, false))
      return true;

   /* In different turns of a loop around both. */
   nir_loop *loop = only_a ? loop_around(&only_a->cf_node)
                           : loop_around(&a->instr.block->cf_node);
   for (; loop; loop = loop_around(&loop->cf_node))
      if (!are_apart(a, b, loop, NULL, true))
         return true;
   return false;
}

static bool
is_image_load(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_image_deref_load ||
          intr->intrinsic == nir_intrinsic_image_deref_sparse_load;
}

/* Whether it is a store Metal makes with texture.write(). */
static bool
is_image_write(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_image_deref_store &&
          !(nir_intrinsic_access(intr) & ACCESS_ATOMIC);
}

/* The accesses to images, and the barriers over them. */
static void
collect_image_order(nir_function_impl *impl, struct util_dynarray *accesses)
{
   util_dynarray_clear(accesses);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (is_image_load(intr) ||
             intr->intrinsic == nir_intrinsic_image_deref_store ||
             intr->intrinsic == nir_intrinsic_image_deref_atomic ||
             intr->intrinsic == nir_intrinsic_image_deref_atomic_swap ||
             (intr->intrinsic == nir_intrinsic_barrier &&
              (nir_intrinsic_memory_modes(intr) & nir_var_image)))
            util_dynarray_append(accesses, intr);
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

   nir_loop *loop = outermost_loop(&a->instr, NULL);
   return is_fixed(a->src[0].ssa, loop) && is_fixed(a->src[3].ssa, loop);
}

/* Whether next can run after the store and needs its value to be there. A
 * barrier needs that of an image the shader reads: another invocation can be the
 * one that does. Two elements of an array can be one image, which counts for all
 * but stores. */
static bool
needs_store(nir_intrinsic_instr *store, nir_intrinsic_instr *next)
{
   if (!can_follow(&store->instr, &next->instr))
      return false;
   if (next->intrinsic == nir_intrinsic_barrier)
      return !(nir_intrinsic_access(store) & ACCESS_NON_READABLE);
   if (next->intrinsic == nir_intrinsic_image_deref_store)
      return may_be_same_texel(store, next) && !same_value(store, next);
   return (nir_intrinsic_get_var(store, 0) == nir_intrinsic_get_var(next, 0) &&
           !(nir_compare_derefs(nir_src_as_deref(store->src[0]),
                                nir_src_as_deref(next->src[0])) &
             nir_derefs_equal_bit)) ||
          may_be_same_texel(store, next);
}

/* Fences the image of a store in the loop where the outermost loop ends. Only
 * if the store ran: else the descriptor may not be there. The index of an array
 * element comes out of the loop with the store, wherever the loop gets it. If
 * it changes in the loop, only the element stored to last is fenced. */
static void
fence_after_loop(nir_intrinsic_instr *store)
{
   nir_loop *loop = outermost_loop(&store->instr, NULL);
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

/* Metal orders a texture.write() with what the invocation does to the texel
 * later only if a texture fence is between them: a second write() can lose, a
 * read() can miss the value and an atomic can work on the old one. Vulkan orders
 * them by program order. fence_image() fences the stores without
 * ACCESS_NON_READABLE. nir_opt_access() leaves that out for every store to an
 * image the shader reads, and sets it for every other. So set it here where
 * nothing that needs the store can follow, and clear it where a store can. Only
 * a read_write texture can be fenced, so then the image is no longer write-only
 * either. Stores of one value through one descriptor need no fence, and those to
 * a coherent or volatile image the shader reads all keep it: another invocation
 * can wait for the value.
 *
 * Run after nir_opt_access and before descriptors are lowered, while accesses
 * name their variable, and after push constants are lowered: each access loads
 * the base of its descriptor's index on its own, often from one, and
 * nir_opt_cse() merges only lowered loads. kk_nir_order_stores_after_atomics()
 * orders the stores after an atomic one.
 *
 * A store in a loop that is needed only behind the loop is fenced once, where
 * the outermost loop ends. Without fence_in_loops that is also so if stores of
 * that loop need it and the shader does not read the image: the order of these
 * stores is not kept. */
bool
kk_nir_order_image_stores(nir_shader *nir, bool fence_in_loops)
{
   struct util_dynarray accesses = UTIL_DYNARRAY_INIT;
   struct util_dynarray in_loops = UTIL_DYNARRAY_INIT;
   collect_image_order(nir_shader_get_entrypoint(nir), &accesses);
   bool progress = false;
   /* What follows a continue is in the else branch of an if (false), so a way
    * through the turn that never runs would count. */
   if (util_dynarray_num_elements(&accesses, nir_intrinsic_instr *))
      NIR_PASS(progress, nir, nir_opt_dead_cf);
   if (util_dynarray_num_elements(&accesses, nir_intrinsic_instr *) > 1)
      NIR_PASS(progress, nir, nir_opt_cse);

   /* The passes may have replaced the shader's instructions. */
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   collect_image_order(impl, &accesses);
   nir_metadata_require(impl,
                        nir_metadata_block_index | nir_metadata_instr_index);
   util_dynarray_foreach(&accesses, nir_intrinsic_instr *, first) {
      if (!is_image_write(*first))
         continue;
      nir_variable *image = nir_intrinsic_get_var(*first, 0);
      const enum gl_access_qualifier access = nir_intrinsic_access(*first);
      const bool is_read = !(access & ACCESS_NON_READABLE);
      if (is_read && ((access | image->data.access) &
                      (ACCESS_COHERENT | ACCESS_VOLATILE)))
         continue;

      nir_loop *loop = outermost_loop(&(*first)->instr, NULL);
      bool in_loop = false, later = false;
      util_dynarray_foreach(&accesses, nir_intrinsic_instr *, next) {
         if (!needs_store(*first, *next))
            continue;
         if (loop && outermost_loop(&(*next)->instr, NULL) == loop)
            in_loop |= fence_in_loops || is_read || !is_image_write(*next);
         else
            later = true;
      }
      if (!is_read && !in_loop && !later)
         continue;
      /* One fence behind the loop is enough if no turn needs one, but it is for
       * one element of an array. */
      const bool after_loop =
         loop && later && !in_loop &&
         ((!fence_in_loops && !is_read) ||
          is_fixed((*first)->src[0].ssa, loop));
      if (in_loop || later)
         image->data.access &= ~ACCESS_NON_READABLE;
      if (after_loop)
         util_dynarray_append(&in_loops, *first);
      nir_intrinsic_set_access(*first, (in_loop || later) && !after_loop
                                          ? access & ~ACCESS_NON_READABLE
                                          : access | ACCESS_NON_READABLE);
      progress = true;
   }
   util_dynarray_fini(&accesses);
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

struct image_accesses {
   struct util_dynarray atomics, stores, loads;
};

static void
collect_image_accesses(nir_function_impl *impl, struct image_accesses *images)
{
   util_dynarray_clear(&images->atomics);
   util_dynarray_clear(&images->stores);
   util_dynarray_clear(&images->loads);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         switch (intr->intrinsic) {
         case nir_intrinsic_image_deref_atomic:
         case nir_intrinsic_image_deref_atomic_swap:
            util_dynarray_append(&images->atomics, intr);
            break;
         case nir_intrinsic_image_deref_store:
            util_dynarray_append(nir_intrinsic_access(intr) & ACCESS_ATOMIC
                                    ? &images->atomics
                                    : &images->stores,
                                 intr);
            break;
         case nir_intrinsic_image_deref_load:
         case nir_intrinsic_image_deref_sparse_load:
            util_dynarray_append(&images->loads, intr);
            break;
         default:
            break;
         }
      }
   }
   nir_metadata_require(impl, nir_metadata_block_index |
                                 nir_metadata_instr_index |
                                 nir_metadata_dominance);
}

/* Whether an invocation may make the store to a texel after an atomic on it. */
static bool
may_follow_atomic(nir_intrinsic_instr *store,
                  const struct util_dynarray *atomics)
{
   util_dynarray_foreach(atomics, nir_intrinsic_instr *, atomic) {
      if (can_follow(&(*atomic)->instr, &store->instr) &&
          may_be_same_texel(*atomic, store))
         return true;
   }
   return false;
}

/* Whether an invocation can get from the block to the end of the shader, or to
 * the next turn of a loop around start, without the other block. */
static bool
can_avoid(const nir_block *other, nir_block *start, const nir_block *block,
          BITSET_WORD *seen)
{
   for (unsigned i = 0; i < ARRAY_SIZE(block->successors); i++) {
      nir_block *next = block->successors[i];
      if (!next || next == other || BITSET_TEST(seen, next->index))
         continue;
      BITSET_SET(seen, next->index);
      if (!next->successors[0] || nir_block_dominates(next, start) ||
          can_avoid(other, start, next, seen))
         return true;
   }
   return false;
}

/* Whether every invocation that makes the store also runs the atomic, before
 * or after it. In a loop that is in the same turn if after it: the descriptor
 * both name can be another one in the next. */
static bool
always_with(nir_function_impl *impl, const nir_intrinsic_instr *store,
            const nir_intrinsic_instr *atomic)
{
   nir_block *stores = store->instr.block, *atomics = atomic->instr.block;
   if (stores == atomics ? atomic->instr.index < store->instr.index
                         : nir_block_dominates(atomics, stores))
      return true;
   /* The invocation can end between the two. */
   if (impl->function->shader->info.stage == MESA_SHADER_FRAGMENT)
      return false;
   if (stores == atomics)
      return true;
   BITSET_WORD *seen = rzalloc_array(NULL, BITSET_WORD,
                                      BITSET_WORDS(impl->num_blocks + 1));
   const bool always = !can_avoid(atomics, stores, stores, seen);
   ralloc_free(seen);
   return always;
}

/* Whether an atomic shows that the store's texture was made for them. */
static bool
has_atomic_texture(nir_function_impl *impl, nir_intrinsic_instr *store,
                   const struct util_dynarray *atomics)
{
   util_dynarray_foreach(atomics, nir_intrinsic_instr *, atomic) {
      if ((nir_compare_derefs(nir_src_as_deref((*atomic)->src[0]),
                              nir_src_as_deref(store->src[0])) &
           nir_derefs_equal_bit) &&
          always_with(impl, store, *atomic))
         return true;
   }
   return false;
}

/* Merges ifs in a row that have one condition, so that a store and an atomic
 * that run together are in one block. A condition of two parts is a branch of its
 * own first, and each if has a copy of it. */
static void
merge_branches(nir_shader *nir)
{
   const nir_opt_peephole_select_options select = {.limit = 8};
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_peephole_select, &select);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_if, 0);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
   } while (progress);
}

/* Metal does not order texture.write() after an invocation's own atomic on the
 * texel, not even with texture.fence() between them, and the atomic's result
 * can stay. Vulkan orders the two by program order. Metal has atomic_store()
 * for this, which costs about as much as write(), but not for 64-bit texels,
 * and on a texture made without Metal's atomic usage every one can get lost.
 * An atomic the invocation also runs through the store's own descriptor shows
 * that the texture has it. One in a branch not taken shows nothing: a D3D
 * shader may have an image of another format bound then. An atomic store is an
 * atomic to the stores after it: Metal does not order write() after it either.
 * The other stores get a fence before them, over mem_device: that is what
 * orders the two, and mem_texture would only make it slower. It makes a long
 * loop about 2.5 times slower, and Metal aborts a vertex function that runs for
 * more than about 20 ms. Run while stores name their variable and before
 * kk_nir_order_image_stores(), which has no atomic stores to order. */
bool
kk_nir_order_stores_after_atomics(nir_shader *nir)
{
   struct image_accesses images = {
      UTIL_DYNARRAY_INIT, UTIL_DYNARRAY_INIT, UTIL_DYNARRAY_INIT};
   collect_image_accesses(nir_shader_get_entrypoint(nir), &images);
   bool any = false;
   util_dynarray_foreach(&images.stores, nir_intrinsic_instr *, store)
      any |= may_follow_atomic(*store, &images.atomics);

   if (any) {
      /* Each access may load its descriptor's index on its own, and what a
       * specialization constant decides is still a branch. The passes may
       * replace the shader's instructions. */
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dead_cf);
      NIR_PASS(_, nir, nir_opt_cse);
      merge_branches(nir);
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      collect_image_accesses(impl, &images);
      nir_builder b = nir_builder_create(impl);
      bool again;
      do {
         again = false;
         util_dynarray_foreach(&images.stores, nir_intrinsic_instr *, store) {
            const enum gl_access_qualifier access =
               nir_intrinsic_access(*store);
            if (!(access & ACCESS_ATOMIC) &&
                (*store)->src[3].ssa->bit_size == 32 &&
                may_follow_atomic(*store, &images.atomics) &&
                has_atomic_texture(impl, *store, &images.atomics)) {
               nir_intrinsic_set_access(*store, access | ACCESS_ATOMIC);
               util_dynarray_append(&images.atomics, *store);
               again = true;
            }
         }
      } while (again);
      util_dynarray_foreach(&images.stores, nir_intrinsic_instr *, store) {
         if (!(nir_intrinsic_access(*store) & ACCESS_ATOMIC) &&
             may_follow_atomic(*store, &images.atomics)) {
            b.cursor = nir_before_instr(&(*store)->instr);
            nir_barrier(&b, .execution_scope = SCOPE_NONE,
                        .memory_scope = SCOPE_DEVICE,
                        .memory_semantics = NIR_MEMORY_ACQ_REL,
                        .memory_modes = nir_var_mem_ssbo);
         }
      }
      nir_progress(true, impl, nir_metadata_control_flow);
   }
   util_dynarray_fini(&images.atomics);
   util_dynarray_fini(&images.stores);
   util_dynarray_fini(&images.loads);
   return any;
}

static bool
is_image_atomic(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_image_deref_atomic ||
          intr->intrinsic == nir_intrinsic_image_deref_atomic_swap ||
          (intr->intrinsic == nir_intrinsic_image_deref_store &&
           (nir_intrinsic_access(intr) & ACCESS_ATOMIC));
}

enum input_kind { INPUT_NEW, INPUT_UNRELATED, INPUT_COMPUTED };

struct input_state {
   nir_def *def;
   /* The kind of each value looked at, by its index. A value can be reached in
    * many ways. */
   uint8_t *kinds;
   /* Values left to look at. */
   unsigned budget;
};

/* Whether an invocation can come from one block to the other and not pass the
 * block stop. */
static bool
can_reach(nir_block *from, const nir_block *to, const nir_block *stop,
          BITSET_WORD *seen)
{
   if (from == to)
      return true;
   for (unsigned i = 0; i < ARRAY_SIZE(from->successors); i++) {
      nir_block *next = from->successors[i];
      if (!next || next == stop || BITSET_TEST(seen, next->index))
         continue;
      BITSET_SET(seen, next->index);
      if (can_reach(next, to, stop, seen))
         return true;
   }
   return false;
}

static bool
def_can_reach(nir_def *def, nir_block *to, const nir_block *stop)
{
   const nir_function_impl *impl = nir_cf_node_get_function(&to->cf_node);
   BITSET_WORD *seen =
      rzalloc_array(NULL, BITSET_WORD, BITSET_WORDS(impl->num_blocks + 1));
   const bool reaches = can_reach(nir_def_block(def), to, stop, seen);
   ralloc_free(seen);
   return reaches;
}

/* Whether the value is not computed from state->def, on some way from there to
 * its use. Not knowing it is not. */
static bool
src_is_unrelated(nir_src *src, void *data)
{
   struct input_state *state = data;
   if (src->ssa == state->def)
      return false;
   nir_instr *instr = nir_def_instr(src->ssa);
   if (instr->type != nir_instr_type_alu && instr->type != nir_instr_type_phi)
      return true;
   uint8_t *kind = &state->kinds[src->ssa->index];
   if (*kind != INPUT_NEW)
      return *kind == INPUT_UNRELATED;
   /* Also while a loop leads back to it. */
   *kind = INPUT_UNRELATED;
   if (!state->budget)
      return true;
   state->budget--;

   bool unrelated = false;
   if (instr->type == nir_instr_type_alu) {
      unrelated = nir_foreach_src(instr, src_is_unrelated, state);
   } else {
      nir_foreach_phi_src(way, nir_instr_as_phi(instr)) {
         if (src_is_unrelated(&way->src, state) &&
             def_can_reach(state->def, way->pred, instr->block)) {
            unrelated = true;
            break;
         }
      }
   }
   if (!unrelated)
      *kind = INPUT_COMPUTED;
   return unrelated;
}

/* Whether the access gets its texel or its value from the load. */
static bool
depends_on(nir_intrinsic_instr *access, nir_intrinsic_instr *load)
{
   const nir_function_impl *impl =
      nir_cf_node_get_function(&load->instr.block->cf_node);
   struct input_state state = {
      &load->def, rzalloc_array(NULL, uint8_t, impl->ssa_alloc), 256};
   const bool depends =
      !nir_foreach_src(&access->instr, src_is_unrelated, &state);
   ralloc_free(state.kinds);
   return depends;
}

/* Whether the accesses are through one descriptor, in all turns of the loops
 * around a. */
static bool
same_image(nir_intrinsic_instr *a, nir_intrinsic_instr *b)
{
   return (nir_compare_derefs(nir_src_as_deref(a->src[0]),
                              nir_src_as_deref(b->src[0])) &
           nir_derefs_equal_bit) &&
          is_fixed(a->src[0].ssa, outermost_loop(&a->instr, NULL));
}

struct load_order {
   nir_builder b;
   /* A load, or an atomic or atomic store. */
   nir_intrinsic_instr *first;
   /* Blocks seen, twice: before and after another run of first. */
   BITSET_WORD *seen;
   /* Whether to put the fences, or only to look for the need of one. */
   bool fence;
   bool found;
};

/* Whether accesses to first's texel behind the instruction are in order. Every
 * Metal barrier over mem_texture keeps a load before what follows, at any
 * scope, and nir_to_msl prints one for each barrier over images. For an atomic
 * it prints them stronger. */
static bool
orders_first(struct load_order *order, nir_intrinsic_instr *intr, bool again)
{
   if (intr->intrinsic == nir_intrinsic_barrier)
      return (nir_intrinsic_memory_modes(intr) & nir_var_image) &&
             nir_intrinsic_memory_scope(intr) > SCOPE_INVOCATION;
   if (!is_image_load(order->first))
      return false;
   /* The load is over before this atomic, and so before what is behind it, also
    * if the atomic is on another texel. */
   if (is_image_atomic(intr))
      return !again && depends_on(intr, order->first) &&
             same_image(order->first, intr);
   /* fence_image() puts a fence after the store. */
   return (intr->intrinsic == nir_intrinsic_image_deref_fence_kk ||
           (intr->intrinsic == nir_intrinsic_image_deref_store &&
            !(nir_intrinsic_access(intr) & ACCESS_NON_READABLE))) &&
          same_image(order->first, intr);
}

/* Whether next, which can run after first, needs a fence before it. A load
 * that a later access depends on is over before it. */
static bool
needs_fence(struct load_order *order, nir_intrinsic_instr *next, bool again)
{
   nir_intrinsic_instr *first = order->first;
   if (!is_image_load(first))
      return is_image_load(next) && !nir_def_is_unused(&next->def) &&
             may_be_same_texel(first, next);
   return (is_image_atomic(next) ||
           next->intrinsic == nir_intrinsic_image_deref_store) &&
          may_be_same_texel(first, next) &&
          (again || !depends_on(next, first));
}

/* Puts the fence that keeps next after first right before it. After a load
 * through another descriptor it is one over mem_texture: either image can be
 * one Metal has no texture.fence() for, as that needs a read_write texture. */
static void
fence_before(nir_builder *b, nir_intrinsic_instr *first,
             nir_intrinsic_instr *next)
{
   b->cursor = nir_before_instr(&next->instr);
   const bool after_load = is_image_load(first);
   if (!after_load || !same_image(first, next)) {
      nir_barrier(b, .execution_scope = SCOPE_NONE,
                  .memory_scope = SCOPE_DEVICE,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes =
                     nir_var_image | (after_load ? 0 : nir_var_mem_ssbo));
      return;
   }
   const nir_alu_type type =
      nir_intrinsic_has_atomic_op(next)
         ? nir_atomic_op_type(nir_intrinsic_atomic_op(next)) |
              next->src[3].ssa->bit_size
         : nir_intrinsic_src_type(next);
   nir_image_deref_fence_kk(b, next->src[0].ssa,
                            .image_dim = nir_intrinsic_image_dim(next),
                            .image_array = nir_intrinsic_image_array(next),
                            .src_type = type);
}

/* Puts a fence before the accesses first has to be over for, on all ways from
 * the instruction. */
static void
order_from(struct load_order *order, nir_block *block, nir_instr *instr,
           bool again)
{
   nir_intrinsic_instr *first = order->first;
   for (; instr; instr = nir_instr_next(instr)) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr == first) {
         /* What follows is the same for an atomic. */
         if (!is_image_load(first))
            return;
         again = true;
         continue;
      }
      if (needs_fence(order, intr, again)) {
         order->found = true;
         if (order->fence)
            fence_before(&order->b, first, intr);
         return;
      }
      if (orders_first(order, intr, again))
         return;
   }
   for (unsigned i = 0; i < ARRAY_SIZE(block->successors); i++) {
      nir_block *next = block->successors[i];
      if (!next || BITSET_TEST(order->seen, next->index * 2 + again))
         continue;
      BITSET_SET(order->seen, next->index * 2 + again);
      order_from(order, next, nir_block_first_instr(next), again);
   }
}

/* Puts the fences, or tells whether one is needed. */
static bool
order_loads(nir_shader *nir, struct image_accesses *images, bool fence)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   collect_image_accesses(impl, images);
   const unsigned words = BITSET_WORDS(impl->num_blocks * 2 + 2);
   struct load_order order = {
      .b = nir_builder_create(impl),
      .seen = rzalloc_array(NULL, BITSET_WORD, words),
      .fence = fence,
   };
   struct util_dynarray *const firsts[] = {&images->atomics, &images->loads};
   for (unsigned i = 0; i < ARRAY_SIZE(firsts); i++) {
      util_dynarray_foreach(firsts[i], nir_intrinsic_instr *, first) {
         if (is_image_load(*first) && nir_def_is_unused(&(*first)->def))
            continue;
         order.first = *first;
         memset(order.seen, 0, words * sizeof(BITSET_WORD));
         order_from(&order, (*first)->instr.block,
                    nir_instr_next(&(*first)->instr), false);
      }
   }
   ralloc_free(order.seen);
   nir_progress(fence && order.found, impl, nir_metadata_control_flow);
   return order.found;
}

/* Metal does not order a texture's read() after the thread's own atomic or
 * atomic_store() on the texel, and texture.fence() does not help: only a fence
 * over both memories at device scope does. Nor does it order an atomic,
 * atomic_store() or write() after the thread's own read(), which can return the
 * later value, but there texture.fence() is enough, and nothing is needed if
 * the later access uses what was read. Vulkan orders all of them by program
 * order.
 * Run after the passes that order stores, which decide what is an atomic store
 * and which stores fence_image() fences. */
bool
kk_nir_order_loads(nir_shader *nir)
{
   struct image_accesses images = {
      UTIL_DYNARRAY_INIT, UTIL_DYNARRAY_INIT, UTIL_DYNARRAY_INIT};
   bool progress = order_loads(nir, &images, false);
   if (progress) {
      /* Coordinates are compared by their values. */
      NIR_PASS(_, nir, nir_opt_cse);
      progress = order_loads(nir, &images, true);
   }

   /* The loads after an atomic have their fence now. */
   bool atomic_stores = false;
   util_dynarray_foreach(&images.atomics, nir_intrinsic_instr *, atomic)
      atomic_stores |= (*atomic)->intrinsic == nir_intrinsic_image_deref_store;
   if (progress || atomic_stores) {
      util_dynarray_foreach(&images.atomics, nir_intrinsic_instr *, atomic)
         nir_intrinsic_set_access(*atomic, nir_intrinsic_access(*atomic) |
                                              ACCESS_NON_READABLE);
   }
   util_dynarray_fini(&images.atomics);
   util_dynarray_fini(&images.stores);
   util_dynarray_fini(&images.loads);
   return progress || atomic_stores;
}

static bool
fence_image(struct nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_after_instr(&intr->instr);

   /* A store to a write-only image needs a fence only for a later store, see
    * kk_nir_order_image_stores(). An atomic or atomic store needs none if the
    * loads after it have their own, see kk_nir_order_loads(). */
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
