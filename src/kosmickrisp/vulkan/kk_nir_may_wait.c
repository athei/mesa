/*
 * Copyright 2026 Alexander Theißen
 * SPDX-License-Identifier: MIT
 */

#include "kk_shader.h"

#include "nir.h"
#include "nir_constant_expressions.h"
#include "nir_deref.h"

/* Finds loops in which a run could wait for a write that it has to make
 * itself. Runs before the buffers are lowered, as each access is one
 * instruction with a deref then. */

static const nir_variable_mode buffer_modes =
   nir_var_mem_ssbo | nir_var_mem_global;

static bool
is_buffer(const nir_intrinsic_instr *intr)
{
   return nir_deref_mode_may_be(nir_src_as_deref(intr->src[0]), buffer_modes);
}

static bool
is_image(const nir_intrinsic_instr *intr)
{
   return nir_intrinsic_has_image_dim(intr);
}

static bool
is_swap(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_deref_atomic_swap ||
          intr->intrinsic == nir_intrinsic_image_deref_atomic_swap;
}

static bool
is_atomic(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_deref_atomic ||
          intr->intrinsic == nir_intrinsic_image_deref_atomic || is_swap(intr);
}

static bool
is_load(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_image_deref_load ||
          intr->intrinsic == nir_intrinsic_image_deref_sparse_load ||
          (intr->intrinsic == nir_intrinsic_load_deref && is_buffer(intr));
}

static bool
is_store(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_image_deref_store ||
          (intr->intrinsic == nir_intrinsic_store_deref && is_buffer(intr));
}

static nir_scalar
get_compared(const nir_intrinsic_instr *swap)
{
   return nir_scalar_resolved(swap->src[is_image(swap) ? 3 : 1].ssa, 0);
}

static nir_loop *
get_loop(const nir_cf_node *node)
{
   while (node && node->type != nir_cf_node_loop)
      node = node->parent;
   return node ? nir_cf_node_as_loop((nir_cf_node *)node) : NULL;
}

static bool
is_inside(const nir_cf_node *node, const nir_loop *loop)
{
   while (node && node != &loop->cf_node)
      node = node->parent;
   return node;
}

static nir_block *
get_block_after(nir_cf_node *node)
{
   return nir_cf_node_as_block(nir_cf_node_next(node));
}

/* Texel buffers and storage buffers can be views of the same memory. */
static bool
uses_buffer(const nir_intrinsic_instr *intr)
{
   return !is_image(intr) ||
          nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_BUF;
}

/* Whether both surely access the same place. */
static bool
is_same_place(const nir_intrinsic_instr *a, const nir_intrinsic_instr *b)
{
   if (is_image(a) != is_image(b) ||
       !(nir_compare_derefs(nir_src_as_deref(a->src[0]),
                            nir_src_as_deref(b->src[0])) &
         nir_derefs_equal_bit))
      return false;
   if (!is_image(a))
      return true;
   if (nir_intrinsic_image_dim(a) == GLSL_SAMPLER_DIM_MS)
      return false;
   const unsigned coords = nir_image_intrinsic_coord_components(a);
   for (unsigned i = 0; i < coords; i++) {
      if (!nir_scalar_equal(nir_scalar_resolved(a->src[1].ssa, i),
                            nir_scalar_resolved(b->src[1].ssa, i)))
         return false;
   }
   return true;
}

static bool is_fixed(nir_def *def, const nir_loop *loop, unsigned depth);

struct fixed_state {
   const nir_loop *loop;
   unsigned depth;
};

static bool
is_src_fixed(nir_src *src, void *data)
{
   const struct fixed_state *state = data;
   return is_fixed(src->ssa, state->loop, state->depth);
}

/* Whether the value is the same in each turn of the loop. */
static bool
is_fixed(nir_def *def, const nir_loop *loop, unsigned depth)
{
   nir_instr *instr = nir_def_instr(def);
   if (!loop || !is_inside(&instr->block->cf_node, loop))
      return true;
   if (!depth || instr->type == nir_instr_type_phi)
      return false;
   if (instr->type == nir_instr_type_intrinsic &&
       !nir_intrinsic_can_reorder(nir_instr_as_intrinsic(instr)))
      return false;
   if (instr->type != nir_instr_type_intrinsic &&
       instr->type != nir_instr_type_alu &&
       instr->type != nir_instr_type_deref &&
       instr->type != nir_instr_type_load_const)
      return false;
   struct fixed_state state = {loop, depth - 1};
   return nir_foreach_src(instr, is_src_fixed, &state);
}

static bool
has_fixed_place(const nir_intrinsic_instr *intr, const nir_loop *loop)
{
   return is_fixed(intr->src[0].ssa, loop, 16) &&
          (!is_image(intr) || is_fixed(intr->src[1].ssa, loop, 16));
}

/* Whether a load through a descriptor that the shader does not write through
 * sees what it writes through another one of the same memory. In the Vulkan
 * memory model a load is only marked as coherent later, by
 * nir_lower_memory_model(), so any barrier for such memory counts. For an
 * image only the variable says that it is coherent. ACCESS_CAN_REORDER does
 * not tell: kk_nir_keep_coherent_loads() leaves it on a load that only a
 * barrier of the shader makes visible. */
static bool
sees_other_descriptors(nir_function_impl *impl, const nir_intrinsic_instr *load)
{
   enum gl_access_qualifier access = nir_intrinsic_access(load);
   if (is_image(load)) {
      const nir_variable *image =
         nir_deref_instr_get_variable(nir_src_as_deref(load->src[0]));
      if (!image)
         return true;
      access |= image->data.access;
   }
   if (access & (ACCESS_COHERENT | ACCESS_VOLATILE))
      return true;
   const nir_variable_mode modes = is_image(load) ? nir_var_image : buffer_modes;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_barrier &&
             (nir_intrinsic_memory_semantics(intr) & NIR_MEMORY_MAKE_VISIBLE) &&
             (nir_intrinsic_memory_modes(intr) & modes))
            return true;
      }
   }
   return false;
}

/* Whether the read can return what a write of the shader has changed. */
static bool
reads_written_memory(nir_function_impl *impl, const nir_intrinsic_instr *read)
{
   if (!is_atomic(read)) {
      if (!is_load(read) ||
          ((nir_intrinsic_access(read) & ACCESS_NON_WRITEABLE) &&
           !sees_other_descriptors(impl, read)))
         return false;
   }
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if ((is_store(intr) || is_atomic(intr)) &&
             uses_buffer(intr) == uses_buffer(read))
            return true;
      }
   }
   return false;
}

static void
append_phis(struct util_dynarray *values, nir_block *block)
{
   nir_foreach_phi(phi, block)
      util_dynarray_append(values, &phi->def);
}

static bool
is_discard(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_demote:
   case nir_intrinsic_demote_if:
   case nir_intrinsic_terminate:
   case nir_intrinsic_terminate_if:
      return true;
   default:
      return false;
   }
}

/* Whether what depends on the instruction is not followed: it writes a
 * variable, or discards the thread, which can end each loop around it. */
static bool
is_not_followed(const nir_instr *instr)
{
   if (is_discard(instr))
      return true;
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   return intr->intrinsic == nir_intrinsic_store_scratch ||
          (intr->intrinsic == nir_intrinsic_store_deref &&
           nir_deref_mode_may_be(nir_src_as_deref(intr->src[0]),
                                 nir_var_function_temp | nir_var_shader_temp));
}

static bool
hides_dependence(nir_cf_node *node)
{
   nir_foreach_block_in_cf_node(block, node) {
      nir_foreach_instr(instr, block) {
         if (is_not_followed(instr))
            return true;
      }
   }
   return false;
}

/* Whether a jump out of the loop or to its next turn can depend on the branch.
 * Appends what else depends on it: the values that its two ways differ in, and
 * those of the loops around it that it ends. */
static bool
branch_decides(nir_if *branch, nir_loop *loop, struct util_dynarray *values)
{
   if (hides_dependence(&branch->cf_node))
      return true;
   nir_foreach_block_in_cf_node(block, &branch->cf_node) {
      if (!nir_block_ends_in_jump(block))
         continue;
      nir_loop *left = get_loop(&block->cf_node);
      if (!left || !is_inside(&branch->cf_node, left))
         continue;
      if (left == loop || hides_dependence(&left->cf_node))
         return true;
      append_phis(values, nir_loop_first_block(left));
      append_phis(values, get_block_after(&left->cf_node));
   }
   append_phis(values, get_block_after(&branch->cf_node));
   return false;
}

/* Whether the loop goes on or ends by what the shader has read from memory that
 * it writes. That can also have been before the loop: a compiler takes the read
 * out of a loop that waits, if nothing says that others write there. */
static bool
ends_by_memory(nir_function_impl *impl, nir_loop *loop)
{
   BITSET_WORD *seen =
      rzalloc_array(NULL, BITSET_WORD, BITSET_WORDS(impl->ssa_alloc));
   struct util_dynarray values = UTIL_DYNARRAY_INIT;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             reads_written_memory(impl, nir_instr_as_intrinsic(instr)))
            util_dynarray_append(&values, nir_instr_def(instr));
      }
   }

   bool ends = false;
   while (!ends && util_dynarray_contains(&values, nir_def *)) {
      nir_def *value = util_dynarray_pop(&values, nir_def *);
      if (BITSET_TEST(seen, value->index))
         continue;
      BITSET_SET(seen, value->index);
      nir_foreach_use_including_if(src, value) {
         if (nir_src_is_if(src)) {
            ends |= branch_decides(nir_src_use_if(src), loop, &values);
            continue;
         }
         nir_instr *user = nir_src_use_instr(src);
         ends |= is_not_followed(user);
         if (nir_instr_def(user))
            util_dynarray_append(&values, nir_instr_def(user));
      }
   }
   util_dynarray_fini(&values);
   ralloc_free(seen);
   return ends;
}

struct known {
   enum {
      UNKNOWN,
      CONSTANT,
      /* What a compare-exchange that takes place compares with and returns */
      EXCHANGED,
   } kind;
   uint8_t comp;
   nir_const_value value;
};

/* A turn after its compare-exchange has taken place, and the start of the next
 * one. */
struct turn {
   nir_function_impl *impl;
   nir_loop *loop;
   const nir_intrinsic_instr *swap;
   struct known *values;
   unsigned blocks_left;
};

static struct known
get_known(const struct known *values, nir_scalar scalar)
{
   if (nir_scalar_is_const(scalar)) {
      return (struct known){.kind = CONSTANT,
                            .value = nir_scalar_as_const_value(scalar)};
   }
   struct known known = values[scalar.def->index];
   if (known.comp != scalar.comp)
      return (struct known){UNKNOWN};
   known.comp = 0;
   return known;
}

static bool
is_known_as(struct known known, uint64_t value, unsigned bit_size)
{
   return known.kind == CONSTANT &&
          nir_const_value_as_uint(known.value, bit_size) == value;
}

static struct known
evaluate(const struct known *values, const nir_alu_instr *alu)
{
   const nir_op_info *info = &nir_op_infos[alu->op];
   const unsigned def_bits = alu->def.bit_size;
   if (alu->def.num_components != 1)
      return (struct known){UNKNOWN};

   struct known known[NIR_ALU_MAX_INPUTS];
   nir_const_value *constants[NIR_ALU_MAX_INPUTS];
   bool all_constant = true;
   for (unsigned i = 0; i < info->num_inputs; i++) {
      if (info->input_sizes[i] > 1)
         return (struct known){UNKNOWN};
      known[i] = get_known(values, nir_scalar_resolved(alu->src[i].src.ssa,
                                                       alu->src[i].swizzle[0]));
      constants[i] = &known[i].value;
      all_constant &= known[i].kind == CONSTANT;
   }

   if ((alu->op == nir_op_ieq || alu->op == nir_op_ine) &&
       known[0].kind == EXCHANGED && known[1].kind == EXCHANGED) {
      return (struct known){
         .kind = CONSTANT,
         .value = nir_const_value_for_bool(alu->op == nir_op_ieq, def_bits)};
   }
   if (alu->op == nir_op_bcsel && known[0].kind == CONSTANT)
      return known[nir_const_value_as_bool(known[0].value, 1) ? 1 : 2];
   if (alu->op == nir_op_iand || alu->op == nir_op_ior) {
      const uint64_t wins =
         alu->op == nir_op_iand ? 0 : BITFIELD64_MASK(def_bits);
      for (unsigned i = 0; i < 2; i++) {
         if (is_known_as(known[i], wins, def_bits))
            return known[i];
      }
   }
   if (!all_constant)
      return (struct known){UNKNOWN};

   unsigned bit_size =
      nir_alu_type_get_type_size(info->output_type) ? 0 : def_bits;
   for (unsigned i = 0; i < info->num_inputs && !bit_size; i++) {
      if (!nir_alu_type_get_type_size(info->input_types[i]))
         bit_size = nir_src_bit_size(alu->src[i].src);
   }
   struct known result = {.kind = CONSTANT};
   nir_eval_const_opcode(alu->op, &result.value, NULL, 1,
                         bit_size ? bit_size : 32, constants, 0);
   return result;
}

static bool can_try_again(struct turn *turn, nir_block *block);

static bool
can_try_again_from(struct turn *turn, nir_block *next, nir_block *from)
{
   struct known *before = turn->values;
   const unsigned count = turn->impl->ssa_alloc;
   nir_loop *loop = get_loop(&next->cf_node);
   const bool is_next_turn = from && loop &&
                             next == nir_loop_first_block(loop) &&
                             is_inside(&from->cf_node, loop);
   /* The other ways of this turn still need its values. */
   if (is_next_turn) {
      turn->values = ralloc_array(NULL, struct known, count);
      memcpy(turn->values, before, count * sizeof(*before));
   }
   nir_foreach_phi(phi, next) {
      struct known known = {UNKNOWN};
      if (from && phi->def.num_components == 1) {
         known = get_known(
            before, nir_scalar_resolved(
                       nir_phi_get_src_from_block(phi, from)->src.ssa, 0));
      }
      turn->values[phi->def.index] = known;
   }
   const bool tries = can_try_again(turn, next);
   if (is_next_turn) {
      ralloc_free(turn->values);
      turn->values = before;
   }
   return tries;
}

/* Follows the ways from the instruction, or from the end of the block. */
static bool
can_try_again_after(struct turn *turn, nir_block *block, nir_instr *instr)
{
   for (; instr; instr = nir_instr_next(instr)) {
      nir_def *def = nir_instr_def(instr);
      if (def && instr->type != nir_instr_type_phi) {
         turn->values[def->index] =
            instr->type == nir_instr_type_alu
               ? evaluate(turn->values, nir_instr_as_alu(instr))
               : (struct known){UNKNOWN};
      }
   }

   nir_if *branch = nir_block_get_following_if(block);
   struct known condition = {UNKNOWN};
   if (branch) {
      condition =
         get_known(turn->values, nir_scalar_resolved(branch->condition.ssa, 0));
   }
   for (unsigned i = 0; i < ARRAY_SIZE(block->successors); i++) {
      nir_block *next = block->successors[i];
      if (next && !(branch && is_known_as(condition, i, 1)) &&
          can_try_again_from(turn, next, block))
         return true;
   }
   return false;
}

/* Whether a way from the block gets to the compare-exchange again. A loop
 * inside this one is taken to end with any values, as it is looked at on its
 * own. */
static bool
can_try_again(struct turn *turn, nir_block *block)
{
   if (!is_inside(&block->cf_node, turn->loop))
      return false;
   if (block == turn->swap->instr.block || !turn->blocks_left)
      return true;
   turn->blocks_left--;

   nir_loop *inner = get_loop(&block->cf_node);
   if (inner == turn->loop)
      return can_try_again_after(turn, block, nir_block_first_instr(block));
   while (get_loop(inner->cf_node.parent) != turn->loop)
      inner = get_loop(inner->cf_node.parent);
   return can_try_again_from(turn, get_block_after(&inner->cf_node), NULL);
}

/* Whether the loop ends when the compare-exchange takes place, before it tries
 * again. fxc tests what it returned at the head of the next turn. */
static bool
ends_with(nir_function_impl *impl, nir_loop *loop,
          const nir_intrinsic_instr *swap)
{
   struct turn turn = {
      .impl = impl,
      .loop = loop,
      .swap = swap,
      .values = rzalloc_array(NULL, struct known, impl->ssa_alloc),
      .blocks_left = 256,
   };
   const nir_scalar compared = get_compared(swap);
   turn.values[swap->def.index] = (struct known){.kind = EXCHANGED};
   turn.values[compared.def->index] =
      (struct known){.kind = EXCHANGED, .comp = compared.comp};
   const bool tries = can_try_again_after(
      &turn, swap->instr.block, nir_instr_next((nir_instr *)&swap->instr));
   ralloc_free(turn.values);
   return !tries;
}

static bool
is_in_each_turn(nir_loop *loop, const nir_intrinsic_instr *intr)
{
   if (get_loop(&intr->instr.block->cf_node) != loop)
      return false;
   nir_block *first = nir_loop_first_block(loop);
   util_dynarray_foreach(&first->predecessors, nir_block *, from) {
      if (is_inside(&(*from)->cf_node, loop) &&
          !nir_block_dominates(intr->instr.block, *from))
         return false;
   }
   return true;
}

/* Whether each turn compares with what this turn or the one before has read
 * from the place of the swap. */
static bool
is_just_read(nir_scalar value, const nir_intrinsic_instr *swap, nir_loop *loop,
             unsigned depth)
{
   if (value.def == &swap->def)
      return true;
   nir_instr *instr = nir_def_instr(value.def);
   if (!depth || !is_inside(&instr->block->cf_node, loop))
      return false;
   if (instr->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
      return is_load(load) && value.comp == 0 && is_same_place(load, swap);
   }
   if (instr->type != nir_instr_type_phi)
      return false;
   const bool is_first = instr->block == nir_loop_first_block(loop);
   if (is_first && !has_fixed_place(swap, loop))
      return false;
   nir_foreach_phi_src(src, nir_instr_as_phi(instr)) {
      const bool from_before =
         is_first && !is_inside(&src->pred->cf_node, loop);
      if (!from_before &&
          !is_just_read(nir_scalar_resolved(src->src.ssa, value.comp), swap,
                        loop, depth - 1))
         return false;
   }
   return true;
}

/* Whether the loop surely ends in a run that does not write: it repeats a
 * compare-exchange with what it has just read, and ends when that takes place.
 * So it only goes on after another run has changed the memory. */
static bool
ends_without_write(nir_function_impl *impl, nir_loop *loop)
{
   nir_foreach_block_in_cf_node(block, &loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_instr *swap = nir_instr_as_intrinsic(instr);
         if (is_swap(swap) && is_in_each_turn(loop, swap) &&
             is_just_read(get_compared(swap), swap, loop, 8) &&
             ends_with(impl, loop, swap))
            return true;
      }
   }
   return false;
}

/* Whether a run of the shader that does not write could wait forever, for a
 * lock, for its turn or for its own value. Any loop counts that ends by memory
 * the shader writes, unless it surely ends without the write. */
bool
kk_nir_may_wait_for_own_write(const nir_shader *nir)
{
   if (!nir->info.writes_memory)
      return false;

   nir_shader *copy = nir_shader_clone(NULL, nir);
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, copy, nir_opt_copy_prop);
      NIR_PASS(progress, copy, nir_opt_constant_folding);
      NIR_PASS(progress, copy, nir_opt_cse);
      NIR_PASS(progress, copy, nir_opt_dce);
   } while (progress);

   nir_function_impl *impl = nir_shader_get_entrypoint(copy);
   nir_metadata_require(impl,
                        nir_metadata_dominance | nir_metadata_block_index);
   bool waits = false;
   nir_foreach_block(block, impl) {
      nir_loop *loop = get_loop(&block->cf_node);
      waits |= loop && block == nir_loop_first_block(loop) &&
               ends_by_memory(impl, loop) && !ends_without_write(impl, loop);
   }
   ralloc_free(copy);
   return waits;
}
