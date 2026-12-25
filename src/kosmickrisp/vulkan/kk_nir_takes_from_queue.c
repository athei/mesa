/*
 * Copyright 2026 Alexander Theißen
 * SPDX-License-Identifier: MIT
 */

#include "kk_shader.h"

#include "nir.h"
#include "nir_deref.h"

/* Finds shaders whose groups share a queue in device memory: a loop claims a
 * place with an atomic and waits until another group has written there. Runs
 * before the buffers are lowered, as each access is one instruction with a
 * deref then. */

static const nir_variable_mode buffer_modes =
   nir_var_mem_ssbo | nir_var_mem_global;

static const nir_variable_mode local_modes =
   nir_var_mem_shared | nir_var_function_temp | nir_var_shader_temp;

struct queue_state {
   nir_function_impl *impl;
   /* Values that come from the result of a claim */
   BITSET_WORD *claimed;
   struct util_dynarray values;
   /* Variables that such a value was stored to */
   struct set *variables;
};

static bool
is_buffer(const nir_intrinsic_instr *intr)
{
   return nir_deref_mode_may_be(nir_src_as_deref(intr->src[0]), buffer_modes);
}

static bool
is_swap(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_deref_atomic_swap ||
          intr->intrinsic == nir_intrinsic_image_deref_atomic_swap;
}

static bool
is_device_atomic(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      return true;
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
      return is_buffer(intr);
   default:
      return false;
   }
}

/* Whether the atomic can change the memory. One that cannot is a load. */
static bool
is_changing(const nir_intrinsic_instr *atomic)
{
   const unsigned first = nir_intrinsic_has_image_dim(atomic) ? 3 : 1;
   const nir_src value = atomic->src[first];
   if (is_swap(atomic) && value.ssa == atomic->src[first + 1].ssa)
      return false;
   if (!nir_src_is_const(value))
      return true;
   if (is_swap(atomic)) {
      const nir_src exchanged = atomic->src[first + 1];
      return !nir_src_is_const(exchanged) ||
             nir_src_as_uint(value) != nir_src_as_uint(exchanged);
   }
   switch (nir_intrinsic_atomic_op(atomic)) {
   case nir_atomic_op_iadd:
   case nir_atomic_op_ior:
   case nir_atomic_op_ixor:
   case nir_atomic_op_umax:
      return nir_src_as_uint(value) != 0;
   case nir_atomic_op_iand:
   case nir_atomic_op_umin:
      return nir_src_as_int(value) != -1;
   default:
      return true;
   }
}

static bool
is_volatile_load(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_deref:
      if (!is_buffer(intr))
         return false;
      break;
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
      break;
   default:
      return false;
   }
   return nir_intrinsic_access(intr) & ACCESS_VOLATILE;
}

static bool
is_shared_load(nir_intrinsic_instr *intr)
{
   return kk_nir_is_coherent_load(intr) || is_volatile_load(intr);
}

/* Whether the shader can see by it what another group writes meanwhile. An
 * atomic whose result is not used tells it nothing. */
static bool
is_shared_read(nir_intrinsic_instr *intr)
{
   if (is_device_atomic(intr))
      return !nir_def_is_unused(&intr->def);
   return is_shared_load(intr);
}

static bool
reads_group_number(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_workgroup_id:
   case nir_intrinsic_load_workgroup_index:
   case nir_intrinsic_load_base_workgroup_id:
   case nir_intrinsic_load_num_workgroups:
   case nir_intrinsic_load_global_invocation_id:
   case nir_intrinsic_load_global_invocation_index:
   case nir_intrinsic_load_base_global_invocation_id:
   case nir_intrinsic_load_global_size:
      return true;
   default:
      return false;
   }
}

/* The innermost loop around the node, or NULL. */
static const nir_loop *
get_parent_loop(const nir_cf_node *node)
{
   do
      node = node->parent;
   while (node && node->type != nir_cf_node_loop);
   return node ? nir_cf_node_as_loop((nir_cf_node *)node) : NULL;
}

/* A maximum of 0 also stands for a loop without an exit. */
static bool
has_fixed_turns(const nir_loop *loop)
{
   return loop->info->exact_trip_count_known && loop->info->max_trip_count > 0u;
}

/* Whether the number of turns of the loop, or of any loop in it, depends on
 * what it loads. One without is as good as the same code without loops. One
 * with a fixed number of turns around a queue is not: its groups can wait in
 * one turn for what the last group did in the turn before. */
static bool
is_open(const nir_loop *loop)
{
   nir_foreach_block_in_cf_node(block, (nir_cf_node *)&loop->cf_node) {
      if (!has_fixed_turns(get_parent_loop(&block->cf_node)))
         return true;
   }
   return false;
}

/* The innermost open loop around the block, or NULL. */
static const nir_loop *
get_open_loop(const nir_block *block)
{
   const nir_loop *loop = get_parent_loop(&block->cf_node);
   while (loop && !is_open(loop))
      loop = get_parent_loop(&loop->cf_node);
   return loop;
}

static void
add_value(struct queue_state *state, nir_def *def)
{
   if (BITSET_TEST(state->claimed, def->index))
      return;
   BITSET_SET(state->claimed, def->index);
   util_dynarray_append(&state->values, def);
}

/* Adds what is loaded from the variable the value is stored to. Its elements
 * are not told apart. */
static void
add_variable(struct queue_state *state, const nir_intrinsic_instr *store)
{
   nir_deref_instr *deref = nir_src_as_deref(store->src[0]);
   if (!nir_deref_mode_must_be(deref, local_modes))
      return;
   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var || _mesa_set_search(state->variables, var))
      return;
   _mesa_set_add(state->variables, var);

   nir_foreach_block(block, state->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_load_deref &&
             nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0])) ==
                var)
            add_value(state, &intr->def);
      }
   }
}

/* A comparison is not followed: a value it chooses is not a claimed place. */
static void
follow_use(struct queue_state *state, nir_src *src)
{
   nir_instr *user = nir_src_use_instr(src);
   switch (user->type) {
   case nir_instr_type_alu:
   case nir_instr_type_deref:
   case nir_instr_type_phi: {
      nir_def *def = nir_instr_def(user);
      if (def->bit_size > 1)
         add_value(state, def);
      break;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(user);
      if (src != &intr->src[0] && intr->intrinsic == nir_intrinsic_store_deref)
         add_variable(state, intr);
      else if (src == &intr->src[0] &&
               (intr->intrinsic == nir_intrinsic_read_first_invocation ||
                intr->intrinsic == nir_intrinsic_read_invocation))
         add_value(state, &intr->def);
      break;
   }
   default:
      break;
   }
}

static bool
is_claimed_place(const struct queue_state *state,
                 const nir_intrinsic_instr *load)
{
   const unsigned place = nir_intrinsic_has_image_dim(load) ? 1 : 0;
   return BITSET_TEST(state->claimed, load->src[place].ssa->index);
}

/* Whether the loop itself, without the open loops in it, loads from a claimed
 * place and changes memory with an atomic. */
static bool
loop_takes(const struct queue_state *state, const nir_loop *loop)
{
   bool takes = false, changes = false;
   nir_foreach_block_in_cf_node(block, (nir_cf_node *)&loop->cf_node) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (is_device_atomic(intr))
            changes |= is_changing(intr);
         else if (get_open_loop(block) == loop && is_shared_load(intr))
            takes |= is_claimed_place(state, intr);
      }
   }
   return takes && changes;
}

/* Whether each loop that can wait for another group takes work from a queue,
 * and the shader does not tell its groups apart. Groups of such a shader can
 * start after others have ended: these leave work in the queue or have found it
 * done. That is not so for a loop in which all groups of a dispatch meet, so
 * the answer is no if in doubt.
 *
 * Two kinds of queue cannot be told from one whose groups can start late. One
 * ends when a counter says that all groups of the dispatch are idle. In the
 * other a group waits for a place that a later group claims. */
bool
kk_nir_takes_from_queue(nir_shader *nir)
{
   if (!nir->info.writes_memory)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_metadata_require(impl, nir_metadata_loop_analysis,
                        nir_var_function_temp, false);
   struct queue_state state = {
      .impl = impl,
      .claimed =
         rzalloc_array(NULL, BITSET_WORD, BITSET_WORDS(impl->ssa_alloc)),
      .values = UTIL_DYNARRAY_INIT,
      .variables = _mesa_pointer_set_create(NULL),
   };

   bool takes = true;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         takes &= !reads_group_number(intr);
         if (is_device_atomic(intr) && is_changing(intr))
            add_value(&state, &intr->def);
      }
   }
   while (takes && util_dynarray_contains(&state.values, nir_def *)) {
      nir_def *value = util_dynarray_pop(&state.values, nir_def *);
      nir_foreach_use(src, value)
         follow_use(&state, src);
   }

   bool waits = false;
   nir_foreach_block(block, impl) {
      const nir_loop *loop = get_open_loop(block);
      if (!takes || !loop)
         continue;
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic ||
             !is_shared_read(nir_instr_as_intrinsic(instr)))
            continue;
         waits = true;
         takes &= loop_takes(&state, loop);
      }
   }

   _mesa_set_destroy(state.variables, NULL);
   util_dynarray_fini(&state.values);
   ralloc_free(state.claimed);
   return takes && waits;
}
