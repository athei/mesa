/*
 * Copyright 2026 Alexander Theißen
 * SPDX-License-Identifier: MIT
 */

#include "kk_shader.h"

#include "util/format/u_format.h"
#include "nir.h"
#include "nir_builder.h"

static bool
is_atomic(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_global_atomic ||
          intr->intrinsic == nir_intrinsic_image_deref_atomic ||
          intr->intrinsic == nir_intrinsic_bindless_image_atomic;
}

static bool
is_atomic_swap(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_global_atomic_swap ||
          intr->intrinsic == nir_intrinsic_image_deref_atomic_swap ||
          intr->intrinsic == nir_intrinsic_bindless_image_atomic_swap;
}

static bool
is_store(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_store_global ||
          intr->intrinsic == nir_intrinsic_image_deref_store ||
          intr->intrinsic == nir_intrinsic_bindless_image_store;
}

static bool
is_image(const nir_intrinsic_instr *intr)
{
   return nir_intrinsic_has_image_dim(intr);
}

/* The source with the value the intrinsic writes. An image has its coordinate
 * and sample before it, and a swap the compared value. */
static unsigned
get_data_src(const nir_intrinsic_instr *intr)
{
   if (intr->intrinsic == nir_intrinsic_store_global)
      return 0;
   return (is_image(intr) ? 3 : 1) + is_atomic_swap(intr);
}

/* The operand with which the atomic does not change the memory. An exchange has
 * none. */
static nir_const_value
get_neutral_operand(const nir_intrinsic_instr *intr)
{
   const nir_op op = nir_atomic_op_to_alu(nir_intrinsic_atomic_op(intr));
   /* -0.0 + 0.0 is 0.0 */
   return op == nir_op_fadd
             ? nir_const_value_for_float(-0.0, intr->def.bit_size)
             : nir_alu_binop_identity(op, intr->def.bit_size);
}

/* Whether the shader sees which samples were covered before the depth test:
 * Metal also computes its centroid from the mask the function asks for.
 * system_values_read may be from when the mask was still a variable, and then
 * does not have it. */
static bool
depends_on_coverage(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         const nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_load_sample_mask_in ||
             op == nir_intrinsic_load_barycentric_centroid ||
             op == nir_intrinsic_load_centroid_frag_coord_kk)
            return true;
      }
   }
   return false;
}

/* A sample that fails an early depth test has no run, so take the coverage from
 * after the test. A function cannot have both masks, so a shader that depends
 * on the one from before the test keeps that. Run before the passes that read
 * the coverage themselves. */
void
kk_nir_use_tested_coverage(nir_shader *nir)
{
   if (nir->info.fs.early_fragment_tests &&
       !depends_on_coverage(nir_shader_get_entrypoint(nir)))
      nir->info.fs.post_depth_coverage = true;
}

static bool
is_float_image(const nir_intrinsic_instr *intr)
{
   if (!is_image(intr))
      return false;
   const nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   return deref ? glsl_get_sampler_result_type(deref->type) == GLSL_TYPE_FLOAT
                : util_format_is_float(nir_intrinsic_format(intr));
}

static bool
is_write(const nir_intrinsic_instr *intr)
{
   return is_store(intr) || is_atomic(intr) || is_atomic_swap(intr);
}

/* Whether the shader has a texture.write(). A 64-bit atomic on an image is one
 * under a lock, see kk_nir_lower_atomic64(). */
bool
kk_nir_writes_texture(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (is_write(intr) && is_image(intr) &&
                (is_store(intr) || intr->def.bit_size == 64))
               return true;
         }
      }
   }
   return false;
}

/* Lets the intrinsic change the memory only if <writes>. An atomic still
 * returns what the memory has. */
static void
write_only_if(nir_builder *b, nir_intrinsic_instr *intr, nir_def *writes)
{
   if (is_store(intr) || nir_def_is_unused(&intr->def)) {
      nir_push_if(b, writes);
      nir_instr_remove(&intr->instr);
      nir_builder_instr_insert(b, &intr->instr);
      nir_pop_if(b, NULL);
      return;
   }

   const unsigned data_src = get_data_src(intr);
   nir_def *value = intr->src[data_src].ssa;
   const nir_atomic_op op = nir_intrinsic_atomic_op(intr);
   const unsigned bit_size = intr->def.bit_size;

   if (op != nir_atomic_op_xchg) {
      nir_def *keep;
      if (is_atomic_swap(intr)) {
         keep = intr->src[data_src - 1].ssa;
      } else {
         const nir_const_value neutral = get_neutral_operand(intr);
         keep = nir_build_imm(b, 1, bit_size, &neutral);
      }
      nir_src_rewrite(&intr->src[data_src], nir_bcsel(b, writes, value, keep));
      return;
   }

   /* No value to exchange leaves the memory as it is, so read it with an add of
    * 0. A float image has no such add. */
   nir_push_if(b, writes);
   nir_instr *exchange = nir_instr_clone(b->shader, &intr->instr);
   nir_builder_instr_insert(b, exchange);
   nir_push_else(b, NULL);
   nir_def *held = nir_imm_zero(b, 1, bit_size);
   if (!is_float_image(intr)) {
      nir_intrinsic_instr *add =
         nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
      nir_intrinsic_set_atomic_op(add, nir_atomic_op_iadd);
      add->src[data_src] = nir_src_for_ssa(held);
      nir_builder_instr_insert(b, &add->instr);
      held = &add->def;
   }
   nir_pop_if(b, NULL);
   nir_def_replace(&intr->def, nir_if_phi(b, nir_instr_def(exchange), held));
}

static bool
lower_write(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (!is_write(intr))
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   write_only_if(b, intr, data);
   return true;
}

/* The value at the place of the atomic, without an atomic. Metal does not
 * order a texture's read() after the thread's own atomic without a fence over
 * both memories, and kk_nir_order_loads() has already run. */
static nir_def *
load_atomic_place(nir_builder *b, const nir_intrinsic_instr *intr)
{
   const unsigned bit_size = intr->def.bit_size;
   if (!is_image(intr)) {
      return nir_build_load_global(b, 1, bit_size, intr->src[0].ssa,
                                   .align_mul = bit_size / 8,
                                   .access = ACCESS_COHERENT);
   }

   nir_barrier(b, .execution_scope = SCOPE_NONE, .memory_scope = SCOPE_DEVICE,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_image | nir_var_mem_ssbo);
   nir_def *sources[] = {intr->src[0].ssa, intr->src[1].ssa, intr->src[2].ssa,
                         nir_imm_int(b, 0)};
   const nir_intrinsic_op op =
      intr->intrinsic == nir_intrinsic_image_deref_atomic
         ? nir_intrinsic_image_deref_load
         : nir_intrinsic_bindless_image_load;
   nir_intrinsic_instr *load = nir_intrinsic_instr_create(b->shader, op);
   for (unsigned i = 0; i < ARRAY_SIZE(sources); i++)
      load->src[i] = nir_src_for_ssa(sources[i]);
   load->num_components = 4;
   nir_def_init(&load->instr, &load->def, 4, bit_size);
   nir_intrinsic_set_image_dim(load, nir_intrinsic_image_dim(intr));
   nir_intrinsic_set_image_array(load, nir_intrinsic_image_array(intr));
   nir_intrinsic_set_format(load, nir_intrinsic_format(intr));
   nir_intrinsic_set_access(
      load,
      (nir_intrinsic_access(intr) & ~ACCESS_NON_READABLE) | ACCESS_COHERENT);
   nir_intrinsic_set_dest_type(
      load, (is_float_image(intr) ? nir_type_float : nir_type_uint) | bit_size);
   nir_builder_instr_insert(b, &load->instr);
   return nir_channel(b, &load->def, 0);
}

static bool
lower_discarded_write(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (!is_write(intr))
      return false;
   const bool returns = !is_store(intr) && !nir_def_is_unused(&intr->def);
   b->cursor = nir_before_instr(&intr->instr);
   nir_push_if(b, nir_inot(b, nir_is_helper_invocation(b, 1)));
   nir_instr *write = nir_instr_clone(b->shader, &intr->instr);
   nir_builder_instr_insert(b, write);
   if (!returns) {
      nir_pop_if(b, NULL);
      nir_instr_remove(&intr->instr);
      return true;
   }
   nir_push_else(b, NULL);
   nir_def *value = is_atomic_swap(intr) ? intr->src[get_data_src(intr) - 1].ssa
                                         : load_atomic_place(b, intr);
   nir_pop_if(b, NULL);
   nir_def_replace(&intr->def, nir_if_phi(b, nir_instr_def(write), value));
   return true;
}

/* Lets a run write memory only until it discards. Vulkan leaves undefined what
 * an atomic returns after that, and so does nir_lower_helper_writes(). But a
 * loop that waits for the value then may never end. So a compare-exchange
 * returns the compared value, as if it took place, and any other atomic what
 * the memory has. The value comes from a load: Metal drops an atomic of a
 * thread that has discarded, and returns something else. */
bool
kk_nir_lower_discarded_writes(nir_shader *nir)
{
   bool progress = nir_shader_intrinsics_pass(nir, lower_discarded_write,
                                              nir_metadata_none, NULL);
   NIR_PASS(progress, nir, nir_lower_is_helper_invocation);
   return progress;
}

/* Whether this is the run of the pixel's first covered sample in <sample_mask>,
 * in a function that Metal runs once for each covered sample. */
nir_def *
kk_nir_is_first_sample(nir_builder *b, uint32_t sample_mask)
{
   nir_def *covered =
      nir_iand_imm(b, nir_load_sample_mask_in(b), sample_mask);
   nir_def *first = nir_iand(b, covered, nir_ineg(b, covered));
   nir_def *sample = nir_load_sample_id(b);
   return nir_ieq(b, first, nir_ishl(b, nir_imm_int(b, 1), sample));
}

/* Metal runs a fragment function that writes memory once for each covered
 * sample. Direct3D runs a shader without sample shading once for its pixel, so
 * let only the run of the first covered sample write. The others still run for
 * the color of their sample, and read what an atomic would return.
 *
 * Not for a shader with kk_nir_may_wait_for_own_write().
 *
 * Run before the passes that use the sample id themselves. */
bool
kk_nir_lower_pixel_writes(nir_shader *nir)
{
   assert(nir->info.stage == MESA_SHADER_FRAGMENT);
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   if (nir->info.fs.uses_sample_shading || !nir->info.writes_memory)
      return false;

   /* With the coverage from before the test, the pixels whose first covered
    * sample failed write nothing. */
   kk_nir_use_tested_coverage(nir);

   /* msl_lower_static_sample_mask() adds the pipeline's sample mask */
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   return nir_shader_intrinsics_pass(nir, lower_write, nir_metadata_none,
                                     kk_nir_is_first_sample(&b, UINT32_MAX));
}

static bool
is_in_loop(const nir_instr *instr)
{
   const nir_cf_node *node = &instr->block->cf_node;
   while (node && node->type != nir_cf_node_loop)
      node = node->parent;
   return node;
}

/* Whether a loop may wait for what the compare-exchange returns. */
static bool
is_retried_swap(nir_intrinsic_instr *intr)
{
   return is_atomic_swap(intr) && !nir_def_is_unused(&intr->def) &&
          is_in_loop(&intr->instr);
}

/* Whether kk_nir_lower_retried_swaps() has to run. Prepares the shader for it,
 * before the passes that read the coverage themselves. */
bool
kk_nir_prepare_retried_swaps(nir_shader *nir)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             is_retried_swap(nir_instr_as_intrinsic(instr))) {
            kk_nir_use_tested_coverage(nir);
            return true;
         }
      }
   }
   return false;
}

struct retried_swaps_state {
   nir_def *writes;
   nir_def *zero;
};

static bool
lower_retried_swap(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct retried_swaps_state *state = data;

   if ((intr->intrinsic == nir_intrinsic_load_global ||
        intr->intrinsic == nir_intrinsic_load_global_bounded) &&
       !(nir_intrinsic_access(intr) & ACCESS_NON_WRITEABLE) &&
       is_in_loop(&intr->instr)) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_src_rewrite(&intr->src[0],
                      nir_iadd(b, intr->src[0].ssa, state->zero));
      return true;
   }

   if (!is_retried_swap(intr))
      return false;
   nir_variable *failed =
      nir_local_variable_create(b->impl, glsl_bool_type(), "swap_failed");
   b->cursor = nir_before_impl(b->impl);
   nir_store_var(b, failed, nir_imm_true(b), 1);
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *takes_place = nir_load_var(b, failed);
   nir_store_var(b, failed, nir_inot(b, takes_place), 1);
   nir_def *compared = intr->src[get_data_src(intr) - 1].ssa;
   nir_def *returned = nir_bcsel(b, takes_place, compared,
                                 nir_iadd_imm(b, compared, 1));
   nir_def *value = nir_bcsel(b, state->writes, &intr->def, returned);
   nir_def_rewrite_uses_after(&intr->def, value);
   return true;
}

/* In the loop over the samples Metal also runs the threads whose pixel is in
 * the quad but does not cover the sample, for the derivatives. It drops their
 * atomics, which return 0, and lets them read textures. A loop that repeats a
 * compare-exchange until it takes place then does not end, and nor does its
 * SIMD-group. simd_is_helper_thread() is false for such a thread if the pixel
 * covers another sample. So return the compared value to each thread that does
 * not cover the sample, as if the exchange took place. A loop can also wait
 * until the exchange fails, as one that compares and stores the same value to
 * see a lock released. So return another value every second time. A loop that
 * waits for one other value still does not end.
 *
 * Metal takes a buffer load out of that loop if the address is the same for all
 * samples. A run then compares with the value from before the exchange of the
 * run ahead of it, and its loop does not end either. So add a zero to the
 * address that depends on the sample: the id is below 256. Metal left the
 * bounded loads in the loop, as measured, but no document promises that.
 *
 * Run after the passes that change what the shader reads as its coverage: a
 * sample that only the sample mask leaves out can still have a run, in which
 * Metal does the atomics. They leave the memory as it is, see
 * kk_nir_lower_pixel_writes(). */
bool
kk_nir_lower_retried_swaps(nir_shader *nir)
{
   nir_builder b =
      nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(nir)));
   nir_def *sample = nir_load_sample_id(&b);
   nir_def *runs = nir_ine_imm(
      &b,
      nir_iand(&b, nir_load_sample_mask_in(&b),
               nir_ishl(&b, nir_imm_int(&b, 1), sample)),
      0);
   struct retried_swaps_state state = {
      .writes =
         nir_iand(&b, runs, nir_inot(&b, nir_load_helper_invocation(&b, 1))),
      .zero = nir_u2u64(&b, nir_ushr_imm(&b, sample, 8)),
   };
   bool progress = nir_shader_intrinsics_pass(
      nir, lower_retried_swap, nir_metadata_control_flow, &state);
   NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
   return progress;
}
