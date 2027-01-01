/*
 * Copyright 2026 Alexander Theißen
 * SPDX-License-Identifier: MIT
 */

#include "kk_shader.h"

#include "nir.h"
#include "nir_builder.h"

/* 0 that Metal takes to be different for each sample: the id is below 256. */
nir_def *
kk_nir_load_sample_zero(nir_builder *b)
{
   return nir_ushr_imm(b, nir_load_sample_id(b), 8);
}

/* The lanes with a run for this sample for which <condition> is true. */
static nir_def *
get_lanes(nir_builder *b, nir_def *condition)
{
   nir_def *lane = nir_ishl(b, nir_b2i32(b, condition),
                            nir_load_subgroup_invocation(b));
   return nir_reduce(b, nir_iadd(b, lane, kk_nir_load_sample_zero(b)),
                     .reduction_op = nir_op_ior);
}

static bool
lower_subgroup(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *value;
   switch (intr->intrinsic) {
   case nir_intrinsic_reduce:
      /* The others are shuffles by now */
      assert(intr->def.bit_size == 32);
      nir_src_rewrite(
         &intr->src[0],
         nir_iadd(b, intr->src[0].ssa, kk_nir_load_sample_zero(b)));
      return true;
   case nir_intrinsic_ballot:
      value = get_lanes(b, intr->src[0].ssa);
      break;
   case nir_intrinsic_vote_any:
      value = nir_ine_imm(b, get_lanes(b, intr->src[0].ssa), 0);
      break;
   case nir_intrinsic_vote_all:
      value = nir_ieq_imm(b, get_lanes(b, nir_inot(b, intr->src[0].ssa)), 0);
      break;
   case nir_intrinsic_read_first_invocation:
      value = nir_read_invocation(
         b, intr->src[0].ssa, nir_find_lsb(b, get_lanes(b, nir_imm_true(b))));
      break;
   default:
      return false;
   }
   nir_def_replace(&intr->def, value);
   return true;
}

/* Metal runs a fragment function that writes memory in a loop over the samples
 * of the pixel (KK_WORKAROUND_23). It takes a SIMD-group operation out of that
 * loop if the operand is the same for all samples. The operation then also has
 * the lanes that have no run for this sample. In a shader that runs per sample
 * those are not part of the subgroup, so make each operand depend on the
 * sample. Metal does not fold the zero, as measured: no document promises it.
 *
 * msl_nir_lower_subgroups() has reduced the other operations to these and to
 * reads of a lane that one of these has found. simd_is_first() has no operand
 * and stays in the loop. */
bool
kk_nir_lower_sample_subgroups(nir_shader *nir)
{
   assert(nir->info.stage == MESA_SHADER_FRAGMENT);
   return nir_shader_intrinsics_pass(nir, lower_subgroup,
                                     nir_metadata_control_flow, NULL);
}

static bool
lower_helper(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_helper_invocation &&
       intr->intrinsic != nir_intrinsic_is_helper_invocation)
      return false;

   kk_nir_use_tested_coverage(b->shader);
   b->cursor = nir_after_instr(&intr->instr);
   nir_def *bit = nir_ishl(b, nir_imm_int(b, 1), nir_load_sample_id(b));
   nir_def *covered = nir_iand(b, nir_load_sample_mask_in(b), bit);
   nir_def *helper = nir_ior(b, &intr->def, nir_ieq_imm(b, covered, 0));
   nir_def_rewrite_uses_after(&intr->def, helper);
   return true;
}

/* With early tests the SIMD-group of a sample also has threads whose pixel only
 * covers other samples, and simd_is_helper_thread() is false for them. Metal
 * drops what they write. In a shader that runs per sample they are helpers of
 * this one: one that leaves those out of its subgroup operations then has the
 * right subgroup. If the shader reads its coverage or a centroid input, the
 * coverage here is the one from before the tests too, and a thread whose sample
 * failed the depth test is still no helper.
 *
 * Run before the passes that change what the shader reads as its coverage. */
bool
kk_nir_lower_sample_helpers(nir_shader *nir)
{
   assert(nir->info.stage == MESA_SHADER_FRAGMENT);
   return nir_shader_intrinsics_pass(nir, lower_helper,
                                     nir_metadata_control_flow, NULL);
}
