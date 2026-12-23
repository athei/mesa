/*
 * Copyright 2023 Valve Corporation
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "msl_private.h"
#include "nir.h"
#include "nir_builder.h"

static bool
needs_bool_widening(nir_intrinsic_instr *intrin)
{
   switch (intrin->intrinsic) {
   case nir_intrinsic_read_invocation:
   case nir_intrinsic_read_first_invocation:
   case nir_intrinsic_reduce:
   case nir_intrinsic_quad_broadcast:
   case nir_intrinsic_quad_swap_horizontal:
   case nir_intrinsic_quad_swap_vertical:
   case nir_intrinsic_quad_swap_diagonal:
   case nir_intrinsic_rotate:
   case nir_intrinsic_shuffle:
   case nir_intrinsic_shuffle_down:
   case nir_intrinsic_shuffle_up:
   case nir_intrinsic_shuffle_xor:
      return true;
   default:
      return false;
   }
}

static bool
lower_bool_ops(nir_builder *b, nir_intrinsic_instr *intrin, void *_unused)
{
   if (!needs_bool_widening(intrin))
      return false;

   if (intrin->def.bit_size != 1)
      return false;

   b->cursor = nir_before_instr(&intrin->instr);
   nir_def *widen = nir_b2i32(b, intrin->src[0].ssa);
   nir_src_rewrite(&intrin->src[0], widen);
   intrin->def.bit_size = 32;
   b->cursor = nir_after_instr(&intrin->instr);
   nir_def *narrow = nir_b2b1(b, &intrin->def);
   nir_def_rewrite_uses_after(&intrin->def, narrow);

   return true;
}

/* Keep 32-bit integer reductions over the whole subgroup (cluster size 0 or
 * at least the subgroup size) as native simd_* operations instead of lowering
 * them to shuffle trees. nir_to_msl ignores the cluster size of the kept
 * reductions, so smaller clusters must be lowered here.
 *
 * Float reductions stay lowered because the Apple GPU backend miscompiles
 * repeated float/half simd_* reductions across divergent control flow
 * (reusing a dominating unconditional reduction inside a divergent branch,
 * failing dEQP subgroup arithmetic tests). 8, 16 and 64-bit reductions
 * stay lowered because they are untested.
 *
 * The same holds for scans, of which Metal has sums and products. The shuffle
 * tree of a scan costs more than instructions: threadgroups that wait for each
 * other in a loop with one can keep others from running at all. Scans of
 * fragment shaders stay lowered, Metal does not say whether helper threads
 * take part in the native ones.
 */
struct subgroups_filter {
   unsigned subgroup_size;
   mesa_shader_stage stage;
};

static bool
lower_subgroups_filter(const nir_intrinsic_instr *intrin, const void *data)
{
   const struct subgroups_filter *filter = data;

   if (intrin->intrinsic == nir_intrinsic_exclusive_scan ||
       intrin->intrinsic == nir_intrinsic_inclusive_scan) {
      const nir_op op = nir_intrinsic_reduction_op(intrin);
      return intrin->def.bit_size != 32 ||
             filter->stage == MESA_SHADER_FRAGMENT ||
             (op != nir_op_iadd && op != nir_op_imul);
   }

   if (intrin->intrinsic != nir_intrinsic_reduce)
      return true;

   unsigned cluster_size = nir_intrinsic_cluster_size(intrin);
   if (intrin->def.bit_size != 32 ||
       (cluster_size != 0 && cluster_size < filter->subgroup_size))
      return true;

   switch (nir_intrinsic_reduction_op(intrin)) {
   case nir_op_iadd:
   case nir_op_imul:
   case nir_op_imin:
   case nir_op_umin:
   case nir_op_imax:
   case nir_op_umax:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
      return false;
   default:
      return true;
   }
}

void
msl_nir_lower_subgroups(nir_shader *nir)
{
   const struct subgroups_filter filter = {
      .subgroup_size = 32,
      .stage = nir->info.stage,
   };
   const nir_lower_subgroups_options subgroups_options = {
      .filter = lower_subgroups_filter,
      .filter_data = &filter,
      .subgroup_size = filter.subgroup_size,
      .ballot_bit_size = 32,
      .ballot_components = 1,
      .lower_subgroup_masks = true,
      .lower_vote_ieq = true,
      .lower_vote_feq = true,
      .lower_vote_bool_eq = true,
      .lower_inverse_ballot = true,
      /* Metal requires relative shuffle operations to have uniform delta */
      .lower_relative_shuffle = true,
      /* Metal reduce operations do not support certain types or cluster size;
       * lower_subgroups_filter keeps the native ones */
      .lower_reduce = true,
      /* Metal rotate operations do not support cluster size */
      .lower_rotate_clustered_to_shuffle = true,
   };
   NIR_PASS(_, nir, nir_lower_subgroups, &subgroups_options);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_bool_ops,
            nir_metadata_control_flow, NULL);
}
