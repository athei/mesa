/*
 * Copyright 2026 Alexander Theißen
 * SPDX-License-Identifier: MIT
 */

#include "kk_shader.h"

#include "nir.h"
#include "nir_builder.h"
#include "nir_deref.h"

static const nir_variable_mode buffer_modes =
   nir_var_mem_ssbo | nir_var_mem_global;

static bool
is_image_load(const nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_image_deref_load ||
          intr->intrinsic == nir_intrinsic_image_deref_sparse_load;
}

static bool
is_load(const nir_intrinsic_instr *intr)
{
   return is_image_load(intr) ||
          (intr->intrinsic == nir_intrinsic_load_deref &&
           nir_deref_mode_may_be(nir_src_as_deref(intr->src[0]), buffer_modes));
}

static const nir_deref_instr *
get_root(const nir_intrinsic_instr *load)
{
   nir_deref_instr *deref = nir_src_as_deref(load->src[0]);
   for (nir_deref_instr *parent; (parent = nir_deref_instr_parent(deref));)
      deref = parent;
   return deref;
}

/* In the Vulkan memory model spirv_to_nir() puts a barrier right before a
 * coherent load, or before the first of the loads it splits one into, and
 * nir_opt_combine_barriers() can merge it with one before it. A barrier with
 * other semantics only orders memory, and says nothing about the load. */
static bool
is_made_visible(nir_intrinsic_instr *load)
{
   const nir_variable_mode modes =
      is_image_load(load) ? nir_var_image : buffer_modes;
   for (nir_instr *instr = nir_instr_prev(&load->instr); instr;
        instr = nir_instr_prev(instr)) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;
      const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (intr->intrinsic == nir_intrinsic_barrier)
         return (nir_intrinsic_memory_semantics(intr) &
                 NIR_MEMORY_MAKE_VISIBLE) &&
                (nir_intrinsic_memory_modes(intr) & modes);
      if (!is_load(intr) || get_root(intr) != get_root(load))
         return false;
   }
   return false;
}

/* Whether it is a load of device memory that sees what others write there. Only
 * before nir_lower_memory_model(). */
bool
kk_nir_is_coherent_load(nir_intrinsic_instr *load)
{
   if (!is_load(load))
      return false;
   enum gl_access_qualifier access = nir_intrinsic_access(load);
   if (is_image_load(load)) {
      const nir_variable *image =
         nir_deref_instr_get_variable(nir_src_as_deref(load->src[0]));
      access |= image ? image->data.access : 0;
   }
   return (access & ACCESS_COHERENT) || is_made_visible(load);
}

static bool
keep_coherent_load(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (!kk_nir_is_coherent_load(intr) ||
       !(nir_intrinsic_access(intr) & ACCESS_CAN_REORDER))
      return false;
   nir_intrinsic_set_access(intr,
                            nir_intrinsic_access(intr) & ~ACCESS_CAN_REORDER);
   return true;
}

/* nir_opt_access() lets a load move if the shader does not write through its
 * descriptor. A coherent load still has to see what is written through another
 * descriptor of the memory, or by another invocation, and a loop that waits for
 * that does not end if the load is moved out of it.
 * Run right after nir_opt_access(). */
bool
kk_nir_keep_coherent_loads(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, keep_coherent_load,
                                     nir_metadata_control_flow, NULL);
}
