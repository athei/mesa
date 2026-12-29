/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_device.h"
#include "kk_physical_device.h"
#include "kk_shader.h"

#include "kosmickrisp/clc/kk_precompiled_shader.h"

#include "libkk_shaders.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "nir/nir.h"
#include "nir/nir_builder.h"

struct kk_kernel_job {
   struct kk_compile_job job;
   uint32_t index;
};

static void
kk_compile_kernel(struct kk_device *dev, struct kk_compile_job *job)
{
   const uint32_t index = container_of(job, struct kk_kernel_job, job)->index;
   const uint32_t *bin = libkk_AppleSilicon[index];
   const struct kk_precompiled_info *info = (void *)bin;
   const char *msl = (const char *)bin + sizeof(*info);
   struct kk_precompiled_shader *shader =
      &dev->precompiled_cache.shaders[index];

   mtl_library *library =
      mtl_new_library(dev->mtl_compiler_handle, msl,
                      kk_device_physical(dev)->info.msl_version,
                      MTL_MATH_MODE_FAST,
                      MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST, false);
   if (library == NULL)
      return;

   /* TODO_KOSMICKRISP Do not hardcode the entrypoint */
   mtl_function_descriptor *function =
      mtl_new_library_function_descriptor(library, "main_entrypoint");
   uint32_t local_size_threads = info->workgroup_size[0] *
                                 info->workgroup_size[1] *
                                 info->workgroup_size[2];
   shader->pipeline = mtl_new_compute_pipeline_state(
      dev->mtl_compiler_handle, function, local_size_threads);
   mtl_release(function);
   mtl_release(library);

   memcpy(&shader->info, info, sizeof(*info));
}

VkResult
kk_device_init_lib(struct kk_device *dev)
{
   struct kk_kernel_job jobs[LIBKK_NUM_PROGRAMS];
   bool compiled = true;

   for (uint32_t i = 0u; i < LIBKK_NUM_PROGRAMS; ++i) {
      jobs[i] = (struct kk_kernel_job){
         .job.run = kk_compile_kernel,
         .index = i,
      };
      kk_compile_queue_add(dev, &jobs[i].job);
   }

   for (uint32_t i = 0u; i < LIBKK_NUM_PROGRAMS; ++i) {
      kk_compile_queue_wait(dev, &jobs[i].job);
      compiled &= dev->precompiled_cache.shaders[i].pipeline != NULL;
   }

   if (compiled)
      return VK_SUCCESS;

   kk_device_finish_lib(dev);
   return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
}

void
kk_device_finish_lib(struct kk_device *dev)
{
   for (uint32_t i = 0; i < LIBKK_NUM_PROGRAMS; ++i)
      mtl_release(dev->precompiled_cache.shaders[i].pipeline);
}
