/*
 * Copyright © 2025 LunarG, Inc
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "vulkan/vulkan_core.h"

#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_cmd_dgc.h"
#include "kk_descriptor_set_layout.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_physical_device.h"
#include "kk_resident_workgroups.h"
#include "kk_shader.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "util/log.h"
#include "vk_common_entrypoints.h"

/* KK_WORKAROUND_28 */
#define KK_QUEUE_MAX_PARTS 4096u

/* An indirect dispatch always has the same number of parts, as the CPU encodes
 * them, and each costs time even if it is empty. They cover this many groups at
 * the size of kk_queue_part_size(), unless that takes more than the maximum. */
#define KK_QUEUE_INDIRECT_GROUPS    4096u
#define KK_QUEUE_INDIRECT_MIN_PARTS 8u
#define KK_QUEUE_INDIRECT_MAX_PARTS 64u

/* False when Metal refused the pipeline, whose dispatches are left out */
static bool
kk_finish_dispatch_pipeline(struct kk_cmd_buffer *cmd)
{
   return kk_shader_finish_compile(kk_cmd_buffer_device(cmd),
                                   cmd->state.shaders[MESA_SHADER_COMPUTE]);
}

static void
kk_flush_compute_state(struct kk_cmd_buffer *cmd)
{
   mtl_compute_encoder *encoder = cs_get_compute(cmd);

   // Fill Metal argument buffer with descriptor set addresses
   struct kk_descriptor_state *desc = &cmd->state.cs.descriptors;

   if (desc->push_dirty)
      kk_cmd_buffer_flush_push_descriptors(cmd, desc);
   if (desc->root_dirty)
      kk_upload_descriptor_root(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

   if (desc->root.addr)
      kk_cmd_bind_root_to_argument_table(cmd, desc->root.addr);

   const struct kk_shader *shader = cmd->state.shaders[MESA_SHADER_COMPUTE];
   mtl_compute_set_pipeline_state(encoder, shader->pipeline.cs);
   kk_cmd_use_shader(cmd, shader);
}

static void
kk_predicate_compute(struct kk_cmd_buffer *cmd, uint64_t indirect_addr_out,
                     uint64_t indirect_addr_in)
{
   uint64_t cond_addr = cmd->state.cond_render.address;

   /* TODO_KOSMICKRISP: This can be accomplished more efficiently using device
    * generated commands, constructing an indirect command buffer on the GPU
    * which only contains the commands to run if the condition is true. For the
    * time being, we apply predicates by zeroing out disabled indirect data */
   struct kk_grid grid = kk_grid_1d(1u);
   if (cmd->state.cond_render.inverted) {
      libkk_predicate_indirect_eq_zero(cmd, grid, false, indirect_addr_out,
                                       indirect_addr_in, cond_addr, 3u, 3u);
   } else {
      libkk_predicate_indirect_neq_zero(cmd, grid, false, indirect_addr_out,
                                        indirect_addr_in, cond_addr, 3u, 3u);
   }

   /* Make indirect count visible. */
   mtl_barrier_after_encoder_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                    MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

static void
kk_stats_dispatch(struct kk_cmd_buffer *cmd, uint64_t groups,
                  uint32_t stride_B, uint32_t count,
                  struct mtl_size local_size)
{
   uint64_t counter = cmd->state.stats.addr[KK_STAT_CS_INVOCATIONS];
   if (!counter)
      return;

   /* The kernel adds to the counter without atomics. */
   kk_cmd_barrier(cmd, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH);
   libkk_dispatch_stats(cmd, kk_grid_1d(1), true, groups,
                        stride_B / sizeof(uint32_t), count,
                        local_size.x * local_size.y * local_size.z, counter);
}

/* KK_WORKAROUND_28. The groups in one part of a dispatch of the shader, 0 if it
 * starts whole. */
static uint32_t
kk_queue_part_size(const struct kk_device *dev, const struct kk_shader *cs)
{
   const struct kk_physical_device *pdev = kk_device_physical(dev);
   if (!cs->info.cs.takes_from_queue ||
       (pdev->settings.disabled_workarounds & BITFIELD64_BIT(28)))
      return 0u;

   const struct mtl_size size = cs->info.cs.local_size;
   const uint32_t groups = kk_resident_workgroups(
      size.x * size.y * size.z,
      mtl_compute_pipeline_static_threadgroup_memory(cs->pipeline.cs),
      dev->gpu_core_count);
   mesa_logw_once("kk: the groups of CS %016" PRIx64 "%s share a queue, so "
                  "they start in parts of normally %u",
                  cs->info.name.hash, kk_shader_name_suffix(&cs->info.name),
                  groups);
   return groups;
}

static void
kk_barrier_between_parts(mtl_compute_encoder *encoder)
{
   mtl_barrier_after_encoder_stages(encoder, MTL_STAGE_DISPATCH,
                                    MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_DEVICE);
}

static void
kk_dispatch_groups(struct kk_cmd_buffer *cmd, struct mtl_size groups,
                   const struct kk_shader *cs)
{
   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   const struct mtl_size size = cs->info.cs.local_size;
   const uint64_t total = groups.x * groups.y * groups.z;
   const uint64_t part = kk_queue_part_size(kk_cmd_buffer_device(cmd), cs);

   if (!part || total <= part ||
       DIV_ROUND_UP(total, part) > KK_QUEUE_MAX_PARTS) {
      const struct mtl_size grid = {
         .x = groups.x * size.x,
         .y = groups.y * size.y,
         .z = groups.z * size.z,
      };
      mtl_dispatch_threads(encoder, grid, size);
      return;
   }

   /* The shader does not read which group it is, so the parts can be rows. */
   for (uint64_t first = 0u; first < total; first += part) {
      if (first)
         kk_barrier_between_parts(encoder);
      const struct mtl_size grid = {
         .x = MIN2(part, total - first) * size.x,
         .y = size.y,
         .z = size.z,
      };
      mtl_dispatch_threads(encoder, grid, size);
   }
}

/* Flushes the compute state and starts the groups of the
 * VkDispatchIndirectCommand at the address. */
static void
kk_dispatch_groups_indirect(struct kk_cmd_buffer *cmd, uint64_t groups,
                            const struct kk_shader *cs)
{
   const uint32_t part = kk_queue_part_size(kk_cmd_buffer_device(cmd), cs);
   uint32_t parts = 1u;

   if (part) {
      parts = CLAMP(DIV_ROUND_UP(KK_QUEUE_INDIRECT_GROUPS, part),
                    KK_QUEUE_INDIRECT_MIN_PARTS, KK_QUEUE_INDIRECT_MAX_PARTS);
      const struct kk_ptr split =
         kk_pool_alloc(cmd, parts * sizeof(VkDispatchIndirectCommand), 4u);
      if (unlikely(split.gpu == 0))
         return;

      libkk_split_dispatch(cmd, kk_grid_1d(1u), false, split.gpu, groups, part,
                           parts, part * KK_QUEUE_MAX_PARTS);
      /* Make the parts visible to the indirect dispatches. */
      mtl_barrier_after_encoder_stages(cs_get_compute(cmd), MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      groups = split.gpu;
   }

   kk_flush_compute_state(cmd);
   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   for (uint32_t i = 0u; i < parts; i++) {
      if (i)
         kk_barrier_between_parts(encoder);
      mtl_dispatch_threadgroups_with_indirect_buffer(
         encoder, groups + i * sizeof(VkDispatchIndirectCommand),
         cs->info.cs.local_size);
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDispatchBase(VkCommandBuffer commandBuffer, uint32_t baseGroupX,
                   uint32_t baseGroupY, uint32_t baseGroupZ,
                   uint32_t groupCountX, uint32_t groupCountY,
                   uint32_t groupCountZ)
{
   /* Metal validation dislikes empty disptaches */
   if (groupCountX * groupCountY * groupCountZ == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (!kk_finish_dispatch_pipeline(cmd))
      return;

   struct kk_descriptor_state *desc = &cmd->state.cs.descriptors;
   desc->root_dirty |= desc->root.cs.base_group[0] != baseGroupX;
   desc->root_dirty |= desc->root.cs.base_group[1] != baseGroupY;
   desc->root_dirty |= desc->root.cs.base_group[2] != baseGroupZ;
   desc->root.cs.base_group[0] = baseGroupX;
   desc->root.cs.base_group[1] = baseGroupY;
   desc->root.cs.base_group[2] = baseGroupZ;

   struct kk_shader *cs = cmd->state.shaders[MESA_SHADER_COMPUTE];
   struct mtl_size local_size = cs->info.cs.local_size;

   if (cmd->state.cond_render.enabled) {
      /* Convert to indirect for predication */
      VkDispatchIndirectCommand indirect = {
         .x = groupCountX,
         .y = groupCountY,
         .z = groupCountZ,
      };
      struct kk_ptr patched =
         kk_pool_upload(cmd, &indirect, sizeof(indirect), 4u);
      if (unlikely(patched.gpu == 0)) {
         return;
      }

      kk_predicate_compute(cmd, patched.gpu, patched.gpu);
      kk_stats_dispatch(cmd, patched.gpu, sizeof(indirect), 1u, local_size);
      kk_dispatch_groups_indirect(cmd, patched.gpu, cs);
   } else {
      const struct mtl_size groups = {
         .x = groupCountX,
         .y = groupCountY,
         .z = groupCountZ,
      };

      cmd->state.stats.pending[KK_STAT_CS_INVOCATIONS] +=
         groups.x * groups.y * groups.z * local_size.x * local_size.y *
         local_size.z;

      kk_flush_compute_state(cmd);
      kk_dispatch_groups(cmd, groups, cs);
   }

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDispatchIndirect2KHR(VkCommandBuffer commandBuffer,
                           const VkDispatchIndirect2InfoKHR *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (!kk_finish_dispatch_pipeline(cmd))
      return;

   struct kk_descriptor_state *desc = &cmd->state.cs.descriptors;
   desc->root_dirty |= desc->root.cs.base_group[0] != 0;
   desc->root_dirty |= desc->root.cs.base_group[1] != 0;
   desc->root_dirty |= desc->root.cs.base_group[2] != 0;
   desc->root.cs.base_group[0] = 0;
   desc->root.cs.base_group[1] = 0;
   desc->root.cs.base_group[2] = 0;

   struct kk_shader *cs = cmd->state.shaders[MESA_SHADER_COMPUTE];
   struct mtl_size local_size = cs->info.cs.local_size;

   if (cmd->state.cond_render.enabled) {
      struct kk_ptr patched =
         kk_pool_alloc(cmd, sizeof(VkDispatchIndirectCommand), 4u);
      if (unlikely(patched.gpu == 0)) {
         return;
      }

      kk_predicate_compute(cmd, patched.gpu, pInfo->addressRange.address);
      kk_stats_dispatch(cmd, patched.gpu, sizeof(VkDispatchIndirectCommand),
                        1u, local_size);
      kk_dispatch_groups_indirect(cmd, patched.gpu, cs);
   } else {
      kk_stats_dispatch(cmd, pInfo->addressRange.address,
                        sizeof(VkDispatchIndirectCommand), 1u, local_size);
      kk_dispatch_groups_indirect(cmd, pInfo->addressRange.address, cs);
   }

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);
}

void
kk_cmd_dispatch_generated(struct kk_cmd_buffer *cmd,
                          const struct kk_indirect_commands_layout *layout,
                          const VkGeneratedCommandsInfoEXT *info)
{
   struct kk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct libkk_dgc_params params;
   struct kk_dgc_buffers bufs;

   if (!kk_finish_dispatch_pipeline(cmd) ||
       !kk_dgc_prepare(cmd, layout, info, &params, &bufs))
      return;

   for (uint32_t i = 0; i < 3; i++) {
      desc->root_dirty |= desc->root.cs.base_group[i] != 0;
      desc->root.cs.base_group[i] = 0;
   }

   kk_flush_compute_state(cmd);
   params.template_root = desc->root.addr;
   kk_dgc_process(cmd, &params);

   struct kk_shader *cs = cmd->state.shaders[MESA_SHADER_COMPUTE];
   struct mtl_size local_size = cs->info.cs.local_size;
   kk_stats_dispatch(cmd, bufs.cmds, bufs.cmd_stride_B, info->maxSequenceCount,
                     local_size);
   kk_flush_compute_state(cmd);
   mtl_compute_encoder *encoder = cs_get_compute(cmd);

   for (uint32_t i = 0; i < info->maxSequenceCount; i++) {
      if (bufs.roots)
         kk_cmd_bind_root_to_argument_table(
            cmd, bufs.roots + (uint64_t)i * bufs.root_stride_B);
      mtl_dispatch_threadgroups_with_indirect_buffer(
         encoder, bufs.cmds + (uint64_t)i * bufs.cmd_stride_B, local_size);
   }

   if (desc->root.addr)
      kk_cmd_bind_root_to_argument_table(cmd, desc->root.addr);
}
