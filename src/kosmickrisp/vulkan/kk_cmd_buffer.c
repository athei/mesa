/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_cmd_buffer.h"

#include <stdlib.h>

#include "kk_buffer.h"
#include "kk_cmd_pool.h"
#include "kk_descriptor_set_layout.h"
#include "kk_entrypoints.h"
#include "kk_format.h"
#include "kk_icb.h"
#include "kk_image_view.h"
#include "kk_instance.h"
#include "kk_physical_device.h"
#include "kk_query_pool.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_command_buffer.h"
#include "kosmickrisp/bridge/mtl_device.h"
#include "kosmickrisp/bridge/mtl_encoder.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_format.h"
#include "vk_pipeline_layout.h"

static void
kk_descriptor_state_fini(struct kk_cmd_buffer *cmd,
                         struct kk_descriptor_state *desc)
{
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   for (unsigned i = 0; i < KK_MAX_SETS; i++) {
      vk_free(&pool->vk.alloc, desc->push[i]);
      desc->push[i] = NULL;
   }
}

static void
kk_cmd_release_resources(struct kk_device *dev, struct kk_cmd_buffer *cmd)
{
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   kk_cmd_release_dynamic_ds_state(cmd);
   kk_descriptor_state_fini(cmd, &cmd->state.gfx.descriptors);
   kk_descriptor_state_fini(cmd, &cmd->state.cs.descriptors);

   kk_cmd_pool_free_bo_list(pool, &cmd->uploader.bos);

   util_dynarray_foreach(&cmd->textures, mtl_texture *, texture) {
      mtl_release(*texture);
   }
   util_dynarray_clear(&cmd->textures);

   /* Release all BOs used as descriptor buffers for submissions */
   util_dynarray_foreach(&cmd->large_bos, struct kk_bo *, bo) {
      kk_destroy_bo(dev, *bo);
   }
   util_dynarray_clear(&cmd->large_bos);
   util_dynarray_clear(&cmd->post_render_writes);
   util_dynarray_clear(&cmd->post_render_stats);
   util_dynarray_clear(&cmd->pending_query_copies);
   util_dynarray_clear(&cmd->ts_resolves);
   util_dynarray_clear(&cmd->ts_fills);
   util_dynarray_clear(&cmd->ts_stage_map);
   util_dynarray_clear(&cmd->barrier.targets);
   cmd->ts_shared.heap = NULL;
   cmd->ts_written = false;
   cmd->query_barrier.op = KK_QUERY_OP_NONE;
   cmd->query_barrier.synced_stages = 0u;
   cmd->query_barrier.post_stages = 0u;
   kk_timestamp_entries_release(dev, &cmd->ts_entries);
   kk_icbs_release(dev, &cmd->icbs);

   util_dynarray_foreach(&cmd->metal.done_bufs, mtl_command_buffer *, cb) {
      kk_cmd_pool_return_cmd_buf(pool, *cb);
   }
   util_dynarray_clear(&cmd->metal.done_bufs);
   cmd->metal.cmd_buf_used = false;
   cmd->metal.cmd_buf_passes = 0u;
   cmd->metal.cmd_buf_debug_depth = 0u;
   cmd->metal.pre_render_active = false;
}

/* Ends Metal command buffer recording and returns allocator to pool for reuse */
static void
end_recording(struct kk_cmd_buffer *cmd, bool flush_ts_resolves)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   if (cmd->vk.state != MESA_VK_COMMAND_BUFFER_STATE_RECORDING)
      return;

   /* Add a barrier for all dependency chain stages for which we haven't seen
    * actual work because we can only track within the command buffer. */
   enum mtl_stages chained_stages_after = 0u;
   for (uint i = 0u; i < ARRAY_SIZE(cmd->barrier.chained_stages); i++) {
      if (!cmd->barrier.chained_stages[i])
         continue;

      chained_stages_after |= cmd->barrier.chained_stages[i];
   }

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   if ((chained_stages_after & enabled_stages) != 0u) {
      if (cmd->metal.compute != NULL) {
         mtl_barrier_after_stages(cmd->metal.compute, chained_stages_after,
                                  enabled_stages,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      } else if (cmd->metal.render != NULL) {
         mtl_barrier_after_stages(cmd->metal.render, chained_stages_after,
                                  enabled_stages,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      } else {
         cmd->barrier.pending.after |= chained_stages_after;
         cmd->barrier.pending.before |= enabled_stages;
      }
   }

   /* A barrier that no encoder has followed is still pending, and the command
    * buffers after this one have to wait for it too. That includes barriers
    * from a stage to itself, which are in no dependency chain. Start a new
    * compute encoder, which flushes it. */
   if ((cmd->barrier.pending.after & enabled_stages) != 0u &&
       (cmd->barrier.pending.before & enabled_stages) != 0u)
      cs_get_compute(cmd);

   cs_end(cmd);
   /* Timestamp resolves are encoded only from vkEndCommandBuffer, after the
    * last encoder; a reset or freed command buffer drops them. */
   if (flush_ts_resolves)
      kk_cmd_flush_ts_resolves(cmd);
   mtl_end_command_buffer(cmd->metal.cmd_buf);
   kk_cmd_pool_return_allocator(kk_cmd_buffer_pool(cmd), cmd->metal.allocator);
   cmd->metal.allocator = NULL;
   if (cmd->metal.pre_render_allocator) {
      kk_cmd_pool_return_allocator(kk_cmd_buffer_pool(cmd),
                                   cmd->metal.pre_render_allocator);
      cmd->metal.pre_render_allocator = NULL;
   }
}

static void
kk_destroy_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer)
{
   struct kk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct kk_cmd_buffer, vk);
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   if (cmd->drawable)
      mtl_release(cmd->drawable);

   /* Ensure closed command buffer for safe returns to pool */
   end_recording(cmd, false);
   if (cmd->metal.cmd_buf)
      kk_cmd_pool_return_cmd_buf(pool, cmd->metal.cmd_buf);
   cmd->metal.cmd_buf = NULL;

   mtl_release(cmd->argument_table);
   if (cmd->metal.pre_render_arg_table)
      mtl_release(cmd->metal.pre_render_arg_table);

   vk_command_buffer_finish(&cmd->vk);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   kk_cmd_release_resources(dev, cmd);
   util_dynarray_fini(&cmd->metal.done_bufs);
   util_dynarray_fini(&cmd->large_bos);
   util_dynarray_fini(&cmd->textures);
   util_dynarray_fini(&cmd->post_render_writes);
   util_dynarray_fini(&cmd->post_render_stats);
   util_dynarray_fini(&cmd->pending_query_copies);
   util_dynarray_fini(&cmd->ts_resolves);
   util_dynarray_fini(&cmd->ts_fills);
   util_dynarray_fini(&cmd->ts_stage_map);
   util_dynarray_fini(&cmd->ts_entries);
   util_dynarray_fini(&cmd->icbs);
   util_dynarray_fini(&cmd->barrier.targets);

   vk_free(&pool->vk.alloc, cmd);
}

static VkResult
kk_create_cmd_buffer(struct vk_command_pool *vk_pool,
                     VkCommandBufferLevel level,
                     struct vk_command_buffer **cmd_buffer_out)
{
   struct kk_cmd_pool *pool = container_of(vk_pool, struct kk_cmd_pool, vk);
   struct kk_device *dev = kk_cmd_pool_device(pool);
   struct kk_cmd_buffer *cmd;
   VkResult result;

   cmd = vk_zalloc(&pool->vk.alloc, sizeof(*cmd), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (cmd == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = vk_command_buffer_init_with_params(
      &cmd->vk, &(struct vk_command_buffer_init_params){
                   .pool = &pool->vk,
                   .ops = &kk_cmd_buffer_ops,
                   .level = level,
                   .needs_cmd_queue = true,
                });
   if (result != VK_SUCCESS)
      goto alloc_fail;

   cmd->metal.done_bufs = UTIL_DYNARRAY_INIT;
   cmd->ts_resolves = UTIL_DYNARRAY_INIT;
   cmd->ts_fills = UTIL_DYNARRAY_INIT;
   cmd->ts_stage_map = UTIL_DYNARRAY_INIT;
   cmd->ts_entries = UTIL_DYNARRAY_INIT;
   cmd->icbs = UTIL_DYNARRAY_INIT;
   cmd->post_render_writes = UTIL_DYNARRAY_INIT;
   cmd->post_render_stats = UTIL_DYNARRAY_INIT;
   cmd->pending_query_copies = UTIL_DYNARRAY_INIT;
   cmd->barrier.targets = UTIL_DYNARRAY_INIT;

   {
      mtl_argument_table_descriptor *desc = mtl_new_argument_table_descriptor();
      /* Root at 0, samplers at 1 and per draw data at 2 */
      mtl_set_max_buffer_binding_count(desc, 3u);
      cmd->argument_table = mtl_new_argument_table(dev->mtl_handle, desc);
      mtl_set_address(cmd->argument_table, dev->samplers.table.bo->gpu, 1u);
      mtl_release(desc);
   }

   cmd->large_bos = UTIL_DYNARRAY_INIT;
   cmd->textures = UTIL_DYNARRAY_INIT;

   cmd->vk.dynamic_graphics_state.vi = &cmd->state.gfx._dynamic_vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &cmd->state.gfx._dynamic_sl;

   list_inithead(&cmd->uploader.bos);

   *cmd_buffer_out = &cmd->vk;

   return VK_SUCCESS;

alloc_fail:
   vk_free(&pool->vk.alloc, cmd);
   return result;
}

static void
kk_reset_cmd_buffer_internal(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   /* Ensure closed command buffer so we can start it again */
   end_recording(cmd, false);
   kk_cmd_release_resources(dev, cmd);

   cmd->uploader.bo = NULL;
   cmd->uploader.offset = 0;

   memset(&cmd->state, 0, sizeof(cmd->state));
   cmd->uses_heap = false;
   cmd->keep_heap = false;

   cmd->barrier.pending.after = 0u;
   cmd->barrier.pending.before = 0u;
   cmd->barrier.targets_known = false;
   memset(cmd->barrier.chained_stages, 0, sizeof(cmd->barrier.chained_stages));
   memset(cmd->barrier.needs_consumer_barrier, 0,
          sizeof(cmd->barrier.needs_consumer_barrier));
}

static void
kk_reset_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer,
                    UNUSED VkCommandBufferResetFlags flags)
{
   struct kk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct kk_cmd_buffer, vk);

   kk_reset_cmd_buffer_internal(cmd);
   vk_command_buffer_reset(&cmd->vk);
   cmd->submitted = false;
   cmd->one_time_submit = false;
   cmd->postponed = false;
}

const struct vk_command_buffer_ops kk_cmd_buffer_ops = {
   .create = kk_create_cmd_buffer,
   .reset = kk_reset_cmd_buffer,
   .destroy = kk_destroy_cmd_buffer,
};

VKAPI_ATTR VkResult VKAPI_CALL
kk_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                      const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   /* If this is the first time starting the command buffer allocate Metal
    * resources */
   if (cmd->metal.cmd_buf == NULL) {
      cmd->metal.cmd_buf = kk_cmd_pool_get_cmd_buf(pool);

      if (cmd->metal.cmd_buf == NULL)
         goto fail_cmd;

      if (cmd->vk.base.object_name)
         mtl_command_buffer_set_label(cmd->metal.cmd_buf,
                                      cmd->vk.base.object_name);
   }

   vk_command_buffer_begin(&cmd->vk, pBeginInfo);
   cmd->one_time_submit =
      pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
   cmd->loop_shaders.count = 0u;

   /* vk_command_buffer_begin will reset the command buffer meaning the
    * allocator may be returned to the pool. Request a new one. */
   if (cmd->metal.allocator == NULL) {
      cmd->metal.allocator = kk_cmd_pool_get_allocator(pool);

      if (cmd->metal.allocator == NULL)
         goto fail_allocator;
   }
   mtl_begin_command_buffer(cmd->metal.cmd_buf, cmd->metal.allocator);
   cmd->metal.cmd_buf_used = false;
   cmd->metal.cmd_buf_passes = 0u;
   cmd->metal.cmd_buf_debug_depth = 0u;
   cmd->metal.pre_render_active = false;

   return VK_SUCCESS;

fail_allocator:
   kk_cmd_pool_return_cmd_buf(kk_cmd_buffer_pool(cmd), cmd->metal.cmd_buf);
   cmd->metal.cmd_buf = NULL;
fail_cmd:
   return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (cmd->postponed) {
      struct kk_device *dev = kk_cmd_buffer_device(cmd);

      /* With an error, such as no memory for the queue, commands are missing
       * and the command buffer is invalid. */
      if (!vk_command_buffer_has_error(&cmd->vk))
         vk_cmd_queue_execute(&cmd->vk.cmd_queue, commandBuffer,
                              &dev->vk.dispatch_table);
      vk_cmd_queue_reset(&cmd->vk.cmd_queue);
      cmd->postponed = false;
   }

   end_recording(cmd, true);

   return vk_command_buffer_end(&cmd->vk);
}

bool
kk_cmd_bound_unfinished(const struct kk_cmd_buffer *cmd,
                        VkPipelineBindPoint bind_point)
{
   /* The vertex shader has the pipelines of all graphics stages */
   const struct kk_shader *shader =
      cmd->state.shaders[bind_point == VK_PIPELINE_BIND_POINT_COMPUTE
                            ? MESA_SHADER_COMPUTE
                            : MESA_SHADER_VERTEX];

   return shader && !kk_compile_job_is_done(&shader->compile);
}

void
kk_cmd_add_loop_shader(struct kk_cmd_buffer *cmd,
                       const struct kk_shader *shader)
{
   struct kk_loop_shaders *loops = &cmd->loop_shaders;
   const struct kk_shader_name *name = &shader->info.name;
   uint32_t i = loops->count;

   while (i > 0u && memcmp(&loops->names[i - 1u], name, sizeof(*name)))
      i--;
   if (i == 0u) {
      /* A new one takes the place of the oldest when the list is full. */
      i = loops->count < ARRAY_SIZE(loops->names) ? ++loops->count : 1u;
   }
   memmove(&loops->names[i - 1u], &loops->names[i],
           (loops->count - i) * sizeof(*name));
   loops->names[loops->count - 1u] = *name;
}

static void
kk_encoder_update_debug(struct kk_cmd_buffer *cmd, mtl_command_encoder *encoder)
{
   /* Since there are many Metal command buffers and encoders for each Vulkan
    * command buffer, we need to copy debug state from Vulkan to Metal when
    * new Metal objects are created. */
   if (cmd->vk.base.object_name)
      mtl_encoder_set_label(encoder, cmd->vk.base.object_name);

   util_dynarray_foreach(&cmd->vk.labels, VkDebugUtilsLabelEXT, label)
      mtl_encoder_push_debug_group(encoder, label->pLabelName);
}

static bool
kk_cmd_syncs_render_passes(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   return kk_physical_device_instance(pdev)->drirc.misc.sync_render_passes;
}

static struct kk_render_target
kk_render_target_of_view(const struct kk_image_view *iview)
{
   const struct kk_image *image =
      container_of(iview->vk.image, struct kk_image, vk);
   const struct kk_image_plane *plane =
      &image->planes[iview->planes[0].image_plane];

   /* The pages of a sparse image can be those of any other one, a drawable has
    * no address, and host memory can be imported at more than one. */
   if (image->sparse || !plane->mem || !plane->mem->bo->mtl_handle)
      return (struct kk_render_target){.end = UINT64_MAX};

   return (struct kk_render_target){
      .plane = plane,
      .start = plane->addr,
      .end = plane->addr + plane->layout.size_B,
      .level = iview->vk.base_mip_level,
      .base_layer = iview->vk.base_array_layer,
      .layer_count = iview->vk.layer_count,
   };
}

static bool
kk_render_targets_overlap(const struct kk_render_target *a,
                          const struct kk_render_target *b)
{
   if (a->plane && a->plane == b->plane)
      return a->level == b->level &&
             a->base_layer < b->base_layer + b->layer_count &&
             b->base_layer < a->base_layer + a->layer_count;

   return a->start < b->end && b->start < a->end;
}

/* An attachment and a resolve target for each color, depth and stencil. */
#define KK_MAX_RENDER_TARGETS (2u * (KK_MAX_RTS + 2u))

/* Every pass is compared with the whole list, so a pass that would make it
 * longer has a barrier, which empties it. */
#define KK_MAX_LISTED_RENDER_TARGETS 1024u

/* Returns how many targets the render state has, none outside a pass. */
static uint32_t
kk_get_render_targets(const struct kk_rendering_state *render,
                      struct kk_render_target targets[KK_MAX_RENDER_TARGETS])
{
   const struct kk_attachment *atts[KK_MAX_RTS + 2u];
   uint32_t att_count = 0u, count = 0u;

   for (uint32_t i = 0u; i < render->color_att_count; i++)
      atts[att_count++] = &render->color_att[i];
   atts[att_count++] = &render->depth_att;
   atts[att_count++] = &render->stencil_att;

   for (uint32_t i = 0u; i < att_count; i++) {
      if (atts[i]->iview)
         targets[count++] = kk_render_target_of_view(atts[i]->iview);
      if (atts[i]->resolve_iview)
         targets[count++] = kk_render_target_of_view(atts[i]->resolve_iview);
   }
   return count;
}

static void
kk_cmd_list_render_targets(struct kk_cmd_buffer *cmd,
                           const struct kk_render_target *targets,
                           uint32_t count)
{
   if (count == 0u)
      return;

   void *listed = util_dynarray_grow(&cmd->barrier.targets,
                                     struct kk_render_target, count);
   if (likely(listed))
      memcpy(listed, targets, count * sizeof(*targets));
   else
      cmd->barrier.targets_known = false;
}

/* Later render passes wait for all the earlier ones from here on. A pass that
 * is open can go on in another encoder, so its targets stay. */
static void
kk_cmd_render_passes_synced(struct kk_cmd_buffer *cmd)
{
   if (!kk_cmd_syncs_render_passes(cmd))
      return;

   struct kk_render_target targets[KK_MAX_RENDER_TARGETS];
   uint32_t count = kk_get_render_targets(&cmd->state.gfx.render, targets);

   util_dynarray_clear(&cmd->barrier.targets);
   cmd->barrier.targets_known = true;
   kk_cmd_list_render_targets(cmd, targets, count);
}

void
kk_cmd_order_render_pass(struct kk_cmd_buffer *cmd)
{
   if (!kk_cmd_syncs_render_passes(cmd))
      return;

   struct kk_render_target targets[KK_MAX_RENDER_TARGETS];
   uint32_t count = kk_get_render_targets(&cmd->state.gfx.render, targets);
   if (count == 0u)
      return;

   uint32_t listed = util_dynarray_num_elements(&cmd->barrier.targets,
                                                struct kk_render_target);
   bool wait = !cmd->barrier.targets_known ||
               listed + count > KK_MAX_LISTED_RENDER_TARGETS;
   util_dynarray_foreach(&cmd->barrier.targets, struct kk_render_target, t) {
      for (uint32_t i = 0u; i < count && !wait; i++)
         wait = kk_render_targets_overlap(&targets[i], t);
      if (wait)
         break;
   }

   /* The barrier lists the targets, now or when the encoder starts. */
   if (wait)
      kk_cmd_barrier(cmd, MTL_STAGE_FRAGMENT, MTL_STAGE_FRAGMENT);
   else
      kk_cmd_list_render_targets(cmd, targets, count);
}

static void
kk_cmd_flush_pending_barriers(struct kk_cmd_buffer *cmd,
                              mtl_command_encoder *encoder)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   enum mtl_stages enabled_stages = kk_enabled_stages(dev);

   cmd->barrier.pending.after &= enabled_stages;
   cmd->barrier.pending.before &= enabled_stages;

   if (cmd->barrier.pending.before != 0u && cmd->barrier.pending.after != 0u) {
      mtl_barrier_after_queue_stages(encoder, cmd->barrier.pending.after,
                                     cmd->barrier.pending.before,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      u_foreach_bit(i, (uint32_t)cmd->barrier.pending.before) {
         /* We won't need consumer barriers for these stages in the future. */
         enum mtl_stages stage = (enum mtl_stages)(1u << i);
         uint index = mtl_stage_to_index(stage);
         cmd->barrier.needs_consumer_barrier[index] &=
            ~cmd->barrier.pending.after;
      }

      if (cmd->barrier.pending.after & cmd->barrier.pending.before &
          MTL_STAGE_FRAGMENT)
         kk_cmd_render_passes_synced(cmd);
   }

   cmd->barrier.pending.before = 0u;
   cmd->barrier.pending.after = 0u;
}

/* Ends the run of timestamps that share a sample (kk_CmdWriteTimestamp2):
 * the encoder that starts may do work that the next timestamp has to come
 * after. The reports after the first of the run take its value when the
 * timestamps are flushed (kk_cmd_flush_ts_resolves). */
static void
kk_ts_run_end(struct kk_cmd_buffer *cmd)
{
   if (cmd->ts_shared.heap && cmd->ts_shared.count > 1u) {
      struct kk_ts_fill fill = {
         .src_addr = cmd->ts_shared.first_addr,
         .dst_addr = cmd->ts_shared.first_addr + sizeof(uint64_t),
         .count = cmd->ts_shared.count - 1u,
      };
      util_dynarray_append(&cmd->ts_fills, fill);
   }
   cmd->ts_shared.heap = NULL;
}

/* The render encoders a Metal command buffer gets at most. Metal does not run
 * one that has too many: on an M5 Max 36864 fail right after the commit with
 * MTL_COMMAND_QUEUE_ERROR_TIMEOUT, and 36352 run, with one draw each or eight.
 * Compute encoders take room as well, but less: 65536 run. The limit is not one
 * of the commit, which can have more in several command buffers. */
#define KK_MAX_CMD_BUF_PASSES 4096u

void
cs_start_render(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *state = &cmd->state.gfx;
   uint32_t view_mask = state->render.view_mask;
   assert(state->render_pass_descriptor);

   /* Ensure no other active encoder, aka compute */
   cs_end(cmd);

   /* Start the render encoder in a new Metal command buffer when this one is
    * full, or so that a pre-render command buffer can run right before it. The
    * latter only once the command buffer has asked for one: each split costs an
    * end and a begin and grows the commit. */
   if (cmd->metal.cmd_buf_used &&
       (cmd->wants_pre_render ||
        cmd->metal.cmd_buf_passes >= KK_MAX_CMD_BUF_PASSES)) {
      struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);
      mtl_command_buffer *next_cb = kk_cmd_pool_get_cmd_buf(pool);
      if (likely(next_cb)) {
         for (uint32_t i = 0; i < cmd->metal.cmd_buf_debug_depth; i++)
            mtl_command_buffer_pop_debug_group(cmd->metal.cmd_buf);
         mtl_end_command_buffer(cmd->metal.cmd_buf);
         util_dynarray_append(&cmd->metal.done_bufs, cmd->metal.cmd_buf);
         cmd->metal.cmd_buf = next_cb;
         mtl_begin_command_buffer(cmd->metal.cmd_buf, cmd->metal.allocator);
         if (cmd->vk.base.object_name)
            mtl_command_buffer_set_label(cmd->metal.cmd_buf,
                                         cmd->vk.base.object_name);
         if (cmd->drawable)
            mtl_command_buffer_use_drawable_residency(cmd->metal.cmd_buf,
                                                      cmd->drawable);
         if (cmd->metal.cmd_buf_debug_depth > 0u) {
            cmd->metal.cmd_buf_debug_depth = 0u;
            util_dynarray_foreach(&cmd->vk.labels, VkDebugUtilsLabelEXT,
                                  label) {
               mtl_command_buffer_push_debug_group(cmd->metal.cmd_buf,
                                                   label->pLabelName);
               cmd->metal.cmd_buf_debug_depth++;
            }
         }
         cmd->metal.cmd_buf_used = false;
         cmd->metal.cmd_buf_passes = 0u;
      }
   }
   cmd->metal.cmd_buf_passes++;

   cmd->metal.render = mtl_new_render_command_encoder_with_descriptor(
      cmd->metal.cmd_buf, state->render_pass_descriptor);
   cmd->metal.render_cb_fresh = !cmd->metal.cmd_buf_used;
   cmd->metal.render_heap_read = false;
   cmd->metal.render_viewports = 1u;
   cmd->metal.render_scissors = 0u;
   cmd->metal.pre_render_heap_B = 0u;
   cmd->metal.cmd_buf_used = true;
   kk_ts_run_end(cmd);

   kk_cmd_flush_pending_barriers(cmd, cmd->metal.render);
   kk_encoder_update_debug(cmd, cmd->metal.render);
   /* Starting a new render pass means we already flushed and no barrier is
    * needed. */
   state->render.write_available = false;
   state->render.ds_write_available = false;
   state->render.storage_write_available = false;
   state->render.seen_barrier = false;

   uint32_t layer_ids[KK_MAX_MULTIVIEW_VIEW_COUNT] = {};
   uint32_t count = 0u;
   u_foreach_bit(id, view_mask)
      layer_ids[count++] = id;
   if (view_mask == 0u) {
      layer_ids[count++] = 0;
   }
   mtl_set_vertex_amplification_count(cmd->metal.render, layer_ids, count);

   /* Argument table won't ever change */
   mtl_render_set_argument_table(
      cmd->metal.render, cmd->argument_table,
      MTL_RENDER_STAGE_VERTEX | MTL_RENDER_STAGE_FRAGMENT);

   kk_cmd_buffer_dirty_all_gfx(cmd);
}

mtl_render_encoder *
cs_get_render(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;

   if (gfx->need_to_start_render_pass) {
      gfx->render.samples = gfx->pipeline_sample_count;
      mtl_render_pass_descriptor_set_default_raster_sample_count(
         cmd->state.gfx.render_pass_descriptor, gfx->render.samples);
      gfx->need_to_start_render_pass = false;
      cs_start_render(cmd);
   }

   assert(cmd->barrier.pending.after == 0u);
   assert(cmd->barrier.pending.before == 0u);

   return cmd->metal.render;
}

void
kk_cmd_flush_query_copies(struct kk_cmd_buffer *cmd)
{
   uint32_t copy_count = util_dynarray_num_elements(
      &cmd->pending_query_copies, struct libkk_copy_query_entry);
   if (copy_count == 0)
      return;

   cmd->query_barrier.encoding = true;
   if (copy_count == 1) {
      struct libkk_copy_query_entry *e = util_dynarray_element(
         &cmd->pending_query_copies, struct libkk_copy_query_entry, 0);
      struct libkk_copy_queries_args args = {
         .availability = e->availability,
         .results = e->results,
         .oq_index = e->oq_index,
         .dst_addr = e->dst_addr,
         .dst_stride = 0u,
         .first_query = e->query,
         .flags = e->flags,
         .reports_per_query = e->reports_per_query,
      };
      util_dynarray_clear(&cmd->pending_query_copies);
      libkk_copy_queries_struct(cmd, kk_grid_1d(1), false, args);
   } else {
      struct kk_ptr copies_gpu =
         kk_pool_upload(cmd, cmd->pending_query_copies.data,
                        copy_count * sizeof(struct libkk_copy_query_entry), 8u);
      util_dynarray_clear(&cmd->pending_query_copies);
      if (likely(copies_gpu.gpu)) {
         libkk_copy_queries_array(cmd, kk_grid_1d(copy_count), false,
                                  copies_gpu.gpu);
      }
   }
   cmd->query_barrier.encoding = false;
}

void
kk_cmd_flush_query_barrier(struct kk_cmd_buffer *cmd, bool ending_encoder)
{
   if (cmd->query_barrier.op == KK_QUERY_OP_NONE)
      return;

   kk_cmd_flush_query_copies(cmd);

   if (cmd->metal.compute && cmd->query_barrier.post_stages) {
      enum mtl_stages post_stages = cmd->query_barrier.post_stages;
      if (!ending_encoder && (post_stages & MTL_STAGES_ALL_COMPUTE_ENCODER)) {
         mtl_barrier_after_encoder_stages(
            cmd->metal.compute, MTL_STAGE_DISPATCH,
            post_stages & MTL_STAGES_ALL_COMPUTE_ENCODER,
            MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }
      mtl_barrier_after_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                               post_stages,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   cmd->query_barrier.op = KK_QUERY_OP_NONE;
   cmd->query_barrier.synced_stages = 0u;
   cmd->query_barrier.post_stages = 0u;
}

/* Makes cs_get_compute return the pre-render compute encoder of the render
 * encoder until kk_cmd_pre_render_end. Returns false, with nothing encoded,
 * when it cannot be created; the caller then takes the path that ends the
 * render encoder. */
bool
kk_cmd_pre_render_begin(struct kk_cmd_buffer *cmd)
{
   assert(cmd->metal.render != NULL && cmd->metal.render_cb_fresh);
   assert(!cmd->metal.pre_render_active);

   if (cmd->metal.pre_render_compute == NULL) {
      struct kk_device *dev = kk_cmd_buffer_device(cmd);
      struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

      if (cmd->metal.pre_render_allocator == NULL) {
         cmd->metal.pre_render_allocator = kk_cmd_pool_get_allocator(pool);
         if (unlikely(!cmd->metal.pre_render_allocator))
            return false;
      }

      if (cmd->metal.pre_render_arg_table == NULL) {
         mtl_argument_table_descriptor *desc =
            mtl_new_argument_table_descriptor();
         mtl_set_max_buffer_binding_count(desc, 3u);
         cmd->metal.pre_render_arg_table =
            mtl_new_argument_table(dev->mtl_handle, desc);
         mtl_release(desc);
         if (unlikely(!cmd->metal.pre_render_arg_table))
            return false;
         mtl_set_address(cmd->metal.pre_render_arg_table,
                         dev->samplers.table.bo->gpu, 1u);
      }

      mtl_command_buffer *cb = kk_cmd_pool_get_cmd_buf(pool);
      if (unlikely(!cb))
         return false;

      mtl_begin_command_buffer(cb, cmd->metal.pre_render_allocator);
      mtl_compute_encoder *enc = mtl_new_compute_command_encoder(cb);
      if (unlikely(!enc)) {
         mtl_end_command_buffer(cb);
         kk_cmd_pool_return_cmd_buf(pool, cb);
         return false;
      }

      mtl_compute_set_argument_table(enc, cmd->metal.pre_render_arg_table);
      /* The command buffer runs after all work committed before it: the
       * render encoder's command buffer starts with the render encoder
       * (render_cb_fresh), so that is all work recorded before it. */
      mtl_barrier_after_queue_stages(enc, kk_enabled_stages(dev),
                                     MTL_STAGE_DISPATCH,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      cmd->metal.pre_render_cb = cb;
      cmd->metal.pre_render_compute = enc;
   }

   cmd->metal.pre_render_active = true;
   return true;
}

void
kk_cmd_pre_render_end(struct kk_cmd_buffer *cmd)
{
   assert(cmd->metal.pre_render_active);
   cmd->metal.pre_render_active = false;
}

mtl_compute_encoder *
cs_get_compute_no_query_flush(struct kk_cmd_buffer *cmd)
{
   if (cmd->metal.pre_render_active)
      return cmd->metal.pre_render_compute;

   /* If we are inside render, we need to force a restart later */
   if (cmd->metal.render) {
      struct kk_device *dev = kk_cmd_buffer_device(cmd);
      /* The next render encoder of the pass loads the attachments this one
       * stores, through the same textures, which Device visibility covers.
       * An active occlusion query accumulates into the visibility result
       * buffer across the two encoders, and memory written through one
       * sparse alias is read through another only with ResourceAlias. */
      enum mtl_visibility_options visibility =
         cmd->state.gfx.occlusion.mode != MTL_VISIBILITY_RESULT_MODE_DISABLED ||
               p_atomic_read(&dev->sparse_alias_visibility)
            ? MTL_VISIBILITY_OPTION_RESOURCE_ALIAS
            : MTL_VISIBILITY_OPTION_DEVICE;
      kk_apply_attachment_store_ops(cmd, true);
      mtl_barrier_after_stages(cmd->metal.render, MTL_STAGE_FRAGMENT,
                               MTL_STAGE_FRAGMENT, visibility);
      cs_end(cmd);
      kk_cmd_buffer_dirty_all_gfx(cmd);
      cmd->state.gfx.need_to_start_render_pass = true;
   }

   if (cmd->metal.compute == NULL) {
      cmd->metal.compute = mtl_new_compute_command_encoder(cmd->metal.cmd_buf);
      cmd->metal.cmd_buf_used = true;
      kk_ts_run_end(cmd);
      mtl_compute_set_argument_table(cmd->metal.compute, cmd->argument_table);
      kk_encoder_update_debug(cmd, cmd->metal.compute);

      for (uint i = 0u; i < ARRAY_SIZE(cmd->barrier.needs_consumer_barrier);
           i++) {
         cmd->barrier.needs_consumer_barrier[i] = MTL_STAGE_ALL;
      }

      kk_cmd_flush_pending_barriers(cmd, cmd->metal.compute);
   }

   assert(cmd->barrier.pending.after == 0u);
   assert(cmd->barrier.pending.before == 0u);

   return cmd->metal.compute;
}

mtl_compute_encoder *
cs_get_compute(struct kk_cmd_buffer *cmd)
{
   if (cmd->metal.pre_render_active)
      return cmd->metal.pre_render_compute;

   kk_cmd_flush_query_barrier(cmd, false);
   return cs_get_compute_no_query_flush(cmd);
}

static void
end_encoder(struct kk_cmd_buffer *cmd, mtl_command_encoder *encoder)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   /* Resolving the counter heap is part of MTL_STAGE_BLIT, and the resolves
    * of the timestamps this encoder wrote come after it. They read the
    * counter heap and write the query pool BO, both the driver's own. */
   if (cmd->ts_written)
      mtl_barrier_after_stages(encoder, kk_enabled_stages(dev), MTL_STAGE_BLIT,
                               MTL_VISIBILITY_OPTION_DEVICE);
   cmd->ts_written = false;

   mtl_end_encoding(encoder);
   mtl_release(encoder);
}

static int
kk_ts_resolve_compare(const void *a, const void *b)
{
   const struct kk_ts_resolve *x = a, *y = b;
   if (x->heap != y->heap)
      return (uintptr_t)x->heap < (uintptr_t)y->heap ? -1 : 1;
   if (x->index != y->index)
      return x->index < y->index ? -1 : 1;
   if (x->dst_addr != y->dst_addr)
      return x->dst_addr < y->dst_addr ? -1 : 1;
   return 0;
}

/* Each counter-heap resolve runs as a separate encoder that Metal inserts into
 * the command buffer, and the GPU idles around each one. Pending resolves are
 * therefore kept until the command buffer ends, or until a query reset or copy
 * needs them, and runs of consecutive entries are merged into one resolve.
 *
 * Must be called with no encoder open, so that every timestamp write has passed
 * its encoder's end barrier.
 */
void
kk_cmd_flush_ts_resolves(struct kk_cmd_buffer *cmd)
{
   assert(!cmd->metal.render && !cmd->metal.compute);

   kk_ts_run_end(cmd);

   const unsigned count =
      util_dynarray_num_elements(&cmd->ts_resolves, struct kk_ts_resolve);
   if (!count && !util_dynarray_num_elements(&cmd->ts_fills, struct kk_ts_fill))
      return;

   struct kk_ts_resolve *r = cmd->ts_resolves.data;
   if (count)
      qsort(r, count, sizeof(*r), kk_ts_resolve_compare);

   /* A run of consecutive heap entries can be merged only if their reports are
    * contiguous too. Both a timestamp heap entry and a query report are one
    * uint64_t, and reports are laid out back to back.
    */
   for (unsigned i = 0; i < count;) {
      unsigned n = 1;
      while (i + n < count && r[i + n].heap == r[i].heap &&
             r[i + n].index == r[i].index + n &&
             r[i + n].dst_addr == r[i].dst_addr + n * sizeof(uint64_t))
         n++;
      mtl_command_resolve_counter_heap(cmd->metal.cmd_buf, r[i].heap,
                                       r[i].index, n, r[i].dst_addr);
      cmd->metal.cmd_buf_used = true;
      i += n;
   }

   util_dynarray_clear(&cmd->ts_resolves);

   /* The first report of each run of timestamps that share a sample holds
    * it now. One dispatch per run copies it into the others, after the
    * resolves; the readers wait for MTL_STAGE_DISPATCH (kk_query_stages). */
   if (!util_dynarray_num_elements(&cmd->ts_fills, struct kk_ts_fill))
      return;

   kk_cmd_barrier(cmd, MTL_STAGE_BLIT, MTL_STAGE_DISPATCH);
   util_dynarray_foreach(&cmd->ts_fills, struct kk_ts_fill, f) {
      libkk_fill_u64(cmd, kk_grid_1d(f->count), false, f->dst_addr,
                     f->src_addr);
   }
   util_dynarray_clear(&cmd->ts_fills);
   cs_end(cmd);
}

bool
kk_cmd_has_pending_ts_resolves(const struct kk_cmd_buffer *cmd)
{
   return util_dynarray_num_elements(&cmd->ts_resolves, struct kk_ts_resolve) ||
          util_dynarray_num_elements(&cmd->ts_fills, struct kk_ts_fill) ||
          (cmd->ts_shared.heap && cmd->ts_shared.count > 1u);
}

void
kk_cmd_barrier(struct kk_cmd_buffer *cmd, enum mtl_stages after_stages,
               enum mtl_stages before_stages)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   assert(cmd->metal.render == NULL);

   kk_cmd_flush_query_barrier(cmd, false);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   after_stages &= enabled_stages;
   before_stages &= enabled_stages;

   if (after_stages == 0u || before_stages == 0u)
      return;

   if (cmd->metal.compute) {
      enum mtl_stages used_stages = mtl_compute_used_stages(cmd->metal.compute);

      /* If we emit a producer barrier, we handle the stages of previous
       * encoders there. That way we can hopefully omit the consumer barrier
       * here more often. */
      enum mtl_stages consumer_before_stages =
         (used_stages & after_stages)
            ? (before_stages & MTL_STAGES_ALL_COMPUTE_ENCODER)
            : before_stages;
      enum mtl_stages producer_after_stages = (used_stages & after_stages)
                                                 ? after_stages
                                                 : (after_stages & used_stages);

      enum mtl_stages consumer_after_stages = 0u;
      u_foreach_bit(i, (uint32_t)consumer_before_stages) {
         /* Look for stage->stage combinations for which we haven't emitted a
          * consumer barrier in this encoder. */
         enum mtl_stages stage = (enum mtl_stages)(1u << i);
         uint index = mtl_stage_to_index(stage);
         consumer_after_stages |=
            after_stages & cmd->barrier.needs_consumer_barrier[index];
         cmd->barrier.needs_consumer_barrier[index] &= ~after_stages;
      }
      if (consumer_after_stages) {
         /* Make work from previous encoders available for commands in this
          * and subsequent encoders. */
         mtl_barrier_after_queue_stages(
            cmd->metal.compute, consumer_after_stages, consumer_before_stages,
            MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }

      if (producer_after_stages) {
         /* Make work from this and previous encoders available for subsequent
          * encoders. */
         mtl_barrier_after_stages(cmd->metal.compute, producer_after_stages,
                                  before_stages,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

         if (before_stages & MTL_STAGES_ALL_COMPUTE_ENCODER) {
            /* Make work from this encoder available for future commands in this
             * encoder. A write through one alias of sparse memory is only
             * visible through another with resource alias visibility, and a
             * read where a sparse image has no memory needs it to return
             * zeros after a write. */
            enum mtl_visibility_options visibility =
               p_atomic_read(&dev->sparse_alias_visibility)
                  ? MTL_VISIBILITY_OPTION_RESOURCE_ALIAS
                  : MTL_VISIBILITY_OPTION_DEVICE;
            mtl_barrier_after_encoder_stages(
               cmd->metal.compute, after_stages & used_stages,
               before_stages & MTL_STAGES_ALL_COMPUTE_ENCODER, visibility);
         }
      }

      if (after_stages & before_stages & MTL_STAGE_FRAGMENT)
         kk_cmd_render_passes_synced(cmd);
   } else {
      /* Don't start a compute encoder for the barrier, let the next encoder
       * flush it using a consumer barrier. */
      cmd->barrier.pending.before |= before_stages;
      cmd->barrier.pending.after |= after_stages;
   }
}

enum mtl_stages
kk_cmd_add_chained_barrier_stages(struct kk_cmd_buffer *cmd,
                                  enum mtl_stages after_stages,
                                  enum mtl_stages before_stages)
{
   /*
    * Vulkan execution dependency chains:
    * There's two pipeline barriers: STAGE A -> STAGE B + STAGE B -> STAGE C
    * STAGE C is guaranteed to wait for STAGE A even if there was never any work
    * that fits STAGE B.
    * Metal doesn't guarantee this and will just drop the barrier if there's no
    * work for a stage. So we need to work around that.
    */

   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   after_stages &= enabled_stages;
   before_stages &= enabled_stages;

   /* Collect all chained stages for the stages we need to wait for */
   enum mtl_stages chained_stages = 0u;
   u_foreach_bit(i, (uint32_t)after_stages) {
      enum mtl_stages stage = (enum mtl_stages)(1u << i);
      uint index = mtl_stage_to_index(stage);
      chained_stages |= cmd->barrier.chained_stages[index];
   }

   /* Add all chained stages to each of the stage we delay */
   u_foreach_bit(i, (uint32_t)before_stages) {
      enum mtl_stages stage = (enum mtl_stages)(1u << i);
      uint index = mtl_stage_to_index(stage);
      cmd->barrier.chained_stages[index] |=
         (after_stages | chained_stages) & ~stage;
   }
   return chained_stages;
}

/* The statistics kernels add to the counters without atomics, so each one
 * waits for the work before it, and the work after them in the encoder waits
 * for the last. Earlier encoders are waited for once.
 */
static void
kk_run_stats_ops(struct kk_cmd_buffer *cmd, const struct kk_stats_op *ops,
                 uint32_t count)
{
   if (count == 0)
      return;

   kk_cmd_barrier(cmd, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH);

   uint32_t i = 0;
   while (i < count) {
      const struct kk_stats_op *op = &ops[i];
      if (i > 0)
         mtl_barrier_after_encoder_stages(cs_get_compute(cmd),
                                          MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      if (!op->draws) {
         libkk_add_u64(cmd, kk_grid_1d(1), true, op->counter[0], op->value);
         i++;
         continue;
      }

      if (op->index_size_B) {
         libkk_stats_restart_draws(
            cmd, kk_grid_1d(1024), true, op->draws, op->stride_el, op->count,
            op->index_buffer, op->index_buffer_size_el, op->index_size_B,
            op->restart_index, op->prim, op->counter[0], op->counter[1],
            op->counter[2], op->counter[3], op->counter[4]);
         i++;
         continue;
      }

      uint32_t end = i, total = 0;
      while (end < count && ops[end].draws && !ops[end].index_size_B &&
             !memcmp(ops[end].counter, op->counter, sizeof(op->counter))) {
         total += ops[end].count;
         end++;
      }

      struct kk_ptr entries = kk_pool_alloc(
         cmd, MAX2(total, 1u) * sizeof(struct libkk_stats_draw), 8u);
      if (likely(entries.cpu) && total) {
         struct libkk_stats_draw *e = entries.cpu;
         for (uint32_t j = i; j < end; j++) {
            for (uint32_t k = 0; k < ops[j].count; k++) {
               *(e++) = (struct libkk_stats_draw){
                  .draw = ops[j].draws +
                          (uint64_t)k * ops[j].stride_el * sizeof(uint32_t),
                  .prim = ops[j].prim,
                  .patch_size = ops[j].patch_size,
               };
            }
         }

         libkk_stats_draws(cmd, kk_grid_1d(1024), true, entries.gpu, total,
                           op->counter[0], op->counter[1], op->counter[2],
                           op->counter[3], op->counter[4], op->counter[5]);
      }
      i = end;
   }

   mtl_barrier_after_encoder_stages(cs_get_compute(cmd), MTL_STAGE_DISPATCH,
                                    MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
}

void
kk_cmd_stats_op(struct kk_cmd_buffer *cmd, const struct kk_stats_op *op)
{
   if (cmd->metal.render)
      util_dynarray_append(&cmd->post_render_stats, *op);
   else
      kk_run_stats_ops(cmd, op, 1u);
}

static void
flush_post_render_writes(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   assert(cmd->metal.render == NULL);

   uint32_t stats_count = util_dynarray_num_elements(&cmd->post_render_stats,
                                                     struct kk_stats_op);
   if (!stats_count && !util_dynarray_num_elements(&cmd->post_render_writes,
                                                   struct libkk_imm_write))
      return;

   /* Set before the first kernel opens the compute encoder that flushes it. */
   cmd->barrier.pending.after |=
      MTL_STAGES_ALL_RENDER_ENCODER & kk_enabled_stages(dev);
   cmd->barrier.pending.before |= MTL_STAGE_DISPATCH;

   if (stats_count) {
      kk_run_stats_ops(cmd, cmd->post_render_stats.data, stats_count);
      util_dynarray_clear(&cmd->post_render_stats);
   }

   assert(cmd->metal.render == NULL);

   uint32_t write_count = util_dynarray_num_elements(&cmd->post_render_writes,
                                                     struct libkk_imm_write);
   if (write_count == 1) {
      struct libkk_imm_write *w = util_dynarray_element(
         &cmd->post_render_writes, struct libkk_imm_write, 0);
      libkk_write_u32(cmd, kk_grid_1d(1), true, (uint64_t)w->address, w->value);
   } else if (write_count > 1) {
      struct kk_ptr writes_gpu =
         kk_pool_upload(cmd, cmd->post_render_writes.data,
                        write_count * sizeof(struct libkk_imm_write), 8u);
      if (likely(writes_gpu.gpu)) {
         libkk_write_u32_array(cmd, kk_grid_1d(write_count), true,
                               writes_gpu.gpu);
      }
   }

   util_dynarray_clear(&cmd->post_render_writes);
}

void
cs_end(struct kk_cmd_buffer *cmd)
{
   assert(cmd);

   /* Render first as it may open a compute encoder for post render writes. */
   if (cmd->metal.render) {
      if (cmd->metal.pre_render_compute) {
         mtl_barrier_after_stages(cmd->metal.pre_render_compute,
                                  MTL_STAGE_DISPATCH,
                                  MTL_STAGE_VERTEX | MTL_STAGE_DISPATCH,
                                  MTL_VISIBILITY_OPTION_DEVICE);
         mtl_end_encoding(cmd->metal.pre_render_compute);
         mtl_release(cmd->metal.pre_render_compute);
         cmd->metal.pre_render_compute = NULL;
         mtl_end_command_buffer(cmd->metal.pre_render_cb);
         util_dynarray_append(&cmd->metal.done_bufs,
                              cmd->metal.pre_render_cb);
         cmd->metal.pre_render_cb = NULL;
         cmd->metal.pre_render_active = false;
      }

      end_encoder(cmd, cmd->metal.render);
      cmd->metal.render = NULL;

      /* The stage map is only valid for the current render encoder */
      util_dynarray_clear(&cmd->ts_stage_map);
      flush_post_render_writes(cmd);
   }

   if (cmd->metal.compute) {
      kk_cmd_flush_query_barrier(cmd, true);
      end_encoder(cmd, cmd->metal.compute);
      cmd->metal.compute = NULL;
   }
}

void
kk_cmd_bind_root_to_argument_table(struct kk_cmd_buffer *cmd, uint64_t addr)
{
   mtl_set_address(cmd->argument_table, addr, 0u);
   cmd->state.root_addr = addr;
}

/* Returns true if a render pass split is required. The main cases are:
 * - Texture write -> barrier -> attachment read
 * - Attachment write -> barrier -> texture read
 * - Depth/stencil write -> barrier -> depth/stencil read (Metal limitation)
 *
 * For color attachment write -> barrier -> color attachment read there is no
 * need to split the render pass.
 *
 * TODO_KOSMICKRISP Potential improvement would be to track where the
 * attachments lie in memory and check against the buffers/images provided in
 * the barrier to avoid splitting a render pass that will never overlap the
 * attachment memory. Meaning there was no write to the attachment and therefore
 * no split is needed.
 */
static bool
kk_barrier_requires_encoder_split(struct kk_cmd_buffer *cmd,
                                  const VkDependencyInfo *dep)
{
   const VkAccessFlags2 texture_read_access =
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
   const VkAccessFlags2 any_write_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 ds_write_access =
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 storage_write_access =
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   struct kk_rendering_state *render = &cmd->state.gfx.render;
   const bool has_ds =
      render->depth_att.iview != NULL || render->stencil_att.iview != NULL;

   VkAccessFlags2 src = 0, dst = 0;
   for (uint32_t i = 0; i < dep->memoryBarrierCount; i++) {
      src |= dep->pMemoryBarriers[i].srcAccessMask;
      dst |= dep->pMemoryBarriers[i].dstAccessMask;
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; i++) {
      src |= dep->pBufferMemoryBarriers[i].srcAccessMask;
      dst |= dep->pBufferMemoryBarriers[i].dstAccessMask;
   }
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; i++) {
      src |= dep->pImageMemoryBarriers[i].srcAccessMask;
      dst |= dep->pImageMemoryBarriers[i].dstAccessMask;
   }

   if (src & any_write_access)
      render->write_available = true;
   if (has_ds && (src & ds_write_access))
      render->ds_write_available = true;
   if (src & storage_write_access)
      render->storage_write_available = true;

   if (render->write_available && (dst & texture_read_access))
      return true;

   return (render->ds_write_available || render->storage_write_available) &&
          (dst & VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                       const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   enum mtl_stages after_stages = 0u;
   enum mtl_stages before_stages = 0u;
   vk_dependency_info_to_mtl(pDependencyInfo, &after_stages, &before_stages,
                             dev->vk.enabled_features.conditionalRendering);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   after_stages &= enabled_stages;
   before_stages &= enabled_stages;

   after_stages |=
      kk_cmd_add_chained_barrier_stages(cmd, after_stages, before_stages);

   /* TODO_KOSMICKRISP Lighten barriers according to the actual requested
    * barrier. To take advantage of this we need to remove the chaining of
    * encoders. */
   if (cmd->metal.render) {
      after_stages &= MTL_STAGES_ALL_RENDER_ENCODER;
      before_stages &= MTL_STAGES_ALL_RENDER_ENCODER;

      /* Multisample attachments require render pass split always. Then based on
       * the barrier and if we are using depth/stencil or not, we may have to
       * break the render pass. See comment in kk_barrier_requires_encoder_split
       */
      if (cmd->state.gfx.render.samples > 1 ||
          kk_barrier_requires_encoder_split(cmd, pDependencyInfo)) {
         kk_apply_attachment_store_ops(cmd, true);
         mtl_barrier_after_stages(cmd->metal.render,
                                  after_stages | MTL_STAGE_FRAGMENT,
                                  before_stages | MTL_STAGE_FRAGMENT,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         cs_end(cmd);
         cs_start_render(cmd);
      } else {
         cmd->state.gfx.render.seen_barrier = true;
         /* Metal doesn't require a barrier for framebuffer fetch.
          * So if the barrier was just for that, we can drop it.
          * Metal allows only the pre-raster stages for `afterStages` in
          * an intra-render-encoder barrier. */
         after_stages &= MTL_STAGE_VERTEX | MTL_STAGE_OBJECTS | MTL_STAGE_MESH;
         if (after_stages != 0u) {
            /* Barriers in Vulkan render passes only support stages related to
             * render passes. So we can just use the intra-encoder barrier here.
             */
            mtl_barrier_after_encoder_stages(
               cmd->metal.render, after_stages, before_stages,
               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         }
      }
   } else {
      kk_cmd_barrier(cmd, after_stages, before_stages);
   }
}

static void
kk_bind_descriptor_sets(struct kk_descriptor_state *desc,
                        const VkBindDescriptorSetsInfoKHR *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   /* From the Vulkan 1.3.275 spec:
    *
    *    "When binding a descriptor set (see Descriptor Set Binding) to
    *    set number N...
    *
    *    If, additionally, the previously bound descriptor set for set
    *    N was bound using a pipeline layout not compatible for set N,
    *    then all bindings in sets numbered greater than N are
    *    disturbed."
    *
    * This means that, if some earlier set gets bound in such a way that
    * it changes set_dynamic_buffer_start[s], this binding is implicitly
    * invalidated.
    */
   uint8_t dyn_buffer_start =
      pipeline_layout->dynamic_descriptor_offset[info->firstSet];

   uint32_t next_dyn_offset = 0;
   for (uint32_t i = 0; i < info->descriptorSetCount; ++i) {
      unsigned s = i + info->firstSet;
      VK_FROM_HANDLE(kk_descriptor_set, set, info->pDescriptorSets[i]);

      if (desc->sets[s] != set) {
         if (set != NULL) {
            desc->root.sets[s] = set->addr;
            desc->set_sizes[s] = set->size;
         } else {
            desc->root.sets[s] = 0;
            desc->set_sizes[s] = 0;
         }
         desc->sets[s] = set;

         /* Binding descriptors invalidates push descriptors */
         desc->push_dirty &= ~BITFIELD_BIT(s);
      }

      if (pipeline_layout->set_layouts[s] != NULL) {
         const struct kk_descriptor_set_layout *set_layout =
            vk_to_kk_descriptor_set_layout(pipeline_layout->set_layouts[s]);

         if (set != NULL && set_layout->vk.dynamic_descriptor_count > 0) {
            for (uint32_t j = 0; j < set_layout->vk.dynamic_descriptor_count;
                 j++) {
               struct kk_buffer_address addr = set->dynamic_buffers[j];
               uint64_t offset = info->pDynamicOffsets[next_dyn_offset + j];
               if (addr.residency) {
                  addr.residency +=
                     ((addr.base_addr % KK_SPARSE_PAGE_SIZE) + offset) /
                     KK_SPARSE_PAGE_SIZE;
               }
               addr.base_addr += offset;
               desc->root.dynamic_buffers[dyn_buffer_start + j] = addr;
            }
            next_dyn_offset += set->layout->vk.dynamic_descriptor_count;
         }

         dyn_buffer_start += set_layout->vk.dynamic_descriptor_count;
      } else {
         assert(set == NULL);
      }
   }
   assert(dyn_buffer_start <= KK_MAX_DYNAMIC_BUFFERS);
   assert(next_dyn_offset <= info->dynamicOffsetCount);

   desc->root_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBindDescriptorSets2KHR(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) {
      kk_bind_descriptor_sets(&cmd->state.gfx.descriptors,
                              pBindDescriptorSetsInfo);
   }

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      kk_bind_descriptor_sets(&cmd->state.cs.descriptors,
                              pBindDescriptorSetsInfo);
   }
}

static struct kk_push_descriptor_set *
kk_cmd_push_descriptors(struct kk_cmd_buffer *cmd,
                        struct kk_descriptor_state *desc,
                        struct kk_descriptor_set_layout *set_layout,
                        uint32_t set)
{
   assert(set < KK_MAX_SETS);
   if (unlikely(desc->push[set] == NULL)) {
      size_t size = sizeof(*desc->push[set]);
      desc->push[set] = vk_zalloc(&cmd->vk.pool->alloc, size, 8,
                                  VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (unlikely(desc->push[set] == NULL)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return NULL;
      }
   }

   /* Pushing descriptors replaces whatever sets are bound */
   desc->push[set]->layout = set_layout;
   desc->sets[set] = NULL;
   desc->push_dirty |= BITFIELD_BIT(set);

   return desc->push[set];
}

static void
kk_push_descriptor_set(struct kk_cmd_buffer *cmd,
                       struct kk_descriptor_state *desc,
                       const VkPushDescriptorSetInfoKHR *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   struct kk_descriptor_set_layout *set_layout =
      vk_to_kk_descriptor_set_layout(pipeline_layout->set_layouts[info->set]);

   struct kk_push_descriptor_set *push_set =
      kk_cmd_push_descriptors(cmd, desc, set_layout, info->set);
   if (unlikely(push_set == NULL))
      return;

   kk_push_descriptor_set_update(push_set, info->descriptorWriteCount,
                                 info->pDescriptorWrites);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPushDescriptorSet2KHR(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) {
      kk_push_descriptor_set(cmd, &cmd->state.gfx.descriptors,
                             pPushDescriptorSetInfo);
   }

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      kk_push_descriptor_set(cmd, &cmd->state.cs.descriptors,
                             pPushDescriptorSetInfo);
   }
}

static void
kk_push_constants(UNUSED struct kk_cmd_buffer *cmd,
                  struct kk_descriptor_state *desc,
                  const VkPushConstantsInfoKHR *info)
{
   memcpy(desc->root.push + info->offset, info->pValues, info->size);
   desc->root_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPushConstants2KHR(VkCommandBuffer commandBuffer,
                        const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS)
      kk_push_constants(cmd, &cmd->state.gfx.descriptors, pPushConstantsInfo);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      kk_push_constants(cmd, &cmd->state.cs.descriptors, pPushConstantsInfo);
}

void
kk_cmd_release_dynamic_ds_state(struct kk_cmd_buffer *cmd)
{
   if (cmd->state.gfx.is_depth_stencil_dynamic &&
       cmd->state.gfx.depth_stencil_state)
      mtl_release(cmd->state.gfx.depth_stencil_state);
   cmd->state.gfx.depth_stencil_state = NULL;
}

static VkResult
kk_cmd_buffer_alloc_bo(struct kk_cmd_buffer *cmd, struct kk_cmd_bo **bo_out)
{
   VkResult result = kk_cmd_pool_alloc_bo(kk_cmd_buffer_pool(cmd), bo_out);
   if (result != VK_SUCCESS)
      return result;

   list_addtail(&(*bo_out)->link, &cmd->uploader.bos);
   return VK_SUCCESS;
}

struct kk_ptr
kk_pool_alloc(struct kk_cmd_buffer *cmd, uint32_t size_B, uint32_t alignment_B)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_uploader *uploader = &cmd->uploader;

   /* Specially handle large allocations owned by the command buffer, e.g. used
    * for statically allocated vertex output buffers with geometry shaders.
    */
   if (size_B > KK_CMD_BO_SIZE) {
      struct kk_bo *buffer = NULL;
      const VkResult result =
         kk_alloc_bo(dev, &cmd->vk.base, size_B, alignment_B, &buffer);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return (struct kk_ptr){0};
      }
      util_dynarray_append(&cmd->large_bos, buffer);

      return (struct kk_ptr){
         .gpu = buffer->gpu,
         .cpu = buffer->cpu,

         .buffer = buffer->map,
         .offset = 0u,
      };
   }

   assert(size_B <= KK_CMD_BO_SIZE);
   assert(alignment_B > 0);

   const uint32_t offset = align(uploader->offset, alignment_B);

   assert(offset <= KK_CMD_BO_SIZE);
   if (uploader->bo != NULL && size_B <= KK_CMD_BO_SIZE - offset) {
      uploader->offset = offset + size_B;

      return (struct kk_ptr){
         .gpu = uploader->bo->gpu + offset,
         .cpu = uploader->bo->cpu + offset,

         .buffer = uploader->bo->map,
         .offset = offset,
      };
   }

   struct kk_cmd_bo *bo;
   const VkResult result = kk_cmd_buffer_alloc_bo(cmd, &bo);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return (struct kk_ptr){0};
   }

   /* Pick whichever of the current upload BO and the new BO will have more
    * room left to be the BO for the next upload.  If our upload size is
    * bigger than the old offset, we're better off burning the whole new
    * upload BO on this one allocation and continuing on the current upload
    * BO.
    */
   if (uploader->bo == NULL || size_B < uploader->offset) {
      uploader->bo = bo->bo;
      uploader->offset = size_B;
   }

   return (struct kk_ptr){
      .gpu = bo->bo->gpu,
      .cpu = bo->bo->cpu,

      .buffer = bo->bo->map,
      .offset = 0u,
   };
}

struct kk_ptr
kk_pool_upload(struct kk_cmd_buffer *cmd, const void *data, uint32_t size,
               uint32_t alignment)
{
   struct kk_ptr T = kk_pool_alloc(cmd, size, alignment);
   if (unlikely(T.cpu == NULL))
      return (struct kk_ptr){0};

   memcpy(T.cpu, data, size);
   return T;
}

uint64_t
kk_upload_descriptor_root(struct kk_cmd_buffer *cmd,
                          VkPipelineBindPoint bind_point)
{
   struct kk_descriptor_state *desc = kk_get_descriptors_state(cmd, bind_point);
   struct kk_root_descriptor_table *root = &desc->root;
   struct kk_ptr root_ptr = kk_pool_alloc(cmd, sizeof(*root), 8u);
   if (unlikely(!root_ptr.gpu))
      return 0u;

   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   root->addr = root_ptr.gpu;
   root->sparse_residency =
      dev->sparse_residency.bo ? dev->sparse_residency.bo->gpu : 0u;
   root->atomic64 = dev->atomic64.bo->gpu;

   memcpy(root_ptr.cpu, root, sizeof(*root));
   desc->root_dirty = false;

   return root_ptr.gpu;
}

void
kk_cmd_buffer_flush_push_descriptors(struct kk_cmd_buffer *cmd,
                                     struct kk_descriptor_state *desc)
{
   u_foreach_bit(set_idx, desc->push_dirty) {
      struct kk_push_descriptor_set *push_set = desc->push[set_idx];
      struct kk_ptr push_gpu = kk_pool_upload(
         cmd, push_set->data, sizeof(push_set->data), KK_MIN_UBO_ALIGNMENT);
      if (unlikely(!push_gpu.gpu))
         return;

      desc->root.sets[set_idx] = push_gpu.gpu;
      desc->set_sizes[set_idx] = sizeof(push_set->data);
   }

   desc->root_dirty = true;
   desc->push_dirty = 0;
}

void
kk_dispatch_precomp(struct kk_cmd_buffer *cmd, struct kk_grid grid,
                    bool pre_gfx, enum libkk_program idx, void *data,
                    size_t data_size)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_precompiled_shader *prog = &dev->precompiled_cache.shaders[idx];

   mtl_compute_encoder *encoder = cmd->query_barrier.encoding
                                     ? cs_get_compute_no_query_flush(cmd)
                                     : cs_get_compute(cmd);

   struct kk_ptr data_gpu = kk_pool_upload(cmd, data, data_size, 8u);
   if (unlikely(!data_gpu.gpu))
      return;

   mtl_argument_table *arg_table = cmd->metal.pre_render_active
                                      ? cmd->metal.pre_render_arg_table
                                      : cmd->argument_table;

   mtl_set_address(arg_table, data_gpu.gpu, 0u);
   mtl_compute_set_pipeline_state(encoder, prog->pipeline);

   struct mtl_size local_size = {
      .x = prog->info.workgroup_size[0],
      .y = prog->info.workgroup_size[1],
      .z = prog->info.workgroup_size[2],
   };

   if (grid.mode == KK_GRID_DIRECT)
      mtl_dispatch_threads(encoder, grid.size, local_size);
   else
      mtl_dispatch_threadgroups_with_indirect_buffer(encoder, grid.addr,
                                                     local_size);

   if (!cmd->metal.pre_render_active) {
      kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);

      /* Rebind the existing root. */
      mtl_set_address(cmd->argument_table, cmd->state.root_addr, 0u);
   }
}

void
kk_cmd_write(struct kk_cmd_buffer *cmd, struct libkk_imm_write write)
{
   /* If we are mid render, queue the write for when we are done */
   if (cmd->metal.render)
      util_dynarray_append(&cmd->post_render_writes, write);
   else
      libkk_write_u32(cmd, kk_grid_1d(1), true, write.address, write.value);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPushDescriptorSetWithTemplate2KHR(
   VkCommandBuffer commandBuffer, const VkPushDescriptorSetWithTemplateInfoKHR
                                     *pPushDescriptorSetWithTemplateInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_descriptor_update_template, template,
                  pPushDescriptorSetWithTemplateInfo->descriptorUpdateTemplate);
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout,
                  pPushDescriptorSetWithTemplateInfo->layout);

   struct kk_descriptor_state *desc =
      kk_get_descriptors_state(cmd, template->bind_point);
   struct kk_descriptor_set_layout *set_layout = vk_to_kk_descriptor_set_layout(
      pipeline_layout->set_layouts[pPushDescriptorSetWithTemplateInfo->set]);
   struct kk_push_descriptor_set *push_set = kk_cmd_push_descriptors(
      cmd, desc, set_layout, pPushDescriptorSetWithTemplateInfo->set);
   if (unlikely(push_set == NULL))
      return;

   kk_push_descriptor_set_update_template(
      push_set, set_layout, template,
      pPushDescriptorSetWithTemplateInfo->pData);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginConditionalRendering2EXT(
   VkCommandBuffer commandBuffer,
   const VkConditionalRenderingBeginInfo2EXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   cmd->state.cond_render.address =
      pConditionalRenderingBegin->addressRange.address;
   cmd->state.cond_render.inverted = pConditionalRenderingBegin->flags &
                                     VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;
   cmd->state.cond_render.enabled = true;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdEndConditionalRenderingEXT(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   cmd->state.cond_render.enabled = false;
}

static enum mtl_store_action
kk_get_attachment_store_op(const struct kk_rendering_state *render,
                           const struct kk_attachment *attachment,
                           bool force_store, VkImageAspectFlags aspect)
{
   bool renderpass_resolve =
      kk_attachment_do_renderpass_resolve(render, attachment, aspect);
   force_store |=
      attachment->resolve_mode != VK_RESOLVE_MODE_NONE && !renderpass_resolve;

   force_store |= (attachment->load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
                   attachment->load_op == VK_ATTACHMENT_LOAD_OP_NONE) &&
                  attachment->store_op == VK_ATTACHMENT_STORE_OP_NONE;

   enum mtl_store_action store_action =
      force_store
         ? MTL_STORE_ACTION_STORE
         : vk_attachment_store_op_to_mtl_store_action(attachment->store_op);

   if (renderpass_resolve) {
      if (store_action == MTL_STORE_ACTION_STORE)
         store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;
      else if (store_action == MTL_STORE_ACTION_DONT_CARE)
         store_action = MTL_STORE_ACTION_MULTISAMPLE_RESOLVE;
   }

   return store_action;
}

/* <pass_goes_on> when the pass is not over with the open encoder: the next one
 * loads what this one stores. */
void
kk_apply_attachment_store_ops(struct kk_cmd_buffer *cmd, bool pass_goes_on)
{
   if (!cmd->metal.render)
      return;

   struct kk_rendering_state *render = &cmd->state.gfx.render;
   mtl_render_encoder *encoder = cs_get_render(cmd);

   const bool force_store = pass_goes_on || render->force_attachment_store;

   for (uint32_t i = 0; i < render->color_att_count; i++) {
      uint32_t logical_index = cmd->state.gfx.render.color_map[i];

      if (render->color_att[i].iview &&
          logical_index != MESA_VK_ATTACHMENT_UNUSED) {
         enum mtl_store_action store_action =
            kk_get_attachment_store_op(render, &render->color_att[i],
                                       force_store, VK_IMAGE_ASPECT_COLOR_BIT);

         mtl_render_set_color_store_action(encoder, store_action,
                                           logical_index);
      }
   }
   enum mtl_store_action depth_store_action = MTL_STORE_ACTION_UNKNOWN;
   enum mtl_store_action stencil_store_action = MTL_STORE_ACTION_UNKNOWN;
   if (render->depth_att.iview) {
      depth_store_action = kk_get_attachment_store_op(
         render, &render->depth_att, force_store, VK_IMAGE_ASPECT_DEPTH_BIT);
   }
   if (render->stencil_att.iview) {
      stencil_store_action =
         kk_get_attachment_store_op(render, &render->stencil_att, force_store,
                                    VK_IMAGE_ASPECT_STENCIL_BIT);
   }
   bool ds_resolve_dont_care =
      depth_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE ||
      stencil_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE;
   bool ds_store = depth_store_action == MTL_STORE_ACTION_STORE ||
                   stencil_store_action == MTL_STORE_ACTION_STORE;
   /* Metal does not allow combining MTL_STORE_ACTION_MULTISAMPLE_RESOLVE
    * (so resolve but don't care about the MS data) for depth/stencil with
    * MTL_STORE_ACTION_STORE for the other one of depth/stencil regardless of
    * whether it's the same texture or different ones. */
   bool ds_force_ms_store = ds_resolve_dont_care && ds_store;

   if (render->depth_att.iview) {
      if (depth_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE &&
          ds_force_ms_store)
         depth_store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;

      mtl_render_set_depth_store_action(encoder, depth_store_action);
   }
   if (render->stencil_att.iview) {
      if (stencil_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE &&
          ds_force_ms_store)
         stencil_store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;

      mtl_render_set_stencil_store_action(encoder, stencil_store_action);
   }

   render->loads_attachments |= pass_goes_on;
}

/* KK_WORKAROUND_29: whether an encoder that loads attachments must not resolve
 * this one. */
bool
kk_attachment_needs_shader_resolve(const struct kk_attachment *attachment)
{
   const struct vk_image_view *iview = &attachment->iview->vk;
   struct kk_device *dev =
      container_of(iview->base.device, struct kk_device, vk);
   const struct kk_physical_device *pdev = kk_device_physical(dev);

   return iview->image->samples == VK_SAMPLE_COUNT_8_BIT &&
          !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(29));
}

bool
kk_attachment_do_renderpass_resolve(const struct kk_rendering_state *render,
                                    const struct kk_attachment *attachment,
                                    VkImageAspectFlags aspect)
{
   if (!render->rendering_to_whole_framebuffer)
      return false;

   if (attachment->resolve_mode == VK_RESOLVE_MODE_NONE ||
       !attachment->resolve_iview || !attachment->iview)
      return false;

   /* The pass that resumes a suspended one loads what that has stored, and
    * resolves it again. */
   if ((render->loads_attachments ||
        (render->flags & VK_RENDERING_SUSPENDING_BIT)) &&
       kk_attachment_needs_shader_resolve(attachment))
      return false;

   /* There appears to be a synchronization bug in Metal.
    * Producer barriers do not synchronize depth render pass resolves
    * properly, even when it's STAGE_ALL -> STAGE_ALL.
    * Force meta resolves for depth and stencil for now. */
   if (!(attachment->resolve_iview->vk.aspects & VK_IMAGE_ASPECT_COLOR_BIT))
      return false;

   /* Dynamic rendering doesn't allow different formats but the Mesa Vulkan
    * runtime does it anyway when emulating legacy render passes.
    * Just fall back to meta resolves instead of creating views on the fly. */
   if (attachment->vk_format != attachment->resolve_iview->vk.view_format)
      return false;

   if (attachment->flags &
       VK_RENDERING_ATTACHMENT_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR)
      return false;

   enum pipe_format p_format = vk_format_to_pipe_format(attachment->vk_format);
   const struct kk_va_format *format_features = kk_get_va_format(p_format);

   if (!format_features->resolve)
      return false;

   /* From the spec:
    * The aspectMask of any image view specified for pDepthAttachment or
    * pStencilAttachment is ignored. Instead, depth attachments are
    * automatically treated as if VK_IMAGE_ASPECT_DEPTH_BIT was specified
    * for their aspect masks, and stencil attachments are automatically
    * treated as if VK_IMAGE_ASPECT_STENCIL_BIT was specified for their
    * aspect masks.
    *
    * That's why we have an extra parameter for what we use the attachment for.
    */

   if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      return attachment->resolve_mode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT ||
             attachment->resolve_mode == VK_RESOLVE_MODE_MIN_BIT ||
             attachment->resolve_mode == VK_RESOLVE_MODE_MAX_BIT;

   } else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      return attachment->resolve_mode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
   } else {
      return attachment->resolve_mode == VK_RESOLVE_MODE_AVERAGE_BIT;
   }
}

/* VK_AMD_buffer_marker */
VKAPI_ATTR void VKAPI_CALL
kk_CmdWriteMarkerToMemoryAMD(VkCommandBuffer commandBuffer,
                             const VkMemoryMarkerInfoAMD *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct libkk_imm_write write;

   /* We accept breaking render passes here because this is a debugging tool.
    * Batching writes to execute them at the end of the render pass would defeat
    * the purpose. */
   struct mtl_compute_encoder *enc = cs_get_compute(cmd);

   enum mtl_stages marker_stages = vk_pipeline_stages_to_mtl_stages(
      pInfo->stage, true, dev->vk.enabled_features.conditionalRendering);
   marker_stages |= MTL_STAGE_DISPATCH; // The order between marker writes needs
                                        // to be preserved

   enum mtl_stages used_stages = mtl_compute_used_stages(enc);
   if (used_stages & marker_stages)
      mtl_barrier_after_encoder_stages(
         enc, marker_stages & MTL_STAGES_ALL_COMPUTE_ENCODER,
         MTL_STAGE_DISPATCH, MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   mtl_barrier_after_queue_stages(enc, marker_stages, MTL_STAGE_DISPATCH,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   write.value = pInfo->marker;
   write.address = pInfo->dstRange.address;
   kk_cmd_write(cmd, write);
}

void
kk_cmd_buffer_set_label(struct kk_cmd_buffer *cmd, const char *label)
{
   if (cmd->metal.cmd_buf)
      mtl_command_buffer_set_label(cmd->metal.cmd_buf, label);

   if (cmd->metal.compute)
      mtl_encoder_set_label(cmd->metal.compute, label);

   if (cmd->metal.render)
      mtl_encoder_set_label(cmd->metal.render, label);
}

/* VK_EXT_debug_utils */
VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer,
                              const VkDebugUtilsLabelEXT *pLabelInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, _commandBuffer);

   vk_common_CmdBeginDebugUtilsLabelEXT(_commandBuffer, pLabelInfo);

   if (cmd->metal.render)
      mtl_encoder_push_debug_group(cmd->metal.render, pLabelInfo->pLabelName);
   else if (cmd->metal.compute)
      mtl_encoder_push_debug_group(cmd->metal.compute, pLabelInfo->pLabelName);
   else {
      mtl_command_buffer_push_debug_group(cmd->metal.cmd_buf,
                                          pLabelInfo->pLabelName);
      cmd->metal.cmd_buf_debug_depth++;
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdEndDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, _commandBuffer);
   vk_common_CmdEndDebugUtilsLabelEXT(_commandBuffer);

   if (cmd->metal.render)
      mtl_encoder_pop_debug_group(cmd->metal.render);
   else if (cmd->metal.compute)
      mtl_encoder_pop_debug_group(cmd->metal.compute);
   else if (cmd->metal.cmd_buf_debug_depth > 0u) {
      mtl_command_buffer_pop_debug_group(cmd->metal.cmd_buf);
      cmd->metal.cmd_buf_debug_depth--;
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdInsertDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer,
                               const VkDebugUtilsLabelEXT *pLabelInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, _commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   if (kk_device_capture_label(dev, pLabelInfo->pLabelName))
      return;

   /* We purposely don't call the common implementation here. It makes
    * debug regions that last until the next vkCmdInsertDebugUtilsLabelEXT()
    * or vkCmdBeginDebugUtilsLabelEXT() call.
    * The Metal debug signpost does not need this, and it interferes
    * with propagating the begin/end debug regions to all of the
    * Metal command buffers and encoders. */
   if (cmd->metal.render)
      mtl_encoder_insert_debug_signpost(cmd->metal.render,
                                        pLabelInfo->pLabelName);

   if (cmd->metal.compute)
      mtl_encoder_insert_debug_signpost(cmd->metal.compute,
                                        pLabelInfo->pLabelName);
}
