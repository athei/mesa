/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_query_pool.h"

#include "kosmickrisp/libkk/kk_query.h"

#include "kk_bo.h"
#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_physical_device.h"
#include "kk_query_table.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

struct kk_query_report {
   uint64_t value;
};

/* Timestamp resolves are merged on the assumption that reports are one
 * uint64_t each, back to back. */
static_assert(sizeof(struct kk_query_report) == sizeof(uint64_t),
              "query reports must be 64-bit");

/* Timestamps are sampled into entries of Metal counter heaps and resolved
 * into the pool BO by the same Metal command buffer
 * (kk_cmd_flush_ts_resolves), so an entry
 * is only in use while a command buffer that samples into it can still
 * execute; the results are read from the BO. Metal gives a process at most
 * KK_TS_MAX_HEAPS counter heaps, so the heaps belong to the device rather
 * than to a pool, and a pool holds only its results.
 *
 * Each entry is either in the device's free list or in the ts_entries of
 * exactly one command buffer:
 *
 * - The thread recording a command buffer takes entries for it in
 *   vkCmdWriteTimestamp2. The application synchronizes recording, so
 *   ts_entries needs no lock; the free list is under timestamps.lock.
 * - The command buffer returns them in kk_cmd_release_resources, when it is
 *   reset (also by vkBeginCommandBuffer or vkResetCommandPool) or destroyed.
 *   Vulkan forbids both while it is pending, so its Metal command buffer, the
 *   GPU writes and the resolves are complete.
 * - A command buffer submitted again is recorded once more into an internal
 *   one with entries of its own (kk_queue.c), which the queue resets in the
 *   completion callback, on Metal's thread, once the GPU is done with it.
 *
 * The heaps are created as entries run out, never released before the
 * device, and stored before their entries enter the free list. No other lock
 * of the driver is taken while timestamps.lock is held. */
void
kk_device_init_timestamps(struct kk_device *dev)
{
   simple_mtx_init(&dev->timestamps.lock, mtx_plain);
   util_dynarray_init(&dev->timestamps.free, NULL);
}

void
kk_device_finish_timestamps(struct kk_device *dev)
{
   for (uint32_t h = 0; h < dev->timestamps.heap_count; h++)
      mtl_release(dev->timestamps.heaps[h]);
   util_dynarray_fini(&dev->timestamps.free);
   simple_mtx_destroy(&dev->timestamps.lock);
}

/* A refused heap is retried this long after, since Metal's limit counts the
 * heaps of the whole process. */
#define KK_TS_GROW_RETRY_NS 1000000000ull

/* Add a heap and its entries to the free list, unless KK_TS_MAX_HEAPS exist
 * or Metal refused one less than KK_TS_GROW_RETRY_NS ago. Called with the
 * lock held. */
static void
kk_timestamps_grow_locked(struct kk_device *dev)
{
   struct util_dynarray *free_entries = &dev->timestamps.free;
   uint32_t h = dev->timestamps.heap_count;
   uint64_t now = os_time_get_nano();
   mtl_counter_heap *heap = NULL;

   if (h == KK_TS_MAX_HEAPS || now < dev->timestamps.next_grow_ns)
      return;

   /* The free list gets room for every entry of every heap, so returning
    * entries never has to grow it. */
   uint32_t cap = (h + 1) * KK_TS_HEAP_ENTRIES * sizeof(uint32_t);
   if (util_dynarray_ensure_cap(free_entries, cap))
      heap = mtl_new_timestamp_counter_heap(dev->mtl_handle,
                                            KK_TS_HEAP_ENTRIES);

   if (heap == NULL) {
      dev->timestamps.next_grow_ns = now + KK_TS_GROW_RETRY_NS;
      return;
   }

   dev->timestamps.heaps[h] = heap;
   dev->timestamps.heap_count = h + 1;
   for (uint32_t i = KK_TS_HEAP_ENTRIES; i > 0; i--)
      util_dynarray_append(free_entries, h * KK_TS_HEAP_ENTRIES + i - 1);
}

/* Take a counter-heap entry for a timestamp that `cmd` samples. Returns false
 * when every entry is held by command buffers and no heap can be added. */
static bool
kk_timestamp_entry_take(struct kk_cmd_buffer *cmd, mtl_counter_heap **heap,
                        uint32_t *index)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct util_dynarray *free_entries = &dev->timestamps.free;
   uint32_t entry;

   simple_mtx_lock(&dev->timestamps.lock);
   if (!util_dynarray_contains(free_entries, uint32_t))
      kk_timestamps_grow_locked(dev);
   bool found = util_dynarray_contains(free_entries, uint32_t);
   if (found) {
      entry = util_dynarray_pop(free_entries, uint32_t);
   } else if (!dev->timestamps.logged) {
      dev->timestamps.logged = true;
      if (dev->timestamps.heap_count == 0)
         mesa_logw("Cannot create a timestamp counter heap; timestamps read "
                   "0 until one can be created");
      else
         mesa_logw("All %u timestamp counter heap entries are held by "
                   "command buffers; timestamps read 0 until some are reset "
                   "or destroyed",
                   dev->timestamps.heap_count * KK_TS_HEAP_ENTRIES);
   }
   simple_mtx_unlock(&dev->timestamps.lock);

   if (!found)
      return false;

   util_dynarray_append(&cmd->ts_entries, entry);
   /* The heap was stored before its entries went into the free list, under
    * the lock this entry was taken with. */
   *heap = dev->timestamps.heaps[entry / KK_TS_HEAP_ENTRIES];
   *index = entry % KK_TS_HEAP_ENTRIES;
   return true;
}

void
kk_timestamp_entries_release(struct kk_device *dev,
                             struct util_dynarray *entries)
{
   uint32_t count = util_dynarray_num_elements(entries, uint32_t);
   if (count == 0)
      return;

   /* The free list hands out entries from its end. Returning them last taken
    * first lets the next command buffer take them in the order this one
    * did, so that consecutive queries get ascending entries after a reset
    * too, as on a fresh device. */
   const uint32_t *taken = entries->data;
   simple_mtx_lock(&dev->timestamps.lock);
   uint32_t *free_end =
      util_dynarray_grow(&dev->timestamps.free, uint32_t, count);
   for (uint32_t i = 0; i < count; i++)
      free_end[i] = taken[count - 1 - i];
   simple_mtx_unlock(&dev->timestamps.lock);
   util_dynarray_clear(entries);
}

uint16_t *
kk_pool_index_ptr(const struct kk_query_pool *pool)
{
   return (uint16_t *)((uint8_t *)pool->bo->cpu + pool->index_start);
}

static uint32_t
kk_reports_per_query(struct kk_query_pool *pool)
{
   switch (pool->vk.query_type) {
   case VK_QUERY_TYPE_OCCLUSION:
   case VK_QUERY_TYPE_TIMESTAMP:
      return 1;
   case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT:
      return 2;
   case VK_QUERY_TYPE_PIPELINE_STATISTICS:
      return util_bitcount(pool->vk.pipeline_statistics);
   default:
      UNREACHABLE("Unsupported query type");
   }
}

static uint32_t *
kk_query_available_map(struct kk_query_pool *pool, uint32_t query)
{
   assert(query < pool->vk.query_count);
   return (uint32_t *)pool->bo->cpu + query;
}

static uint64_t
kk_query_offset(struct kk_query_pool *pool, uint32_t query)
{
   assert(query < pool->vk.query_count);
   return pool->query_start + query * pool->query_stride;
}

static inline bool
kk_pool_is_oq(struct kk_query_pool *pool)
{
   return pool->vk.query_type == VK_QUERY_TYPE_OCCLUSION;
}

static inline bool
kk_pool_is_ts(struct kk_query_pool *pool)
{
   return pool->vk.query_type == VK_QUERY_TYPE_TIMESTAMP;
}

static uint32_t
kk_query_report_index(struct kk_query_pool *pool, uint32_t query)
{
   if (kk_pool_is_oq(pool))
      return kk_pool_index_ptr(pool)[query];

   return query * kk_reports_per_query(pool);
}

static uint64_t
kk_query_report_addr(struct kk_device *dev, struct kk_query_pool *pool,
                     uint32_t query)
{
   struct kk_bo *bo =
      kk_pool_is_oq(pool) ? dev->occlusion_queries.bo : pool->bo;

   uint32_t index = kk_query_report_index(pool, query);
   return bo->gpu + pool->query_start + (index * sizeof(uint64_t));
}

static uint64_t
kk_query_available_addr(struct kk_query_pool *pool, uint32_t query)
{
   assert(query < pool->vk.query_count);
   return pool->bo->gpu + query * sizeof(uint32_t);
}

static struct kk_query_report *
kk_query_report_map(struct kk_device *dev, struct kk_query_pool *pool,
                    uint32_t query)
{
   struct kk_bo *bo =
      kk_pool_is_oq(pool) ? dev->occlusion_queries.bo : pool->bo;

   uint64_t *queries = (uint64_t *)(bo->cpu + pool->query_start);
   uint32_t index = kk_query_report_index(pool, query);

   return (struct kk_query_report *)&queries[index];
}

static void
host_zero_queries(struct kk_device *dev, struct kk_query_pool *pool,
                  uint32_t first_index, uint32_t num_queries,
                  bool set_available)
{
   for (uint32_t i = 0; i < num_queries; i++) {
      struct kk_query_report *reports =
         kk_query_report_map(dev, pool, first_index + i);

      /* Timestamp pools have no availability word: an unavailable query is
       * the sentinel sitting in the report, which the resolve overwrites. */
      uint64_t value = 0;
      if (kk_pool_is_ts(pool)) {
         value = set_available ? 0 : LIBKK_QUERY_UNAVAILABLE;
      } else {
         uint32_t *available = kk_query_available_map(pool, first_index + i);
         *available = set_available;
      }

      for (unsigned j = 0; j < kk_reports_per_query(pool); ++j) {
         reports[j].value = value;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateQueryPool(VkDevice device, const VkQueryPoolCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator,
                   VkQueryPool *pQueryPool)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_physical_device *pdev = kk_device_physical(dev);
   struct kk_query_pool *pool;
   VkResult result = VK_SUCCESS;

   pool =
      vk_query_pool_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*pool));
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* VUID-VkQueryPoolCreateInfo-queryCount-02763: queryCount must be greater
    * than 0 */
   assert(pool->vk.query_count > 0);

   /* We place the availability, then index, and then data (if in this buffer).
    * Timestamp pools carry availability in the report itself, so they need no
    * availability array. */
   uint32_t availability_size = 0;
   uint32_t index_size = 0;
   if (!kk_pool_is_ts(pool)) {
      availability_size = pool->vk.query_count * sizeof(uint32_t);
      index_size = sizeof(uint16_t) * pool->vk.query_count;
   }

   pool->index_start = align(availability_size, sizeof(struct kk_query_report));
   uint32_t bo_size =
      align(pool->index_start + index_size, sizeof(struct kk_query_report));

   uint32_t reports_per_query = kk_reports_per_query(pool);
   pool->query_stride = reports_per_query * sizeof(struct kk_query_report);

   /* For occlusion queries, results come from the global visibility buffer */
   if (kk_pool_is_oq(pool)) {
      pool->query_start = 0;
   } else {
      pool->query_start = bo_size;
      bo_size += pool->query_stride * pool->vk.query_count;
   }

   result = kk_alloc_bo(dev, &dev->vk.base, bo_size, 8, &pool->bo);
   if (result != VK_SUCCESS) {
      kk_DestroyQueryPool(device, kk_query_pool_to_handle(pool), pAllocator);
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   if (kk_pool_is_oq(pool)) {
      uint16_t *remap_index = kk_pool_index_ptr(pool);

      for (unsigned i = 0; i < pool->vk.query_count; ++i) {
         uint64_t zero = 0;
         unsigned index;

         VkResult result =
            kk_query_table_add(dev, &dev->occlusion_queries, zero, &index);

         if (result != VK_SUCCESS) {
            kk_DestroyQueryPool(device, kk_query_pool_to_handle(pool),
                                pAllocator);
            return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         }

         /* We increment as we go so we can clean up properly if we run out */
         remap_index[pool->oq.queries++] = index;
      }
   } else if (kk_pool_is_ts(pool) && pdev->settings.gpu_capture_enabled) {
      mesa_logw(
         "Using stub query pool because Metal GPU captures don't support counter pools\n");
   }

   if (pCreateInfo->flags & VK_QUERY_POOL_CREATE_RESET_BIT_KHR)
      host_zero_queries(dev, pool, 0, pool->vk.query_count, false);

   *pQueryPool = kk_query_pool_to_handle(pool);

   return result;
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroyQueryPool(VkDevice device, VkQueryPool queryPool,
                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);

   if (!pool)
      return;

   if (kk_pool_is_oq(pool)) {
      uint16_t *remap_index = kk_pool_index_ptr(pool);
      for (unsigned i = 0; i < pool->oq.queries; ++i) {
         kk_query_table_remove(dev, &dev->occlusion_queries, remap_index[i]);
      }
   }

   kk_destroy_bo(dev, pool->bo);

   vk_query_pool_destroy(&dev->vk, pAllocator, &pool->vk);
}

VKAPI_ATTR void VKAPI_CALL
kk_ResetQueryPool(VkDevice device, VkQueryPool queryPool, uint32_t firstQuery,
                  uint32_t queryCount)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);

   host_zero_queries(dev, pool, firstQuery, queryCount, false);
}

static void
emit_zero_queries(struct kk_cmd_buffer *cmd, struct kk_query_pool *pool,
                  uint32_t first_index, uint32_t num_queries,
                  bool set_available)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_bo *results_bo =
      kk_pool_is_oq(pool) ? dev->occlusion_queries.bo : pool->bo;

   struct libkk_reset_query_args info = {
      .availability = kk_pool_is_ts(pool) ? 0u : pool->bo->gpu,
      .results = results_bo->gpu + pool->query_start,
      .oq_index = kk_pool_is_oq(pool) ? pool->bo->gpu + pool->index_start : 0u,

      .first_query = first_index,
      .reports_per_query = kk_reports_per_query(pool),
      .set_available = set_available,
   };
   libkk_reset_query_struct(cmd, kk_grid_1d(num_queries), false, info);
}

static uint32_t
kk_mv_query_count(struct kk_cmd_buffer *cmd)
{
   struct kk_rendering_state *render = &cmd->state.gfx.render;
   return render->view_mask ? util_bitcount(render->view_mask) : 1;
}

static enum mtl_stages
kk_query_stages(struct kk_query_pool *pool)
{
   enum mtl_stages stages = 0u;

   /* The resolveCounterHeap runs on the blit stage and it needs to be available
    * for the compute job to copy results to the bo. */
   if (kk_pool_is_ts(pool))
      stages |= MTL_STAGE_BLIT;

   /* kk_cmd_write executions for query availability, timestamps or
    * CopyQueryResults. */
   stages |= MTL_STAGE_DISPATCH;

   /* Occlusion queries */
   if (kk_pool_is_oq(pool))
      stages |= MTL_STAGE_FRAGMENT;

   /* Fragment shaders count their invocations into statistics queries. */
   if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS)
      stages |= MTL_STAGE_FRAGMENT;

   return stages;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdResetQueryPool(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                     uint32_t firstQuery, uint32_t queryCount)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);

   assert(cmd->metal.render == NULL);

   /* A prior timestamp write may have a resolve still pending. Land it before
    * the reset zeroes the pool BO, otherwise the deferred resolve would clobber
    * the reset and leave the query spuriously available. */
   if (kk_cmd_has_pending_ts_resolves(cmd)) {
      cs_end(cmd);
      kk_cmd_flush_ts_resolves(cmd);
   }

   /* The Vulkan spec section on vkCmdResetQueryPool states:
    * This command defines an execution dependency between other query commands
    * that reference the same query.
    *
    * The first synchronization scope includes all commands which reference
    * the queries in queryPool indicated by firstQuery and queryCount that
    * occur earlier in submission order.
    *
    * The second synchronization scope includes all commands which reference
    * the queries in queryPool indicated by firstQuery and queryCount that
    * occur later in submission order.
    *
    * The operation of this command happens after the first scope and happens
    * before the second scope. */

   if (!queryCount)
      return;

   if (cmd->query_barrier.op != KK_QUERY_OP_RESET)
      kk_cmd_flush_query_barrier(cmd, false);

   struct mtl_compute_encoder *encoder = cs_get_compute_no_query_flush(cmd);
   enum mtl_stages used_stages = mtl_compute_used_stages(cmd->metal.compute);
   enum mtl_stages query_stages = kk_query_stages(pool);
   enum mtl_stages missing_stages =
      query_stages & ~cmd->query_barrier.synced_stages;

   if (missing_stages) {
      mtl_barrier_after_queue_stages(encoder, missing_stages,
                                     MTL_STAGE_DISPATCH,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      if (missing_stages & used_stages) {
         mtl_barrier_after_encoder_stages(encoder, missing_stages & used_stages,
                                          MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }

      cmd->query_barrier.synced_stages |= missing_stages;
   }

   cmd->query_barrier.op = KK_QUERY_OP_RESET;
   cmd->query_barrier.post_stages |= query_stages;

   cmd->query_barrier.encoding = true;
   emit_zero_queries(cmd, pool, firstQuery, queryCount, false);
   cmd->query_barrier.encoding = false;
}

typedef struct {
   VkPipelineStageFlags2 vk_flags;
   enum mtl_render_stages stage;
} StageMapping;

/* This table is sorted in reverse pipeline order so that we pick the latest
 * metal stage if given a mask of more than one vulkan stage */
static const StageMapping stage_lut[] = {
   {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
       VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
       VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
       VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
    MTL_RENDER_STAGE_TILE},

   {VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
       VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
    MTL_RENDER_STAGE_FRAGMENT},

   {VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT, MTL_RENDER_STAGE_MESH},

   {VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT, MTL_RENDER_STAGE_OBJECT},

   {VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
       VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
       VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
       VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
       VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
       VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
       VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
       VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
       VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
    MTL_RENDER_STAGE_VERTEX},
};

static enum mtl_render_stages
kk_pipeline_stages_to_mtl_render_stage(VkPipelineStageFlags2 vk_flags)
{
   /* `stage` is a first synchronization scope, where TOP_OF_PIPE and NONE both
    * mean no stage of execution. */
   if (vk_flags == VK_PIPELINE_STAGE_2_NONE)
      return MTL_RENDER_STAGE_VERTEX;

   for (size_t i = 0; i < ARRAY_SIZE(stage_lut); ++i) {
      if (vk_flags & stage_lut[i].vk_flags) {
         return stage_lut[i].stage;
      }
   }

   /* There are currently no restrictions on non-renderpass stages being passed
    * to vkCmdWriteTimestamp*() in a renderpass, map them to the last stage */
   return MTL_RENDER_STAGE_TILE;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdWriteTimestamp2(VkCommandBuffer commandBuffer,
                      VkPipelineStageFlags2 stage, VkQueryPool queryPool,
                      uint32_t query)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_physical_device *pdev = kk_device_physical(dev);
   assert(kk_pool_is_ts(pool));

   if (pdev->settings.gpu_capture_enabled) {
      /* There is no counter heap because we are capturing. */
      libkk_write_u32(cmd, kk_grid_1d(1), true,
                      kk_query_report_addr(dev, pool, query), 0u);

      return;
   }

   uint32_t count = kk_mv_query_count(cmd);
   enum mtl_render_stages mtl_stage =
      kk_pipeline_stages_to_mtl_render_stage(stage);

   mtl_counter_heap *heap = NULL;
   uint32_t heap_index = 0;
   bool compute_write = false;
   bool waits = stage != VK_PIPELINE_STAGE_2_NONE &&
                stage != VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;

   /* A timestamp written in a render encoder waits only for the earlier
    * draws of that encoder. Unless the timestamp waits for nothing, end the
    * render encoder and write it from a compute encoder, which waits for
    * `stage` of all earlier commands. The next draw restarts the render
    * pass. */
   if (cmd->metal.render && waits)
      cs_get_compute(cmd);

   if (!waits && cmd->ts_shared.heap) {
      /* Timestamps at NONE and TOP_OF_PIPE wait for nothing, so one with no
       * encoder started since the last of them shares that one's sample.
       * The report right after the run's last takes the value of the run's
       * first when the run ends (kk_ts_run_end); any other resolves the
       * sample like the timestamp that took it. */
      assert(cmd->metal.render == NULL && cmd->metal.compute == NULL);
      uint64_t addr = kk_query_report_addr(dev, pool, query);
      if (count == 1u && cmd->ts_shared.consecutive &&
          addr == cmd->ts_shared.first_addr +
                     cmd->ts_shared.count * sizeof(uint64_t)) {
         cmd->ts_shared.count++;
         return;
      }
      cmd->ts_shared.consecutive = false;
      for (uint32_t i = 0; i < count; i++) {
         struct kk_ts_resolve resolve = {
            .heap = cmd->ts_shared.heap,
            .index = cmd->ts_shared.index,
            .dst_addr = kk_query_report_addr(dev, pool, query + i),
         };
         util_dynarray_append(&cmd->ts_resolves, resolve);
      }
      return;
   }

   if (cmd->metal.render) {
      /* If we've already issued a timestamp write for a render stage, reuse it
       * because reissuing might return a 0 timestamp
       */
      util_dynarray_foreach(&cmd->ts_stage_map, struct kk_ts_stage_entry,
                            entry) {
         if (entry->stage == mtl_stage) {
            heap = entry->heap;
            heap_index = entry->index;
            break;
         }
      }

      if (heap == NULL &&
          kk_timestamp_entry_take(cmd, &heap, &heap_index)) {
         struct kk_ts_stage_entry entry = {.heap = heap,
                                           .stage = mtl_stage,
                                           .index = heap_index};
         util_dynarray_append(&cmd->ts_stage_map, entry);

         mtl_render_write_timestamp(cmd->metal.render, mtl_stage, heap,
                                    heap_index);
         cmd->ts_written = true;
      }
   } else if (kk_timestamp_entry_take(cmd, &heap, &heap_index)) {
      /* compute encoder active or nothing active. If the latter, the write will
       * create a new compute encoder.  The timestamp write needs a dispatch of
       * its own before it (mtl_compute_write_timestamp).  This one rewrites
       * the low half of the sentinel the report already holds, which leaves
       * the query unavailable until the resolve lands. The write and the
       * timestamp after it wait for `stage` of the earlier commands. */
      enum mtl_stages stages = vk_pipeline_stages_to_mtl_stages(
         stage, true, dev->vk.enabled_features.conditionalRendering);
      stages |=
         kk_cmd_add_chained_barrier_stages(cmd, stages, MTL_STAGE_DISPATCH);
      kk_cmd_barrier(cmd, stages, MTL_STAGE_DISPATCH);

      libkk_write_u32(cmd, kk_grid_1d(1), true,
                      kk_query_report_addr(dev, pool, query),
                      (uint32_t)LIBKK_QUERY_UNAVAILABLE);

      /* The dispatch is not encoded when its upload cannot be allocated,
       * which leaves the command buffer in the error state. A write without
       * it would not be performed, and its resolve would copy the timestamp
       * of the entry's previous owner into the query. So a command buffer in
       * the error state samples no timestamp: the query stays unavailable,
       * and the entry goes back to the device with the others. */
      if (vk_command_buffer_has_error(&cmd->vk))
         return;

      mtl_compute_write_timestamp(cmd->metal.compute, heap, heap_index);
      cmd->ts_written = true;
      compute_write = true;
   }

   if (heap == NULL) {
      /* No entry: make the queries available with a timestamp of 0, one
       * 64-bit store each, so that no reader sees a report that is neither
       * the sentinel nor the value. */
      emit_zero_queries(cmd, pool, query, count, true);
      return;
   }

   /* Resolve the Metal timestamp value to all multiview query indices so that
    * they all become available. */
   for (uint32_t i = 0; i < count; i++) {
      struct kk_ts_resolve resolve = {
         .heap = heap,
         .index = heap_index,
         .dst_addr = kk_query_report_addr(dev, pool, query + i),
      };
      util_dynarray_append(&cmd->ts_resolves, resolve);
   }

   /* A compute encoder performs only the first few timestamp writes encoded
    * in it (mtl_compute_write_timestamp), so each one ends its encoder. */
   if (compute_write) {
      cs_end(cmd);
      if (!waits) {
         cmd->ts_shared.heap = heap;
         cmd->ts_shared.index = heap_index;
         cmd->ts_shared.first_addr = kk_query_report_addr(dev, pool, query);
         cmd->ts_shared.count = 1u;
         cmd->ts_shared.consecutive = count == 1u;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                           uint32_t query, VkQueryControlFlags flags,
                           uint32_t index)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   if (pool->vk.query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) {
      cmd->state.gfx.xfb.queries[index] =
         kk_query_report_addr(dev, pool, query);
      return;
   }

   if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
      struct kk_stats_state *stats = &cmd->state.stats;
      uint64_t report = kk_query_report_addr(dev, pool, query);
      uint32_t enabled = pool->vk.pipeline_statistics;

      memset(stats, 0, sizeof(*stats));
      u_foreach_bit(i, enabled) {
         if (i < KK_STAT_COUNT) {
            stats->addr[i] =
               report + util_bitcount(enabled & BITFIELD_MASK(i)) *
                           sizeof(struct kk_query_report);
         }
      }
      stats->active = true;
      return;
   }

   cmd->state.gfx.occlusion.mode = flags & VK_QUERY_CONTROL_PRECISE_BIT
                                      ? MTL_VISIBILITY_RESULT_MODE_COUNTING
                                      : MTL_VISIBILITY_RESULT_MODE_BOOLEAN;
   cmd->state.gfx.dirty |= KK_DIRTY_OCCLUSION;
   uint16_t *remap_index = kk_pool_index_ptr(pool);
   cmd->state.gfx.occlusion.index = remap_index[query];
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdEndQueryIndexedEXT(VkCommandBuffer commandBuffer, VkQueryPool queryPool,
                         uint32_t query, uint32_t index)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);

   if (pool->vk.query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) {
      cmd->state.gfx.xfb.queries[index] = 0;
   } else if (pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
      struct kk_stats_state *stats = &cmd->state.stats;
      for (uint32_t i = 0; i < KK_STAT_COUNT; i++) {
         if (stats->addr[i] && stats->pending[i]) {
            kk_cmd_stats_op(cmd, &(struct kk_stats_op){
                                    .counter[0] = stats->addr[i],
                                    .value = stats->pending[i],
                                 });
         }
      }
      memset(stats, 0, sizeof(*stats));
   } else {
      cmd->state.gfx.occlusion.mode = MTL_VISIBILITY_RESULT_MODE_DISABLED;
      cmd->state.gfx.dirty |= KK_DIRTY_OCCLUSION;
   }

   /* Make the query available. The Vulkan spec states:
    * If queries are used while executing a render pass instance that has
    * multiview enabled, the query uses N consecutive query indices in the
    * query pool (starting at query) where N is the number of bits set in the
    * view mask in the subpass the query is used in. How the numerical
    * results of the query are distributed among the queries is
    * implementation-dependent.
    * ...
    * Queries used with multiview rendering must not span subpasses, i.e.
    * they must begin and end in the same subpass.
    *
    * Inside a render pass, the writes wait for the render encoder when it
    * ends (flush_post_render_writes). Outside one, they wait for the stages
    * that write the query's results here.
    */
   if (cmd->metal.render == NULL)
      kk_cmd_barrier(cmd, kk_query_stages(pool), MTL_STAGE_DISPATCH);

   uint64_t addr = kk_query_available_addr(pool, query);
   uint32_t count = kk_mv_query_count(cmd);
   for (uint32_t i = 0; i < count; i++) {
      kk_cmd_write(cmd, (struct libkk_imm_write){addr, true});
      addr += sizeof(uint32_t);
   }
}

static bool
kk_query_is_available(struct kk_device *dev, struct kk_query_pool *pool,
                      uint32_t query)
{
   if (kk_pool_is_ts(pool)) {
      /* The resolve of the sampled value is what makes the query available. */
      const struct kk_query_report *report =
         kk_query_report_map(dev, pool, query);
      return p_atomic_read((const uint64_t *)&report->value) !=
             LIBKK_QUERY_UNAVAILABLE;
   }

   uint32_t *available = kk_query_available_map(pool, query);
   return p_atomic_read(available) != 0;
}

#define KK_QUERY_TIMEOUT 2000000000ull

static VkResult
kk_query_wait_for_available(struct kk_device *dev, struct kk_query_pool *pool,
                            uint32_t query)
{
   uint64_t abs_timeout_ns = os_time_get_absolute_timeout(KK_QUERY_TIMEOUT);

   while (os_time_get_nano() < abs_timeout_ns) {
      if (kk_query_is_available(dev, pool, query))
         return VK_SUCCESS;

      VkResult status = vk_device_check_status(&dev->vk);
      if (status != VK_SUCCESS)
         return status;
   }

   return kk_device_set_lost(dev, "A query did not become available within %u s",
                             (unsigned)(KK_QUERY_TIMEOUT / 1000000000ull));
}

static void
cpu_write_query_result(void *dst, uint32_t idx, VkQueryResultFlags flags,
                       uint64_t result)
{
   if (flags & VK_QUERY_RESULT_64_BIT) {
      uint64_t *dst64 = dst;
      dst64[idx] = result;
   } else {
      uint32_t *dst32 = dst;
      dst32[idx] = result;
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_GetQueryPoolResults(VkDevice device, VkQueryPool queryPool,
                       uint32_t firstQuery, uint32_t queryCount,
                       size_t dataSize, void *pData, VkDeviceSize stride,
                       VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);

   if (vk_device_is_lost(&dev->vk))
      return VK_ERROR_DEVICE_LOST;

   VkResult status = VK_SUCCESS;
   for (uint32_t i = 0; i < queryCount; i++) {
      const uint32_t query = firstQuery + i;

      bool available = kk_query_is_available(dev, pool, query);

      if (!available && (flags & VK_QUERY_RESULT_WAIT_BIT)) {
         status = kk_query_wait_for_available(dev, pool, query);
         if (status != VK_SUCCESS)
            return status;

         available = true;
      }

      bool write_results = available || (flags & VK_QUERY_RESULT_PARTIAL_BIT);

      const struct kk_query_report *src = kk_query_report_map(dev, pool, query);
      assert(i * stride < dataSize);
      void *dst = (char *)pData + i * stride;

      uint32_t reports = kk_reports_per_query(pool);
      if (write_results) {
         for (uint32_t j = 0; j < reports; j++) {
            cpu_write_query_result(dst, j, flags, src[j].value);
         }
      }

      if (!write_results)
         status = VK_NOT_READY;

      if (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT)
         cpu_write_query_result(dst, reports, flags, available);
   }

   return status;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyQueryPoolResultsToMemoryKHR(
   VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t firstQuery,
   uint32_t queryCount, const VkStridedDeviceAddressRangeKHR *pDstRange,
   VkAddressCommandFlagsKHR dstFlags, VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_query_pool, pool, queryPool);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   /* Timestamp results are resolved into the pool BO on a deferred command
    * buffer; make sure any pending resolve lands before this copy reads it.
    * This also gives VK_QUERY_RESULT_WAIT_BIT its meaning for timestamps. */
   if (kk_cmd_has_pending_ts_resolves(cmd)) {
      cs_end(cmd);
      kk_cmd_flush_ts_resolves(cmd);
   }

   if (!queryCount)
      return;

   enum mtl_stages after_stages = kk_query_stages(pool);

   if (cmd->query_barrier.op != KK_QUERY_OP_COPY)
      kk_cmd_flush_query_barrier(cmd, false);

   /* We have no way to check availability of query results, so always sync. */
   mtl_compute_encoder *encoder = cs_get_compute_no_query_flush(cmd);
   enum mtl_stages missing_stages =
      after_stages & ~cmd->query_barrier.synced_stages;

   if (missing_stages) {
      mtl_barrier_after_queue_stages(encoder, missing_stages,
                                     MTL_STAGE_DISPATCH,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      enum mtl_stages used_stages = mtl_compute_used_stages(cmd->metal.compute);
      if (used_stages & missing_stages)
         mtl_barrier_after_encoder_stages(
            encoder, missing_stages & MTL_STAGES_ALL_COMPUTE_ENCODER,
            MTL_STAGE_DISPATCH, MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      cmd->query_barrier.synced_stages |= missing_stages;
   }

   cmd->query_barrier.op = KK_QUERY_OP_COPY;
   cmd->query_barrier.post_stages |= kk_enabled_stages(dev);

   struct kk_bo *results_bo =
      kk_pool_is_oq(pool) ? dev->occlusion_queries.bo : pool->bo;

   if (queryCount == 1) {
      struct libkk_copy_query_entry entry = {
         .availability = kk_pool_is_ts(pool) ? 0u : pool->bo->gpu,
         .results = results_bo->gpu + pool->query_start,
         .oq_index =
            kk_pool_is_oq(pool) ? pool->bo->gpu + pool->index_start : 0u,
         .dst_addr = pDstRange->address,
         .query = firstQuery,
         .flags = flags,
         .reports_per_query = kk_reports_per_query(pool),
      };
      util_dynarray_append(&cmd->pending_query_copies, entry);
      return;
   }

   kk_cmd_flush_query_copies(cmd);

   struct libkk_copy_queries_args args = {
      .availability = kk_pool_is_ts(pool) ? 0u : pool->bo->gpu,
      .results = results_bo->gpu + pool->query_start,
      .oq_index = kk_pool_is_oq(pool) ? pool->bo->gpu + pool->index_start : 0u,
      .dst_addr = pDstRange->address,
      .dst_stride = pDstRange->stride,
      .first_query = firstQuery,
      .flags = flags,
      .reports_per_query = kk_reports_per_query(pool),
   };
   cmd->query_barrier.encoding = true;
   libkk_copy_queries_struct(cmd, kk_grid_1d(queryCount), false, args);
   cmd->query_barrier.encoding = false;
}
