/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_queue.h"
#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_device.h"
#include "kk_device_memory.h"
#include "kk_image.h"
#include "kk_bo.h"
#include "kk_entrypoints.h"
#include "kk_physical_device.h"
#include "kk_sync.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "vk_cmd_queue.h"
#include "vk_common_entrypoints.h"

#include "compiler/shader_info.h"
#include "util/ralloc.h"

#include <inttypes.h>
#include <time.h>

/* A command buffer committed to the Metal queue, from its commit until its
 * feedback. */
struct kk_commit_data {
   struct list_head link;
   struct kk_queue *queue;
   /* The queue's re-recorded copy, or NULL for the application's own. */
   struct kk_cmd_buffer *cmd;
   /* The queue's own command buffer for the mappings of a sparse bind */
   bool sparse_bind;
   uint64_t commit_ns;
   struct kk_queue_waits waits;
   /* A copy, since the application can record its command buffer again before
    * the feedback comes */
   struct kk_loop_shaders loop_shaders;
};

/* A Metal 4 queue lets a compute dispatch that does not end run on with no
 * error (120 s measured), and the event signals committed after it do not
 * run, so every wait on them would hang. A command buffer that has not
 * completed this long after it could start marks the device lost instead.
 * Metal has no call that cancels it; it runs until the process exits.
 *
 * The time counts from the later of its Metal commit and the previous
 * command buffer's completion, so a backlog of command buffers that each
 * finish in time does not add up. A submit the runtime holds back until the
 * values it waits for are pending is not committed and does not age, and a
 * committed command buffer only waits for work committed before it and for
 * its drawable. It does age while other GPU work keeps it from running: a
 * compute dispatch that does not end on another queue of the process also
 * loses this device once this command buffer has waited behind it this
 * long. The clock is the uptime, which stops while the Mac sleeps, so work
 * committed before a sleep does not time out on wake.
 */
#define KK_COMMIT_TIMEOUT_S 10u

uint64_t
kk_queue_uptime_ns(void)
{
   return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

void
kk_queue_wait_for_idle(struct kk_queue *queue)
{
   mtx_lock(&queue->mutex);
   while (queue->work_in_flight > 0u)
      u_cnd_monotonic_wait(&queue->cond, &queue->mutex);
   mtx_unlock(&queue->mutex);
}

VkResult
kk_queue_wait_for_idle_or_lost(struct kk_queue *queue)
{
   /* Nothing signals the condition when the device is lost, and the status
    * check is what loses it after a timeout. */
   const uint64_t slice_ns = 100000000ull;
   struct kk_device *dev = kk_queue_device(queue);

   for (;;) {
      VkResult result = vk_device_check_status(&dev->vk);
      if (result != VK_SUCCESS)
         return result;

      const uint64_t deadline = os_time_get_nano() + slice_ns;
      const struct timespec ts = {
         .tv_sec = deadline / 1000000000ull,
         .tv_nsec = deadline % 1000000000ull,
      };
      mtx_lock(&queue->mutex);
      if (queue->work_in_flight > 0u)
         u_cnd_monotonic_timedwait(&queue->cond, &queue->mutex, &ts);
      const bool idle = queue->work_in_flight == 0u;
      mtx_unlock(&queue->mutex);
      if (idle)
         return VK_SUCCESS;
   }
}

static void
kk_queue_work_done_locked(struct kk_queue *queue)
{
   assert(queue->work_in_flight > 0u);
   if (--queue->work_in_flight == 0u)
      u_cnd_monotonic_broadcast(&queue->cond);
}

static void
kk_queue_release_cmd_buffer_locked(struct kk_queue *queue,
                                   struct kk_cmd_buffer *cmd)
{
   kk_cmd_buffer_ops.reset(&cmd->vk, 0u);
   util_dynarray_append(&queue->free_cmd_buffers, &cmd->vk);
}

static void
kk_queue_waits_release(struct kk_queue_waits *waits)
{
   for (uint32_t i = 0u; i < waits->count; i++)
      mtl_release(waits->events[i].event);
   waits->count = 0u;
   waits->omitted = 0u;
   waits->drawable = false;
}

static void
kk_queue_waits_add(struct kk_queue_waits *waits, mtl_shared_event *event,
                   uint64_t value)
{
   for (uint32_t i = 0u; i < waits->count; i++) {
      if (waits->events[i].event == event) {
         waits->events[i].value = MAX2(waits->events[i].value, value);
         return;
      }
   }

   /* Submits without a command buffer can add waits with no commit to take
    * them. Those met by now hold nothing back. */
   if (waits->count == KK_QUEUE_MAX_WAITS) {
      uint32_t kept = 0u;
      for (uint32_t i = 0u; i < waits->count; i++) {
         if (mtl_shared_event_get_signaled_value(waits->events[i].event) >=
             waits->events[i].value)
            mtl_release(waits->events[i].event);
         else
            waits->events[kept++] = waits->events[i];
      }
      waits->count = kept;
      if (kept == KK_QUEUE_MAX_WAITS) {
         waits->omitted++;
         return;
      }
   }

   waits->events[waits->count].event = mtl_retain(event);
   waits->events[waits->count].value = value;
   waits->count++;
}

/* Records a commit about to be made; NULL when out of memory. */
static struct kk_commit_data *
kk_queue_begin_commit_locked(struct kk_queue *queue, struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_queue_device(queue);
   struct kk_commit_data *commit;

   if (!list_is_empty(&queue->free_commits)) {
      commit =
         list_first_entry(&queue->free_commits, struct kk_commit_data, link);
      list_del(&commit->link);
   } else {
      commit = vk_alloc(&dev->vk.alloc, sizeof(*commit), 8,
                        VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
      if (commit == NULL)
         return NULL;
   }

   commit->queue = queue;
   commit->cmd = cmd;
   commit->sparse_bind = false;
   commit->loop_shaders.count = 0u;
   commit->commit_ns = kk_queue_uptime_ns();
   /* The references to the events move with them. */
   commit->waits = queue->waits;
   queue->waits.count = 0u;
   queue->waits.omitted = 0u;
   queue->waits.drawable = false;
   list_addtail(&commit->link, &queue->commits);
   queue->work_in_flight++;
   return commit;
}

static void
kk_queue_end_commit_locked(struct kk_queue *queue,
                           struct kk_commit_data *commit)
{
   /* Only the oldest one's completion lets the next one start; a later one
    * that completes first must not reset the clock of a stuck oldest one. */
   if (list_first_entry(&queue->commits, struct kk_commit_data, link) == commit)
      queue->last_completion_ns = kk_queue_uptime_ns();
   list_del(&commit->link);
   kk_queue_waits_release(&commit->waits);
   list_add(&commit->link, &queue->free_commits);
   kk_queue_work_done_locked(queue);
}

static void
kk_queue_append_waits(char **text, const struct kk_queue_waits *waits)
{
   for (uint32_t i = 0u; i < waits->count; i++)
      ralloc_asprintf_append(
         text, "%s event %p value %" PRIu64 " (signaled %" PRIu64 ")",
         i ? "," : "", waits->events[i].event, waits->events[i].value,
         mtl_shared_event_get_signaled_value(waits->events[i].event));
   if (waits->omitted)
      ralloc_asprintf_append(text, ", %u more events", waits->omitted);
   if (waits->drawable)
      ralloc_asprintf_append(text, "%s a drawable", waits->count ? "," : "");
   else if (waits->count == 0u)
      ralloc_asprintf_append(text, " none");
}

char *
kk_queue_describe(struct kk_queue *queue)
{
   mtx_lock(&queue->mutex);
   char *text = ralloc_asprintf(
      NULL, "command buffers outstanding: %u, waits since the last commit:",
      queue->work_in_flight);
   if (text != NULL)
      kk_queue_append_waits(&text, &queue->waits);
   mtx_unlock(&queue->mutex);
   return text;
}

static void
kk_commit_append_loop_shaders(char **text, const struct kk_commit_data *commit)
{
   static const char *const type[] = {
      [SHADER_INFO_HASH_TYPE_RAW] = "",
      [SHADER_INFO_HASH_TYPE_DXIL] = ".dxil",
      [SHADER_INFO_HASH_TYPE_DXBC] = ".dxbc",
   };

   ralloc_asprintf_append(text, ", last shaders with loops:");
   for (uint32_t i = 0u; i < commit->loop_shaders.count; i++) {
      const struct kk_shader_name *name = &commit->loop_shaders.names[i];
      ralloc_asprintf_append(text, "%s %s %016" PRIx64 "%s", i ? "," : "",
                             _mesa_shader_stage_to_abbrev(name->stage),
                             name->hash, type[name->hash_type]);
   }
   if (commit->loop_shaders.count == 0u)
      ralloc_asprintf_append(text, " none");
}

/* Says how old a command buffer is and what the queue had to wait for before
 * it. An event below its value holds it back; when each has its value, the
 * drawable, if any, or Metal does, or its work does not end. The caller frees
 * the string, which is NULL when out of memory. */
static char *
kk_queue_describe_commit_locked(struct kk_queue *queue,
                                const struct kk_commit_data *commit,
                                uint64_t now_ns)
{
   char *text = ralloc_asprintf(
      NULL, "%scommitted %.1f s ago, command buffers outstanding: %u, waits:",
      commit->sparse_bind ? "sparse bind " : "",
      (double)(now_ns - commit->commit_ns) / 1e9, queue->work_in_flight);

   if (text != NULL) {
      kk_queue_append_waits(&text, &commit->waits);
      kk_commit_append_loop_shaders(&text, commit);
   }
   return text;
}

VkResult
kk_queue_check_timeout(struct kk_queue *queue)
{
   bool timed_out = false;
   char *what = NULL;

   mtx_lock(&queue->mutex);
   if (!list_is_empty(&queue->commits)) {
      struct kk_commit_data *oldest =
         list_first_entry(&queue->commits, struct kk_commit_data, link);
      const uint64_t start_ns =
         MAX2(oldest->commit_ns, queue->last_completion_ns);
      const uint64_t now_ns = kk_queue_uptime_ns();

      timed_out = now_ns - start_ns >= KK_COMMIT_TIMEOUT_S * 1000000000ull;
      if (timed_out)
         what = kk_queue_describe_commit_locked(queue, oldest, now_ns);
   }
   mtx_unlock(&queue->mutex);

   if (!timed_out)
      return VK_SUCCESS;

   VkResult result = kk_device_set_lost(
      kk_queue_device(queue),
      "A command buffer did not complete within %u s; its GPU work keeps "
      "running until the process exits (%s)",
      KK_COMMIT_TIMEOUT_S, what ? what : "out of memory");
   ralloc_free(what);
   return result;
}

/* Marks the device lost. The Vulkan runtime logs the reason only in a debug
 * build or for a debug callback, so it also goes to the standard error, for
 * the first loss of the device. */
VkResult
kk_device_set_lost(struct kk_device *dev, const char *format, ...)
{
   /* Holds KK_QUEUE_MAX_WAITS waits and the shaders of kk_loop_shaders
    * (kk_queue_describe_commit_locked). */
   char message[3072];
   va_list args;

   /* The device is lost already, which a later reason does not change. This
    * reads the runtime's flag, not lost_logged: check_status callers assert
    * that the device is lost when this returns VK_ERROR_DEVICE_LOST. */
   if (vk_device_is_lost_no_report(&dev->vk))
      return VK_ERROR_DEVICE_LOST;
   va_start(args, format);
   vsnprintf(message, sizeof(message), format, args);
   va_end(args);
   if (!p_atomic_xchg(&dev->lost_logged, 1))
      mesa_loge("%s", message);
   return vk_device_set_lost(&dev->vk, "%s", message);
}

static void
check_device_lost(const struct kk_commit_data *commit,
                  struct mtl_feedback_data *data)
{
   struct kk_device *dev = kk_queue_device(commit->queue);

   if (data->error != MTL_COMMAND_QUEUE_ERROR_NONE) {
      char *loops = ralloc_strdup(NULL, "");
      if (loops != NULL)
         kk_commit_append_loop_shaders(&loops, commit);
      kk_device_set_lost(dev, "Command queue error: %s, with message \"%s\"%s",
                         mtl_command_queue_error_to_string(data->error),
                         data->error_message, loops ? loops : "");
      ralloc_free(loops);
      memset((uint8_t *)dev->atomic64.bo->cpu + KK_ATOMIC64_LOCK_OFFSET, 0,
             KK_ATOMIC64_ARENA_SIZE - KK_ATOMIC64_LOCK_OFFSET);
   }

   const uint32_t *atomic64 = dev->atomic64.bo->cpu;
   if (p_atomic_read(&atomic64[KK_ATOMIC64_TIMEOUT]))
      kk_device_set_lost(dev, "A 64-bit atomic timed out waiting for its lock");
}

static void
commit_callback(struct mtl_feedback_data *data)
{
   struct kk_commit_data *commit = (struct kk_commit_data *)data->user_data;
   struct kk_queue *queue = commit->queue;

   check_device_lost(commit, data);

   mtx_lock(&queue->mutex);
   kk_queue_end_commit_locked(queue, commit);
   mtx_unlock(&queue->mutex);
}

static void
rerecord_commit_callback(struct mtl_feedback_data *data)
{
   struct kk_commit_data *commit = (struct kk_commit_data *)data->user_data;
   struct kk_queue *queue = commit->queue;
   struct kk_device *dev = kk_queue_device(queue);

   check_device_lost(commit, data);

   /* Completion callbacks are called from multiple threads, so we need to
    * ensure the access to queue resources is safe. */
   mtx_lock(&queue->mutex);

   kk_queue_release_cmd_buffer_locked(queue, commit->cmd);

   assert(queue->commits_in_flight > 0u);
   if (--queue->commits_in_flight == 0u) {
      kk_ResetCommandPool(kk_device_to_handle(dev),
                          kk_cmd_pool_to_handle(queue->cmd_pool), 0u);
      u_cnd_monotonic_broadcast(&queue->cond);
   }
   kk_queue_end_commit_locked(queue, commit);

   mtx_unlock(&queue->mutex);
}

static bool
kk_cmd_buffer_has_work(struct kk_cmd_buffer *cmd)
{
   return cmd->metal.cmd_buf;
}

/* Puts the Metal command buffers of cmd into the queue's commit array in
 * commit order: those it finished before (pre-render compute and split
 * render passes, kk_cmd_buffer.c) and then the open one. Returns false when
 * out of memory. */
static bool
kk_queue_gather_cmd_bufs(struct kk_queue *queue, struct kk_cmd_buffer *cmd)
{
   assert(kk_cmd_buffer_has_work(cmd));

   uint32_t done_count =
      util_dynarray_num_elements(&cmd->metal.done_bufs, mtl_command_buffer *);
   /* util_dynarray_resize returns a pointer past the old contents, so the
    * list is written from the array's data after a clear. */
   util_dynarray_clear(&queue->commit_bufs);
   if (!util_dynarray_resize(&queue->commit_bufs, mtl_command_buffer *,
                             done_count + 1u))
      return false;

   mtl_command_buffer **bufs = queue->commit_bufs.data;
   memcpy(bufs, cmd->metal.done_bufs.data,
          done_count * sizeof(mtl_command_buffer *));
   bufs[done_count] = cmd->metal.cmd_buf;
   return true;
}

/* Commits what kk_queue_gather_cmd_bufs gathered */
static void
kk_queue_commit(struct kk_queue *queue, mtl_feedback_handler_callback callback,
                void *user_data)
{
   mtl_commit_options *options = mtl_new_commit_options();
   mtl_commit_options_add_feedback_handler(options, callback, user_data);
   mtl_command_queue_commit(
      queue->mtl_handle, queue->commit_bufs.data,
      util_dynarray_num_elements(&queue->commit_bufs, mtl_command_buffer *),
      options);
   mtl_release(options);
}

static VkResult
rerecord_and_commit_cmd_buffer(struct kk_queue *queue,
                               struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_queue_device(queue);
   struct vk_command_buffer *vk_cmd = NULL;
   struct kk_cmd_buffer *rerecord;
   VkResult result = VK_SUCCESS;

   /* Completion callbacks are called from multiple threads, so we need to
    * ensure the access to queue resources is safe. */
   mtx_lock(&queue->mutex);

   if (util_dynarray_num_elements(&queue->free_cmd_buffers,
                                  struct vk_command_buffer *) > 0u) {
      vk_cmd = util_dynarray_pop(&queue->free_cmd_buffers,
                                 struct vk_command_buffer *);
   } else {
      result = kk_cmd_buffer_ops.create(
         &queue->cmd_pool->vk, VK_COMMAND_BUFFER_LEVEL_PRIMARY, &vk_cmd);
      if (result != VK_SUCCESS)
         goto unlock;
   }

   rerecord = container_of(vk_cmd, struct kk_cmd_buffer, vk);
   VkCommandBuffer rerecord_handle = kk_cmd_buffer_to_handle(rerecord);
   const VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   result = kk_BeginCommandBuffer(rerecord_handle, &begin_info);
   if (result != VK_SUCCESS)
      goto release;

   /* The drawable is not part of the recorded commands. */
   if (cmd->drawable)
      mtl_command_buffer_use_drawable_residency(rerecord->metal.cmd_buf,
                                                cmd->drawable);
   vk_cmd_queue_execute(&cmd->vk.cmd_queue, rerecord_handle,
                        &dev->vk.dispatch_table);

   result = kk_EndCommandBuffer(rerecord_handle);
   if (result != VK_SUCCESS)
      goto release;

   if (!kk_cmd_buffer_has_work(rerecord))
      goto release;

   if (!kk_queue_gather_cmd_bufs(queue, rerecord)) {
      result = vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto release;
   }

   /* Need to ensure the new buffers allocated at record are resident. */
   kk_device_make_resources_resident(dev);

   struct kk_commit_data *commit =
      kk_queue_begin_commit_locked(queue, rerecord);
   if (commit == NULL) {
      result = vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto release;
   }
   commit->loop_shaders = rerecord->loop_shaders;
   queue->commits_in_flight++;
   kk_queue_commit(queue, rerecord_commit_callback, commit);

   mtx_unlock(&queue->mutex);
   return VK_SUCCESS;

release:
   kk_queue_release_cmd_buffer_locked(queue, rerecord);
unlock:
   mtx_unlock(&queue->mutex);
   return result;
}

static void
kk_queue_bind_buffer(struct kk_queue *queue, struct kk_buffer *buffer,
                     const VkSparseMemoryBind *bind,
                     struct util_dynarray *fills)
{
   VK_FROM_HANDLE(kk_device_memory, mem, bind->memory);

   struct mtl_sparse_buffer_mapping mapping = {
      .first_page = bind->resourceOffset / KK_SPARSE_PAGE_SIZE,
      .page_count = DIV_ROUND_UP(bind->size, KK_SPARSE_PAGE_SIZE),
      .heap_page = mem ? bind->memoryOffset / KK_SPARSE_PAGE_SIZE : 0u,
      .map = mem != NULL,
   };
   mtl_command_queue_update_buffer_mappings(
      queue->mtl_handle, buffer->metal.handle,
      mem ? mem->bo->mtl_handle : NULL, &mapping, 1u);
   queue->sparse_unmapped = !mapping.map;

   if (buffer->residency.pages) {
      struct mtl_buffer_fill fill = {
         .offset = buffer->residency.offset + mapping.first_page,
         .size = mapping.page_count,
         .value = mapping.map,
      };
      util_dynarray_append(fills, fill);
   }
}

struct kk_texture_mapping {
   mtl_texture *texture;
   mtl_heap *heap;
   struct mtl_sparse_texture_mapping mapping;
};

static void
kk_queue_map_texture(struct kk_queue *queue, struct util_dynarray *deferred,
                     mtl_texture *texture, struct kk_device_memory *mem,
                     struct mtl_sparse_texture_mapping mapping)
{
   mapping.map = mem != NULL;
   if (!mapping.map)
      mapping.heap_page = 0u;

   struct kk_texture_mapping op = {
      .texture = texture,
      .heap = mem ? mem->bo->mtl_handle : NULL,
      .mapping = mapping,
   };

   if (deferred) {
      util_dynarray_append(deferred, op);
      return;
   }

   mtl_command_queue_update_texture_mappings(queue->mtl_handle, op.texture,
                                             op.heap, &op.mapping, 1u);
   if (!mapping.map)
      queue->sparse_unmapped = true;
}

static struct util_dynarray *
kk_plane_deferred(struct kk_image_plane *plane, struct util_dynarray *deferred)
{
   return (plane->layout.usage & MTL_TEXTURE_USAGE_SHADER_WRITE) ? NULL
                                                                 : deferred;
}

static void
kk_queue_map_tail_page(struct kk_queue *queue, struct util_dynarray *deferred,
                       struct kk_image_plane *plane, mtl_texture *texture,
                       uint32_t texture_tail_level,
                       uint32_t layer, uint64_t page,
                       struct kk_device_memory *mem, uint64_t heap_page)
{
   struct mtl_sparse_texture_mapping mapping = {
      .size = {1, 1, 1},
      .slice = layer,
      .heap_page = heap_page,
   };

   for (uint32_t level = plane->sparse.tail_level; level < texture_tail_level;
        level++) {
      struct mtl_size tiles = kk_sparse_level_tiles(plane, level);
      uint64_t count = tiles.x * tiles.y * tiles.z;
      if (page < count) {
         mapping.level = level;
         mapping.origin = (struct mtl_size){
            page % tiles.x, (page / tiles.x) % tiles.y,
            page / (tiles.x * tiles.y)};
         kk_queue_map_texture(queue, deferred, texture, mem, mapping);
         return;
      }
      page -= count;
   }

   if (texture_tail_level >= plane->layout.levels)
      return;

   mapping.level = texture_tail_level;
   mapping.origin = (struct mtl_size){page, 0, 0};
   kk_queue_map_texture(queue, deferred, texture, mem, mapping);
}

static void
kk_queue_bind_image_tail(struct kk_queue *queue, struct util_dynarray *deferred,
                         struct kk_image_plane *plane, uint32_t layer, uint64_t page, uint64_t count,
                         struct kk_device_memory *mem, uint64_t heap_page)
{
   const struct kk_sparse_layout *sparse = &plane->sparse;
   const uint64_t tail_pages = sparse->tail_size_B / KK_SPARSE_PAGE_SIZE;
   const uint64_t residency_pages =
      plane->mtl_handle_residency
         ? kk_sparse_tail_pages(plane, plane->mtl_handle_residency,
                                sparse->residency_tail_level)
         : 0u;

   for (uint64_t i = 0; i < count; i++, page++, heap_page++) {
      kk_queue_map_tail_page(queue, kk_plane_deferred(plane, deferred), plane,
                             plane->mtl_handle, sparse->texture_tail_level,
                             layer, page, mem, heap_page);

      uint64_t last = page + 1 == tail_pages ? residency_pages : page + 1;
      for (uint64_t r = page; r < MIN2(last, residency_pages); r++)
         kk_queue_map_tail_page(queue, deferred, plane,
                                plane->mtl_handle_residency,
                                sparse->residency_tail_level, layer, r, mem,
                                heap_page);
   }
}

static void
kk_queue_bind_image_opaque(struct kk_queue *queue,
                           struct util_dynarray *deferred,
                           struct kk_image *image,
                           const VkSparseMemoryBind *bind)
{
   VK_FROM_HANDLE(kk_device_memory, mem, bind->memory);
   struct kk_image_plane *plane = &image->planes[0];
   const struct kk_sparse_layout *sparse = &plane->sparse;

   uint64_t page = bind->resourceOffset / KK_SPARSE_PAGE_SIZE;
   uint64_t page_count = DIV_ROUND_UP(bind->size, KK_SPARSE_PAGE_SIZE);
   uint64_t heap_page = bind->memoryOffset / KK_SPARSE_PAGE_SIZE;
   const uint64_t layer_pages = sparse->layer_stride_B / KK_SPARSE_PAGE_SIZE;

   while (page_count > 0 && layer_pages > 0) {
      uint32_t layer = page / layer_pages;
      uint64_t layer_page = page % layer_pages;
      if (layer >= plane->layout.layers)
         break;

      uint32_t level = 0;
      while (level < sparse->tail_level &&
             layer_page >=
                sparse->level_offset_B[level + 1] / KK_SPARSE_PAGE_SIZE)
         level++;

      uint64_t level_page =
         layer_page - sparse->level_offset_B[level] / KK_SPARSE_PAGE_SIZE;
      uint64_t count;
      struct mtl_sparse_texture_mapping mapping = {
         .level = level,
         .slice = layer,
         .heap_page = heap_page,
      };

      if (level == sparse->tail_level) {
         uint64_t tail_pages = sparse->tail_size_B / KK_SPARSE_PAGE_SIZE;
         count = MIN2(page_count, tail_pages - level_page);
         kk_queue_bind_image_tail(queue, deferred, plane, layer, level_page,
                                  count, mem, heap_page);
      } else {
         struct mtl_size tiles = kk_sparse_level_tiles(plane, level);
         uint64_t x = level_page % tiles.x;
         uint64_t y = (level_page / tiles.x) % tiles.y;
         uint64_t z = level_page / (tiles.x * tiles.y);
         count = MIN2(page_count, tiles.x - x);
         mapping.origin = (struct mtl_size){x, y, z};
         mapping.size = (struct mtl_size){count, 1, 1};
         kk_queue_map_texture(queue, kk_plane_deferred(plane, deferred),
                              plane->mtl_handle, mem, mapping);
         if (plane->mtl_handle_residency)
            kk_queue_map_texture(queue, deferred, plane->mtl_handle_residency,
                                 mem, mapping);
      }

      page += count;
      page_count -= count;
      heap_page += count;
   }
}

static void
kk_queue_bind_image(struct kk_queue *queue, struct util_dynarray *deferred,
                    struct kk_image *image,
                    const VkSparseImageMemoryBind *bind)
{
   VK_FROM_HANDLE(kk_device_memory, mem, bind->memory);
   struct kk_image_plane *plane = &image->planes[0];
   const struct mtl_size tile = plane->sparse.tile_px;

   struct mtl_sparse_texture_mapping mapping = {
      .origin = {bind->offset.x / tile.x, bind->offset.y / tile.y,
                 bind->offset.z / tile.z},
      .size = {DIV_ROUND_UP(bind->extent.width, tile.x),
               DIV_ROUND_UP(bind->extent.height, tile.y),
               DIV_ROUND_UP(bind->extent.depth, tile.z)},
      .level = bind->subresource.mipLevel,
      .slice = bind->subresource.arrayLayer,
      .heap_page = bind->memoryOffset / KK_SPARSE_PAGE_SIZE,
   };
   kk_queue_map_texture(queue, kk_plane_deferred(plane, deferred),
                        plane->mtl_handle, mem, mapping);
   if (plane->mtl_handle_residency)
      kk_queue_map_texture(queue, deferred, plane->mtl_handle_residency, mem,
                           mapping);
}

/* The order matters: Metal stalls the queue for 4 s when a texture without
 * shader write usage is mapped after one that has it and before another
 * texture with shader write usage or a buffer, with no command buffer in
 * between. So buffers come first, then textures with shader write usage, then
 * the page of KK_WORKAROUND_24, which is a buffer, then the others.
 */
static void
kk_queue_bind_sparse(struct kk_queue *queue, struct vk_queue_submit *submit,
                     struct util_dynarray *fills)
{
   struct util_dynarray deferred = UTIL_DYNARRAY_INIT;

   for (uint32_t i = 0; i < submit->buffer_bind_count; i++) {
      const VkSparseBufferMemoryBindInfo *info = &submit->buffer_binds[i];
      VK_FROM_HANDLE(kk_buffer, buffer, info->buffer);

      for (uint32_t j = 0; j < info->bindCount; j++)
         kk_queue_bind_buffer(queue, buffer, &info->pBinds[j], fills);
   }

   for (uint32_t i = 0; i < submit->image_opaque_bind_count; i++) {
      const VkSparseImageOpaqueMemoryBindInfo *info =
         &submit->image_opaque_binds[i];
      VK_FROM_HANDLE(kk_image, image, info->image);

      for (uint32_t j = 0; j < info->bindCount; j++)
         kk_queue_bind_image_opaque(queue, &deferred, image, &info->pBinds[j]);
   }

   for (uint32_t i = 0; i < submit->image_bind_count; i++) {
      const VkSparseImageMemoryBindInfo *info = &submit->image_binds[i];
      VK_FROM_HANDLE(kk_image, image, info->image);

      for (uint32_t j = 0; j < info->bindCount; j++)
         kk_queue_bind_image(queue, &deferred, image, &info->pBinds[j]);
   }

   /* KK_WORKAROUND_24 */
   struct kk_device *dev = kk_queue_device(queue);
   if (queue->sparse_unmapped && dev->sparse_spare.buffer) {
      const struct mtl_sparse_buffer_mapping spare = {
         .page_count = 1u,
         .map = true,
      };
      mtl_command_queue_update_buffer_mappings(
         queue->mtl_handle, dev->sparse_spare.buffer,
         dev->sparse_spare.bo->mtl_handle, &spare, 1u);
   }
   queue->sparse_unmapped = false;

   util_dynarray_foreach(&deferred, struct kk_texture_mapping, op) {
      mtl_command_queue_update_texture_mappings(queue->mtl_handle, op->texture,
                                                op->heap, &op->mapping, 1u);
   }
   util_dynarray_fini(&deferred);
}

/* Maps the memory and commits the command buffer that later work waits for the
 * mappings with. Its record comes first, so that nothing is mapped without. */
static VkResult
kk_queue_submit_sparse_bind(struct kk_queue *queue,
                            struct vk_queue_submit *submit)
{
   struct kk_device *dev = kk_queue_device(queue);

   mtx_lock(&queue->mutex);
   struct kk_commit_data *commit = kk_queue_begin_commit_locked(queue, NULL);
   if (commit != NULL)
      commit->sparse_bind = true;
   mtx_unlock(&queue->mutex);
   if (commit == NULL)
      return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct util_dynarray fills = UTIL_DYNARRAY_INIT;
   kk_queue_bind_sparse(queue, submit, &fills);

   mtl_commit_options *options = mtl_new_commit_options();
   mtl_commit_options_add_feedback_handler(options, commit_callback, commit);
   mtl_command_queue_commit_mapping_barrier(
      queue->mtl_handle, dev->mtl_handle,
      dev->sparse_residency.bo ? dev->sparse_residency.bo->map : NULL,
      util_dynarray_begin(&fills),
      util_dynarray_num_elements(&fills, struct mtl_buffer_fill), options);
   mtl_release(options);
   util_dynarray_fini(&fills);
   return VK_SUCCESS;
}

static VkResult kk_queue_submit_locked(struct kk_queue *queue,
                                       struct vk_queue_submit *submit);

static VkResult
kk_queue_submit(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct kk_queue *queue = container_of(vk_queue, struct kk_queue, vk);
   struct kk_device *dev = kk_queue_device(queue);

   if (vk_queue_is_lost(&queue->vk))
      return VK_ERROR_DEVICE_LOST;

   simple_mtx_lock(&dev->atomic64.lock);
   /* Under the lock, since kk_device_lock_atomic64 can hold it until the
    * device is lost. It then leaves the flags of the 64-bit atomics alone, so
    * the shaders it was called for must not run. */
   VkResult result = vk_device_check_status(&dev->vk);
   if (result == VK_SUCCESS)
      result = kk_queue_submit_locked(queue, submit);
   simple_mtx_unlock(&dev->atomic64.lock);
   return result;
}

static VkResult
kk_queue_submit_locked(struct kk_queue *queue, struct vk_queue_submit *submit)
{
   struct kk_device *dev = kk_queue_device(queue);

   for (struct vk_sync_wait *wait = submit->waits,
                            *end = submit->waits + submit->wait_count;
        wait != end; ++wait) {
      struct kk_sync_timeline *sync =
         container_of(wait->sync, struct kk_sync_timeline, base);
      mtl_wait_for_event(queue->mtl_handle, sync->mtl_handle, wait->wait_value);
   }

   if (submit->wait_count > 0u) {
      mtx_lock(&queue->mutex);
      for (uint32_t i = 0u; i < submit->wait_count; i++) {
         struct kk_sync_timeline *sync = container_of(
            submit->waits[i].sync, struct kk_sync_timeline, base);
         kk_queue_waits_add(&queue->waits, sync->mtl_handle,
                            submit->waits[i].wait_value);
      }
      mtx_unlock(&queue->mutex);
   }

   /* Ensure any changes to residency are propagated before we submit any
    * work. All resources should have been allocated before submission.
    * Otherwise, users are playing with fire. */
   kk_device_make_resources_resident(dev);

   if (vk_queue_submit_has_bind(submit)) {
      VkResult result = kk_queue_submit_sparse_bind(queue, submit);
      if (result != VK_SUCCESS)
         return result;
   }

   for (uint32_t i = 0; i < submit->command_buffer_count; ++i) {
      struct kk_cmd_buffer *cmd_buffer =
         container_of(submit->command_buffers[i], struct kk_cmd_buffer, vk);

      if (cmd_buffer->drawable) {
         mtl_command_queue_wait_for_drawable(queue->mtl_handle,
                                             cmd_buffer->drawable);
         mtx_lock(&queue->mutex);
         queue->waits.drawable = true;
         mtx_unlock(&queue->mutex);
      }

      /* Metal's command buffers are one time use, re-record multiple
       * submissions. */
      if (cmd_buffer->submitted) {
         VkResult result = rerecord_and_commit_cmd_buffer(queue, cmd_buffer);
         if (result != VK_SUCCESS)
            return result;
      } else if (kk_cmd_buffer_has_work(cmd_buffer)) {
         if (!kk_queue_gather_cmd_bufs(queue, cmd_buffer))
            return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);
         mtx_lock(&queue->mutex);
         struct kk_commit_data *commit =
            kk_queue_begin_commit_locked(queue, NULL);
         if (commit != NULL)
            commit->loop_shaders = cmd_buffer->loop_shaders;
         mtx_unlock(&queue->mutex);
         if (commit == NULL)
            return vk_error(queue, VK_ERROR_OUT_OF_HOST_MEMORY);
         kk_queue_commit(queue, commit_callback, commit);
      }

      cmd_buffer->submitted = true;

      if (cmd_buffer->drawable) {
         mtl_command_queue_signal_drawable(queue->mtl_handle,
                                           cmd_buffer->drawable);
         mtl_release(cmd_buffer->drawable);
         cmd_buffer->drawable = NULL;
      }
   }

   for (uint32_t i = 0u; i < submit->signal_count; ++i) {
      struct vk_sync_signal *signal = &submit->signals[i];
      struct kk_sync_timeline *sync =
         container_of(signal->sync, struct kk_sync_timeline, base);
      mtl_signal_event(queue->mtl_handle, sync->mtl_handle,
                       signal->signal_value);
      kk_sync_timeline_set_pending(sync, signal->signal_value);
   }

   return VK_SUCCESS;
}

VkResult
kk_queue_init(struct kk_device *dev, struct kk_queue *queue,
              const VkDeviceQueueCreateInfo *pCreateInfo,
              uint32_t index_in_family)
{
   const VkDeviceQueueGlobalPriorityCreateInfo *priority_info =
      vk_find_struct_const(pCreateInfo->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO);
   const VkQueueGlobalPriority global_priority =
      priority_info ? priority_info->globalPriority
                    : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;

   /* From the Vulkan 1.3.295 spec:
    *
    *    "If the globalPriorityQuery feature is enabled and the requested
    *    global priority is not reported via
    *    VkQueueFamilyGlobalPriorityPropertiesKHR, the driver implementation
    *    must fail the queue creation. In this scenario,
    *    VK_ERROR_INITIALIZATION_FAILED is returned."
    */
   if (dev->vk.enabled_features.globalPriorityQuery &&
       global_priority != VK_QUEUE_GLOBAL_PRIORITY_MEDIUM)
      return VK_ERROR_INITIALIZATION_FAILED;

   if (global_priority > VK_QUEUE_GLOBAL_PRIORITY_MEDIUM)
      return VK_ERROR_NOT_PERMITTED;

   VkResult result;

   result = vk_queue_init(&queue->vk, &dev->vk, pCreateInfo, index_in_family);
   if (result != VK_SUCCESS)
      return result;

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = pCreateInfo->queueFamilyIndex,
   };
   VkCommandPool pool_handle;
   result = kk_CreateCommandPool(kk_device_to_handle(dev), &pool_info, NULL,
                                 &pool_handle);
   if (result != VK_SUCCESS) {
      vk_queue_finish(&queue->vk);
      return result;
   }
   queue->cmd_pool = kk_cmd_pool_from_handle(pool_handle);

   queue->free_cmd_buffers = UTIL_DYNARRAY_INIT;
   queue->commits_in_flight = 0u;
   queue->work_in_flight = 0u;
   queue->last_completion_ns = 0u;
   memset(&queue->waits, 0, sizeof(queue->waits));
   queue->commit_bufs = UTIL_DYNARRAY_INIT;
   list_inithead(&queue->commits);
   list_inithead(&queue->free_commits);
   mtx_init(&queue->mutex, mtx_plain);
   u_cnd_monotonic_init(&queue->cond);

   queue->mtl_handle = mtl_new_command_queue(dev->mtl_handle);
   mtl_command_queue_add_residency_set(queue->mtl_handle,
                                       dev->residency_set.handle);

   queue->vk.driver_submit = kk_queue_submit;

   return VK_SUCCESS;
}

void
kk_queue_finish(struct kk_device *dev, struct kk_queue *queue)
{
   /* There may be in-flight command buffers, wait for them to finish. Metal 4
    * command buffers do not retain their resources, so this waits even when
    * a command buffer timed out: then it lasts until the work ends or the
    * process exits. */
   kk_queue_wait_for_idle(queue);

   mtl_command_queue_remove_residency_set(queue->mtl_handle,
                                          dev->residency_set.handle);
   mtl_release(queue->mtl_handle);

   kk_DestroyCommandPool(kk_device_to_handle(dev),
                         kk_cmd_pool_to_handle(queue->cmd_pool), NULL);
   util_dynarray_fini(&queue->free_cmd_buffers);
   util_dynarray_fini(&queue->commit_bufs);
   kk_queue_waits_release(&queue->waits);
   assert(list_is_empty(&queue->commits));
   list_for_each_entry_safe(struct kk_commit_data, commit, &queue->free_commits,
                            link)
      vk_free(&dev->vk.alloc, commit);
   u_cnd_monotonic_destroy(&queue->cond);
   mtx_destroy(&queue->mutex);

   vk_queue_finish(&queue->vk);
}

VKAPI_ATTR void VKAPI_CALL
kk_QueueInsertDebugUtilsLabelEXT(VkQueue _queue,
                                 const VkDebugUtilsLabelEXT *pLabelInfo)
{
   VK_FROM_HANDLE(vk_queue, vk_queue, _queue);
   struct kk_queue *queue = container_of(vk_queue, struct kk_queue, vk);

   /* A queue label starts or stops a capture with the work submitted after
    * it, as a command buffer label does with the work recorded after it. */
   if (kk_device_capture_label(kk_queue_device(queue), pLabelInfo->pLabelName))
      return;

   vk_common_QueueInsertDebugUtilsLabelEXT(_queue, pLabelInfo);
}
