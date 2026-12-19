/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_sync.h"

#include "kk_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "vk_sync_binary.h"

#include "util/log.h"

#include <inttypes.h>

/* A wait this long is reported once per device. The application may mean it,
 * so it changes nothing else. */
#define KK_LONG_WAIT_S 10u

void
kk_sync_timeline_set_pending(struct kk_sync_timeline *timeline, uint64_t value)
{
   mtx_lock(&timeline->pending_mutex);
   if (value > timeline->pending_value) {
      timeline->pending_value = value;
      u_cnd_monotonic_broadcast(&timeline->pending_cond);
   }
   mtx_unlock(&timeline->pending_mutex);
}

static VkResult
kk_timeline_init(struct vk_device *device, struct vk_sync *sync,
                 uint64_t initial_value)
{
   struct kk_sync_timeline *timeline =
      container_of(sync, struct kk_sync_timeline, base);

   if (mtx_init(&timeline->pending_mutex, mtx_plain) != thrd_success)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (u_cnd_monotonic_init(&timeline->pending_cond) != thrd_success) {
      mtx_destroy(&timeline->pending_mutex);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   struct kk_device *dev = container_of(device, struct kk_device, vk);
   timeline->mtl_handle = mtl_new_shared_event(dev->mtl_handle);
   mtl_shared_event_set_signaled_value(timeline->mtl_handle, initial_value);
   timeline->pending_value = initial_value;

   return VK_SUCCESS;
}

static void
kk_timeline_finish(struct vk_device *device, struct vk_sync *sync)
{
   struct kk_sync_timeline *timeline =
      container_of(sync, struct kk_sync_timeline, base);
   mtl_release(timeline->mtl_handle);
   u_cnd_monotonic_destroy(&timeline->pending_cond);
   mtx_destroy(&timeline->pending_mutex);
}

static VkResult
kk_timeline_signal(struct vk_device *device, struct vk_sync *sync,
                   uint64_t value)
{
   struct kk_sync_timeline *timeline =
      container_of(sync, struct kk_sync_timeline, base);
   mtl_shared_event_set_signaled_value(timeline->mtl_handle, value);
   kk_sync_timeline_set_pending(timeline, value);
   return VK_SUCCESS;
}

static VkResult
kk_timeline_get_value(struct vk_device *device, struct vk_sync *sync,
                      uint64_t *value)
{
   struct kk_sync_timeline *timeline =
      container_of(sync, struct kk_sync_timeline, base);
   *value = mtl_shared_event_get_signaled_value(timeline->mtl_handle);
   return VK_SUCCESS;
}

/* Says what a wait that has lasted KK_LONG_WAIT_S waits for, once per device
 * and flag. A pending value at or above the waited one means that the signal
 * was committed and the queue has not run it, and the queue's own waits say
 * whether an event holds it back; one below it, that nothing committed or
 * signaled by the host reaches the value. */
static void
kk_timeline_report_long_wait(struct kk_device *dev, uint32_t *logged,
                             const char *what,
                             struct kk_sync_timeline *timeline,
                             uint64_t wait_value, uint64_t pending_value)
{
   if (p_atomic_read(logged) || p_atomic_xchg(logged, 1))
      return;

   char *queue = dev->has_queue ? kk_queue_describe(&dev->queue) : NULL;
   mesa_logw("%s has lasted %u s: event %p value %" PRIu64
             " (signaled %" PRIu64 ", pending %" PRIu64 "), %s",
             what, KK_LONG_WAIT_S, timeline->mtl_handle, wait_value,
             mtl_shared_event_get_signaled_value(timeline->mtl_handle),
             pending_value, queue ? queue : "queue state unknown");
   ralloc_free(queue);
}

static VkResult
kk_timeline_wait_pending(struct vk_device *device,
                         struct kk_sync_timeline *timeline,
                         uint64_t wait_value, uint64_t abs_timeout_ns)
{
   /* Wake up now and then so that a lost device ends the wait. */
   const uint64_t slice_ns = 100000000ull;
   struct kk_device *dev = container_of(device, struct kk_device, vk);
   uint64_t start_ns = 0u;
   VkResult result = VK_SUCCESS;

   mtx_lock(&timeline->pending_mutex);
   while (timeline->pending_value < wait_value) {
      result = vk_device_check_status(device);
      if (result != VK_SUCCESS)
         break;

      const uint64_t now = os_time_get_nano();
      if (now >= abs_timeout_ns) {
         result = VK_TIMEOUT;
         break;
      }

      const uint64_t uptime_ns = kk_queue_uptime_ns();
      if (start_ns == 0u)
         start_ns = uptime_ns;
      else if (uptime_ns - start_ns >= KK_LONG_WAIT_S * 1000000000ull)
         kk_timeline_report_long_wait(
            dev, &dev->long_wait_pending_logged,
            "A wait for a semaphore signal to be submitted", timeline,
            wait_value, timeline->pending_value);

      const uint64_t deadline = MIN2(abs_timeout_ns, now + slice_ns);
      const struct timespec ts = {
         .tv_sec = deadline / 1000000000ull,
         .tv_nsec = deadline % 1000000000ull,
      };
      u_cnd_monotonic_timedwait(&timeline->pending_cond,
                                &timeline->pending_mutex, &ts);
   }
   mtx_unlock(&timeline->pending_mutex);

   return result;
}

static VkResult
kk_timeline_wait(struct vk_device *device, struct vk_sync *sync,
                 uint64_t wait_value, enum vk_sync_wait_flags wait_flags,
                 uint64_t abs_timeout_ns)
{
   struct kk_sync_timeline *timeline =
      container_of(sync, struct kk_sync_timeline, base);

   if (wait_flags & VK_SYNC_WAIT_PENDING)
      return kk_timeline_wait_pending(device, timeline, wait_value,
                                      abs_timeout_ns);

   /* abs_timeout_ns is the point in time when we should stop waiting, not the
    * absolute time in ns. Therefore, we need to compute the delta from now to
    * when we should stop waiting and convert to ms for Metal to be happy
    * (Similar to what dzn does).
    */
   uint64_t timeout_ms = 0u;
   if (abs_timeout_ns == OS_TIMEOUT_INFINITE) {
      timeout_ms = OS_TIMEOUT_INFINITE;
   } else {
      uint64_t cur_time = os_time_get_nano();
      uint64_t rel_timeout_ns =
         abs_timeout_ns > cur_time ? abs_timeout_ns - cur_time : 0;

      timeout_ms =
         (rel_timeout_ns / 1000000) + (rel_timeout_ns % 1000000 ? 1 : 0);
   }
   /* Each slice also checks the device, which loses it when a command buffer
    * has run too long (kk_queue_check_timeout). */
   const uint64_t slice_ms = 100u;
   struct kk_device *dev = container_of(device, struct kk_device, vk);
   uint64_t start_ns = 0u;
   for (;;) {
      const uint64_t wait_ms = MIN2(timeout_ms, slice_ms);
      if (mtl_shared_event_wait_until_signaled_value(timeline->mtl_handle,
                                                     wait_value, wait_ms))
         return VK_SUCCESS;

      VkResult status = vk_device_check_status(device);
      if (status != VK_SUCCESS)
         return status;

      if (timeout_ms != OS_TIMEOUT_INFINITE) {
         if (timeout_ms <= slice_ms)
            return VK_TIMEOUT;
         timeout_ms -= wait_ms;
      }

      /* The uptime is first read here, so a poll and a wait that ends within
       * a slice do not read it. */
      const uint64_t uptime_ns = kk_queue_uptime_ns();
      if (start_ns == 0u) {
         start_ns = uptime_ns - wait_ms * 1000000ull;
      } else if (uptime_ns - start_ns >= KK_LONG_WAIT_S * 1000000000ull) {
         mtx_lock(&timeline->pending_mutex);
         const uint64_t pending_value = timeline->pending_value;
         mtx_unlock(&timeline->pending_mutex);
         kk_timeline_report_long_wait(dev, &dev->long_wait_logged,
                                      "A wait for a semaphore", timeline,
                                      wait_value, pending_value);
      }
   }
}

/* The runtime moves the payload of a binary semaphore that a submit waits on
 * into a temporary once the queue has a submit thread. Swapping the shared
 * events hands the payload over and leaves src with an unsignaled event.
 */
VkResult
kk_sync_binary_move(struct vk_device *device, struct vk_sync *dst,
                    struct vk_sync *src)
{
   struct vk_sync_binary *dst_binary = vk_sync_as_binary(dst);
   struct vk_sync_binary *src_binary = vk_sync_as_binary(src);
   struct kk_sync_timeline *dst_timeline =
      container_of(&dst_binary->timeline, struct kk_sync_timeline, base);
   struct kk_sync_timeline *src_timeline =
      container_of(&src_binary->timeline, struct kk_sync_timeline, base);

   mtx_lock(&src_timeline->pending_mutex);
   mtx_lock(&dst_timeline->pending_mutex);

   mtl_shared_event *handle = dst_timeline->mtl_handle;
   dst_timeline->mtl_handle = src_timeline->mtl_handle;
   src_timeline->mtl_handle = handle;

   const uint64_t pending = dst_timeline->pending_value;
   dst_timeline->pending_value = src_timeline->pending_value;
   src_timeline->pending_value = pending;

   dst_binary->next_point = src_binary->next_point;
   src_binary->next_point = src_timeline->pending_value + 1;

   mtx_unlock(&dst_timeline->pending_mutex);
   mtx_unlock(&src_timeline->pending_mutex);

   return VK_SUCCESS;
}

/* No VK_SYNC_FEATURE_WAIT_BEFORE_SIGNAL: a Metal 4 queue that waits for an
 * event value goes on without it, and reports no error, if nothing signaled
 * the value about four seconds after the wait was encoded. The runtime then
 * holds a submit back on its submit thread until every value it waits for is
 * pending, so the queue only waits for values that the host signaled or that
 * work committed before it signals.
 */
const struct vk_sync_type kk_sync_type = {
   .size = sizeof(struct kk_sync_timeline),
   .features = VK_SYNC_FEATURE_TIMELINE | VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT | VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_PENDING,
   .init = kk_timeline_init,
   .finish = kk_timeline_finish,
   .signal = kk_timeline_signal,
   .get_value = kk_timeline_get_value,
   .reset = NULL,
   .move = NULL,
   .wait = kk_timeline_wait,
   .wait_many = NULL,
   .import_opaque_fd = NULL,
   .export_opaque_fd = NULL,
   .import_sync_file = NULL,
   .export_sync_file = NULL,
   .import_win32_handle = NULL,
   .export_win32_handle = NULL,
   .set_win32_export_params = NULL,
};
