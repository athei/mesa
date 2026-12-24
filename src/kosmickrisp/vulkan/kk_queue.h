/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_QUEUE_H
#define KK_QUEUE_H 1

#include "kk_private.h"

#include "kk_cmd_pool.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "vk_queue.h"

#include "c11/threads.h"
#include "util/cnd_monotonic.h"
#include "util/list.h"

/* What the Metal queue waits for between two commits. It is only read to say
 * what a command buffer that timed out or a long wait waits for. */
#define KK_QUEUE_MAX_WAITS 16u

struct kk_queue_waits {
   /* Each event once, retained, with the highest value waited for. The
    * semaphore may be gone before the command buffer completes. */
   struct {
      mtl_shared_event *event;
      uint64_t value;
   } events[KK_QUEUE_MAX_WAITS];
   uint32_t count;
   /* Waits left out because the array was full of unmet ones */
   uint32_t omitted;
   bool drawable;
};

struct kk_queue {
   struct vk_queue vk;
   struct mtl_command_queue *mtl_handle;

   /* A page of a buffer or of a texture with shader write usage was unmapped,
    * and no page of a buffer was mapped since. Textures without that usage do
    * not count, their updates are deferred. */
   bool sparse_unmapped;

   /* Resources for command buffer re-recording. These are required for
    * SIMULTANEOUS_USE command buffers where the same command buffer can be
    * submitted multiple times at the same time. Metal's command buffers are a
    * one time use, so the queue will own the re-recorded ones. */
   struct kk_cmd_pool *cmd_pool;
   struct util_dynarray free_cmd_buffers;
   uint32_t commits_in_flight;
   uint32_t work_in_flight;
   /* struct kk_commit_data of the command buffers committed to Metal whose
    * feedback has not come yet, oldest first, and of finished ones to reuse.
    */
   struct list_head commits;
   struct list_head free_commits;
   /* Uptime of the last commit feedback, 0 before the first. */
   uint64_t last_completion_ns;
   /* The waits encoded since the last commit, which move into the record of
    * the next one. Guarded by mutex, since a long wait on another thread
    * prints them. */
   struct kk_queue_waits waits;
   /* The Metal command buffers of the commit being made, in commit order
    * (kk_queue_gather_cmd_bufs). Submits to a queue are serialized. */
   struct util_dynarray commit_bufs;
   mtx_t mutex;
   struct u_cnd_monotonic cond;
};

static inline struct kk_device *
kk_queue_device(struct kk_queue *queue)
{
   return (struct kk_device *)queue->vk.base.device;
}

VkResult kk_queue_init(struct kk_device *dev, struct kk_queue *queue,
                       const VkDeviceQueueCreateInfo *pCreateInfo,
                       uint32_t index_in_family);

/* Without an end when work does not complete, as freeing its resources needs */
void kk_queue_wait_for_idle(struct kk_queue *queue);

/* Gives up on a lost device, whose work may still run then. It loses the
 * device itself when a command buffer times out. */
VkResult kk_queue_wait_for_idle_or_lost(struct kk_queue *queue);

VkResult kk_queue_check_timeout(struct kk_queue *queue);

/* Says how many commits have no feedback yet and what the queue waits for
 * since the last one, which holds back signals with no commit of their own.
 * The caller frees the string, which is NULL when out of memory. */
char *kk_queue_describe(struct kk_queue *queue);

/* The clock of the commit and wait limits: it stops while the Mac sleeps. */
uint64_t kk_queue_uptime_ns(void);

void kk_queue_finish(struct kk_device *dev, struct kk_queue *queue);

#endif
