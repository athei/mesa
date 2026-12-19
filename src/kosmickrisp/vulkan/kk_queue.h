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
#include "util/list.h"

struct kk_queue {
   struct vk_queue vk;
   struct mtl_command_queue *mtl_handle;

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
   /* The Metal command buffers of the commit being made, in commit order
    * (kk_queue_gather_cmd_bufs). Submits to a queue are serialized. */
   struct util_dynarray commit_bufs;
   mtx_t mutex;
   cnd_t cond;
};

static inline struct kk_device *
kk_queue_device(struct kk_queue *queue)
{
   return (struct kk_device *)queue->vk.base.device;
}

VkResult kk_queue_init(struct kk_device *dev, struct kk_queue *queue,
                       const VkDeviceQueueCreateInfo *pCreateInfo,
                       uint32_t index_in_family);

void kk_queue_wait_for_idle(struct kk_queue *queue);

VkResult kk_queue_check_timeout(struct kk_queue *queue);

void kk_queue_finish(struct kk_device *dev, struct kk_queue *queue);

#endif
