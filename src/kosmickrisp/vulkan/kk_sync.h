/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_SYNC_TYPES_H
#define KK_SYNC_TYPES_H 1

#include "kosmickrisp/bridge/mtl_types.h"

#include "util/cnd_monotonic.h"

#include "vk_sync.h"

struct kk_queue;

struct kk_sync_timeline {
   struct vk_sync base;
   mtl_shared_event *mtl_handle;

   /* Highest value the host signaled or work committed to the queue will
    * signal, for VK_SYNC_WAIT_PENDING.
    */
   uint64_t pending_value;
   mtx_t pending_mutex;
   struct u_cnd_monotonic pending_cond;
};

extern const struct vk_sync_type kk_sync_type;

void kk_sync_timeline_set_pending(struct kk_sync_timeline *timeline,
                                  uint64_t value);

VkResult kk_sync_binary_move(struct vk_device *device, struct vk_sync *dst,
                             struct vk_sync *src);

#endif
