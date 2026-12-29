/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_DEVICE_H
#define KK_DEVICE_H 1

#include "kk_private.h"

#include "kk_compile_queue.h"
#include "kk_query_table.h"
#include "kk_queue.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "kosmickrisp/clc/kk_precompiled_shader.h"
#include "libkk_shaders.h"

#include "util/u_dynarray.h"
#include "util/u_idalloc.h"
#include "util/vma.h"

#include "vk_device.h"
#include "vk_meta.h"
#include "vk_queue.h"

struct kk_bo;
struct kk_physical_device;
struct vk_pipeline_cache;

struct kk_residency_set {
   simple_mtx_t mutex;
   mtl_residency_set *handle;
};

struct mtl_sampler_packed {
   enum mtl_sampler_address_mode mode_u;
   enum mtl_sampler_address_mode mode_v;
   enum mtl_sampler_address_mode mode_w;
   enum mtl_sampler_border_color border_color;

   enum mtl_sampler_min_mag_filter min_filter;
   enum mtl_sampler_min_mag_filter mag_filter;
   enum mtl_sampler_mip_filter mip_filter;
   enum mtl_sampler_reduction_mode reduction_mode;

   enum mtl_compare_function compare_func;
   float lod_bias;
   float min_lod;
   float max_lod;
   uint32_t max_anisotropy;
   bool normalized_coordinates;
};

struct kk_rc_sampler {
   struct mtl_sampler_packed key;

   mtl_sampler *handle;

   /* Reference count for this hardware sampler, protected by the heap mutex */
   uint16_t refcount;

   /* Index of this hardware sampler in the hardware sampler heap */
   uint16_t index;
};

struct kk_sampler_heap {
   simple_mtx_t lock;

   struct kk_query_table table;

   /* Map of mtl_sampler_packed to kk_rc_sampler */
   struct hash_table *ht;
};

struct kk_precompiled_cache {
   struct kk_precompiled_shader shaders[LIBKK_NUM_PROGRAMS];
};

struct kk_device {
   struct vk_device vk;

   mtl_device *mtl_handle;
   mtl_compiler *mtl_compiler_handle;
   uint32_t gpu_core_count;

   struct kk_compile_queue compile_queue;

   /* Dispatch table exposed to the user. Required since we need to record all
    * commands due to Metal limitations */
   struct vk_device_dispatch_table exposed_dispatch_table;

   struct kk_sampler_heap samplers;
   struct kk_query_table occlusion_queries;

   /* The Metal counter heaps that the timestamp queries of every pool of the
    * device are sampled into, created as needed (see kk_query_pool.c). */
   struct {
      simple_mtx_t lock;
      mtl_counter_heap *heaps[KK_TS_MAX_HEAPS];
      uint32_t heap_count;
      /* No heap is tried before this os_time_get_nano() time, set when
       * Metal refused one */
      uint64_t next_grow_ns;
      /* Set once a timestamp found no free entry and said so; logged once
       * per device */
      bool logged;
      /* Entries no command buffer holds, as uint32_t heap index *
       * KK_TS_HEAP_ENTRIES + entry index */
      struct util_dynarray free;
   } timestamps;

   /* Indirect command buffers no command buffer holds (struct kk_icb *),
    * and the kernel that fills them (kk_icb.c) */
   struct {
      simple_mtx_t lock;
      struct util_dynarray free;
      mtl_compute_pipeline_state *fill;
      struct kk_compile_job compile;
   } icbs;

   /* Track all heaps the user allocated so we can set them all as resident when
    * recording as required by Metal. */
   struct kk_residency_set residency_set;

   struct kk_precompiled_cache precompiled_cache;

   bool has_queue;
   struct kk_queue queue;

   struct vk_meta_device meta;

   /* Geomtry heap */
   struct kk_bo *heap;
   util_once_flag heap_init_once;

   bool gpu_capture_active;

   /* Set once the reason of a lost device went to the standard error */
   uint32_t lost_logged;

   /* Set once a long wait for a semaphore value, and one for its signal to be
    * submitted, went to the standard error (kk_sync.c) */
   uint32_t long_wait_logged;
   uint32_t long_wait_pending_logged;

   struct {
      struct kk_bo *bo;
      struct util_vma_heap heap;
      struct util_idalloc views;
      struct util_idalloc tags;
      simple_mtx_t lock;
   } sparse_residency;

   struct {
      struct kk_bo *bo;
      mtl_buffer *buffer;
   } sparse_spare;

   /* Set once a buffer or image with sparse aliasing, or a sparse residency
    * image with shader write usage, was created. Accesses through another alias
    * of the same memory, and reads of such an image where it has no memory,
    * need resource alias visibility in the barriers within an encoder too. */
   uint32_t sparse_alias_visibility;

   struct {
      struct kk_bo *bo;
      simple_mtx_t lock;
      uint32_t locked;
      /* Set once a 64-bit storage view of an image without atomic usage
       * was bound and said so (kk_descriptor_set.c) */
      uint32_t warned_no_atomic_usage;
   } atomic64;
};

void kk_device_lock_atomic64(struct kk_device *dev, uint32_t classes);

VK_DEFINE_HANDLE_CASTS(kk_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

static inline void
kk_device_count_sparse_residency(struct kk_device *dev, int delta)
{
   p_atomic_add((uint32_t *)dev->sparse_residency.bo->cpu, delta);
}

static inline struct kk_physical_device *
kk_device_physical(const struct kk_device *dev)
{
   return (struct kk_physical_device *)dev->vk.physical;
}

bool kk_device_capture_label(struct kk_device *dev, const char *name);
VkResult PRINTFLIKE(2, 3)
   kk_device_set_lost(struct kk_device *dev, const char *format, ...);
VkResult kk_device_init_meta(struct kk_device *dev);
void kk_device_finish_meta(struct kk_device *dev);
VkResult kk_device_init_lib(struct kk_device *dev);
void kk_device_finish_lib(struct kk_device *dev);
void kk_device_add_heap_to_residency_set(struct kk_device *dev, mtl_heap *heap);
void kk_device_remove_heap_from_residency_set(struct kk_device *dev,
                                              mtl_heap *heap);
void kk_device_add_buffer_to_residency_set(struct kk_device *dev,
                                           mtl_buffer *buffer);
void kk_device_remove_buffer_from_residency_set(struct kk_device *dev,
                                                mtl_buffer *buffer);
void kk_device_make_resources_resident(struct kk_device *dev);

enum mtl_stages kk_enabled_stages(struct kk_device *dev);

/* Required to create a sampler */
mtl_sampler *kk_sampler_create(struct kk_device *dev,
                               const struct mtl_sampler_packed *packed);
VkResult kk_sampler_heap_add(struct kk_device *dev,
                             struct mtl_sampler_packed desc,
                             struct kk_rc_sampler **out);
void kk_sampler_heap_remove(struct kk_device *dev, struct kk_rc_sampler *rc);

#endif // KK_DEVICE_H
