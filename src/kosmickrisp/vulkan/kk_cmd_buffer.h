/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_CMD_BUFFER_H
#define KK_CMD_BUFFER_H 1

#include "kk_private.h"

#include "kk_descriptor_set.h"
#include "kk_image.h"
#include "kk_nir_lower_vbo.h"
#include "kk_shader.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "kosmickrisp/libkk/kk_query.h"

#include "util/u_dynarray.h"

#include "vk_command_buffer.h"

#include <stdio.h>

struct kk_query_pool;

/* The rasterizer state the shaders that emulate rasterization read
 * (kk_nir_lower_line_stipple and the polygon mode point geometry shader):
 * the scale (x, y) and offset (x, y) of each viewport transform, the stipple
 * factor << 16 | the pattern, the VkCullModeFlags and whether
 * counter-clockwise triangles face front, after the tessellator's winding */
struct kk_raster_data {
   float viewport_xform[KK_MAX_VIEWPORTS * 4];
   uint32_t stipple;
   uint32_t cull_mode;
   uint32_t front_ccw;
};

struct kk_root_descriptor_table {
   uint64_t addr;

   union {
      struct {
         /* Vertex input state */
         uint32_t buffer_strides[KK_MAX_VBUFS];
         uint64_t attrib_base[KK_MAX_ATTRIBS];
         uint32_t attrib_clamps[KK_MAX_ATTRIBS];

         float blend_constant[4];
         float clip_z_coeff;

         float viewport_z_range[KK_MAX_VIEWPORTS * 2];
         bool emulate_depth_clamp;
         bool emulate_viewport_z;

         /* struct kk_raster_data, uploaded only for the pipelines that read
          * it */
         uint64_t raster_data;
      } draw;
      struct {
         uint32_t base_group[3];
      } cs;
   };

   /* Client push constants */
   uint8_t push[KK_MAX_PUSH_SIZE];

   /* Descriptor set base addresses */
   uint64_t sets[KK_MAX_SETS];

   /* Dynamic buffer bindings */
   struct kk_buffer_address dynamic_buffers[KK_MAX_DYNAMIC_BUFFERS];

   /* Start index in dynamic_buffers where each set starts */
   uint8_t set_dynamic_buffer_start[KK_MAX_SETS];

   uint64_t sparse_residency;
   uint64_t atomic64;
   uint32_t zero;

   /* What the vertex stage of a draw adds to z / w, see kk_flush_depth_bias */
   float depth_bias_offset[KK_MAX_VIEWPORTS];
};

struct kk_descriptor_state {
   bool root_dirty;
   struct kk_root_descriptor_table root;

   uint32_t set_sizes[KK_MAX_SETS];
   struct kk_descriptor_set *sets[KK_MAX_SETS];

   uint32_t push_dirty;
   struct kk_push_descriptor_set *push[KK_MAX_SETS];
};

#define KK_SINK_RO_OFFSET 64
#define KK_SINK_SIZE      128

struct kk_per_draw_data {
   uint32_t draw_id;
   uint32_t index_size;
   /* Mask of outputs flowing VS->TCS, VS->GS, or TES->GS . */
   uint64_t vertex_outputs;

   /* Address of vertex param buffer if geom/tess is used, else 0 */
   uint64_t vertex_params;

   /* Address of tessellation param buffer if tessellation used, else 0 */
   uint64_t tess_params;

   uint64_t base_vertex_addr;
   uint64_t base_instance_addr;

   /* Address of geometry param buffer if a GS is used, else 0 */
   uint64_t geometry_params;

   /* Whether the last vertex of a primitive is its provoking vertex */
   uint32_t provoking_last;
   uint32_t rasterization_stream;

   uint64_t sink;
   uint64_t fs_invocations;
   uint64_t provoking_ids;
};

struct kk_attachment {
   VkRenderingAttachmentFlagsKHR flags;
   VkFormat vk_format;
   struct kk_image_view *iview;

   VkResolveModeFlagBits resolve_mode;
   struct kk_image_view *resolve_iview;

   VkAttachmentLoadOp load_op;
   VkAttachmentStoreOp store_op;
   VkClearValue clear_value;
};

struct kk_rendering_state {
   VkRenderingFlagBits flags;

   VkRect2D area;
   uint32_t layer_count;
   uint32_t view_mask;
   uint32_t samples;

   uint32_t color_att_count;
   struct kk_attachment color_att[KK_MAX_RTS];
   uint8_t color_map[KK_MAX_RTS];
   /* The Metal color attachments of the pass, MTL_PIXEL_FORMAT_INVALID where
    * it has none */
   enum mtl_pixel_format color_formats[KK_MAX_RTS];
   struct kk_attachment depth_att;
   struct kk_attachment stencil_att;
   struct kk_attachment fsr_att;

   bool ms_bresenham_lines;
   /* Barrier tracking to understand if we need to split render passes. */
   bool write_available;
   bool ds_write_available;
   bool storage_write_available;
   bool seen_barrier;
   bool sample_locations_enable;
   uint32_t sample_locations_count;
   VkSampleLocationEXT sample_locations[KK_MAX_SAMPLES];
   bool force_attachment_store;
   bool rendering_to_whole_framebuffer;
   /* The open encoder of the pass loads an attachment, or the next one does
    * when none is open. */
   bool loads_attachments;
   /* The pass began at vkCmdBeginCustomResolveEXT. */
   bool custom_resolve;
};

/* Dirty tracking bits for state not tracked by vk_dynamic_graphics_state or
 * shaders_dirty.
 */
enum kk_dirty {
   KK_DIRTY_VB = BITFIELD_BIT(0),
   KK_DIRTY_OCCLUSION = BITFIELD_BIT(1),
};

struct kk_graphics_state {
   struct kk_rendering_state render;
   struct kk_descriptor_state descriptors;
   struct kk_per_draw_data per_draw_data;

   mtl_depth_stencil_state *depth_stencil_state;
   bool fs_stats_bound;
   /* The bound render pipeline supports indirect command buffers */
   bool icb_bound;
   mtl_render_pass_descriptor *render_pass_descriptor;
   bool is_depth_stencil_dynamic;
   bool is_cull_front_and_back;
   bool need_to_start_render_pass;

   /* The part of the depth bias that Metal does not add, see
    * kk_flush_depth_bias */
   float depth_bias_offset;

   enum kk_dirty dirty;
   uint32_t pipeline_sample_count;

   struct {
      enum mtl_visibility_result_mode mode;

      /* If enabled, index of the current occlusion query in the occlusion heap.
       * There can only be one active at a time (hardware constraint).
       */
      uint16_t index;
   } occlusion;

   /* Index buffer */
   struct {
      struct kk_addr_range gpu;
      uint8_t bytes_per_index;
      uint64_t null_addr;
   } index;

   /* Vertex buffers */
   struct {
      struct kk_addr_range addr_range[KK_MAX_VBUFS];
   } vb;

   /* Tessellation state */
   struct {
      /* Grid buffer for when the draw is indirect */
      struct kk_ptr indirect_ptr;
      uint64_t out_draws_addr;
      uint64_t statistic;
      struct kk_tess_info info;
      enum mesa_prim prim;
   } tess;

   /* Rasterization draw of the GS output */
   struct {
      struct kk_addr_range index;
      uint32_t index_count;
      uint32_t instance_count;
   } gs;

   struct {
      struct kk_addr_range buffers[KK_MAX_XFB_BUFFERS];
      uint64_t offsets;
      uint64_t queries[KK_MAX_XFB_STREAMS];
   } xfb;

   /* Needed by vk_command_buffer::dynamic_graphics_state */
   struct vk_vertex_input_state _dynamic_vi;
   struct vk_sample_locations_state _dynamic_sl;
};

struct kk_compute_state {
   struct kk_descriptor_state descriptors;
};

enum kk_stat {
   KK_STAT_IA_VERTICES,
   KK_STAT_IA_PRIMITIVES,
   KK_STAT_VS_INVOCATIONS,
   KK_STAT_GS_INVOCATIONS,
   KK_STAT_GS_PRIMITIVES,
   KK_STAT_C_INVOCATIONS,
   KK_STAT_C_PRIMITIVES,
   KK_STAT_FS_INVOCATIONS,
   KK_STAT_TCS_PATCHES,
   KK_STAT_TES_INVOCATIONS,
   KK_STAT_CS_INVOCATIONS,
   KK_STAT_COUNT,
};

struct kk_stats_state {
   uint64_t addr[KK_STAT_COUNT];
   uint64_t pending[KK_STAT_COUNT];
   bool active;
};


struct kk_stats_op {
   uint64_t draws;
   uint64_t counter[6];
   uint64_t value;
   uint32_t stride_el;
   uint32_t count;
   uint32_t prim;
   uint32_t patch_size;
   uint64_t index_buffer;
   uint32_t index_buffer_size_el;
   uint32_t index_size_B;
   uint32_t restart_index;
};

struct kk_conditional_rendering_state {
   uint64_t address;
   bool inverted;
   bool enabled;
};

struct kk_encoder;

struct kk_uploader {
   /** List of kk_cmd_bo */
   struct list_head bos;

   /* Current addresses */
   struct kk_bo *bo;
   uint32_t offset;
};

/* A pending resolve of one timestamp counter-heap entry into a query pool BO.
 * Recorded by vkCmdWriteTimestamp2 and flushed, merged, when the command buffer
 * ends or before a query reset or copy. */
struct kk_ts_resolve {
   mtl_counter_heap *heap;
   uint32_t index;
   uint64_t dst_addr;
};

/* `count` consecutive reports from dst_addr on that take the value of the
 * report at src_addr once the resolves are done (kk_cmd_flush_ts_resolves). */
struct kk_ts_fill {
   uint64_t src_addr;
   uint64_t dst_addr;
   uint32_t count;
};

struct kk_ts_stage_entry {
   mtl_counter_heap *heap;
   enum mtl_render_stages stage;
   uint32_t index;
};

/* What a render pass draws or resolves to: some layers of a level of an image
 * plane, in the memory from start to end. */
struct kk_render_target {
   /* NULL when the driver does not know the memory of the plane. The target
    * then overlaps with every other one. */
   const struct kk_image_plane *plane;
   uint64_t start;
   uint64_t end;
   uint32_t level;
   uint32_t base_layer;
   uint32_t layer_count;
};

/* The last shaders with a loop that a command buffer uses, in the order of
 * their last use. When the command buffer does not end, one of them is the
 * likely cause. */
struct kk_loop_shaders {
   struct kk_shader_name names[16];
   uint32_t count;
};

struct kk_cmd_buffer {
   struct vk_command_buffer vk;
   struct kk_loop_shaders loop_shaders;

   struct {
      mtl_command_allocator *allocator;
      mtl_command_buffer *cmd_buf;
      mtl_render_encoder *render;
      mtl_compute_encoder *compute;
      /* Metal command buffers ended before cmd_buf, in commit order: the
       * command buffer a render pass split off (cs_start_render) and the
       * pre-render command buffer of each render encoder. */
      struct util_dynarray done_bufs;
      /* cmd_buf has encoded work */
      bool cmd_buf_used;
      /* The render encoders of cmd_buf (KK_MAX_CMD_BUF_PASSES) */
      uint32_t cmd_buf_passes;
      /* Debug groups pushed on cmd_buf itself, outside an encoder */
      uint32_t cmd_buf_debug_depth;
      /* The render encoder is the first work of cmd_buf, so a pre-render
       * command buffer committed before cmd_buf runs before the render
       * encoder and after all earlier work. */
      bool render_cb_fresh;
      /* A draw of the render encoder reads geometry heap data that compute
       * work before the encoder wrote, so the pre-render command buffer must
       * not reset the heap (kk_draw_flushed). */
      bool render_heap_read;
      /* The most viewports the render encoder has had, and the entries its
       * scissors take in Metal's store (kk_set_scissor_rects) */
      uint32_t render_viewports;
      uint32_t render_scissors;
      /* Upper bound of the geometry heap bytes the pre-render command buffer
       * of the render encoder allocates */
      uint64_t pre_render_heap_B;
      /* Compute work that a draw of the render encoder needs before it, such
       * as the unroll of a list with primitive restart, goes into a Metal
       * command buffer of its own that is committed before cmd_buf, so the
       * render encoder does not end for it. */
      mtl_command_allocator *pre_render_allocator;
      mtl_command_buffer *pre_render_cb;
      mtl_compute_encoder *pre_render_compute;
      mtl_argument_table *pre_render_arg_table;
      bool pre_render_active;
   } metal;
   /* A draw inside a render pass needed compute work before it. From then on
    * each render pass starts a new Metal command buffer, so its draws can use
    * a pre-render command buffer. Kept across resets: zink and other
    * layered drivers record into the same command buffers again. */
   bool wants_pre_render;
   /* Pending timestamp resolves (struct kk_ts_resolve) and fills (struct
    * kk_ts_fill). */
   struct util_dynarray ts_resolves;
   struct util_dynarray ts_fills;
   /* The open encoder wrote a timestamp, so it ends with a barrier to the
    * resolves (end_encoder). */
   bool ts_written;
   /* Timestamps already sampled by the current render encoder. (struct
    * kk_ts_stage_entry). */
   struct util_dynarray ts_stage_map;
   /* The sample of the last timestamp at NONE or TOP_OF_PIPE that a compute
    * encoder wrote, until the next encoder starts; heap is NULL otherwise.
    * Timestamps at those stages until then share it (kk_CmdWriteTimestamp2):
    * `count` of them have consecutive reports from first_addr on while
    * `consecutive` holds, and the others resolve the sample themselves.
    */
   struct {
      mtl_counter_heap *heap;
      uint32_t index;
      uint64_t first_addr;
      uint32_t count;
      bool consecutive;
   } ts_shared;
   /* The device's timestamp counter-heap entries this command buffer samples
    * into (uint32_t), held until it is reset or destroyed, when it can no
    * longer be pending. */
   struct util_dynarray ts_entries;
   /* The indirect command buffers its draws use (struct kk_icb *) */
   struct util_dynarray icbs;
   /* Deferred writes due to being mid render encoder */
   struct util_dynarray post_render_writes;
   struct util_dynarray post_render_stats;
   struct util_dynarray pending_query_copies;

   void *drawable;
   mtl_argument_table *argument_table;

   struct {
      struct kk_graphics_state gfx;
      struct kk_compute_state cs;
      struct kk_conditional_rendering_state cond_render;
      struct kk_stats_state stats;
      struct kk_shader *shaders[MESA_SHADER_STAGES];
      /* Address of the binding 0 for when compute dispatches modify it.
       * We are trying to be nice to ourselves. */
      uint64_t root_addr;
      /* Only tracks graphics shaders since compute is always bound for now. */
      uint32_t dirty_shaders;
   } state;

   struct kk_uploader uploader;

   /* Owned large BOs */
   struct util_dynarray large_bos;

   /* Owned textures, placed in the large BOs */
   struct util_dynarray textures;

   /* Does the command buffer use the geometry heap? */
   bool uses_heap;
   bool keep_heap;
   /* Set at vkBeginCommandBuffer. One-time-submit buffers skip command
    * enqueueing in the trampolines since they can never be replayed. */
   bool one_time_submit;
   /* Set when the application binds a pipeline that still compiles, in a
    * primary command buffer with one_time_submit. Its later commands only go
    * into the command queue, and vkEndCommandBuffer encodes them, after what
    * was encoded before. So the wait for the pipeline does not hold up the
    * thread that records, which often creates the next pipeline, and the
    * pipelines of the command buffer compile side by side.
    *
    * The queue copies what the commands point to and holds references to the
    * layouts and templates they name. Other objects and descriptor sets may not
    * be destroyed or changed before the command buffer has run. */
   bool postponed;
   /* Metal command buffers are single-shot: a resubmission must re-record
    * by replaying the enqueued commands (see rerecord_cmd_buffer). */
   bool submitted;

   struct {
      struct {
         enum mtl_stages before;
         enum mtl_stages after;
      } pending;
      enum mtl_stages needs_consumer_barrier[10];
      enum mtl_stages chained_stages[10];
      /* With kk_sync_render_passes, the targets of the render passes since the
       * last barrier from fragment to fragment work (struct kk_render_target).
       * While targets_known is false, a pass has to wait for more than them:
       * for earlier command buffers, for a resolve by draw or a custom one,
       * which read attachments that are not listed, or for targets that the
       * list had no memory for. */
      struct util_dynarray targets;
      bool targets_known;
   } barrier;

   /* Consecutive query resets or copies share one barrier before them and one
    * after them (kk_cmd_flush_query_barrier). `op` is the kind of the open
    * run. `encoding` is set while the run encodes its own dispatches, which
    * must not flush it; every other dispatch flushes it first. */
   struct {
      uint8_t op;
      bool encoding;
      enum mtl_stages synced_stages;
      enum mtl_stages post_stages;
   } query_barrier;
};

enum kk_query_op {
   KK_QUERY_OP_NONE = 0,
   KK_QUERY_OP_COPY,
   KK_QUERY_OP_RESET,
};

VK_DEFINE_HANDLE_CASTS(kk_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

extern const struct vk_command_buffer_ops kk_cmd_buffer_ops;

/* Whether the pipeline bound to the bind point still compiles */
bool kk_cmd_bound_unfinished(const struct kk_cmd_buffer *cmd,
                             VkPipelineBindPoint bind_point);

static inline struct kk_device *
kk_cmd_buffer_device(struct kk_cmd_buffer *cmd)
{
   return (struct kk_device *)cmd->vk.base.device;
}

static inline struct kk_cmd_pool *
kk_cmd_buffer_pool(struct kk_cmd_buffer *cmd)
{
   return (struct kk_cmd_pool *)cmd->vk.pool;
}

static inline struct kk_descriptor_state *
kk_get_descriptors_state(struct kk_cmd_buffer *cmd,
                         VkPipelineBindPoint bind_point)
{
   switch (bind_point) {
   case VK_PIPELINE_BIND_POINT_GRAPHICS:
      return &cmd->state.gfx.descriptors;
   case VK_PIPELINE_BIND_POINT_COMPUTE:
      return &cmd->state.cs.descriptors;
   default:
      UNREACHABLE("Unhandled bind point");
   }
};

void cs_start_render(struct kk_cmd_buffer *cmd);
mtl_render_encoder *cs_get_render(struct kk_cmd_buffer *cmd);
mtl_compute_encoder *cs_get_compute(struct kk_cmd_buffer *cmd);
mtl_compute_encoder *cs_get_compute_no_query_flush(struct kk_cmd_buffer *cmd);
bool kk_cmd_pre_render_begin(struct kk_cmd_buffer *cmd);
void kk_cmd_pre_render_end(struct kk_cmd_buffer *cmd);
void kk_cmd_flush_query_copies(struct kk_cmd_buffer *cmd);
void kk_cmd_flush_query_barrier(struct kk_cmd_buffer *cmd, bool ending_encoder);
void kk_cmd_flush_ts_resolves(struct kk_cmd_buffer *cmd);
bool kk_cmd_has_pending_ts_resolves(const struct kk_cmd_buffer *cmd);
void cs_end(struct kk_cmd_buffer *cmd);

/**
 * With kk_sync_render_passes, makes the render pass that begins wait for the
 * earlier ones if one of them may have drawn to a target of it. The render
 * state has to be set, and the encoder must not have started.
 */
void kk_cmd_order_render_pass(struct kk_cmd_buffer *cmd);

void kk_cmd_bind_root_to_argument_table(struct kk_cmd_buffer *cmd,
                                        uint64_t addr);

/**
 * Emits a simple pipeline barrier with Metal stage flags
 * It takes care of Metal barrier types and works both with or without an active
 * compute encoder. It must not be called with an active render encoder (inside
 * a render pass). It also does not follow the rules for Vulkan execution
 * dependency chains.
 */
void kk_cmd_barrier(struct kk_cmd_buffer *cmd, enum mtl_stages after_stages,
                    enum mtl_stages before_stages);

/**
 * Turns a single MTLStage into an index.
 */
static inline uint
mtl_stage_to_index(enum mtl_stages stage)
{
   assert(__builtin_popcount(stage) == 1u);
   uint index = ffs(stage) - 1u;
   /* The MTLStage bit mask has a large gap. MTL_STAGE_RESOURCE_STATE is bit 27
    * and there are no entries for bits 5-26. So subtract those 21 bits. */
   if (index >= 26u)
      index -= 21;
   return index;
}

/**
 * There has been work for the given Metal stage.
 * Clear the mask of stages we'd otherwise have to wait for in the next barrier.
 */
static inline void
kk_cmd_barrier_chain_clear_stage(struct kk_cmd_buffer *cmd,
                                 enum mtl_stages stage)
{
   /* We have seen work for the given stage.
    * Clear the mask of stages which we'd have to wait for otherwise. */
   uint index = mtl_stage_to_index(stage);
   cmd->barrier.chained_stages[index] = 0u;
}

/**
 * Add `after_stages` to the mask of stages a future barrier, that waits for
 * `before_stages` will also need to wait for.
 * Also returns the mask of additional stages the current barrier
 * (`after_stages` -> `before_stages`) also needs to wait for.
 */
enum mtl_stages
kk_cmd_add_chained_barrier_stages(struct kk_cmd_buffer *cmd,
                                  enum mtl_stages after_stages,
                                  enum mtl_stages before_stages);

void kk_cmd_add_loop_shader(struct kk_cmd_buffer *cmd,
                            const struct kk_shader *shader);

static inline void
kk_cmd_use_shader(struct kk_cmd_buffer *cmd, const struct kk_shader *shader)
{
   if (unlikely(shader->info.has_loop))
      kk_cmd_add_loop_shader(cmd, shader);
}

static void
kk_cmd_buffer_dirty_all_gfx(struct kk_cmd_buffer *cmd)
{
   /* Ensure we flush all graphics state */
   vk_dynamic_graphics_state_dirty_all(&cmd->vk.dynamic_graphics_state);
   cmd->state.dirty_shaders = ~0u;
   cmd->state.gfx.dirty = ~0u;
   cmd->state.gfx.descriptors.root_dirty = true;

   /* We just flushed out the heap use. If we want to use it again, we'll need
    * to queue a free for it again.
    */
   if (!cmd->keep_heap)
      cmd->uses_heap = false;
}

void kk_cmd_release_dynamic_ds_state(struct kk_cmd_buffer *cmd);

mtl_depth_stencil_state *
kk_compile_depth_stencil_state(struct kk_device *device,
                               const struct vk_depth_stencil_state *ds,
                               bool has_depth, bool has_stencil);

/* Copies the depth or the stencil of a region between multisampled images of
 * the same combined format, and leaves the other aspect alone. */
void kk_meta_copy_multisampled_aspect(struct kk_cmd_buffer *cmd,
                                      struct kk_image *src,
                                      struct kk_image *dst,
                                      const VkImageCopy2 *region);

void kk_meta_resolve_rendering(struct kk_cmd_buffer *cmd,
                               const VkRenderingInfo *pRenderingInfo);

struct kk_ptr kk_pool_alloc(struct kk_cmd_buffer *cmd, uint32_t size,
                            uint32_t alignment);

struct kk_ptr kk_pool_upload(struct kk_cmd_buffer *cmd, const void *data,
                             uint32_t size, uint32_t alignment);

uint64_t kk_upload_descriptor_root(struct kk_cmd_buffer *cmd,
                                   VkPipelineBindPoint bind_point);

void kk_cmd_buffer_flush_push_descriptors(struct kk_cmd_buffer *cmd,
                                          struct kk_descriptor_state *desc);

void kk_apply_attachment_store_ops(struct kk_cmd_buffer *cmd,
                                   bool pass_goes_on);

bool kk_attachment_needs_shader_resolve(const struct kk_attachment *attachment);

bool kk_attachment_do_renderpass_resolve(
   const struct kk_rendering_state *render,
   const struct kk_attachment *attachment, VkImageAspectFlags aspect);

enum kk_grid_mode {
   KK_GRID_DIRECT = 0u,
   KK_GRID_INDIRECT,
};
struct kk_grid {
   enum kk_grid_mode mode;
   union {
      struct mtl_size size;
      uint64_t addr;
   };
};

static struct kk_grid
kk_grid_3d(uint32_t x, uint32_t y, uint32_t z)
{
   return (struct kk_grid){
      .mode = KK_GRID_DIRECT,
      .size = {x, y, z},
   };
}

static struct kk_grid
kk_grid_2d(uint32_t x, uint32_t y)
{
   return kk_grid_3d(x, y, 1u);
}

static struct kk_grid
kk_grid_1d(uint32_t x)
{
   return kk_grid_3d(x, 1u, 1u);
}

static struct kk_grid
kk_grid_indirect(uint64_t addr)
{
   return (struct kk_grid){
      .mode = KK_GRID_INDIRECT,
      .addr = addr,
   };
}

static bool
kk_grid_is_indirect(struct kk_grid grid)
{
   return grid.mode != KK_GRID_DIRECT;
}

void kk_dispatch_precomp(struct kk_cmd_buffer *cmd, struct kk_grid grid,
                         bool pre_gfx, enum libkk_program idx, void *data,
                         size_t data_size);

#define MESA_DISPATCH_PRECOMP kk_dispatch_precomp

void kk_cmd_write(struct kk_cmd_buffer *cmd, struct libkk_imm_write write);
void kk_cmd_stats_op(struct kk_cmd_buffer *cmd, const struct kk_stats_op *op);

void kk_cmd_buffer_set_label(struct kk_cmd_buffer *cb, const char *label);

#endif
