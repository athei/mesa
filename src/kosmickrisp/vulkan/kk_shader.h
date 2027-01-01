/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_SHADER_H
#define KK_SHADER_H 1

#include "kk_compile_queue.h"
#include "kk_device_memory.h"
#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_format.h"
#include "kosmickrisp/bridge/mtl_types.h"
#include "kosmickrisp/compiler/kk_sampler_flags.h"
#include "kosmickrisp/compiler/msl_language_version.h"

#include "poly/nir/poly_nir.h"

#include "vk_pipeline_cache.h"

#include "vk_shader.h"

struct kk_cmd_buffer;

struct kk_tess_info {
   enum tess_primitive_mode mode : 8;
   enum gl_tess_spacing spacing  : 8;
   bool points;
   bool ccw;
};
static_assert(sizeof(struct kk_tess_info) == 4, "packed");

static struct kk_tess_info
kk_tess_info_merge(struct kk_tess_info a, struct kk_tess_info b)
{
   static_assert(TESS_PRIMITIVE_UNSPECIFIED == 0, "zero state");
   static_assert(TESS_SPACING_UNSPECIFIED == 0, "zero state");

   /* Just merge by OR'ing the raw bits */
   uint32_t x, y;
   memcpy(&x, &a, sizeof(x));
   memcpy(&y, &b, sizeof(y));

   x |= y;

   struct kk_tess_info out;
   memcpy(&out, &x, sizeof(out));
   return out;
}

/* Names a shader in the message of a lost device */
struct kk_shader_name {
   /* The hash vkd3d-proton gives the D3D shader or, without one, the first 8
    * bytes of the SPIR-V's BLAKE3, with which MESA_SPIRV_DUMP_PATH names its
    * files. 0 for a shader of the driver. */
   uint64_t hash;
   uint32_t hash_type;
   uint32_t stage;
};

/* What vkd3d-proton ends the names of its files with */
static inline const char *
kk_shader_name_suffix(const struct kk_shader_name *name)
{
   switch (name->hash_type) {
   case SHADER_INFO_HASH_TYPE_DXIL:
      return ".dxil";
   case SHADER_INFO_HASH_TYPE_DXBC:
      return ".dxbc";
   default:
      return "";
   }
}

struct kk_shader_info {
   mesa_shader_stage stage;
   struct kk_shader_name name;
   bool has_loop;
   bool uses_per_draw_data;
   bool has_fs_stats;
   uint8_t atomic64_locked;

   /* Required for fragment shader cull distance discards. */
   uint8_t num_cull_distances;

   /* Outputs a VS, or a TES followed by a GS, writes for the next stage */
   uint64_t outputs_written;

   union {
      /* Vertex shader is the pipeline, store all relevant data here. */
      struct {
         /* Required to know which extra states does the pipeline contain for
          * serialization. */
         uint32_t additional_stages_bits;

         uint32_t tess_local_thread_size;

         /* Data needed to start render pass and bind pipeline. */
         uint32_t attribs_read;
         uint32_t sample_count;
         bool provoking_ids;

         /* Data needed for serialization. */
         enum mtl_primitive_topology_class topology;
         enum mtl_pixel_format rt_formats[MAX_DRAW_BUFFERS];
         enum mtl_pixel_format d_format;
         enum mtl_pixel_format s_format;
         uint32_t view_mask;
         VkCompareOp depth_compare_op;
         struct {
            uint8_t depth_fail;
            uint8_t fail;
            uint8_t pass;
            uint8_t compare;
            uint8_t compare_mask;
            uint8_t write_mask;
         } stencil_front, stencil_back;
         uint8_t color_attachment_count;
         bool has_ms;
         /* Metal does alpha to coverage, alpha to one and the blending of
          * color attachment 0, see kk_pipeline_alpha_to_coverage() */
         bool alpha_to_coverage;
         bool alpha_to_one;
         struct mtl_color_attachment_blend rt0_blend;
         /* Reads struct kk_raster_data */
         bool raster_data;
         bool has_ds;
         bool has_depth_write;
         bool has_stencil_test;

         struct poly_gs_info gs;
         /* The GS is the driver's: the transform feedback passthrough or the
          * polygon mode point GS */
         bool internal_gs;
      } vs;

      struct {
         uint64_t tcs_per_vertex_outputs;
         uint32_t tcs_output_stride;
         uint8_t tcs_output_patch_size;
         uint8_t tcs_nr_patch_outputs;

         struct kk_tess_info info;
      } tess;

      struct poly_gs_info gs;

      struct {
         bool uses_flat_varyings;
      } fs;

      struct {
         struct mtl_size local_size;
         /* See kk_nir_takes_from_queue() */
         bool takes_from_queue;
      } cs;
   };
};

/* Threadgroup size the VS, TES and GS compute passes are compiled for and
 * dispatched with */
#define KK_POLY_WG_SIZE 64u

/* A render pipeline compiled when a draw first needs it: for a render pass
 * with other color attachments than the pipeline names, for counting fragment
 * shader invocations, or both. Metal wants both to name the same ones.
 *
 * The vertex shader's list only grows, by at most one entry for each set of
 * color formats among the render passes the pipeline draws in and either value
 * of fs_stats, and an entry does not change once it is in the list.
 * kk_shader_destroy frees them all. */
struct kk_render_variant {
   struct kk_render_variant *next;
   mtl_render_pipeline_state *render;
   enum mtl_pixel_format color_formats[MAX_DRAW_BUFFERS];
   bool fs_stats;
   /* render supports indirect command buffers */
   bool icb;
};

/* Metal handles for binding. */
struct kk_pipeline_handles {
   union {
      struct {
         mtl_render_pipeline_state *render;
         struct kk_render_variant *variants;
         /* VS, TCS, TES and the GS compute pass at most run before the render
          * pipeline. */
         mtl_compute_pipeline_state *pre_render[4];
         mtl_compute_pipeline_state *gs_count;
         mtl_compute_pipeline_state *gs_pre;
         mtl_depth_stencil_state *ds_handle;
         /* ds_handle for render passes without a depth attachment, without a
          * stencil attachment and without either, made on first use */
         mtl_depth_stencil_state *ds_missing[3];
         uint32_t pre_render_count;
         /* render supports indirect command buffers */
         bool render_icb;
      } gfx;
      mtl_compute_pipeline_state *cs;
   };
};

/* The MSL text of a shader, NUL included: zlib-compressed when
 * uncompressed_size is not 0, else as it is */
struct msl_compile_data {
   char *code;
   uint32_t code_size;
   uint32_t uncompressed_size;
   enum msl_language_version language_version;
};

/* What the MSL text of a shader takes from the graphics state */
struct kk_msl_state {
   bool multisampled;
   uint8_t rt_components[MAX_DRAW_BUFFERS];
};

/* A fragment shader before its text, for the one that counts invocations. A
 * draw in a pipeline statistics query makes that from it: few programs have
 * such queries, and it takes as long as the shader's own text. */
struct kk_fs_stats {
   /* nir_serialize(), zlib-compressed when unpacked_size is not 0 */
   void *nir;
   struct kk_fs_stats_info {
      uint32_t nir_size;
      uint32_t unpacked_size;
      /* The state that kk_nir_count_fs_invocations() and the text depend on */
      struct kk_msl_state msl;
      bool has_ms;
      bool per_sample;
      uint8_t samples;
      uint16_t sample_mask;
   } info;
};

struct kk_shader {
   struct vk_shader vk;

   /* Makes the Metal pipelines of a vertex or compute shader. Nothing reads
    * them before kk_shader_finish_compile(). */
   struct kk_compile_job compile;
   struct kk_pipeline_handles pipeline;
   struct kk_shader_info info;
   struct msl_compile_data msl_data[MESA_SHADER_STAGES];
   /* Compute pass of a GS. Its rasterization VS is in
    * msl_data[MESA_SHADER_GEOMETRY]. */
   struct msl_compile_data gs_main;
   struct msl_compile_data gs_count;
   struct msl_compile_data gs_pre;
   struct kk_fs_stats fs_stats;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(kk_shader, vk.base, VkShaderEXT,
                               VK_OBJECT_TYPE_SHADER_EXT);

extern const struct vk_device_shader_ops kk_device_shader_ops;

static inline nir_address_format
kk_buffer_addr_format(VkPipelineRobustnessBufferBehaviorEXT robustness)
{
   switch (robustness) {
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED:
      return nir_address_format_64bit_global_32bit_offset;
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS:
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2:
      return nir_address_format_64bit_bounded_global;
   default:
      UNREACHABLE("Invalid robust buffer access behavior");
   }
}

/* Waits until the pipelines of the shader are compiled. False when Metal
 * refused one, and then nothing may draw or dispatch with it. */
bool kk_shader_finish_compile(struct kk_device *dev, struct kk_shader *shader);

bool
kk_nir_lower_descriptors(nir_shader *nir,
                         const struct vk_pipeline_robustness_state *rs,
                         uint32_t set_layout_count,
                         struct vk_descriptor_set_layout *const *set_layouts,
                         bool sparse_residency, bool atomic_stores);

/* KK_WORKAROUND_18 */
bool kk_nir_add_device_barrier_workaround(nir_shader *nir,
                                          uint32_t gpu_apple_family);

bool kk_nir_lower_poly(struct nir_shader *nir);
bool kk_nir_keep_coherent_loads(nir_shader *nir);
bool kk_nir_is_coherent_load(nir_intrinsic_instr *load);
bool kk_nir_takes_from_queue(nir_shader *nir);
bool kk_nir_may_wait_for_own_write(const nir_shader *nir);
bool kk_nir_lower_pixel_writes(nir_shader *nir);
void kk_nir_use_tested_coverage(nir_shader *nir);
struct nir_def *kk_nir_is_first_sample(struct nir_builder *b,
                                       uint32_t sample_mask);
bool kk_nir_lower_sample_subgroups(nir_shader *nir);
bool kk_nir_lower_sample_helpers(nir_shader *nir);
struct nir_def *kk_nir_load_sample_zero(struct nir_builder *b);
bool kk_nir_writes_texture(nir_shader *nir);
bool kk_nir_lower_discarded_writes(nir_shader *nir);
bool kk_nir_prepare_retried_swaps(nir_shader *nir);
bool kk_nir_lower_retried_swaps(nir_shader *nir);

bool kk_shader_has_color_slots(const struct kk_shader *vs,
                               const enum mtl_pixel_format *pass_formats);
const struct kk_render_variant *
kk_shader_get_render_variant(struct kk_device *dev, struct kk_shader *vs,
                             const enum mtl_pixel_format *pass_formats,
                             bool fs_stats);
mtl_depth_stencil_state *kk_shader_get_ds_state(struct kk_device *dev,
                                                struct kk_shader *vs,
                                                bool has_depth,
                                                bool has_stencil);
bool kk_nir_lower_null_images(nir_shader *nir);

bool kk_nir_order_stores_after_atomics(nir_shader *nir);
bool kk_nir_order_loads(nir_shader *nir);
bool kk_nir_order_image_stores(nir_shader *nir, bool fence_in_loops);

bool kk_nir_lower_textures(nir_shader *nir);

bool kk_nir_lower_vs_multiview(nir_shader *nir, uint32_t view_mask);
bool kk_nir_lower_fs_multiview(nir_shader *nir, uint32_t view_mask);

/* Indicates that the sampler should be overridden to clamp to 0 instead of 1 */
#define KK_TEXTURE_FLAG_CLAMP_TO_0 (1 << 0)
/* Samples the 2D array view of a cube view's faces */
#define KK_TEXTURE_FLAG_CUBE_AS_ARRAY (1 << 1)

/* The GPU keeps LODs in steps of this, rounded down */
#define KK_LOD_STEP (1.0f / 64.0f)

/* The level a sampler with these flags reads at a clamped LOD */
struct nir_def *kk_nir_sampled_level(struct nir_builder *b,
                                     struct nir_def *flags,
                                     struct nir_def *lod);

#define KK_IMAGE_FLAG_UNORM_DEPTH 0x1

bool kk_nir_lower_custom_border(nir_shader *nir);
bool kk_nir_lower_non_seamless_cube(nir_shader *nir);
void kk_nir_lower_line_stipple_output(nir_shader *nir, unsigned start_slot,
                                      unsigned pos_slot);
void kk_nir_lower_line_stipple_fs(nir_shader *nir, unsigned start_slot,
                                  unsigned pos_slot, bool guard_helper_writes);
struct nir_def *kk_load_raster_data(struct nir_builder *b,
                                    unsigned num_components, unsigned offset_B,
                                    struct nir_def *index_B);
bool kk_nir_lower_compute_derivatives(nir_shader *nir);
bool kk_nir_lower_compute_lod_queries(nir_shader *nir, bool native_lod_bias);
#define KK_ATOMIC64_BUFFER      0
#define KK_ATOMIC64_IMAGE       1
#define KK_ATOMIC64_TIMEOUT     2
/* Buffer addresses within any 8 MiB get a lock word each. Fragment shaders
 * whose 64-bit atomics share lock words between many addresses stopped
 * making progress on an Apple M5 Max: with 4096 words, a 248x248 draw doing
 * two locked exchanges per fragment did not finish, while compute did not
 * stall.
 */
#define KK_ATOMIC64_LOCK_COUNT  (1u << 20)
#define KK_ATOMIC64_LOCK_OFFSET 64u
#define KK_ATOMIC64_SPIN_LIMIT  (1u << 25)
/* Words a waiting subgroup does atomics on between two attempts on a lock,
 * and how many it does each time.
 */
#define KK_ATOMIC64_PARK_COUNT  4096u
#define KK_ATOMIC64_PARK_OPS    4u
#define KK_ATOMIC64_PARK_OFFSET \
   (KK_ATOMIC64_LOCK_OFFSET + 4u * KK_ATOMIC64_LOCK_COUNT)
#define KK_ATOMIC64_ARENA_SIZE  \
   (KK_ATOMIC64_PARK_OFFSET + 4u * KK_ATOMIC64_PARK_COUNT)

bool kk_nir_lower_atomic64(nir_shader *nir, uint8_t *locked, bool group,
                           bool multisampled);
bool kk_nir_lower_denorm_preserve(nir_shader *nir);
bool kk_nir_lower_denorm_preserve_ldexp(nir_shader *nir);
bool kk_nir_lower_denorm_flush(nir_shader *nir);
bool kk_nir_lower_fcanonicalize(nir_shader *nir);
bool kk_nir_lower_sampler_minmax(nir_shader *nir);
bool kk_nir_lower_ssbo_residency(nir_shader *nir,
                                 nir_address_format addr_format, bool guard);
bool kk_nir_lower_image_view_min_lod(nir_shader *nir);

VkResult kk_compile_nir_shader(struct kk_device *dev, nir_shader *nir,
                               const VkAllocationCallbacks *alloc,
                               struct kk_shader **shader_out);

void kk_cmd_bind_compute_shader(struct kk_cmd_buffer *cmd,
                                struct kk_shader *shader);

#endif /* KK_SHADER_H */
