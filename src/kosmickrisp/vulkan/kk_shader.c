/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_shader.h"

#include "kk_cmd_buffer.h"
#include "kk_debug.h"
#include "kk_descriptor_set_layout.h"
#include "kk_device.h"
#include "kk_format.h"
#include "kk_instance.h"
#include "kk_nir_lower_vbo.h"
#include "kk_physical_device.h"
#include "kk_sampler.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/ns_process_info.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"
#include "kosmickrisp/compiler/nir_to_msl.h"

#include "nir_builder.h"
#include "nir_control_flow.h"
#include "nir_lower_blend.h"
#include "nir_serialize.h"

#include "poly/nir/poly_nir.h"

#include "vk_blend.h"
#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_pipeline.h"

#define XXH_INLINE_ALL
#include "util/xxhash.h"

#ifdef HAVE_ZLIB
#include <zlib.h>
#endif

static const nir_shader_compiler_options *
kk_get_nir_options(struct vk_physical_device *vk_pdev, mesa_shader_stage stage,
                   UNUSED const struct vk_pipeline_robustness_state *rs)
{
   return &kk_nir_options;
}

static const struct vk_pipeline_robustness_state rs_all_supported = {
   .uniform_buffers =
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
   .storage_buffers =
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2,
   .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2,
};

static struct spirv_to_nir_options
kk_get_spirv_options(struct vk_physical_device *vk_pdev,
                     UNUSED mesa_shader_stage stage,
                     const struct vk_pipeline_robustness_state *rs)
{
   if (KK_DEBUG(FORCE_ROBUSTNESS))
      rs = &rs_all_supported;
   return (struct spirv_to_nir_options){
      .environment = NIR_SPIRV_VULKAN,
      .ssbo_addr_format = kk_buffer_addr_format(rs->storage_buffers),
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .ubo_addr_format = kk_buffer_addr_format(rs->uniform_buffers),
      .shared_addr_format = nir_address_format_32bit_offset,
      .min_ssbo_alignment = KK_MIN_SSBO_ALIGNMENT,
      .min_ubo_alignment = KK_MIN_UBO_ALIGNMENT,
      .store_dxbc_dxil_hashes = true,
   };
}

static void
kk_preprocess_nir(struct vk_physical_device *vk_pdev, nir_shader *nir,
                  UNUSED const struct vk_pipeline_robustness_state *rs)
{
   struct kk_physical_device *pdev =
      container_of(vk_pdev, struct kk_physical_device, vk);

   /* Gather info before preprocess_nir but after some general lowering, so
    * inputs_read and system_values_read are accurately set.
    */
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   NIR_PASS(_, nir, kk_nir_lower_denorm_preserve_ldexp);

   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       kk_physical_device_instance(pdev)->drirc.misc.d3d_sample_inputs)
      NIR_PASS(_, nir, msl_nir_gather_d3d_frag_coord);

   msl_preprocess_nir(nir);

   /* Games expect two shaders to compute the same position, whatever the
    * vs_position_always_invariant option says. After msl_preprocess_nir the
    * outputs are stored from SSA values, so the pass follows SSA values
    * instead of whole variables, and no earlier pass rewrites an op depending
    * on its other uses. */
   NIR_PASS(_, nir, nir_propagate_invariant, true);

   /* Cannot be part of msl_preprocess_nir since clc does not expose
    * has_base_workgroup_id */
   nir_lower_compute_system_values_options csv_options = {
      .has_base_global_invocation_id = 0,
      .has_base_workgroup_id = true,
      .shuffle_local_ids_for_quad_derivatives = true,
      .lower_local_invocation_index =
         nir->info.derivative_group == DERIVATIVE_GROUP_QUADS,
   };
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_options);
}

static bool
has_static_depth_stencil_state(const struct vk_graphics_pipeline_state *state)
{
   if (!state->ds)
      return false;

   return !(
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_DEPTH_COMPARE_OP) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_OP) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_COMPARE_MASK) |
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK));
}

/* Whether a draw may have a depth, depth bounds or stencil test. */
static bool
kk_may_test_depth_stencil(const struct vk_graphics_pipeline_state *state)
{
   const struct vk_depth_stencil_state *ds = state->ds;
   const BITSET_WORD *dynamic = state->dynamic;
   const bool depth =
      !ds || ds->depth.test_enable || ds->depth.bounds_test.enable ||
      BITSET_TEST(dynamic, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE) ||
      BITSET_TEST(dynamic, MESA_VK_DYNAMIC_DS_DEPTH_BOUNDS_TEST_ENABLE);
   const bool stencil =
      !ds || ds->stencil.test_enable ||
      BITSET_TEST(dynamic, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE);

   return (depth && state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED) ||
          (stencil &&
           state->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED);
}

static bool kk_is_possible_both_depth_clip_clamp(
   const struct vk_graphics_pipeline_state *state, bool enabled);

static inline uint8_t
kk_get_logical_color_att_index(const struct vk_graphics_pipeline_state *state,
                               uint8_t i);

struct kk_vs_key {
   enum mesa_prim prim;
   struct vk_vertex_input_state vi;
   bool line_stipple;
   /* Adds a GS, see kk_create_polygon_point_gs */
   bool polygon_points;
   /* Depth clipping and clamping can both be off, see kk_lower_hw_vs */
   bool no_depth_clip_clamp;
};

static enum mesa_prim
kk_assembled_prim(const struct vk_graphics_pipeline_state *state)
{
   enum mesa_prim prim =
      u_decomposed_prim(vk_topology_to_mesa(state->ia->primitive_topology));
   return mesa_prim_has_adjacency(prim) ? u_reduced_prim(prim) : prim;
}

static void
kk_populate_vs_key(struct kk_vs_key *key,
                   const struct vk_graphics_pipeline_state *state)
{
   memset(key, 0, sizeof(*key));
   key->prim = kk_assembled_prim(state);
   key->vi = *state->vi;
   key->line_stipple = state->rs && state->rs->line.stipple.enable;
   key->polygon_points =
      state->rs && state->rs->polygon_mode == VK_POLYGON_MODE_POINT;
   key->no_depth_clip_clamp =
      kk_is_possible_both_depth_clip_clamp(state, false);
}

struct kk_fs_key {
   VkFormat color_formats[MESA_VK_MAX_COLOR_ATTACHMENTS];
   struct vk_color_blend_state color_blend;
   struct vk_depth_stencil_state ds;
   uint32_t rasterization_samples;
   uint16_t static_sample_mask;
   bool sample_shading_enable;
   bool alpha_to_coverage_enable;
   bool alpha_to_one_enable;
   bool has_depth;
   bool has_stencil;
   bool dynamic_input_attachment_map;
   bool line_stipple;
   /* Whether the state copied above was there: none isn't the same as zero */
   bool has_cb;
   bool has_ds;
   bool has_ms;
   /* Depth clipping and clamping can both be on, the shader clamps then */
   bool depth_clip_clamp;
   /* See kk_drop_early_tests. Also set where only part of the depth stencil
    * state is dynamic, and has_ds is not. */
   bool may_test_depth_stencil;
   bool has_ial;
   uint8_t depth_input_att;
   uint8_t stencil_input_att;
   uint8_t input_att_count;
   uint8_t color_att_count;
   uint8_t input_color_map[MESA_VK_MAX_COLOR_ATTACHMENTS];
   uint8_t color_map[MESA_VK_MAX_COLOR_ATTACHMENTS];
};

static void
kk_populate_fs_key(struct kk_fs_key *key,
                   const struct vk_graphics_pipeline_state *state)
{
   memset(key, 0, sizeof(*key));

   /* Required since we [de]serialize blend, and render target swizzle for
    * non-native formats */
   memcpy(key->color_formats, state->rp->color_attachment_formats,
          sizeof(key->color_formats));

   if (has_static_depth_stencil_state(state))
      key->ds = *(state->ds);

   /* Blend state gets [de]serialized, so we need to hash it */
   if (state->cb)
      key->color_blend = *(state->cb);

   if (state->ms) {
      key->rasterization_samples = state->ms->rasterization_samples;
      key->static_sample_mask = state->ms->sample_mask;
      key->sample_shading_enable = state->ms->sample_shading_enable;
      /* Lowered into the shader or set on the render pipeline */
      key->alpha_to_coverage_enable = state->ms->alpha_to_coverage_enable;
      key->alpha_to_one_enable = state->ms->alpha_to_one_enable;
   }

   /* Depth writes are removed unless there's an actual attachment */
   key->has_depth = state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED;
   key->has_stencil =
      state->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED;

   /* Values that modify if a forced depth is present or not */
   key->depth_input_att =
      state->ial ? state->ial->depth_att : MESA_VK_ATTACHMENT_NO_INDEX;
   key->stencil_input_att =
      state->ial ? state->ial->stencil_att : MESA_VK_ATTACHMENT_NO_INDEX;
   key->dynamic_input_attachment_map =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP);

   /* Discards in the shader, see kk_nir_lower_line_stipple */
   key->line_stipple = state->rs && state->rs->line.stipple.enable;
   key->has_cb = state->cb != NULL;
   key->has_ds = has_static_depth_stencil_state(state);
   key->has_ms = state->ms != NULL;
   key->depth_clip_clamp = kk_is_possible_both_depth_clip_clamp(state, true);
   key->may_test_depth_stencil = kk_may_test_depth_stencil(state);

   /* The attachment maps are lowered into the shader */
   key->has_ial = state->ial != NULL;
   if (state->ial) {
      key->input_att_count = state->ial->color_attachment_count;
      memcpy(key->input_color_map, state->ial->color_map,
             sizeof(key->input_color_map));
   }
   key->color_att_count = state->rp->color_attachment_count;
   for (uint32_t i = 0; i < MESA_VK_MAX_COLOR_ATTACHMENTS; i++)
      key->color_map[i] = kk_get_logical_color_att_index(state, i);
}

enum kk_feature_key {
   KK_FEAT_CUSTOM_BORDER = BITFIELD_BIT(0),
   KK_FEAT_NULL_DESCRIPTOR = BITFIELD_BIT(1),
   KK_FEAT_IMAGE_VIEW_MIN_LOD_EMULATED = BITFIELD_BIT(2),
   /* Fragment shaders carry the variant that counts their invocations */
   KK_FEAT_PIPELINE_STATISTICS_QUERY = BITFIELD_BIT(3),
   KK_FEAT_SAMPLER_MINMAX = BITFIELD_BIT(4),
   KK_FEAT_SPARSE_RESIDENCY = BITFIELD_BIT(5),
   KK_FEAT_NON_SEAMLESS_CUBE = BITFIELD_BIT(6),
   /* The device's robustness state, see vk_device_init(). The runtime hashes
    * it for shaders from SPIR-V, but not for the driver's own shaders, which
    * are lowered with it too. */
   KK_FEAT_ROBUST_BUFFER_ACCESS = BITFIELD_BIT(7),
   KK_FEAT_ROBUST_BUFFER_ACCESS_2 = BITFIELD_BIT(8),
   KK_FEAT_ROBUST_IMAGE_ACCESS = BITFIELD_BIT(9),
   KK_FEAT_ROBUST_IMAGE_ACCESS_2 = BITFIELD_BIT(10),
};

/* Whether a draw may have a forced UNORM depth bias with depth clip off, whose
 * constant part the vertex stage has to add */
static bool
kk_vs_needs_depth_bias(const struct vk_graphics_pipeline_state *state,
                       const struct vk_features *feats)
{
   if (!feats->leastRepresentableValueForceUnormRepresentation ||
       (state->rp && state->rp->depth_attachment_format == VK_FORMAT_D16_UNORM))
      return false;

   const struct vk_rasterization_state *rs = state->rs;
   const BITSET_WORD *dynamic = state->dynamic;
   bool dyn_bias = BITSET_TEST(dynamic, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_FACTORS);
   if (!rs)
      return dyn_bias;

   bool dyn_clip =
      BITSET_TEST(dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE) ||
      (rs->depth_clip_enable == VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP &&
       BITSET_TEST(dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE));
   if (!dyn_clip && vk_rasterization_state_depth_clip_enable(rs))
      return false;

   if (!BITSET_TEST(dynamic, MESA_VK_DYNAMIC_RS_DEPTH_BIAS_ENABLE) &&
       !rs->depth_bias.enable)
      return false;

   return dyn_bias ||
          rs->depth_bias.representation ==
             VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT;
}

static enum kk_feature_key
kk_make_feature_key(const struct vk_features *feats,
                    const struct kk_physical_device *pdev)
{
   enum kk_feature_key key = 0;
   if (feats->samplerFilterMinmax && !kk_has_native_sampler_minmax(pdev))
      key |= KK_FEAT_SAMPLER_MINMAX;
   if (feats->sparseResidencyBuffer)
      key |= KK_FEAT_SPARSE_RESIDENCY;
   if (feats->customBorderColors)
      key |= KK_FEAT_CUSTOM_BORDER;
   if (feats->nullDescriptor)
      key |= KK_FEAT_NULL_DESCRIPTOR;
   /* Emulated in shader on M5 and below */
   if (feats->minLod && pdev->info.gpu_apple_family < 11)
      key |= KK_FEAT_IMAGE_VIEW_MIN_LOD_EMULATED;
   if (feats->pipelineStatisticsQuery)
      key |= KK_FEAT_PIPELINE_STATISTICS_QUERY;
   if (feats->nonSeamlessCubeMap)
      key |= KK_FEAT_NON_SEAMLESS_CUBE;
   if (feats->robustBufferAccess)
      key |= KK_FEAT_ROBUST_BUFFER_ACCESS;
   if (feats->robustBufferAccess2)
      key |= KK_FEAT_ROBUST_BUFFER_ACCESS_2;
   if (feats->robustImageAccess)
      key |= KK_FEAT_ROBUST_IMAGE_ACCESS;
   if (feats->robustImageAccess2)
      key |= KK_FEAT_ROBUST_IMAGE_ACCESS_2;
   return key;
}

static void
kk_hash_graphics_state(struct vk_physical_device *device,
                       const struct vk_graphics_pipeline_state *state,
                       const struct vk_features *enabled_features,
                       VkShaderStageFlags stages, blake3_hash blake3_out)
{
   struct kk_physical_device *pdev =
      container_of(device, struct kk_physical_device, vk);

   struct mesa_blake3 blake3_ctx;
   _mesa_blake3_init(&blake3_ctx);

   if (stages & VK_SHADER_STAGE_VERTEX_BIT) {
      struct kk_vs_key key;
      kk_populate_vs_key(&key, state);
      _mesa_blake3_update(&blake3_ctx, &key, sizeof(key));
   }

   /* Not only with a fragment shader: the vertex shader keeps the formats,
    * depth/stencil state and sample count of the pipeline, and a pipeline
    * without a fragment shader gets an empty one made from this state. */
   if (stages & VK_SHADER_STAGE_ALL_GRAPHICS) {
      struct kk_fs_key key;
      kk_populate_fs_key(&key, state);
      _mesa_blake3_update(&blake3_ctx, &key, sizeof(key));

      _mesa_blake3_update(&blake3_ctx, &state->mv->view_mask,
                          sizeof(state->mv->view_mask));
   }

   enum kk_feature_key feature_key =
      kk_make_feature_key(enabled_features, pdev);
   _mesa_blake3_update(&blake3_ctx, &feature_key, sizeof(feature_key));

   if (stages & (VK_SHADER_STAGE_VERTEX_BIT |
                 VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
                 VK_SHADER_STAGE_GEOMETRY_BIT)) {
      bool depth_bias = kk_vs_needs_depth_bias(state, enabled_features);
      _mesa_blake3_update(&blake3_ctx, &depth_bias, sizeof(depth_bias));
   }

   _mesa_blake3_final(&blake3_ctx, blake3_out);
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

struct lower_ycbcr_state {
   uint32_t set_layout_count;
   struct vk_descriptor_set_layout *const *set_layouts;
};

static const struct vk_ycbcr_conversion_state *
lookup_ycbcr_conversion(const void *_state, uint32_t set, uint32_t binding,
                        uint32_t array_index)
{
   const struct lower_ycbcr_state *state = _state;
   assert(set < state->set_layout_count);
   assert(state->set_layouts[set] != NULL);
   const struct kk_descriptor_set_layout *set_layout =
      vk_to_kk_descriptor_set_layout(state->set_layouts[set]);
   assert(binding < set_layout->binding_count);

   const struct kk_descriptor_set_binding_layout *bind_layout =
      &set_layout->binding[binding];

   if (bind_layout->immutable_samplers == NULL)
      return NULL;

   array_index = MIN2(array_index, bind_layout->array_size - 1);

   const struct kk_sampler *sampler =
      bind_layout->immutable_samplers[array_index];

   return sampler && sampler->vk.ycbcr_conversion
             ? &sampler->vk.ycbcr_conversion->state
             : NULL;
}

static unsigned
type_size_vec4(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

static bool
kk_nir_swizzle_fragment_output(nir_builder *b, nir_intrinsic_instr *intrin,
                               void *data)
{
   if (intrin->intrinsic != nir_intrinsic_store_output &&
       intrin->intrinsic != nir_intrinsic_load_output)
      return false;

   unsigned slot = nir_intrinsic_io_semantics(intrin).location;
   if (slot < FRAG_RESULT_DATA0)
      return false;

   const struct vk_graphics_pipeline_state *state =
      (const struct vk_graphics_pipeline_state *)data;
   VkFormat vk_format =
      state->rp->color_attachment_formats[slot - FRAG_RESULT_DATA0];
   if (vk_format == VK_FORMAT_UNDEFINED)
      return false;

   enum pipe_format format = vk_format_to_pipe_format(vk_format);
   const struct kk_va_format *supported_format = kk_get_va_format(format);

   /* Check if we have to apply any swizzle */
   if (!supported_format->is_native) {
      unsigned channel_unswizzle[] = {
         supported_format->unswizzle.red, supported_format->unswizzle.green,
         supported_format->unswizzle.blue, supported_format->unswizzle.alpha};

      if (intrin->intrinsic == nir_intrinsic_store_output) {
         unsigned channel_swizzle[4] = {0u};
         for (uint32_t i = 0u; i < 4; ++i)
            channel_swizzle[channel_unswizzle[i]] = i;

         b->cursor = nir_before_instr(&intrin->instr);
         nir_def *value = intrin->src[0].ssa;
         unsigned first = nir_intrinsic_component(intrin);
         unsigned mask = nir_intrinsic_write_mask(intrin);
         nir_def *undef = nir_undef(b, 1, value->bit_size);
         nir_def *channels[4] = {undef, undef, undef, undef};
         for (unsigned i = 0; i < value->num_components; i++) {
            if ((mask & BITFIELD_BIT(i)) && first + i < 4)
               channels[first + i] = nir_channel(b, value, i);
         }

         nir_def *swizzled = nir_swizzle(b, nir_vec(b, channels, 4),
                                         channel_swizzle, 4);
         nir_src_rewrite(&intrin->src[0], swizzled);
         intrin->num_components = 4;
         nir_intrinsic_set_component(intrin, 0);
         nir_intrinsic_set_write_mask(intrin, 0xf);
      } else {
         b->cursor = nir_after_instr(&intrin->instr);
         nir_def *to_replace = &intrin->def;
         nir_def *swizzled = nir_swizzle(b, to_replace, channel_unswizzle,
                                         to_replace->num_components);
         nir_def_rewrite_uses_after(to_replace, swizzled);
      }
      return true;
   }

   return false;
}

static bool
kk_is_possible_both_depth_clip_clamp(
   const struct vk_graphics_pipeline_state *state, bool enabled)
{
   bool dyn_clamp =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE);
   bool dyn_clip =
      BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE);

   /* If rasterization state is null, clamp must be dynamic, and clip must be
    * inverted from clamp if not also dynamic. Thus, they cannot match unless
    * both are dynamic. */
   if (!state->rs)
      return dyn_clamp && dyn_clip;

   /* If clip is static and inverted from clamp, they can never be the same */
   if (!dyn_clip &&
       state->rs->depth_clip_enable == VK_MESA_DEPTH_CLIP_ENABLE_NOT_CLAMP)
      return false;

   /* Need to account for:
    * - Both are dynamic
    * - Both are static and match the desired value
    * - One is dynamic and the other is static and matches the desired value
    */
   bool static_clamp_match = state->rs->depth_clamp_enable == enabled;
   bool static_clip_match =
      vk_rasterization_state_depth_clip_enable(state->rs) == enabled;
   return (dyn_clamp || static_clamp_match) && (dyn_clip || static_clip_match);
}

static void
kk_lower_vs_vbo(nir_shader *nir, const struct vk_graphics_pipeline_state *state,
                const struct vk_pipeline_robustness_state *rs)
{
   assert(!(nir->info.inputs_read & BITFIELD64_MASK(VERT_ATTRIB_GENERIC0)) &&
          "Fixed-function attributes not used in Vulkan");
   NIR_PASS(_, nir, nir_recompute_io_bases, nir_var_shader_in);
   /* the shader_out portion of this is load-bearing even for tess eval */
   /* Fold constant offset srcs for IO. */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   struct kk_attribute attributes[KK_MAX_ATTRIBS] = {};
   uint64_t attribs_read = nir->info.inputs_read >> VERT_ATTRIB_GENERIC0;
   u_foreach_bit(i, state->vi->attributes_valid) {
      const struct vk_vertex_attribute_state *attr = &state->vi->attributes[i];
      assert(state->vi->bindings_valid & BITFIELD_BIT(attr->binding));
      const struct vk_vertex_binding_state *binding =
         &state->vi->bindings[attr->binding];

      /* nir_assign_io_var_locations compacts vertex inputs, eliminating
       * unused inputs. We need to do the same here to match the locations.
       */
      unsigned slot = util_bitcount64(attribs_read & BITFIELD_MASK(i));
      attributes[slot].divisor = binding->divisor;
      attributes[slot].binding = attr->binding;
      attributes[slot].format = vk_format_to_pipe_format(attr->format);
      attributes[slot].buf = attr->binding;
      attributes[slot].instanced =
         binding->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
   }
   bool robustness2 =
      rs->vertex_inputs ==
      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
   NIR_PASS(_, nir, kk_nir_lower_vbo, attributes, robustness2);
}

/* Lowering for the stage which ends up as the vertex stage on hardware */
static void
kk_lower_hw_vs(struct kk_device *dev, nir_shader *nir,
               const struct vk_graphics_pipeline_state *state, bool is_point)
{
   if (is_point)
      NIR_PASS(_, nir, msl_ensure_vertex_point_size_output);
   else
      nir_shader_intrinsics_pass(nir, msl_nir_vs_remove_point_size_write,
                                 nir_metadata_control_flow, NULL);

   NIR_PASS(_, nir, msl_ensure_vertex_position_output);
   NIR_PASS(_, nir, nir_lower_clip_halfz_dynamic);

   if (!is_point && kk_vs_needs_depth_bias(state, &dev->vk.enabled_features))
      NIR_PASS(_, nir, msl_nir_lower_vs_depth_bias);

   /* In any situation where both clip and clamp can be disabled, we need to
    * add viewport Z transform emulation to the shader */
   if (kk_is_possible_both_depth_clip_clamp(state, false))
      NIR_PASS(_, nir, msl_nir_lower_vs_disabled_depth_clamp_clip);

   NIR_PASS(_, nir, msl_nir_vs_io_types);
}

static inline uint8_t
kk_get_logical_color_att_index(const struct vk_graphics_pipeline_state *state,
                               uint8_t i)
{
   return (state->cal) ? state->cal->color_map[i] : i;
}

static bool
kk_vk_blend_factor_to_mtl(VkBlendFactor factor, uint8_t *out)
{
   switch (factor) {
   case VK_BLEND_FACTOR_ZERO:
      *out = MTL_BLEND_FACTOR_ZERO;
      return true;
   case VK_BLEND_FACTOR_ONE:
      *out = MTL_BLEND_FACTOR_ONE;
      return true;
   case VK_BLEND_FACTOR_SRC_COLOR:
      *out = MTL_BLEND_FACTOR_SOURCE_COLOR;
      return true;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR:
      *out = MTL_BLEND_FACTOR_ONE_MINUS_SOURCE_COLOR;
      return true;
   case VK_BLEND_FACTOR_DST_COLOR:
      *out = MTL_BLEND_FACTOR_DESTINATION_COLOR;
      return true;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR:
      *out = MTL_BLEND_FACTOR_ONE_MINUS_DESTINATION_COLOR;
      return true;
   case VK_BLEND_FACTOR_SRC_ALPHA:
      *out = MTL_BLEND_FACTOR_SOURCE_ALPHA;
      return true;
   case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA:
      *out = MTL_BLEND_FACTOR_ONE_MINUS_SOURCE_ALPHA;
      return true;
   case VK_BLEND_FACTOR_DST_ALPHA:
      *out = MTL_BLEND_FACTOR_DESTINATION_ALPHA;
      return true;
   case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA:
      *out = MTL_BLEND_FACTOR_ONE_MINUS_DESTINATION_ALPHA;
      return true;
   case VK_BLEND_FACTOR_CONSTANT_COLOR:
      *out = MTL_BLEND_FACTOR_BLEND_COLOR;
      return true;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR:
      *out = MTL_BLEND_FACTOR_ONE_MINUS_BLEND_COLOR;
      return true;
   case VK_BLEND_FACTOR_CONSTANT_ALPHA:
      *out = MTL_BLEND_FACTOR_BLEND_ALPHA;
      return true;
   case VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA:
      *out = MTL_BLEND_FACTOR_ONE_MINUS_BLEND_ALPHA;
      return true;
   case VK_BLEND_FACTOR_SRC_ALPHA_SATURATE:
      *out = MTL_BLEND_FACTOR_SOURCE_ALPHA_SATURATED;
      return true;
   default:
      /* Dual source factors: the shader has no second color output */
      return false;
   }
}

static bool
kk_vk_blend_op_to_mtl(VkBlendOp op, uint8_t *out)
{
   switch (op) {
   case VK_BLEND_OP_ADD:
      *out = MTL_BLEND_OPERATION_ADD;
      return true;
   case VK_BLEND_OP_SUBTRACT:
      *out = MTL_BLEND_OPERATION_SUBTRACT;
      return true;
   case VK_BLEND_OP_REVERSE_SUBTRACT:
      *out = MTL_BLEND_OPERATION_REVERSE_SUBTRACT;
      return true;
   case VK_BLEND_OP_MIN:
      *out = MTL_BLEND_OPERATION_MIN;
      return true;
   case VK_BLEND_OP_MAX:
      *out = MTL_BLEND_OPERATION_MAX;
      return true;
   default:
      /* Advanced blend operations */
      return false;
   }
}

/* Whether Metal's alpha to one gives Vulkan's result: Vulkan replaces the
 * alpha of every color attachment, but Metal's alpha to one only reaches
 * color attachment 0 (on an M5 Max, an unblended second attachment kept the
 * shader's alpha), so no other attachment may have alpha.
 */
static bool
kk_other_attachments_take_alpha_to_one(
   const struct vk_graphics_pipeline_state *state, uint8_t att0)
{
   for (uint8_t i = 0u; i < state->rp->color_attachment_count; ++i) {
      if (i == att0 ||
          kk_get_logical_color_att_index(state, i) == MESA_VK_ATTACHMENT_UNUSED)
         continue;

      VkFormat vk_format = state->rp->color_attachment_formats[i];
      if (vk_format != VK_FORMAT_UNDEFINED &&
          util_format_has_alpha(vk_format_to_pipe_format(vk_format)))
         return false;
   }

   return true;
}

/* Whether the render pipeline does alpha to coverage, rather than the
 * fragment shader. Alpha to coverage is never dynamic state here. Metal's
 * own gives the coverage pattern of the GPU, the same as Apple's OpenGL,
 * which is what applications tuned on macOS expect, but it reads the alpha
 * of color attachment 0 as the fragment function returns it. The shader
 * blends, masks and swizzles every other attachment, so for this one it
 * returns the unblended color and the render pipeline does the rest:
 * Metal's blending and write mask for the attachment and Metal's alpha to
 * one, which comes after the coverage. That needs a native format with alpha
 * that Metal can blend (not integer, at most 16 bits per channel when
 * blending), no logic op, no advanced blending, and no dual source blending,
 * since the shader has no second color output for Metal to blend with.
 * Metal's alpha to one also needs no other attachment with alpha (see
 * kk_other_attachments_take_alpha_to_one). Anything else lowers alpha to
 * coverage, and alpha to one, in the shader. Fills blend with the
 * attachment's blending when it returns true.
 */
static bool
kk_pipeline_alpha_to_coverage(const struct vk_graphics_pipeline_state *state,
                              struct mtl_color_attachment_blend *blend)
{
   if (!state->ms || !state->ms->alpha_to_coverage_enable ||
       state->ms->rasterization_samples < 2)
      return false;

   if (state->cb && state->cb->logic_op_enable)
      return false;

   for (uint8_t i = 0u; i < state->rp->color_attachment_count; ++i) {
      if (kk_get_logical_color_att_index(state, i) != 0)
         continue;

      VkFormat vk_format = state->rp->color_attachment_formats[i];
      if (vk_format == VK_FORMAT_UNDEFINED)
         return false;

      enum pipe_format format = vk_format_to_pipe_format(vk_format);
      if (util_format_is_pure_integer(format) ||
          util_format_get_nr_components(format) < 4 ||
          !kk_get_va_format(format)->is_native)
         return false;

      struct mtl_color_attachment_blend out = {
         .write_mask = MTL_COLOR_WRITE_MASK_ALL,
      };
      if (state->cb) {
         const struct vk_color_blend_attachment_state *att =
            &state->cb->attachments[i];

         out.write_mask =
            ((att->write_mask & VK_COLOR_COMPONENT_R_BIT)
                ? MTL_COLOR_WRITE_MASK_RED
                : 0) |
            ((att->write_mask & VK_COLOR_COMPONENT_G_BIT)
                ? MTL_COLOR_WRITE_MASK_GREEN
                : 0) |
            ((att->write_mask & VK_COLOR_COMPONENT_B_BIT)
                ? MTL_COLOR_WRITE_MASK_BLUE
                : 0) |
            ((att->write_mask & VK_COLOR_COMPONENT_A_BIT)
                ? MTL_COLOR_WRITE_MASK_ALPHA
                : 0);

         if (att->blend_enable) {
            if (util_format_get_component_bits(
                   format, UTIL_FORMAT_COLORSPACE_RGB, 0) > 16)
               return false;

            out.blend_enable = true;
            if (!kk_vk_blend_factor_to_mtl(att->src_color_blend_factor,
                                           &out.src_rgb) ||
                !kk_vk_blend_factor_to_mtl(att->dst_color_blend_factor,
                                           &out.dst_rgb) ||
                !kk_vk_blend_factor_to_mtl(att->src_alpha_blend_factor,
                                           &out.src_alpha) ||
                !kk_vk_blend_factor_to_mtl(att->dst_alpha_blend_factor,
                                           &out.dst_alpha) ||
                !kk_vk_blend_op_to_mtl(att->color_blend_op, &out.rgb_op) ||
                !kk_vk_blend_op_to_mtl(att->alpha_blend_op, &out.alpha_op))
               return false;
         }
      }

      if (state->ms->alpha_to_one_enable &&
          !kk_other_attachments_take_alpha_to_one(state, i))
         return false;

      if (blend)
         *blend = out;
      return true;
   }

   return false;
}

struct kk_split_color {
   nir_variable *var[FRAG_RESULT_MAX][2];
   nir_intrinsic_instr *store[FRAG_RESULT_MAX][2];
   uint8_t mask[FRAG_RESULT_MAX][2];
   bool split[FRAG_RESULT_MAX][2];
};

static bool
kk_is_split_color_store(nir_intrinsic_instr *intr)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   return sem.location >= FRAG_RESULT_DATA0 &&
          (nir_intrinsic_component(intr) != 0 ||
           intr->src[0].ssa->num_components < 4);
}

static bool
kk_gather_split_color(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct kk_split_color *split = data;
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location < FRAG_RESULT_DATA0)
      return false;
   if (kk_is_split_color_store(intr))
      split->split[sem.location][sem.dual_source_blend_index] = true;

   unsigned index = sem.dual_source_blend_index;
   unsigned mask = nir_intrinsic_write_mask(intr)
                   << nir_intrinsic_component(intr);
   split->mask[sem.location][index] |= mask;
   if (!split->store[sem.location][index])
      split->store[sem.location][index] = intr;
   return false;
}

static bool
kk_merge_split_color(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct kk_split_color *split = data;
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location < FRAG_RESULT_DATA0)
      return false;
   nir_variable *var = split->var[sem.location][sem.dual_source_blend_index];
   if (!var)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   unsigned first = nir_intrinsic_component(intr);
   nir_def *value = intr->src[0].ssa;
   nir_def *channels[4];
   for (unsigned c = 0; c < 4; c++) {
      channels[c] = c >= first && c - first < value->num_components
                       ? nir_channel(b, value, c - first)
                       : nir_undef(b, 1, value->bit_size);
   }
   nir_store_var(b, var, nir_vec(b, channels, 4),
                 nir_intrinsic_write_mask(intr) << first);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
kk_nir_merge_split_color_outputs(nir_shader *nir)
{
   struct kk_split_color split = {0};
   nir_shader_intrinsics_pass(nir, kk_gather_split_color, nir_metadata_all,
                              &split);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   bool any = false;
   for (unsigned loc = FRAG_RESULT_DATA0; loc < FRAG_RESULT_MAX; loc++) {
      for (unsigned i = 0; i < 2; i++) {
         nir_intrinsic_instr *store = split.store[loc][i];
         if (!store || !split.split[loc][i])
            continue;
         unsigned bit_size = store->src[0].ssa->bit_size;
         split.var[loc][i] = nir_local_variable_create(
            impl, glsl_vector_type(bit_size == 16 ? GLSL_TYPE_UINT16
                                                  : GLSL_TYPE_UINT, 4),
            "split_color");
         nir_store_var(&b, split.var[loc][i], nir_undef(&b, 4, bit_size), 0xf);
         any = true;
      }
   }
   if (!any)
      return false;

   nir_shader_intrinsics_pass(nir, kk_merge_split_color, nir_metadata_none,
                              &split);

   b.cursor = nir_after_impl(impl);
   for (unsigned loc = FRAG_RESULT_DATA0; loc < FRAG_RESULT_MAX; loc++) {
      for (unsigned i = 0; i < 2; i++) {
         nir_intrinsic_instr *store = split.store[loc][i];
         if (!store || !split.split[loc][i])
            continue;
         unsigned count = util_last_bit(split.mask[loc][i]);
         nir_io_semantics sem = nir_intrinsic_io_semantics(store);
         nir_store_output(&b,
                          nir_trim_vector(&b, nir_load_var(&b, split.var[loc][i]),
                                          count),
                          nir_imm_int(&b, 0), .base = nir_intrinsic_base(store),
                          .range = 1, .write_mask = split.mask[loc][i],
                          .component = 0,
                          .src_type = nir_intrinsic_src_type(store),
                          .io_semantics = sem);
      }
   }

   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   return true;
}

static void
kk_lower_fs_blend(nir_shader *nir,
                  const struct vk_graphics_pipeline_state *state,
                  bool metal_blends_rt0)
{
   nir_lower_blend_options opts = {
      .scalar_blend_const = false,
      .logicop_enable = state->cb->logic_op_enable,
      .logicop_func = vk_logic_op_to_pipe(state->cb->logic_op),
   };

   static_assert(ARRAY_SIZE(opts.rt) == 8, "max RTs out of sync");
   for (unsigned i = 0; i < ARRAY_SIZE(opts.rt); ++i) {
      opts.rt[i].format = PIPE_FORMAT_NONE;
   }

   for (unsigned i = 0; i < ARRAY_SIZE(opts.rt); ++i) {
      uint8_t logical_index = kk_get_logical_color_att_index(state, i);
      if (logical_index == MESA_VK_ATTACHMENT_UNUSED) {
         continue;
      }

      /* The render pipeline blends and masks it, the shader returns the
       * color unchanged for alpha to coverage */
      if (logical_index == 0 && metal_blends_rt0)
         continue;

      nir_lower_blend_rt *rt = &opts.rt[logical_index];

      const struct vk_color_blend_attachment_state *att =
         &state->cb->attachments[i];
      rt->format =
         vk_format_to_pipe_format(state->rp->color_attachment_formats[i]);
      rt->colormask = att->write_mask;

      if (!att->blend_enable) {
         rt->rgb.src_factor = rt->alpha.src_factor = PIPE_BLENDFACTOR_ONE;
         rt->rgb.dst_factor = rt->alpha.dst_factor = PIPE_BLENDFACTOR_ZERO;
         rt->rgb.func = rt->alpha.func = PIPE_BLEND_ADD;
      } else if (att->color_blend_op >= VK_BLEND_OP_ZERO_EXT) {
         rt->advanced_blend = true;
         rt->blend_mode = vk_advanced_blend_op_to_pipe(att->color_blend_op);
         rt->src_premultiplied = att->src_premultiplied;
         rt->dst_premultiplied = att->dst_premultiplied;
         rt->overlap = vk_blend_overlap_to_pipe(att->blend_overlap);

         /* Unused by runtime and not supported */
         assert(!att->clamp_results);
      } else {
         rt->rgb.src_factor =
            vk_blend_factor_to_pipe(att->src_color_blend_factor);
         rt->rgb.dst_factor =
            vk_blend_factor_to_pipe(att->dst_color_blend_factor);
         rt->rgb.func = vk_blend_op_to_pipe(att->color_blend_op);

         rt->alpha.src_factor =
            vk_blend_factor_to_pipe(att->src_alpha_blend_factor);
         rt->alpha.dst_factor =
            vk_blend_factor_to_pipe(att->dst_alpha_blend_factor);
         rt->alpha.func = vk_blend_op_to_pipe(att->alpha_blend_op);
      }
   }
   /* Fold constant offset srcs for IO. */
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, kk_nir_merge_split_color_outputs);
   NIR_PASS(_, nir, nir_lower_blend, &opts);
}

static bool
lower_subpass_dim(nir_builder *b, nir_tex_instr *tex, UNUSED void *_data)
{
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS)
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   else if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
      tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
   else
      return false;

   return true;
}

/* KK_WORKAROUND_4. Shaders that discard still need it on macOS 27 at more than
 * one sample. But one that may wait for its own write keeps those after the
 * discard there, as Metal does. */
static bool
kk_needs_discard_tracking(const struct kk_physical_device *pdev,
                          const struct vk_graphics_pipeline_state *state,
                          bool uses_discard, bool may_wait_for_own_write)
{
   return !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(4)) ||
          (uses_discard && !may_wait_for_own_write && state->ms &&
           state->ms->rasterization_samples > 1);
}

/* KK_WORKAROUND_27 */
static bool
kk_loses_early_stores(const struct kk_physical_device *pdev, nir_shader *nir,
                      const struct vk_graphics_pipeline_state *state,
                      bool may_wait_for_own_write)
{
   return !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(27)) &&
          nir->info.stage == MESA_SHADER_FRAGMENT &&
          nir->info.fs.early_fragment_tests && !may_wait_for_own_write &&
          state->ms && state->ms->rasterization_samples > 1 &&
          kk_nir_writes_texture(nir);
}

/* KK_WORKAROUND_27 */
static void
kk_drop_early_tests(const struct kk_physical_device *pdev, nir_shader *nir,
                    const struct vk_graphics_pipeline_state *state,
                    bool may_wait_for_own_write)
{
   if (!kk_loses_early_stores(pdev, nir, state, may_wait_for_own_write) ||
       kk_may_test_depth_stencil(state))
      return;

   const uint32_t samples = BITFIELD_MASK(state->ms->rasterization_samples);
   if (nir->info.fs.uses_discard ||
       (nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)) ||
       (state->ms->sample_mask & samples) != samples ||
       state->ms->alpha_to_coverage_enable ||
       (state->rs && state->rs->line.stipple.enable))
      return;

   nir->info.fs.early_fragment_tests = false;
   nir->info.fs.post_depth_coverage = false;
}

/* The target's samples that the sample mask leaves, if it leaves some out. */
static uint32_t
kk_partial_sample_mask(const struct vk_graphics_pipeline_state *state)
{
   if (!state->ms || state->ms->rasterization_samples <= 1)
      return 0;
   const uint32_t samples = BITFIELD_MASK(state->ms->rasterization_samples);
   const uint32_t mask = state->ms->sample_mask & samples;
   return mask == samples ? 0 : mask;
}

/* How a fragment shader runs, which its nir does not tell after
 * kk_lower_nir(). */
struct kk_fs_runs {
   /* see kk_nir_may_wait_for_own_write() */
   bool may_wait_for_own_write;
   /* The shader or the pipeline asks for a run per sample. nir_lower_blend also
    * sets uses_sample_shading when it reads the target. */
   bool per_sample;
};

/* Metal has no sample mask for a pipeline: it also runs the function for the
 * samples that the mask leaves out. Vulkan and Direct3D test the mask before
 * the shader, which then has no such run. The quad of a run has the same sample
 * in all threads, so none of them computes a derivative with one left out. */
static bool
kk_nir_skip_masked_samples(nir_shader *nir, uint32_t sample_mask)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *bit = nir_ishl(&b, nir_imm_int(&b, 1), nir_load_sample_id(&b));
   nir_push_if(&b, nir_test_mask(&b, bit, sample_mask));
   nir_cf_reinsert(&body, b.cursor);
   nir_pop_if(&b, NULL);

   return nir_progress(true, impl, nir_metadata_none);
}

static bool
keep_coverage(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output ||
       nir_intrinsic_io_semantics(intr).location != FRAG_RESULT_SAMPLE_MASK)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_store_var(b, data, intr->src[0].ssa, 0x1);
   return true;
}

/* KK_WORKAROUND_7 for the coverage that the shader returns */
static bool
kk_nir_discard_uncovered(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_variable *coverage =
      nir_local_variable_create(impl, glsl_uint_type(), "coverage");
   nir_shader_intrinsics_pass(nir, keep_coverage, nir_metadata_control_flow,
                              coverage);

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_store_var(&b, coverage, nir_imm_int(&b, ~0), 0x1);

   b.cursor = nir_after_impl(impl);
   nir_def *bit = nir_ishl(&b, nir_imm_int(&b, 1), nir_load_sample_id(&b));
   nir_discard_if(
      &b, nir_ieq_imm(&b, nir_iand(&b, nir_load_var(&b, coverage), bit), 0));

   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   return true;
}

static void
kk_lower_fs(struct kk_device *dev, nir_shader *nir,
            const struct vk_graphics_pipeline_state *state, bool culls,
            struct kk_fs_runs *runs)
{
   const bool may_wait_for_own_write = runs->may_wait_for_own_write;
   struct kk_physical_device *pdev = kk_device_physical(dev);

   /* The shader's depth has no effect with forced early tests */
   const bool forces_early_tests = nir->info.fs.early_fragment_tests;
   kk_drop_early_tests(pdev, nir, state, may_wait_for_own_write);

   nir->info.fs.uses_sample_shading |=
      state->ms && state->ms->sample_shading_enable;
   runs->per_sample = nir->info.fs.uses_sample_shading;

   const bool multisampled =
      state->ms && state->ms->rasterization_samples > 1;
   const bool retries_swaps = multisampled && kk_nir_prepare_retried_swaps(nir);
   if (multisampled && !may_wait_for_own_write)
      NIR_PASS(_, nir, kk_nir_lower_pixel_writes);

   bool metal_atoc = kk_pipeline_alpha_to_coverage(state, NULL);

   /* Must be lowered before blending */
   if (state->ms) {
      NIR_PASS(_, nir, msl_nir_lower_multisample_alpha,
               state->ms->alpha_to_coverage_enable && !metal_atoc,
               state->ms->alpha_to_one_enable && !metal_atoc);
   }

   /* msl_nir_lower_sample_shading needs to go before blending since
    * nir_lower_blend will always set uses_sample_shading to true if there's any
    * output read. I believe we do not need to lower it always, that is why it
    * goes here but need to double check. */
   const uint32_t partial_mask = kk_partial_sample_mask(state);
   if (runs->per_sample && multisampled && nir->info.fs.early_fragment_tests)
      NIR_PASS(_, nir, kk_nir_lower_sample_helpers);
   if (nir->info.fs.uses_sample_shading)
      NIR_PASS(_, nir, msl_nir_lower_sample_shading, partial_mask != 0,
               kk_physical_device_instance(pdev)->drirc.misc.d3d_sample_inputs);
   /* KK_WORKAROUND_23 */
   if (nir->info.fs.uses_sample_shading && multisampled &&
       nir->info.writes_memory &&
       !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(23)))
      NIR_PASS(_, nir, kk_nir_lower_sample_subgroups);

   if (state->cb)
      kk_lower_fs_blend(nir, state, metal_atoc);

   enum pipe_format rts[MAX_DRAW_BUFFERS] = {PIPE_FORMAT_NONE};
   const struct vk_render_pass_state *rp = state->rp;
   for (uint32_t i = 0u; i < rp->color_attachment_count; ++i) {
      uint8_t logical_index = kk_get_logical_color_att_index(state, i);
      if (logical_index != MESA_VK_ATTACHMENT_UNUSED) {
         rts[logical_index] =
            vk_format_to_pipe_format(rp->color_attachment_formats[i]);
      }
   }

   NIR_PASS(_, nir, msl_nir_fs_force_output_signedness, rts);

   if (state->rp->depth_attachment_format == VK_FORMAT_UNDEFINED ||
       forces_early_tests) {
      NIR_PASS(_, nir, msl_nir_fs_remove_depth_write);
   }

   /* In any situation where both clip and clamp can be enabled, we need to
    * add clamp emulation to the shader */
   if (kk_is_possible_both_depth_clip_clamp(state, true))
      NIR_PASS(_, nir, msl_nir_lower_fs_combined_depth_clamp_clip);

   /* Input attachments are treated as 2D textures. Fixes sampler dimension */
   NIR_PASS(_, nir, nir_shader_tex_pass, lower_subpass_dim, nir_metadata_all,
            NULL);

   /* Swizzle non-native formats' outputs */
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, kk_nir_swizzle_fragment_output,
            nir_metadata_control_flow, (void *)state);

   NIR_PASS(_, nir, msl_nir_fs_io_types);

   /* Also what other passes add later: the cull distances, see
    * msl_nir_lower_clip_cull_distance(), and stippled lines */
   const bool discards =
      nir->info.fs.uses_discard || culls ||
      (state->ms && state->ms->alpha_to_coverage_enable && !metal_atoc) ||
      (state->rs && state->rs->line.stipple.enable);

   /* KK_WORKAROUND_7 */
   const bool loses_coverage =
      !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(7)) &&
      nir->info.fs.early_fragment_tests && (discards || !multisampled);
   if (loses_coverage &&
       (nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK)))
      NIR_PASS(_, nir, kk_nir_discard_uncovered);

   if (state->ms && (~state->ms->sample_mask &
                     BITFIELD_MASK(state->ms->rasterization_samples))) {

      /* For kk_nir_count_fs_invocations(), which cannot tell the reads of the
       * coverage below from those of the shader. */
      if (multisampled)
         kk_nir_use_tested_coverage(nir);

      /* Only a write to memory shows the runs, and with one Metal has a run for
       * each covered sample. kk_nir_lower_pixel_writes() already picks one of
       * them for the other shaders. The coverage and the discard below stay
       * outside, for the runs that are skipped too. */
      if (nir->info.writes_memory &&
          (!multisampled || runs->per_sample || may_wait_for_own_write))
         NIR_PASS(_, nir, kk_nir_skip_masked_samples, state->ms->sample_mask);

      /* KK_WORKAROUND_7 */
      if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(7)) &&
          (!nir->info.fs.early_fragment_tests || loses_coverage)) {
         nir_function_impl *entrypoint = nir_shader_get_entrypoint(nir);
         nir_builder b = nir_builder_at(nir_after_impl(entrypoint));

         nir_def *sample_id = nir_load_sample_id(&b);
         nir_def *sample_bit = nir_ishl(&b, nir_imm_int(&b, 1), sample_id);
         nir_def *sample_mask_bit =
            nir_iand(&b, nir_load_sample_mask_in(&b), sample_bit);
         nir_discard_if(&b, nir_ieq_imm(&b, sample_mask_bit, 0u));
      }
      NIR_PASS(_, nir, msl_lower_static_sample_mask, state->ms->sample_mask);
      if (partial_mask)
         NIR_PASS(_, nir, msl_nir_lower_masked_centroid, partial_mask);
   }
   /* Check https://github.com/KhronosGroup/Vulkan-Portability/issues/54 for
    * explanation on why we need this. */
   else if (nir->info.fs.needs_full_quad_helper_invocations ||
            nir->info.fs.needs_coarse_quad_helper_invocations) {
      struct kk_physical_device *pdev = kk_device_physical(dev);

      /* Metal by default merges triangles which results in incorrect edges, see
       * mentioned issue above. The issue is that if we disable them through
       * writing to the sample mask, then derivatives are broken for multisample
       * rendering in M1 and M2 with macOS 26. This bug is fixed in macOS 27.
       *
       * This is why we are choosing the lesser evil which is incorrect edges
       * for multisampled rendering. Since CTS does not have tests for the edge
       * case with multisample, we get a clean run. This does not mean we are
       * Vulkan conformant with macOS26 for M1 and M2.
       */
      bool ms_bug_present = !ns_is_os_version_at_least(27, 0, 0) &&
                            (pdev->info.gpu_apple_family == 7 ||
                             pdev->info.gpu_apple_family == 8) &&
                            state->ms && state->ms->rasterization_samples > 1;
      if (!ms_bug_present)
         NIR_PASS(_, nir, msl_disable_triangle_merge);
   }
   NIR_PASS(_, nir, msl_nir_lower_centroid_frag_coord,
            multisampled ? state->ms->rasterization_samples : 1, partial_mask);

   if (retries_swaps)
      NIR_PASS(_, nir, kk_nir_lower_retried_swaps);

   /* KK_WORKAROUND_5 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(5)))
      NIR_PASS(_, nir, msl_nir_fake_guard_for_discards);
   /* KK_WORKAROUND_4 */
   if (kk_needs_discard_tracking(pdev, state, nir->info.fs.uses_discard,
                                 may_wait_for_own_write))
      NIR_PASS(_, nir, kk_nir_lower_discarded_writes);
}

static bool
kk_fs_reads_ds_input_attachment(const nir_shader *nir, uint32_t depth_att,
                                uint32_t stencil_att, bool indices_known)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            const nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_image_deref_depth_input_attachment_load:
            case nir_intrinsic_image_deref_stencil_input_attachment_load:
               return true;
            case nir_intrinsic_image_deref_input_attachment_load: {
               if (!indices_known || !nir_src_is_const(intr->src[3]))
                  return true;
               const uint32_t idx =
                  nir_intrinsic_base(intr) + nir_src_as_uint(intr->src[3]);
               if (idx == depth_att || idx == stencil_att)
                  return true;
               break;
            }
            default:
               break;
            }
         }
      }
   }

   return false;
}

static bool
kk_fs_needs_forced_depth_write(const nir_shader *nir,
                               const struct vk_graphics_pipeline_state *state)
{
   const struct vk_input_attachment_location_state *ial = state->ial;
   if (ial == NULL)
      return false;

   const bool has_depth_ia =
      state->rp->depth_attachment_format != VK_FORMAT_UNDEFINED &&
      ial->depth_att != MESA_VK_ATTACHMENT_NO_INDEX;
   const bool has_stencil_ia =
      state->rp->stencil_attachment_format != VK_FORMAT_UNDEFINED &&
      ial->stencil_att != MESA_VK_ATTACHMENT_NO_INDEX;

   if (!has_depth_ia && !has_stencil_ia)
      return false;

   if (has_static_depth_stencil_state(state)) {
      const struct vk_depth_stencil_state *ds = state->ds;

      const bool writes_depth =
         has_depth_ia && ds->depth.test_enable && ds->depth.write_enable;
      const bool writes_stencil =
         has_stencil_ia && ds->stencil.test_enable &&
         ds->stencil.write_enable &&
         (ds->stencil.front.write_mask | ds->stencil.back.write_mask);

      if (!writes_depth && !writes_stencil)
         return false;
   }

   const uint32_t depth_att =
      has_depth_ia ? ial->depth_att : NIR_VARIABLE_NO_INDEX;
   const uint32_t stencil_att =
      has_stencil_ia ? ial->stencil_att : NIR_VARIABLE_NO_INDEX;

   const bool indices_known =
      !BITSET_TEST(state->dynamic, MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP);

   return kk_fs_reads_ds_input_attachment(nir, depth_att, stencil_att,
                                          indices_known);
}

/* A vector load of a storage or uniform buffer that
 * nir_lower_explicit_io splits into one bounded load per component. */
static bool
kk_is_split_buffer_load(nir_intrinsic_instr *intr, nir_variable_mode modes)
{
   if (intr->intrinsic != nir_intrinsic_load_deref ||
       intr->def.num_components < 2 || intr->def.bit_size == 1 ||
       nir_def_is_unused(&intr->def))
      return false;

   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (util_bitcount(deref->modes) != 1 || !(deref->modes & modes) ||
       !glsl_type_is_vector(deref->type))
      return false;

   /* A row-major matrix column has a stride larger than its components. */
   unsigned stride = glsl_get_explicit_stride(deref->type);
   return stride == 0 || stride == intr->def.bit_size / 8;
}

/* The bounded vector load of the components in <value>, a vector of one
 * bounded load per component, or NULL when <value> is not one. */
static nir_def *
kk_join_bounded_load(nir_builder *b, nir_def *value)
{
   if (!nir_def_is_alu(value))
      return NULL;

   nir_alu_instr *vec = nir_def_as_alu(value);
   if (!nir_op_is_vec(vec->op) ||
       nir_op_infos[vec->op].num_inputs != value->num_components)
      return NULL;

   nir_intrinsic_instr *first = NULL;
   for (unsigned i = 0; i < value->num_components; i++) {
      nir_def *comp = vec->src[i].src.ssa;
      if (vec->src[i].swizzle[0] != 0 || comp->num_components != 1 ||
          !nir_def_is_intrinsic(comp))
         return NULL;

      nir_intrinsic_instr *load = nir_def_as_intrinsic(comp);
      if (load->intrinsic != nir_intrinsic_load_global_bounded &&
          load->intrinsic != nir_intrinsic_load_global_constant_bounded)
         return NULL;
      if (first && load->intrinsic != first->intrinsic)
         return NULL;
      if (!first)
         first = load;
   }

   /* The first component's load has the address, offset and bound of the
    * whole vector. */
   nir_intrinsic_instr *load =
      nir_intrinsic_instr_create(b->shader, first->intrinsic);
   for (unsigned i = 0; i < 3; i++)
      load->src[i] = nir_src_for_ssa(first->src[i].ssa);
   load->num_components = value->num_components;
   nir_intrinsic_copy_const_indices(load, first);
   nir_def_init(&load->instr, &load->def, value->num_components,
                value->bit_size);
   nir_builder_instr_insert(b, &load->instr);
   return &load->def;
}

/* nir_lower_explicit_io checks a bounded address one component at a time,
 * so a vec4 load becomes four loads behind four checks. Vulkan allows a
 * check of the whole access, so each vector load of the shader is joined
 * again into one bounded load. Only the components of one load are joined:
 * separate loads stay separate accesses with checks of their own. */
static bool
kk_lower_buffer_io(nir_shader *nir, nir_address_format ssbo_format,
                   nir_address_format ubo_format)
{
   nir_variable_mode bounded = 0;
   if (ssbo_format == nir_address_format_64bit_bounded_global)
      bounded |= nir_var_mem_ssbo;
   if (ubo_format == nir_address_format_64bit_bounded_global)
      bounded |= nir_var_mem_ubo;

   /* Each such load gets a mov of its value, which nir_lower_explicit_io
    * leaves pointing at the components it builds. */
   struct util_dynarray marks = UTIL_DYNARRAY_INIT;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!kk_is_split_buffer_load(intr, bounded))
               continue;

            nir_builder b = nir_builder_at(nir_after_instr(instr));
            nir_def *mark = nir_mov(&b, &intr->def);
            nir_def_rewrite_uses_after(&intr->def, mark);
            util_dynarray_append(&marks, nir_def_as_alu(mark));
         }
      }
   }

   /* Not through NIR_PASS, which may replace the instructions the marks
    * point at with copies. */
   bool progress = nir_lower_explicit_io(nir, nir_var_mem_ssbo, ssbo_format);
   progress |= nir_lower_explicit_io(nir, nir_var_mem_ubo, ubo_format);

   util_dynarray_foreach(&marks, nir_alu_instr *, mark) {
      nir_builder b = nir_builder_at(nir_before_instr(&(*mark)->instr));
      nir_def *value = (*mark)->src[0].src.ssa;
      nir_def *joined = kk_join_bounded_load(&b, value);
      nir_def_replace(&(*mark)->def, joined ? joined : value);
      progress = true;
   }
   util_dynarray_fini(&marks);

   nir_foreach_function_impl(impl, nir)
      nir_progress(progress, impl, nir_metadata_control_flow);
   return progress;
}

/* Returns how a fragment shader runs. <culls> when a stage before it writes
 * cull distances. */
static struct kk_fs_runs
kk_lower_nir(struct kk_device *dev, nir_shader *nir, bool emulated_stage,
             bool culls, const struct vk_pipeline_robustness_state *rs,
             uint32_t set_layout_count,
             struct vk_descriptor_set_layout *const *set_layouts,
             const struct vk_graphics_pipeline_state *state,
             enum kk_feature_key features)
{
   struct kk_physical_device *pdev = kk_device_physical(dev);

   if (nir->info.io_lowered)
      return (struct kk_fs_runs){.may_wait_for_own_write = true};

   if (KK_DEBUG(FORCE_ROBUSTNESS))
      rs = &rs_all_supported;

   const nir_opt_access_options access_options = {
      .is_vulkan = true,
   };
   NIR_PASS(_, nir, nir_opt_access, &access_options);
   NIR_PASS(_, nir, kk_nir_keep_coherent_loads);

   struct kk_fs_runs runs = {
      .may_wait_for_own_write = nir->info.stage == MESA_SHADER_FRAGMENT &&
                                state->ms &&
                                state->ms->rasterization_samples > 1 &&
                                kk_nir_may_wait_for_own_write(nir),
   };

   /* Massage IO related variables to please Metal */
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      NIR_PASS(_, nir, kk_nir_lower_vs_multiview, state->mv->view_mask);

      /* kk_nir_lower_vs_multiview may create a temporary array to assign the
       * correct view index. Since we don't handle derefs, we need to get rid of
       * them. */
      NIR_PASS(_, nir, nir_lower_vars_to_scratch, 0,
               glsl_get_natural_size_align_bytes,
               glsl_get_natural_size_align_bytes);
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, kk_nir_lower_fs_multiview, state->mv->view_mask);

      /* Run before nir_lower_input_attachments() below, which rewrites the
       * subpass loads it looks for. */
      if (kk_fs_needs_forced_depth_write(nir, state))
         NIR_PASS(_, nir, msl_ensure_depth_write);

      msl_nir_lower_input_attachments(nir, state->ial, state->cal);
   }

   const struct lower_ycbcr_state ycbcr_state = {
      .set_layout_count = set_layout_count,
      .set_layouts = set_layouts,
   };
   NIR_PASS(_, nir, nir_vk_lower_ycbcr_tex, lookup_ycbcr_conversion,
            &ycbcr_state);

   if (nir->info.stage == MESA_SHADER_COMPUTE &&
       nir->info.derivative_group != DERIVATIVE_GROUP_NONE) {
      const nir_lower_tex_options txp_options = {.lower_txp = ~0u};
      NIR_PASS(_, nir, nir_lower_tex, &txp_options);
      NIR_PASS(_, nir, kk_nir_lower_compute_derivatives);
   }

   /* Common msl texture lowering needs to happen after ycbcr lowering and
    * before descriptor lowering. */
   const bool native_lod_bias = pdev->info.gpu_apple_family >= 10;
   NIR_PASS(_, nir, msl_lower_textures, !native_lod_bias);
   NIR_PASS(_, nir, kk_nir_lower_compute_lod_queries, native_lod_bias);

   /* Lower push constants before lower_descriptors */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   NIR_PASS(_, nir, kk_nir_order_stores_after_atomics);
   /* Metal aborts a vertex function that runs for more than about 20 ms, and
    * a fence in each turn makes a loop of stores two to three times slower. */
   const bool vertex_function = (nir->info.stage == MESA_SHADER_VERTEX ||
                                 nir->info.stage == MESA_SHADER_TESS_EVAL) &&
                                !emulated_stage;
   NIR_PASS(_, nir, kk_nir_order_image_stores, !vertex_function);
   NIR_PASS(_, nir, kk_nir_order_loads);

   NIR_PASS(_, nir, nir_lower_memory_model);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   NIR_PASS(_, nir, kk_nir_lower_ssbo_residency,
            kk_buffer_addr_format(rs->storage_buffers),
            features & KK_FEAT_SPARSE_RESIDENCY);
   NIR_PASS(_, nir, kk_lower_buffer_io,
            kk_buffer_addr_format(rs->storage_buffers),
            kk_buffer_addr_format(rs->uniform_buffers));

   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            type_size_vec4,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);

   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            shared_var_info);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);

   if (nir->info.zero_initialize_shared_memory && nir->info.shared_size > 0) {
      /* QMD::SHARED_MEMORY_SIZE requires an alignment of 256B so it's safe to
       * align everything up to 16B so we can write whole vec4s.
       */
      nir->info.shared_size = align(nir->info.shared_size, 16);
      NIR_PASS(_, nir, nir_zero_initialize_shared_memory, nir->info.shared_size,
               16);

      /* We need to call lower_compute_system_values again because
       * nir_zero_initialize_shared_memory generates load_invocation_id which
       * has to be lowered to load_invocation_index.
       */
      NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
   }

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_lower_variable_initializers, ~nir_var_function_temp);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out | nir_var_system_value,
            NULL);
   nir->info.io_lowered = true;

   /* Required before kk_nir_lower_vbo so load_input intrinsics' parents are
    * load_const, otherwise the pass will complain */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   /* These passes operate on lowered IO. */
   if (vertex_function) {
      bool is_point =
         nir->info.stage == MESA_SHADER_TESS_EVAL
            ? nir->info.tess.point_mode
            : state->ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      kk_lower_hw_vs(dev, nir, state, is_point);
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      kk_lower_fs(dev, nir, state, culls, &runs);
   }

   /* Before the passes that clone texture instructions, so they handle both
    * of the samples it makes */
   if (features & KK_FEAT_NON_SEAMLESS_CUBE)
      NIR_PASS(_, nir, kk_nir_lower_non_seamless_cube);

   if (features & KK_FEAT_CUSTOM_BORDER)
      NIR_PASS(_, nir, kk_nir_lower_custom_border);

   if (features & KK_FEAT_IMAGE_VIEW_MIN_LOD_EMULATED)
      NIR_PASS(_, nir, kk_nir_lower_image_view_min_lod);

   if (features & KK_FEAT_SAMPLER_MINMAX)
      NIR_PASS(_, nir, kk_nir_lower_sampler_minmax);

   /* Descriptor lowering needs to happen after lowering blend since we will
    * generate a nir_intrinsic_load_blend_const_color_rgba which gets lowered by
    * the lower descriptor pass
    */
   const bool atomic_stores =
      kk_loses_early_stores(pdev, nir, state, runs.may_wait_for_own_write);
   NIR_PASS(_, nir, kk_nir_lower_descriptors, rs, set_layout_count,
            set_layouts, features & KK_FEAT_SPARSE_RESIDENCY, atomic_stores);

   /* KK_WORKAROUND_16 - must be called after kk_nir_lower_descriptors(), which
    * lowers all image intrinsics to be bindless */
   if (rs->images ==
          VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2 &&
       !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(16)))
      NIR_PASS(_, nir, msl_lower_robustness2_images);

   /* KK_WORKAROUND_18 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(18)))
      NIR_PASS(_, nir, kk_nir_add_device_barrier_workaround,
               pdev->info.gpu_apple_family);

   NIR_PASS(_, nir, kk_nir_lower_textures);

   if (features & KK_FEAT_NULL_DESCRIPTOR)
      NIR_PASS(_, nir, kk_nir_lower_null_images);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   return runs;
}

static const struct vk_shader_ops kk_shader_ops;

static const struct poly_gs_info *
kk_shader_gs_info(const struct kk_shader_info *info)
{
   if (info->stage == MESA_SHADER_GEOMETRY)
      return &info->gs;

   if (info->stage == MESA_SHADER_VERTEX &&
       (info->vs.additional_stages_bits & BITFIELD_BIT(MESA_SHADER_GEOMETRY)))
      return &info->vs.gs;

   return NULL;
}

static void
kk_msl_free(struct msl_compile_data *data)
{
   ralloc_free(data->code);
   memset(data, 0, sizeof(*data));
}

/* Copies data compressed, in an allocation of its exact size: a pipeline keeps
 * it for its lifetime and pipeline caches serialize it. *unpacked_size is 0
 * when it did not get smaller and is as it was. Returns NULL when out of
 * memory. */
static void *
kk_pack(const void *data, size_t size, bool fast, uint32_t *packed_size,
        uint32_t *unpacked_size)
{
   if (size > UINT32_MAX)
      return NULL;

#ifdef HAVE_ZLIB
   uLongf bound = compressBound(size);
   Bytef *compressed = malloc(bound);
   if (compressed == NULL)
      return NULL;

   uLongf compressed_size = bound;
   if (compress2(compressed, &compressed_size, data, size,
                 fast ? Z_BEST_SPEED : Z_DEFAULT_COMPRESSION) == Z_OK &&
       compressed_size < size) {
      void *packed = ralloc_memdup(NULL, compressed, compressed_size);
      free(compressed);
      *packed_size = compressed_size;
      *unpacked_size = size;
      return packed;
   }
   free(compressed);
#endif

   *packed_size = size;
   *unpacked_size = 0;
   return ralloc_memdup(NULL, data, size);
}

/* The data of kk_pack() in an allocation for free(), NULL when it is damaged
 * or out of memory. Only for an unpacked_size other than 0. */
static void *
kk_unpack(const void *packed, uint32_t packed_size, uint32_t unpacked_size)
{
#ifdef HAVE_ZLIB
   void *data = malloc(unpacked_size);
   if (data == NULL)
      return NULL;

   uLongf size = unpacked_size;
   if (uncompress(data, &size, packed, packed_size) == Z_OK &&
       size == unpacked_size)
      return data;
   free(data);
#endif
   return NULL;
}

/* Returns false when out of memory. */
static bool
kk_msl_store(const char *msl, enum msl_language_version language_version,
             struct msl_compile_data *data)
{
   data->language_version = language_version;
   data->code = kk_pack(msl, strlen(msl) + 1, false, &data->code_size,
                        &data->uncompressed_size);
   return data->code != NULL;
}

/* nir_to_msl names every entry point this */
static const char kk_msl_entrypoint[] = "main_entrypoint";

/* missing_colors is for fragment shaders, see fs_input_block */
static mtl_library *
kk_msl_new_library(struct kk_device *device,
                   const struct msl_compile_data *data, uint8_t missing_colors,
                   bool preserve_invariance)
{
   struct kk_physical_device *pdev = kk_device_physical(device);

   if (data->code == NULL)
      return NULL;

   const char *msl = data->code;
   char *text = NULL;
   if (data->uncompressed_size != 0) {
      text = kk_unpack(data->code, data->code_size, data->uncompressed_size);
      if (text == NULL || text[data->uncompressed_size - 1] != '\0') {
         free(text);
         return NULL;
      }
      msl = text;
   }

   char *variant = NULL;
   if (missing_colors) {
      variant = ralloc_asprintf(NULL, "#define KK_MISSING_COLORS %u\n%s",
                                missing_colors, msl);
      if (variant == NULL) {
         free(text);
         return NULL;
      }
      msl = variant;
   }

   mtl_library *library = mtl_new_library(
      device->mtl_compiler_handle, msl,
      MIN2((enum mtl_language_version)data->language_version,
           pdev->info.msl_version),
      MTL_MATH_MODE_FAST, MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST,
      preserve_invariance);
   ralloc_free(variant);
   free(text);

   return library;
}

static void
kk_shader_free(struct kk_device *dev, struct kk_shader *shader,
               const VkAllocationCallbacks *pAllocator)
{
   struct kk_pipeline_handles *pipe = &shader->pipeline;

   if (shader->info.stage == MESA_SHADER_COMPUTE) {
      mtl_release(pipe->cs);
      pipe->cs = NULL;
   } else if (shader->info.stage == MESA_SHADER_VERTEX) {
      /* Pre-render compute pipelines. */
      for (uint32_t i = 0u; i < pipe->gfx.pre_render_count; ++i) {
         mtl_release(pipe->gfx.pre_render[i]);
         pipe->gfx.pre_render[i] = NULL;
      }
      pipe->gfx.pre_render_count = 0u;

      /* Graphics pipeline. */
      mtl_release(pipe->gfx.render);
      while (pipe->gfx.variants) {
         struct kk_render_variant *variant = pipe->gfx.variants;
         pipe->gfx.variants = variant->next;
         mtl_release(variant->render);
         free(variant);
      }
      for (uint32_t i = 0u; i < ARRAY_SIZE(pipe->gfx.ds_missing); ++i) {
         if (pipe->gfx.ds_missing[i])
            mtl_release(pipe->gfx.ds_missing[i]);
         pipe->gfx.ds_missing[i] = NULL;
      }
      if (pipe->gfx.ds_handle)
         mtl_release(pipe->gfx.ds_handle);
      pipe->gfx.render = NULL;
      pipe->gfx.ds_handle = NULL;

      if (pipe->gfx.gs_count)
         mtl_release(pipe->gfx.gs_count);
      if (pipe->gfx.gs_pre)
         mtl_release(pipe->gfx.gs_pre);
      pipe->gfx.gs_count = NULL;
      pipe->gfx.gs_pre = NULL;

      /* Serialization data. */
      u_foreach_bit(i, shader->info.vs.additional_stages_bits)
         kk_msl_free(&shader->msl_data[i]);
   }

   kk_msl_free(&shader->msl_data[shader->info.stage]);

   kk_msl_free(&shader->gs_main);
   kk_msl_free(&shader->gs_count);
   kk_msl_free(&shader->gs_pre);
   ralloc_free(shader->fs_stats.nir);

   vk_shader_free(&dev->vk, pAllocator, &shader->vk);
}

static void
kk_shader_destroy(struct vk_device *vk_dev, struct kk_shader *shader,
                  const VkAllocationCallbacks *pAllocator)
{
   struct kk_device *dev = container_of(vk_dev, struct kk_device, vk);

   /* An application's allocator may only be called from its own calls. The
    * runtime passes the device's allocator, not NULL. */
   const PFN_vkFreeFunction default_free = vk_default_allocator()->pfnFree;
   const bool may_orphan =
      dev->vk.alloc.pfnFree == default_free &&
      (pAllocator == NULL || pAllocator->pfnFree == default_free);

   if (kk_compile_queue_remove(dev, &shader->compile, may_orphan))
      kk_shader_free(dev, shader, pAllocator);
}

static bool
gather_vs_inputs(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   struct nir_io_semantics io = nir_intrinsic_io_semantics(intr);
   BITSET_WORD *attribs_read = data;
   BITSET_SET(attribs_read, (io.location - VERT_ATTRIB_GENERIC0));
   return false;
}

static bool
fs_uses_flat_varying(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block_safe(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_input)
                  return true;
            }
         }
      }
   }
   return false;
}

static bool
has_loop(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         if (block->cf_node.parent->type == nir_cf_node_loop)
            return true;
      }
   }
   return false;
}

static void
gather_shader_info(struct kk_shader *shader, nir_shader *nir,
                   const struct vk_graphics_pipeline_state *state)
{
   shader->info.stage = nir->info.stage;
   shader->info.name.stage = nir->info.stage;
   shader->info.name.hash_type = nir->info.hash_type;
   memcpy(&shader->info.name.hash, nir->info.source_blake3,
          sizeof(shader->info.name.hash));
   if (nir->info.hash_type == SHADER_INFO_HASH_TYPE_RAW)
      shader->info.name.hash = util_be64_to_cpu(shader->info.name.hash);
   shader->info.has_loop = has_loop(nir);
   shader->info.uses_per_draw_data = msl_gather_uses_per_draw_data(nir);
   shader->info.num_cull_distances = nir->info.cull_distance_array_size;
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      nir_shader_intrinsics_pass(nir, gather_vs_inputs, nir_metadata_all,
                                 &shader->info.vs.attribs_read);
      shader->info.outputs_written = nir->info.outputs_written;
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* Some meta shaders like vk-meta-resolve will have depth_layout as NONE
       * which is not a valid Metal layout */
      if (nir->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_NONE)
         nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;
      shader->info.fs.uses_flat_varyings = fs_uses_flat_varying(nir);
   } else if (nir->info.stage == MESA_SHADER_COMPUTE) {
      shader->info.cs.local_size.x = nir->info.workgroup_size[0];
      shader->info.cs.local_size.y = nir->info.workgroup_size[1];
      shader->info.cs.local_size.z = nir->info.workgroup_size[2];
   }
}

static void
modify_nir_info(nir_shader *nir)
{
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      /* Vertex attribute fetch is done in shader through argument buffers. */
      nir->info.inputs_read = 0u;
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* Some meta shaders like vk-meta-resolve will have depth_layout as NONE
       * which is not a valid Metal layout */
      if (nir->info.fs.depth_layout == FRAG_DEPTH_LAYOUT_NONE)
         nir->info.fs.depth_layout = FRAG_DEPTH_LAYOUT_ANY;

      /* These values are part of the declaration and go with IO. We only
       * require the instrunctions to understand interpolation mode. */
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_PERSP_SAMPLE);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_PERSP_CENTROID);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_LINEAR_PIXEL);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_LINEAR_CENTROID);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_BARYCENTRIC_LINEAR_SAMPLE);
   }
}

static bool
gather_flat_input(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input)
      return false;

   uint8_t *flat = data;
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   unsigned component = nir_intrinsic_component(intr);
   unsigned mask = BITFIELD_RANGE(component, intr->def.num_components) & 0xf;
   if (nir_src_is_const(intr->src[0])) {
      flat[sem.location + nir_src_as_uint(intr->src[0])] |= mask;
   } else {
      for (unsigned i = 0; i < sem.num_slots; i++)
         flat[sem.location + i] |= mask;
   }
   return false;
}

static bool
gather_input_components(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input &&
       intr->intrinsic != nir_intrinsic_load_interpolated_input)
      return false;

   uint8_t *masks = data;
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   unsigned mask =
      BITFIELD_RANGE(nir_intrinsic_component(intr), intr->def.num_components) &
      0xf;
   for (unsigned i = 0; i < sem.num_slots; i++)
      masks[sem.location + i] |= mask;
   return false;
}

/* The input components a fragment shader reads */
static unsigned
kk_fs_input_components(nir_shader *fs)
{
   uint8_t masks[NUM_TOTAL_VARYING_SLOTS] = {0};
   nir_shader_intrinsics_pass(fs, gather_input_components, nir_metadata_all,
                              masks);
   unsigned count = 0;
   for (unsigned i = 0; i < NUM_TOTAL_VARYING_SLOTS; i++)
      count += util_bitcount(masks[i]);
   return count;
}

static bool
kk_gather_flat_inputs(nir_shader *fs, uint8_t *flat)
{
   memset(flat, 0, NUM_TOTAL_VARYING_SLOTS);
   nir_shader_intrinsics_pass(fs, gather_flat_input, nir_metadata_all, flat);
   for (unsigned i = 0; i < NUM_TOTAL_VARYING_SLOTS; i++) {
      if (flat[i])
         return true;
   }
   return false;
}

static void
kk_provoking_rewrite_block(nir_builder *b, nir_block *block, nir_def *vertex_id,
                           nir_def *first_vertex, const uint8_t *flat,
                           bool is_clone, nir_def *skip_vertex_id,
                           nir_def *skip_first_vertex)
{
   nir_foreach_instr_safe(instr, block) {
      if (instr->type != nir_instr_type_intrinsic)
         continue;

      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (&intr->def == skip_vertex_id || &intr->def == skip_first_vertex)
         continue;

      switch (intr->intrinsic) {
      case nir_intrinsic_load_vertex_id:
         nir_def_replace(&intr->def, vertex_id);
         continue;
      case nir_intrinsic_load_first_vertex:
         nir_def_replace(&intr->def, first_vertex);
         continue;
      default:
         break;
      }

      if (!is_clone)
         continue;

      if (intr->intrinsic == nir_intrinsic_store_output) {
         nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         unsigned keep = 0;
         if (nir_src_is_const(intr->src[1])) {
            unsigned slot = sem.location + nir_src_as_uint(intr->src[1]);
            keep = (flat[slot] >> nir_intrinsic_component(intr)) &
                   nir_intrinsic_write_mask(intr);
         }
         if (keep)
            nir_intrinsic_set_write_mask(intr, keep);
         else
            nir_instr_remove(instr);
         continue;
      }

      if (intr->intrinsic == nir_intrinsic_store_clip_distance_kk ||
          nir_intrinsic_writes_external_memory(intr)) {
         if (nir_intrinsic_infos[intr->intrinsic].has_dest) {
            b->cursor = nir_before_instr(instr);
            nir_def_replace(&intr->def, nir_undef(b, intr->def.num_components,
                                                  intr->def.bit_size));
         } else {
            nir_instr_remove(instr);
         }
      }
   }
}

static bool
kk_nir_lower_vs_provoking_ids(nir_shader *nir, const uint8_t *flat)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   nir_cf_list body, clone;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));
   nir_cf_list_clone(&clone, &body, &impl->cf_node, NULL);

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *per_draw = nir_load_per_draw_ptr_kk(&b, 1, 64);
   nir_def *heap = nir_build_load_global_constant(
      &b, 1, 64,
      nir_iadd_imm(&b, per_draw,
                   offsetof(struct kk_per_draw_data, provoking_ids)),
      .align_mul = 8, .access = ACCESS_CAN_SPECULATE);
   nir_def *has_ids = nir_ine_imm(&b, heap, 0);
   nir_def *vertex_id = nir_load_vertex_id(&b);
   nir_def *first_vertex = nir_load_first_vertex(&b);

   nir_push_if(&b, has_ids);
   nir_def *base = nir_build_load_global_constant(&b, 1, 64, heap,
                                                  .align_mul = 8);
   nir_def *pair = nir_build_load_global_constant(
      &b, 2, 32, nir_iadd(&b, base, nir_u2u64(&b, nir_imul_imm(&b, vertex_id, 8))),
      .align_mul = 8);
   nir_def *base_vertex_addr = nir_build_load_global_constant(
      &b, 1, 64,
      nir_iadd_imm(&b, per_draw,
                   offsetof(struct kk_per_draw_data, base_vertex_addr)),
      .align_mul = 8);
   nir_def *draw_first_vertex = nir_build_load_global_constant(
      &b, 1, 32, base_vertex_addr, .align_mul = 4);
   nir_def *pair_own = nir_channel(&b, pair, 0);
   nir_def *pair_provoking = nir_channel(&b, pair, 1);
   nir_pop_if(&b, NULL);

   nir_def *own = nir_if_phi(&b, pair_own, vertex_id);
   nir_def *provoking = nir_if_phi(&b, pair_provoking, vertex_id);
   nir_def *first = nir_if_phi(&b, draw_first_vertex, first_vertex);

   b.cursor = nir_cf_reinsert(&body, b.cursor);

   nir_if *nif = nir_push_if(&b, has_ids);
   b.cursor = nir_cf_reinsert(&clone, b.cursor);
   nir_pop_if(&b, nif);

   nir_foreach_block_safe(block, impl) {
      bool in_clone = false;
      for (nir_cf_node *node = block->cf_node.parent; node;
           node = node->parent) {
         if (node == &nif->cf_node)
            in_clone = true;
      }
      kk_provoking_rewrite_block(&b, block, in_clone ? provoking : own,
                                 first, flat, in_clone, vertex_id,
                                 first_vertex);
   }

   return nir_progress(true, impl, nir_metadata_none);
}

static bool
lower_vertex_id_zero_base(struct nir_builder *b, nir_intrinsic_instr *intrin,
                          void *data)
{
   if (intrin->intrinsic != nir_intrinsic_load_vertex_id_zero_base)
      return false;

   b->cursor = nir_instr_remove(&intrin->instr);

   nir_def *id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def_rewrite_uses(&intrin->def, id);

   return true;
}

static bool
kk_nir_lower_vertex_id_zero_base(struct nir_shader *nir)
{
   bool progress = nir_shader_intrinsics_pass(nir, lower_vertex_id_zero_base,
                                              nir_metadata_control_flow, NULL);

   if (progress) {
      BITSET_SET(nir->info.system_values_read,
                 SYSTEM_VALUE_GLOBAL_INVOCATION_ID);
      BITSET_CLEAR(nir->info.system_values_read,
                   SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
   }
   return progress;
}

/* Counts the runs that Direct3D has: one for a pixel, or one for each covered
 * sample with <per_sample>, without the samples that are not in the sample
 * mask. Metal runs the function once for each covered sample either way, since
 * the count writes memory, and has no sample mask.
 *
 * With early tests the SIMD-group of a sample also has threads whose pixel only
 * covers other samples. simd_is_helper_thread() is false for them. They would
 * count, and when simd_is_first() chooses one, Metal drops its atomic, and with
 * it the runs of the whole group. */
static void
kk_nir_count_fs_invocations(nir_shader *nir,
                            const struct vk_multisample_state *ms,
                            bool per_sample)
{
   const uint32_t samples = ms ? BITFIELD_MASK(ms->rasterization_samples) : 1;
   const uint32_t sample_mask = ms ? ms->sample_mask & samples : samples;
   const bool multisampled = samples > 1;
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_shader_gather_info(nir, impl);

   const uint64_t late_outputs = BITFIELD64_BIT(FRAG_RESULT_DEPTH) |
                                 BITFIELD64_BIT(FRAG_RESULT_STENCIL) |
                                 BITFIELD64_BIT(FRAG_RESULT_SAMPLE_MASK);
   if (!nir->info.fs.uses_discard && !nir->info.writes_memory &&
       !(nir->info.outputs_written & late_outputs))
      nir->info.fs.early_fragment_tests = true;

   const bool counts_pixels = multisampled && !per_sample;
   /* Or a pixel whose first covered sample fails the test does not count, and a
    * sample that fails it does */
   if (multisampled)
      kk_nir_use_tested_coverage(nir);
   /* Without that coverage no thread can count for the others. */
   const bool counts_groups = !multisampled ||
                              !nir->info.fs.early_fragment_tests ||
                              nir->info.fs.post_depth_coverage;

   nir_builder b = nir_builder_at(nir_before_impl(impl));

   nir_def *per_draw = nir_load_per_draw_ptr_kk(&b, 1, 64);
   nir_def *counter = nir_build_load_global_constant(
      &b, 1, 64,
      nir_iadd_imm(&b, per_draw,
                   offsetof(struct kk_per_draw_data, fs_invocations)),
      .align_mul = 8, .access = ACCESS_CAN_SPECULATE);

   nir_def *counts = nir_inot(&b, nir_load_helper_invocation(&b, 1));
   if (counts_pixels) {
      counts = nir_iand(&b, counts, kk_nir_is_first_sample(&b, sample_mask));
   } else if (multisampled || sample_mask != samples) {
      nir_def *covered =
         nir_iand_imm(&b, nir_load_sample_mask_in(&b), sample_mask);
      nir_def *bit = nir_ishl(&b, nir_imm_int(&b, 1), nir_load_sample_id(&b));
      nir_def *runs = nir_ine_imm(&b, nir_iand(&b, covered, bit), 0);
      counts = nir_iand(&b, counts, runs);
   }
   nir_push_if(&b, counts);
   {
      nir_def *run = nir_imm_int(&b, 1);
      /* See kk_nir_lower_sample_subgroups() */
      if (multisampled)
         run = nir_iadd(&b, run, kk_nir_load_sample_zero(&b));
      nir_def *count = run;
      if (counts_groups)
         count = nir_reduce(&b, run, .reduction_op = nir_op_iadd);
      nir_push_if(&b, counts_groups ? nir_elect(&b, 1) : nir_imm_true(&b));
      {
         nir_def *old = nir_global_atomic(&b, 32, counter, count,
                                          .atomic_op = nir_atomic_op_iadd);
         nir_push_if(&b, nir_ult(&b, nir_iadd(&b, old, count), old));
         nir_global_atomic(&b, 32, nir_iadd_imm(&b, counter, 4),
                           nir_imm_int(&b, 1),
                           .atomic_op = nir_atomic_op_iadd);
         nir_pop_if(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   /* For msl_nir_lower_coherent_access() */
   nir->info.writes_memory = true;
   nir_progress(true, impl, nir_metadata_none);
}

static struct kk_msl_state
kk_get_msl_state(const struct vk_graphics_pipeline_state *state)
{
   struct kk_msl_state msl = {
      .multisampled =
         state && state->ms && state->ms->rasterization_samples > 1,
   };

   /* If the attachment is unused, default to 4 to avoid issues with alpha to
    * coverage with unused attachments. */
   memset(msl.rt_components, 4, sizeof(msl.rt_components));
   for (uint32_t i = 0u; state && i < state->rp->color_attachment_count; ++i) {
      uint8_t logical_index = kk_get_logical_color_att_index(state, i);
      if (logical_index == MESA_VK_ATTACHMENT_UNUSED)
         continue;

      enum pipe_format format =
         vk_format_to_pipe_format(state->rp->color_attachment_formats[i]);
      if (format != PIPE_FORMAT_NONE)
         msl.rt_components[logical_index] =
            util_format_get_nr_components(format);
   }
   return msl;
}

/* Consumes nir. <stage> is the stage of the application's shader, which
 * nir->info.stage no longer is for the stages that run as kernels. Returns
 * false when out of memory.
 */
static bool
kk_compile_msl(struct kk_physical_device *pdev, nir_shader *nir,
               mesa_shader_stage stage, const struct kk_msl_state *state,
               struct msl_compile_data *data, uint8_t *atomic64_locked,
               const bool apply_wa19)
{
   const bool multisampled = state->multisampled;

   NIR_PASS(_, nir, kk_nir_lower_poly);
   NIR_PASS(_, nir, kk_nir_lower_atomic64, atomic64_locked,
            stage == MESA_SHADER_COMPUTE || stage == MESA_SHADER_FRAGMENT,
            multisampled);

   /* KK_WORKAROUND_23 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(23)))
      NIR_PASS(_, nir, msl_nir_lower_coherent_access, multisampled);

   if (nir->info.float_controls_execution_mode &
       FLOAT_CONTROLS_DENORM_PRESERVE_FP32) {
      NIR_PASS(_, nir, nir_opt_algebraic);
      NIR_PASS(_, nir, kk_nir_lower_denorm_preserve);
   }
   NIR_PASS(_, nir, kk_nir_lower_denorm_flush);

   msl_optimize_nir(nir, pdev->settings.disabled_workarounds);
   bool canonicalized = false;
   NIR_PASS(canonicalized, nir, kk_nir_lower_fcanonicalize);
   if (canonicalized) {
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
   }
   modify_nir_info(nir);

   struct nir_to_msl_options translate_options = {
      .mem_ctx = NULL,
      .disabled_workarounds = pdev->settings.disabled_workarounds,
   };

   if (!apply_wa19)
      translate_options.disabled_workarounds |= BITFIELD64_BIT(19);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      for (uint32_t i = 0u; i < MAX_DRAW_BUFFERS; ++i)
         translate_options.rts_component_count[i] = state->rt_components[i];
   }

   /* nir_to_msl returns its string buffer at the capacity it doubled to, up to
    * twice the text. The text lives as long as the pipeline, so kk_msl_store
    * keeps it in an allocation of its own size: a realloc to the smaller size
    * need not give memory back. */
   char *msl = nir_to_msl(nir, &translate_options);
   if (KK_DEBUG(MSL))
      mesa_logi("%s\n", msl);

   bool stored =
      kk_msl_store(msl, translate_options.language_version, data);
   ralloc_free(msl);
   ralloc_free(nir);

   return stored;
}

/* Returns false when out of memory. */
static bool
kk_fs_stats_store(const nir_shader *nir, const struct kk_msl_state *msl,
                  const struct vk_multisample_state *ms, bool per_sample,
                  struct kk_fs_stats *stats)
{
   /* The padding too: the cache data holds all of info */
   memset(stats, 0, sizeof(*stats));
   stats->info.msl = *msl;
   stats->info.per_sample = per_sample;
   if (ms != NULL) {
      stats->info.has_ms = true;
      stats->info.samples = ms->rasterization_samples;
      stats->info.sample_mask = ms->sample_mask;
   }

   /* Not stripped: that also leaves out locations of variables */
   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, nir, false);
   if (!blob.out_of_memory)
      stats->nir = kk_pack(blob.data, blob.size, true, &stats->info.nir_size,
                           &stats->info.unpacked_size);
   blob_finish(&blob);
   return stats->nir != NULL;
}

/* The text that counts, for kk_msl_free(). Returns false when out of memory. */
static bool
kk_fs_stats_text(struct kk_device *dev, const struct kk_fs_stats *stats,
                 struct msl_compile_data *text)
{
   const struct kk_fs_stats_info *info = &stats->info;
   void *unpacked = NULL;
   if (info->unpacked_size != 0) {
      unpacked = kk_unpack(stats->nir, info->nir_size, info->unpacked_size);
      if (unpacked == NULL)
         return false;
   }

   struct blob_reader reader;
   blob_reader_init(&reader, unpacked ? unpacked : stats->nir,
                    unpacked ? info->unpacked_size : info->nir_size);
   nir_shader *nir = nir_deserialize(NULL, &kk_nir_options, &reader);
   free(unpacked);

   const struct vk_multisample_state ms = {
      .rasterization_samples = info->samples,
      .sample_mask = info->sample_mask,
   };
   kk_nir_count_fs_invocations(nir, info->has_ms ? &ms : NULL,
                               info->per_sample);

   /* The shader's own text has the same 64-bit atomics */
   uint8_t atomic64_locked = 0;
   return kk_compile_msl(kk_device_physical(dev), nir, MESA_SHADER_FRAGMENT,
                         &info->msl, text, &atomic64_locked, false);
}

static bool
kk_nir_guard_threads(nir_shader *nir, bool geometry)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   nir_cf_list body;
   nir_cf_extract(&body, nir_before_impl(impl), nir_after_impl(impl));

   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *addr;
   if (geometry) {
      addr = nir_iadd_imm(&b, nir_load_geometry_param_buffer_poly(&b),
                          offsetof(struct poly_geometry_params, grid));
   } else {
      addr = nir_iadd_imm(&b, nir_load_vertex_param_buffer_poly(&b),
                          offsetof(struct poly_vertex_params,
                                   verts_per_instance));
   }

   nir_def *limit = nir_load_global_constant(&b, 1, 32, addr);
   nir_def *id = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_push_if(&b, nir_ult(&b, id, limit));
   nir_cf_reinsert(&body, b.cursor);
   nir_pop_if(&b, NULL);

   return nir_progress(true, impl, nir_metadata_none);
}

static VkResult
kk_compile_shader(struct kk_device *dev, nir_shader *nir,
                  struct kk_shader *prev_stage,
                  const struct vk_pipeline_robustness_state *robustness,
                  const struct vk_graphics_pipeline_state *state,
                  const uint8_t *flat_inputs, bool fs_per_sample,
                  const VkAllocationCallbacks *pAllocator,
                  struct kk_shader **shader_out, bool apply_wa19)
{
   assert(nir->info.io_lowered && "nir must have lowered io");
   struct kk_physical_device *pdev = kk_device_physical(dev);

   struct kk_shader *shader;
   bool stored = true;
   const struct kk_msl_state msl_state = kk_get_msl_state(state);

   mesa_shader_stage stage = nir->info.stage;
   mesa_shader_stage next_stage = nir->info.next_stage;
   shader = vk_shader_zalloc(&dev->vk, &kk_shader_ops, stage, pAllocator,
                             sizeof(*shader));
   if (shader == NULL) {
      ralloc_free(nir);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   gather_shader_info(shader, nir, state);

   unsigned num_cull_distances =
      prev_stage ? prev_stage->info.num_cull_distances : 0;
   /* A GS lowers clip and cull distances on its rasterization VS instead; the
    * stage feeding it has none after linking */
   if (stage != MESA_SHADER_GEOMETRY)
      msl_nir_lower_clip_cull_distance(nir, num_cull_distances);

   /* When using poly to emulate tessellation or GS, the VS and TCS are turned
    * to compute shaders that will be dispatched before the draw call. The TES
    * becomes a VS, or a compute shader when a GS follows. A GS becomes a
    * compute pass plus a VS that rasterizes its output. */
   if (stage == MESA_SHADER_VERTEX) {
      /* VBO lowering needs to go here otherwise, the linking step removes all
       * inputs since we read vertex attributes from UBOs. */
      kk_lower_vs_vbo(nir, state, robustness);
      if (next_stage != MESA_SHADER_FRAGMENT) {
         /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
          * 32-bit, which we support. Lower vertex outputs to scalar. */
         NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_out, NULL,
                  NULL);

         NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
         NIR_PASS(_, nir, kk_nir_lower_vertex_id_zero_base);
         nir->info.stage = MESA_SHADER_COMPUTE;
         memset(&nir->info.cs, 0, sizeof(nir->info.cs));
         nir->xfb_info = NULL;
         NIR_PASS(_, nir, poly_nir_lower_sw_vs);
         NIR_PASS(_, nir, kk_nir_guard_threads, false);
      } else {
         /* Metal's instance_id contains base_instance. When the emulation path
          * is taken, since we launch compute, they correctly get translated.
          * For the non-emulated path we need to subtract base_instance... */
         NIR_PASS(_, nir, msl_nir_lower_instance_id);
         if (flat_inputs) {
            NIR_PASS(_, nir, kk_nir_lower_vs_provoking_ids, flat_inputs);
            shader->info.uses_per_draw_data = true;
            shader->info.vs.provoking_ids = true;
         }
      }
   } else if (stage == MESA_SHADER_TESS_CTRL) {
      /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
       * 32-bit, which we support. Lower TCS inputs & outputs to scalar. */
      NIR_PASS(_, nir, nir_lower_io_to_scalar,
               nir_var_shader_in | nir_var_shader_out, NULL, NULL);

      NIR_PASS(_, nir, poly_nir_lower_tcs, false);

      shader->info.tess.info.ccw = nir->info.tess.ccw;
      shader->info.tess.info.points = nir->info.tess.point_mode;
      shader->info.tess.info.spacing = nir->info.tess.spacing;
      shader->info.tess.info.mode = nir->info.tess._primitive_mode;

      shader->info.tess.tcs_output_patch_size = nir->info.tess.tcs_vertices_out;
      shader->info.tess.tcs_per_vertex_outputs =
         poly_tcs_per_vertex_outputs(nir);
      shader->info.tess.tcs_nr_patch_outputs =
         util_last_bit(nir->info.patch_outputs_written);
      shader->info.tess.tcs_output_stride = poly_tcs_output_stride(nir);
   } else if (stage == MESA_SHADER_TESS_EVAL) {
      /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
       * 32-bit, which we support. Lower TES inputs to scalar, and outputs too
       * when a GS reads them from memory. */
      nir_variable_mode modes = nir_var_shader_in;
      if (next_stage == MESA_SHADER_GEOMETRY)
         modes |= nir_var_shader_out;
      NIR_PASS(_, nir, nir_lower_io_to_scalar, modes, NULL, NULL);

      shader->info.tess.info.ccw = nir->info.tess.ccw;
      shader->info.tess.info.points = nir->info.tess.point_mode;
      shader->info.tess.info.spacing = nir->info.tess.spacing;
      shader->info.tess.info.mode = nir->info.tess._primitive_mode;

      bool to_hw_vs = next_stage != MESA_SHADER_GEOMETRY;
      /* This destroys info so it needs to happen after the gather */
      NIR_PASS(_, nir, poly_nir_lower_tes, to_hw_vs);
      if (!to_hw_vs) {
         shader->info.outputs_written = nir->info.outputs_written;
         NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
         nir->info.stage = MESA_SHADER_COMPUTE;
         memset(&nir->info.cs, 0, sizeof(nir->info.cs));
         nir->xfb_info = NULL;
         NIR_PASS(_, nir, kk_nir_guard_threads, false);
      }
   } else if (stage == MESA_SHADER_GEOMETRY) {
      /* TODO_KOSMICKRISP: Poly lowering breaks with vectorized I/O less than
       * 32-bit, which we support. Lower GS inputs to scalar. */
      NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_in, NULL, NULL);

      nir_shader *count = NULL, *rast = NULL, *pre_gs = NULL;
      shader->info.gs.materialize = true;
      NIR_PASS(_, nir, poly_nir_lower_gs, &count, &rast, &pre_gs,
               &shader->info.gs);

      if (count) {
         count->info.stage = MESA_SHADER_COMPUTE;
         memset(&count->info.cs, 0, sizeof(count->info.cs));
         count->xfb_info = NULL;
         NIR_PASS(_, count, kk_nir_guard_threads, true);
         stored &= kk_compile_msl(pdev, count, stage, &msl_state,
                                  &shader->gs_count,
                                  &shader->info.atomic64_locked, apply_wa19);
      } else {
         ralloc_free(count);
      }

      if (shader->info.gs.xfb)
         stored &= kk_compile_msl(pdev, pre_gs, stage, &msl_state,
                                  &shader->gs_pre,
                                  &shader->info.atomic64_locked, false);
      else
         ralloc_free(pre_gs);

      nir->info.stage = MESA_SHADER_COMPUTE;
      memset(&nir->info.cs, 0, sizeof(nir->info.cs));
      nir->xfb_info = NULL;
      NIR_PASS(_, nir, kk_nir_guard_threads, true);
      stored &= kk_compile_msl(pdev, nir, stage, &msl_state, &shader->gs_main,
                               &shader->info.atomic64_locked, apply_wa19);

      /* From here on, nir is the rasterization VS of the GS */
      nir = rast;

      /* poly selects the rasterized vertex through shader_temp variables,
       * localize them so msl_optimize_nir turns them into SSA */
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);

      kk_lower_hw_vs(dev, nir, state,
                     shader->info.gs.mode == MESA_PRIM_POINTS);
      msl_nir_lower_clip_cull_distance(nir, 0);
      /* Descriptors were lowered with the GS, this lowers the system values
       * the hardware vertex lowering added */
      NIR_PASS(_, nir, kk_nir_lower_descriptors, robustness, 0, NULL, false,
               false);
   }

   /* Only a pipeline statistics query runs the variant, and a device can
    * create one only with pipelineStatisticsQuery */
   if (stage == MESA_SHADER_FRAGMENT &&
       dev->vk.enabled_features.pipelineStatisticsQuery) {
      stored &= kk_fs_stats_store(nir, &msl_state, state ? state->ms : NULL,
                                  fs_per_sample, &shader->fs_stats);
      shader->info.has_fs_stats = true;
   }

   /* KK_WORKAROUND_19 Only the stage that feeds geometry will be dispatched
    * through the buggy Metal entry point. */
   apply_wa19 &= next_stage == MESA_SHADER_GEOMETRY;
   stored &=
      kk_compile_msl(pdev, nir, stage, &msl_state, &shader->msl_data[stage],
                     &shader->info.atomic64_locked, apply_wa19);

   if (!stored) {
      kk_shader_destroy(&dev->vk, shader, pAllocator);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   kk_device_lock_atomic64(dev, shader->info.atomic64_locked);

   *shader_out = shader;

   return VK_SUCCESS;
}

static const struct vk_pipeline_robustness_state rs_none = {
   .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
   .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
   .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2,
};

VkResult
kk_compile_nir_shader(struct kk_device *dev, nir_shader *nir,
                      const VkAllocationCallbacks *alloc,
                      struct kk_shader **shader_out)
{
   const struct kk_physical_device *pdev = kk_device_physical(dev);

   assert(nir->info.stage == MESA_SHADER_COMPUTE);
   if (nir->options == NULL)
      nir->options = kk_get_nir_options((struct vk_physical_device *)&pdev->vk,
                                        nir->info.stage, &rs_none);

   struct kk_shader *shader = NULL;
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   VkResult result =
      kk_compile_shader(dev, nir, NULL, &rs_none, NULL, NULL, false, alloc,
                        &shader, false);
   if (result != VK_SUCCESS)
      return result;

   *shader_out = shader;

   return VK_SUCCESS;
}

static void
nir_opts(nir_shader *nir, void *data)
{
   bool progress;

   do {
      progress = false;

      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);

      NIR_PASS(progress, nir, nir_opt_if, 0);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_licm, NULL);

      NIR_PASS(progress, nir, nir_opt_peephole_select,
               &(nir_opt_peephole_select_options){
                  .limit = 8,
                  .expensive_alu_ok = true,
                  .discard_ok = true,
               });

      NIR_PASS(progress, nir, nir_opt_phi_precision);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);

      NIR_PASS(progress, nir, nir_opt_undef);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
   } while (progress);
}

static nir_shader *
get_empty_nir(struct kk_device *dev, mesa_shader_stage stage,
              const struct vk_graphics_pipeline_state *state,
              enum kk_feature_key features)
{
   nir_shader *nir = nir_shader_create(
      NULL, stage,
      kk_get_nir_options(&kk_device_physical(dev)->vk, stage, NULL));

   nir_function *function = nir_function_create(nir, "main_entrypoint");
   function->is_entrypoint = true;
   nir_function_impl_create(function);

   const struct vk_pipeline_robustness_state no_robustness = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED,
      .null_uniform_buffer_descriptor = false,
      .null_storage_buffer_descriptor = false,
   };
   kk_lower_nir(dev, nir, false, false, &no_robustness, 0u, NULL, state,
                features);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   return nir;
}

static VkResult
kk_compile_compute_pipeline(struct kk_device *device,
                            const struct msl_compile_data *data,
                            uint32_t local_size_threads,
                            mtl_compute_pipeline_state **pipe)
{
   mtl_library *library = kk_msl_new_library(device, data, 0u, false);
   if (library == NULL)
      return VK_ERROR_INVALID_SHADER_NV;

   mtl_function_descriptor *function =
      mtl_new_library_function_descriptor(library, kk_msl_entrypoint);
   mtl_compute_pipeline_state *pipeline = mtl_new_compute_pipeline_state(
      device->mtl_compiler_handle, function, local_size_threads);
   mtl_release(function);
   mtl_release(library);

   if (pipeline == NULL)
      return VK_ERROR_INVALID_SHADER_NV;

   *pipe = pipeline;

   return VK_SUCCESS;
}

static mtl_depth_stencil_state *
kk_compile_ds_state(struct kk_device *device, struct kk_shader_info *info)
{
   mtl_stencil_descriptor *front = NULL;
   mtl_stencil_descriptor *back = NULL;
   mtl_depth_stencil_descriptor *descriptor =
      mtl_new_depth_stencil_descriptor();
   mtl_depth_stencil_descriptor_set_depth_write_enabled(
      descriptor, info->vs.has_depth_write);
   mtl_depth_stencil_descriptor_set_depth_compare_function(
      descriptor, info->vs.depth_compare_op);

   if (info->vs.has_stencil_test) {
      back = mtl_new_stencil_descriptor();
      mtl_stencil_descriptor_set_depth_failure_operation(
         back, info->vs.stencil_back.depth_fail);
      mtl_stencil_descriptor_set_stencil_failure_operation(
         back, info->vs.stencil_back.fail);
      mtl_stencil_descriptor_set_depth_stencil_pass_operation(
         back, info->vs.stencil_back.pass);
      mtl_stencil_descriptor_set_stencil_compare_function(
         back, info->vs.stencil_back.compare);
      mtl_stencil_descriptor_set_read_mask(back,
                                           info->vs.stencil_back.compare_mask);
      mtl_stencil_descriptor_set_write_mask(back,
                                            info->vs.stencil_back.write_mask);
      mtl_depth_stencil_descriptor_set_back_face_stencil(descriptor, back);

      front = mtl_new_stencil_descriptor();
      mtl_stencil_descriptor_set_depth_failure_operation(
         front, info->vs.stencil_front.depth_fail);
      mtl_stencil_descriptor_set_stencil_failure_operation(
         front, info->vs.stencil_front.fail);
      mtl_stencil_descriptor_set_depth_stencil_pass_operation(
         front, info->vs.stencil_front.pass);
      mtl_stencil_descriptor_set_stencil_compare_function(
         front, info->vs.stencil_front.compare);
      mtl_stencil_descriptor_set_read_mask(front,
                                           info->vs.stencil_front.compare_mask);
      mtl_stencil_descriptor_set_write_mask(front,
                                            info->vs.stencil_front.write_mask);
      mtl_depth_stencil_descriptor_set_front_face_stencil(descriptor, front);
   }

   mtl_depth_stencil_state *state =
      mtl_new_depth_stencil_state(device->mtl_handle, descriptor);

   if (front)
      mtl_release(front);
   if (back)
      mtl_release(back);
   mtl_release(descriptor);

   return state;
}

static void
kk_gather_ds_info(const struct vk_depth_stencil_state *ds, bool has_depth,
                  bool has_stencil, struct kk_shader_info *info)
{
   /* Depth */
   if (has_depth && ds->depth.test_enable) {
      info->vs.has_depth_write = ds->depth.write_enable;
      info->vs.depth_compare_op = ds->depth.compare_op;
   } else {
      info->vs.has_depth_write = false;
      info->vs.depth_compare_op = VK_COMPARE_OP_ALWAYS;
   }

   /* Stencil */
   info->vs.has_stencil_test = has_stencil && ds->stencil.test_enable;
   if (info->vs.has_stencil_test) {
      info->vs.stencil_back.depth_fail = ds->stencil.back.op.depth_fail;
      info->vs.stencil_back.fail = ds->stencil.back.op.fail;
      info->vs.stencil_back.pass = ds->stencil.back.op.pass;
      info->vs.stencil_back.compare = ds->stencil.back.op.compare;
      info->vs.stencil_back.compare_mask = ds->stencil.back.compare_mask;
      info->vs.stencil_back.write_mask = ds->stencil.back.write_mask;

      info->vs.stencil_front.depth_fail = ds->stencil.front.op.depth_fail;
      info->vs.stencil_front.fail = ds->stencil.front.op.fail;
      info->vs.stencil_front.pass = ds->stencil.front.op.pass;
      info->vs.stencil_front.compare = ds->stencil.front.op.compare;
      info->vs.stencil_front.compare_mask = ds->stencil.front.compare_mask;
      info->vs.stencil_front.write_mask = ds->stencil.front.write_mask;
   }
}

mtl_depth_stencil_state *
kk_compile_depth_stencil_state(struct kk_device *device,
                               const struct vk_depth_stencil_state *ds,
                               bool has_depth, bool has_stencil)
{
   struct kk_shader_info info = {};
   kk_gather_ds_info(ds, has_depth, has_stencil, &info);
   return kk_compile_ds_state(device, &info);
}

/* The static depth stencil state of a pipeline in a render pass that has the
 * given attachments: the tests of a missing one are off. */
mtl_depth_stencil_state *
kk_shader_get_ds_state(struct kk_device *dev, struct kk_shader *vs,
                       bool has_depth, bool has_stencil)
{
   bool no_depth =
      !has_depth && (vs->info.vs.has_depth_write ||
                     vs->info.vs.depth_compare_op != VK_COMPARE_OP_ALWAYS);
   bool no_stencil = !has_stencil && vs->info.vs.has_stencil_test;
   if (!no_depth && !no_stencil)
      return vs->pipeline.gfx.ds_handle;

   mtl_depth_stencil_state **slot =
      &vs->pipeline.gfx.ds_missing[no_depth + 2u * no_stencil - 1u];
   mtl_depth_stencil_state *state = p_atomic_read(slot);
   if (state)
      return state;

   struct kk_shader_info info = vs->info;
   if (no_depth) {
      info.vs.has_depth_write = false;
      info.vs.depth_compare_op = VK_COMPARE_OP_ALWAYS;
   }
   if (no_stencil)
      info.vs.has_stencil_test = false;
   state = kk_compile_ds_state(dev, &info);

   mtl_depth_stencil_state *old = p_atomic_cmpxchg(slot, NULL, state);
   if (old) {
      mtl_release(state);
      return old;
   }
   return state;
}

/* Only the vertex shader of a pipeline compiles its stages again, for the
 * render variants and when it is deserialized, so the text moves there and
 * the other stage keeps none. */
static void
kk_msl_move(struct msl_compile_data *dst, struct msl_compile_data *src)
{
   *dst = *src;
   memset(src, 0, sizeof(*src));
}

/* Moves all msl shader data to the vertex and gathers information for pipeline
 * compilation. */
static void
gather_graphics_pipeline_create_info(
   const struct vk_graphics_pipeline_state *state, struct kk_shader **shaders,
   uint32_t shader_count)
{
   assert(state && shader_count >= 2 &&
          "state, vertex and fragment shaders are a must");
   struct kk_shader *vs = shaders[0];
   struct kk_shader_info *info = &vs->info;

   /* Render pass data */
   const struct vk_render_pass_state *rp = state->rp;
   bool has_depth = rp->depth_attachment_format != VK_FORMAT_UNDEFINED;
   bool has_stencil = rp->stencil_attachment_format != VK_FORMAT_UNDEFINED;
   {
      info->vs.color_attachment_count = rp->color_attachment_count;
      for (uint8_t i = 0u; i < MAX_DRAW_BUFFERS; ++i) {
         info->vs.rt_formats[i] = MTL_PIXEL_FORMAT_INVALID;
      }
      for (uint8_t i = 0u; i < state->rp->color_attachment_count; ++i) {
         uint8_t logical_index = kk_get_logical_color_att_index(state, i);
         if (logical_index == MESA_VK_ATTACHMENT_UNUSED) {
            continue;
         }
         VkFormat format = state->rp->color_attachment_formats[i];
         info->vs.rt_formats[logical_index] =
            format == VK_FORMAT_UNDEFINED
               ? MTL_PIXEL_FORMAT_INVALID
               : vk_format_to_mtl_pixel_format(format);
      }
      info->vs.d_format =
         has_depth ? vk_format_to_mtl_pixel_format(rp->depth_attachment_format)
                   : MTL_PIXEL_FORMAT_INVALID;
      info->vs.s_format =
         has_stencil
            ? vk_format_to_mtl_pixel_format(rp->stencil_attachment_format)
            : MTL_PIXEL_FORMAT_INVALID;

      info->vs.view_mask = state->mv->view_mask;
   }

   info->vs.has_ds = has_static_depth_stencil_state(state);
   if (info->vs.has_ds)
      kk_gather_ds_info(state->ds, has_depth, has_stencil, info);

   info->vs.has_ms = state->ms != NULL;
   info->vs.sample_count = 1u;
   if (info->vs.has_ms) {
      const struct vk_multisample_state *ms = state->ms;
      info->vs.sample_count = ms->rasterization_samples;
   }
   info->vs.alpha_to_coverage =
      kk_pipeline_alpha_to_coverage(state, &info->vs.rt0_blend);
   info->vs.alpha_to_one =
      info->vs.alpha_to_coverage && state->ms->alpha_to_one_enable;

   /* The vertex shader creates the whole pipeline, so it takes the other
    * stages' sources. */
   struct kk_shader *gs = NULL;
   for (uint32_t i = 1; i < shader_count; ++i) {
      struct kk_shader *s = shaders[i];
      mesa_shader_stage stage = s->info.stage;
      kk_msl_move(&vs->msl_data[stage], &s->msl_data[stage]);

      if (s->info.has_fs_stats) {
         vs->fs_stats = s->fs_stats;
         memset(&s->fs_stats, 0, sizeof(s->fs_stats));
         info->has_fs_stats = true;
         /* The cache refuses an entry with the flag and without the NIR */
         s->info.has_fs_stats = false;
      }

      info->vs.additional_stages_bits |= BITFIELD_BIT(stage);

      if (s->info.stage == MESA_SHADER_TESS_CTRL)
         info->vs.tess_local_thread_size = s->info.tess.tcs_output_patch_size;

      if (s->info.stage == MESA_SHADER_GEOMETRY) {
         kk_msl_move(&vs->gs_main, &s->gs_main);
         if (s->info.gs.count_words && !s->info.gs.materialize)
            kk_msl_move(&vs->gs_count, &s->gs_count);
         if (s->info.gs.xfb)
            kk_msl_move(&vs->gs_pre, &s->gs_pre);
         info->vs.gs = s->info.gs;
         gs = s;
      }
   }

   uint8_t topology = state->ia->primitive_topology;
   if (info->vs.additional_stages_bits & BITFIELD_BIT(MESA_SHADER_TESS_CTRL)) {
      /* TODO_KOSMICKRISP Hackity hack */
      struct kk_shader *tesc = shaders[1];
      struct kk_shader *tese = shaders[2];

      struct kk_tess_info info =
         kk_tess_info_merge(tese->info.tess.info, tesc->info.tess.info);

      /* Determine primitive based on the merged state */
      if (info.points) {
         topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      } else if (info.mode == TESS_PRIMITIVE_ISOLINES) {
         topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
      } else {
         topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      }
   }

   if (gs) {
      /* Only the topology class matters here */
      enum mesa_prim prim = u_reduced_prim(gs->info.gs.mode);
      if (prim == MESA_PRIM_POINTS)
         topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
      else if (prim == MESA_PRIM_LINES)
         topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
      else
         topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   }

   info->vs.topology =
      vk_primitive_topology_to_mtl_primitive_topology_class(topology);
}

/* With *icb, the pipeline supports indirect command buffers if Metal accepts
 * that for its shaders, and *icb says whether it does. The pipeline names the
 * color attachments of color_formats. It does not write the ones vs has no
 * format for, and the ones only vs has a format for are missing. */
static mtl_render_pipeline_state *
kk_new_render_pipeline(struct kk_device *device, struct kk_shader *vs,
                       const enum mtl_pixel_format *color_formats,
                       bool fs_stats, bool *icb)
{
   struct msl_compile_data counting = {0};
   if (fs_stats && !kk_fs_stats_text(device, &vs->fs_stats, &counting))
      return NULL;

   const struct msl_compile_data *fs_data =
      fs_stats ? &counting : &vs->msl_data[MESA_SHADER_FRAGMENT];
   mtl_render_pipeline_state *render = NULL;
   uint8_t missing_colors = 0u;
   for (uint32_t i = 0u; i < MAX_DRAW_BUFFERS; ++i) {
      if (vs->info.vs.rt_formats[i] != MTL_PIXEL_FORMAT_INVALID &&
          color_formats[i] == MTL_PIXEL_FORMAT_INVALID)
         missing_colors |= BITFIELD_BIT(i);
   }

   uint32_t raster_stages = vs->info.vs.additional_stages_bits &
                            BITFIELD_MASK(MESA_SHADER_FRAGMENT);
   mesa_shader_stage vs_stage =
      raster_stages ? util_last_bit(raster_stages) - 1u : MESA_SHADER_VERTEX;
   const struct msl_compile_data *vs_data = &vs->msl_data[vs_stage];
   /* The vertex function's position is [[invariant]] */
   mtl_library *vertex_library =
      kk_msl_new_library(device, vs_data, 0u, true);
   if (vertex_library == NULL) {
      kk_msl_free(&counting);
      return NULL;
   }

   mtl_function_descriptor *vertex_function =
      mtl_new_library_function_descriptor(vertex_library, kk_msl_entrypoint);

   mtl_library *fragment_library =
      kk_msl_new_library(device, fs_data, missing_colors, false);
   if (fragment_library == NULL)
      goto destroy_vertex;
   mtl_function_descriptor *fragment_function =
      mtl_new_library_function_descriptor(fragment_library, kk_msl_entrypoint);

   mtl_render_pipeline_descriptor *pipeline_descriptor =
      mtl_new_render_pipeline_descriptor();
   mtl_render_pipeline_descriptor_set_vertex_shader(pipeline_descriptor,
                                                    vertex_function);
   mtl_render_pipeline_descriptor_set_fragment_shader(pipeline_descriptor,
                                                      fragment_function);

   /* Layered rendering in Metal requires setting primitive topology class */
   mtl_render_pipeline_descriptor_set_input_primitive_topology(
      pipeline_descriptor, vs->info.vs.topology);

   /* If color attachments are reordered there might be unused / invalid gaps
    * in the array so need to check them all, not just first
    * color_attachment_count entries.
    */
   for (uint8_t i = 0; i < MAX_DRAW_BUFFERS; ++i) {
      if (color_formats[i] == MTL_PIXEL_FORMAT_INVALID)
         continue;
      mtl_render_pipeline_descriptor_set_color_attachment_format(
         pipeline_descriptor, i, color_formats[i]);
      if (vs->info.vs.rt_formats[i] == MTL_PIXEL_FORMAT_INVALID) {
         const struct mtl_color_attachment_blend no_write = {
            .write_mask = MTL_COLOR_WRITE_MASK_NONE,
         };
         mtl_render_pipeline_descriptor_set_color_attachment_blend(
            pipeline_descriptor, i, &no_write);
      }
   }

   if (vs->info.vs.view_mask) {
      uint32_t max_amplification = util_bitcount(vs->info.vs.view_mask);
      mtl_render_pipeline_descriptor_set_max_vertex_amplification_count(
         pipeline_descriptor, max_amplification);
   }

   if (vs->info.vs.has_ms) {
      mtl_render_pipeline_descriptor_set_raster_sample_count(
         pipeline_descriptor, vs->info.vs.sample_count);
   }

   if (vs->info.vs.alpha_to_coverage) {
      mtl_render_pipeline_descriptor_set_alpha_to_coverage(pipeline_descriptor,
                                                           true);
      mtl_render_pipeline_descriptor_set_alpha_to_one(
         pipeline_descriptor, vs->info.vs.alpha_to_one);
      if (!(missing_colors & 1u))
         mtl_render_pipeline_descriptor_set_color_attachment_blend(
            pipeline_descriptor, 0, &vs->info.vs.rt0_blend);
   }

   if (*icb) {
      mtl_render_pipeline_descriptor_set_support_indirect_command_buffers(
         pipeline_descriptor, true);
      render = mtl_new_render_pipeline(device->mtl_compiler_handle,
                                       pipeline_descriptor, false);
      if (render == NULL) {
         /* Metal refuses indirect command buffers for some shaders ("AGX:
          * second-level indirections not handled in EI uniform ABI") */
         *icb = false;
         mtl_render_pipeline_descriptor_set_support_indirect_command_buffers(
            pipeline_descriptor, false);
      }
   }

   if (render == NULL)
      render = mtl_new_render_pipeline(device->mtl_compiler_handle,
                                       pipeline_descriptor, true);

   mtl_release(pipeline_descriptor);
   mtl_release(fragment_function);
   mtl_release(fragment_library);
destroy_vertex:
   mtl_release(vertex_function);
   mtl_release(vertex_library);
   kk_msl_free(&counting);

   return render;
}

/* What of a graphics pipeline needs no compile, and may be read at once */
static void
kk_init_graphics_pipeline(struct kk_device *device, struct kk_shader *vs)
{
   struct kk_pipeline_handles *pipe = &vs->pipeline;
   const uint32_t stages = vs->info.vs.additional_stages_bits;

   /* The GS compute pass comes on top of the stages before the last */
   pipe->gfx.pre_render_count =
      util_bitcount(stages) - 1u +
      ((stages & BITFIELD_BIT(MESA_SHADER_GEOMETRY)) ? 1u : 0u);

   if (vs->info.vs.has_ds)
      pipe->gfx.ds_handle = kk_compile_ds_state(device, &vs->info);
}

static VkResult
kk_compile_graphics_pipeline(struct kk_device *device, struct kk_shader *vs)
{
   VkResult result = VK_SUCCESS;
   struct kk_pipeline_handles *pipe = &vs->pipeline;
   mesa_shader_stage vs_stage = MESA_SHADER_VERTEX;

   /* When tessellation or geometry shaders are present, the pair that will be
    * used for the Metal render pipeline will be the fragment shader and the
    * previous stage. This means that any shader before that needs to be a
    * compute pipeline to be launched before the render pipeline. */
   uint32_t stages_bits = vs->info.vs.additional_stages_bits;
   const uint32_t stage_count = util_bitcount(stages_bits) - 1u;
   for (uint32_t i = 0u; i < stage_count; ++i) {
      uint32_t local_thread_size = vs_stage == MESA_SHADER_TESS_CTRL
                                      ? vs->info.vs.tess_local_thread_size
                                      : KK_POLY_WG_SIZE;
      result = kk_compile_compute_pipeline(device, &vs->msl_data[vs_stage],
                                           local_thread_size,
                                           &pipe->gfx.pre_render[i]);

      if (result != VK_SUCCESS)
         return VK_ERROR_INVALID_SHADER_NV;
      vs_stage = u_bit_scan(&stages_bits);
   }

   /* The GS compute pass is the last pre-render pipeline, its rasterization VS
    * pairs with the FS. */
   if (vs->info.vs.additional_stages_bits &
       BITFIELD_BIT(MESA_SHADER_GEOMETRY)) {
      result = kk_compile_compute_pipeline(
         device, &vs->gs_main, KK_POLY_WG_SIZE,
         &pipe->gfx.pre_render[stage_count]);
      if (result != VK_SUCCESS)
         return VK_ERROR_INVALID_SHADER_NV;

      if (vs->info.vs.gs.count_words && !vs->info.vs.gs.materialize) {
         result = kk_compile_compute_pipeline(device, &vs->gs_count,
                                              KK_POLY_WG_SIZE,
                                              &pipe->gfx.gs_count);
         if (result != VK_SUCCESS)
            return VK_ERROR_INVALID_SHADER_NV;
      }

      if (vs->info.vs.gs.xfb) {
         result = kk_compile_compute_pipeline(device, &vs->gs_pre, 1u,
                                              &pipe->gfx.gs_pre);
         if (result != VK_SUCCESS)
            return VK_ERROR_INVALID_SHADER_NV;
      }
   }

   /* Only draws without a tessellation or geometry stage run from indirect
    * command buffers */
   pipe->gfx.render_icb = !(vs->info.vs.additional_stages_bits &
                            (BITFIELD_BIT(MESA_SHADER_TESS_EVAL) |
                             BITFIELD_BIT(MESA_SHADER_GEOMETRY)));
   pipe->gfx.render = kk_new_render_pipeline(
      device, vs, vs->info.vs.rt_formats, false, &pipe->gfx.render_icb);
   if (pipe->gfx.render == NULL)
      result = VK_ERROR_INVALID_SHADER_NV;

   return result;
}

static void
kk_shader_compile(struct kk_device *dev, struct kk_compile_job *job)
{
   struct kk_shader *shader = container_of(job, struct kk_shader, compile);
   const struct kk_shader_info *info = &shader->info;
   const bool compute = info->stage == MESA_SHADER_COMPUTE;
   VkResult result;

   if (compute) {
      const struct mtl_size size = info->cs.local_size;
      result = kk_compile_compute_pipeline(
         dev, &shader->msl_data[MESA_SHADER_COMPUTE], size.x * size.y * size.z,
         &shader->pipeline.cs);
   } else {
      result = kk_compile_graphics_pipeline(dev, shader);
   }

   if (result != VK_SUCCESS)
      mesa_loge("kk: Metal refused the pipeline of %s %016" PRIx64
                "%s, its %s are left out",
                compute ? "CS" : "VS", info->name.hash,
                kk_shader_name_suffix(&info->name),
                compute ? "dispatches" : "draws");
}

static void
kk_shader_destroy_orphan(struct kk_device *dev, struct kk_compile_job *job)
{
   kk_shader_free(dev, container_of(job, struct kk_shader, compile), NULL);
}

/* The last step of creating a compute shader, or a vertex shader with the
 * texts of its pipeline */
static void
kk_shader_queue_compile(struct kk_device *dev, struct kk_shader *shader)
{
   if (shader->info.stage != MESA_SHADER_COMPUTE)
      kk_init_graphics_pipeline(dev, shader);

   shader->compile.run = kk_shader_compile;
   shader->compile.destroy = kk_shader_destroy_orphan;
   kk_compile_queue_add(dev, &shader->compile);
}

bool
kk_shader_finish_compile(struct kk_device *dev, struct kk_shader *shader)
{
   kk_compile_queue_wait(dev, &shader->compile);

   return shader->info.stage == MESA_SHADER_COMPUTE
             ? shader->pipeline.cs != NULL
             : shader->pipeline.gfx.render != NULL;
}

/* Whether the pipeline of vs names a color attachment exactly where the render
 * pass has one. The formats are the same then: the API only lets either side
 * have none. */
bool
kk_shader_has_color_slots(const struct kk_shader *vs,
                          const enum mtl_pixel_format *pass_formats)
{
   for (uint32_t i = 0u; i < MAX_DRAW_BUFFERS; ++i) {
      if ((vs->info.vs.rt_formats[i] == MTL_PIXEL_FORMAT_INVALID) !=
          (pass_formats[i] == MTL_PIXEL_FORMAT_INVALID))
         return false;
   }
   return true;
}

static const struct kk_render_variant *
kk_find_render_variant(const struct kk_render_variant *variant,
                       const enum mtl_pixel_format *color_formats,
                       bool fs_stats)
{
   while (variant && (variant->fs_stats != fs_stats ||
                      memcmp(variant->color_formats, color_formats,
                             sizeof(variant->color_formats))))
      variant = variant->next;
   return variant;
}

/* The pipeline of vs for render passes with the given color attachments, NULL
 * when it does not compile. */
const struct kk_render_variant *
kk_shader_get_render_variant(struct kk_device *dev, struct kk_shader *vs,
                             const enum mtl_pixel_format *pass_formats,
                             bool fs_stats)
{
   struct kk_render_variant **list = &vs->pipeline.gfx.variants;
   struct kk_render_variant *head = p_atomic_read(list);
   const struct kk_render_variant *found =
      kk_find_render_variant(head, pass_formats, fs_stats);
   if (found || (fs_stats && !vs->info.has_fs_stats))
      return found;

   struct kk_render_variant *variant = malloc(sizeof(*variant));
   if (variant == NULL)
      return NULL;

   *variant = (struct kk_render_variant){
      .fs_stats = fs_stats,
      /* Draws that count invocations do not use indirect command buffers */
      .icb = !fs_stats && vs->pipeline.gfx.render_icb,
   };
   memcpy(variant->color_formats, pass_formats, sizeof(variant->color_formats));
   variant->render = kk_new_render_pipeline(dev, vs, pass_formats, fs_stats,
                                            &variant->icb);
   if (variant->render == NULL) {
      free(variant);
      return NULL;
   }

   /* Command buffers record on several threads. When another one put the same
    * variant into the list first, that one stays and this one goes. */
   while (true) {
      variant->next = head;
      struct kk_render_variant *old = p_atomic_cmpxchg(list, head, variant);
      if (old == head)
         return variant;

      head = old;
      found = kk_find_render_variant(head, pass_formats, fs_stats);
      if (found) {
         mtl_release(variant->render);
         free(variant);
         return found;
      }
   }
}

static bool
move_primitive_id(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const unsigned *slot = data;

   /* Metal requires the vertex output and fragment input types to match */
   if (intr->intrinsic == nir_intrinsic_load_primitive_id &&
       b->shader->info.stage == MESA_SHADER_FRAGMENT) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *id = nir_load_input(b, 1, 32, nir_imm_int(b, 0),
                                   .dest_type = nir_type_uint32,
                                   .io_semantics.location = *slot);
      nir_def_replace(&intr->def, id);
      return true;
   }

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_PRIMITIVE_ID)
      return false;

   sem.location = *slot;
   nir_intrinsic_set_io_semantics(intr, sem);
   nir_intrinsic_set_src_type(intr, nir_type_uint32);
   return true;
}

/* Metal's primitive_id attribute numbers the primitives the GS rasterization
 * pass draws, not the value the GS writes. Pass that value as a flat varying
 * in a slot neither shader uses instead. */
static void
kk_forward_gs_primitive_id(nir_shader *gs, nir_shader *fs)
{
   assert(gs->info.io_lowered && fs->info.io_lowered);

   uint64_t used = gs->info.outputs_written | fs->info.inputs_read;
   unsigned slot = VARYING_SLOT_VAR31;
   while (slot >= VARYING_SLOT_VAR0 && (used & BITFIELD64_BIT(slot)))
      --slot;

   if (!(gs->info.outputs_written & VARYING_BIT_PRIMITIVE_ID) ||
       slot < VARYING_SLOT_VAR0)
      return;

   /* Makes progress only if the FS reads the primitive ID */
   if (!nir_shader_intrinsics_pass(fs, move_primitive_id,
                                   nir_metadata_control_flow, &slot))
      return;

   nir_shader_intrinsics_pass(gs, move_primitive_id, nir_metadata_all, &slot);

   BITSET_CLEAR(fs->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
   fs->info.inputs_read |= BITFIELD64_BIT(slot);
   gs->info.outputs_written &= ~VARYING_BIT_PRIMITIVE_ID;
   gs->info.outputs_written |= BITFIELD64_BIT(slot);
}

static void
kk_gather_output_types(nir_shader *nir, struct poly_passthrough_gs_key *key)
{
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_store_output)
               continue;

            nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
            unsigned comps = nir_intrinsic_component(intr) +
                             intr->src[0].ssa->num_components;
            for (unsigned i = 0; i < sem.num_slots; i++) {
               unsigned loc = sem.location + i;
               key->output_types[loc] = nir_intrinsic_src_type(intr);
               key->output_components[loc] =
                  MAX2(key->output_components[loc], comps);
            }
         }
      }
   }
}

static bool
kk_fold_io_offset(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output &&
       intr->intrinsic != nir_intrinsic_load_per_vertex_input)
      return false;

   nir_src *offset = nir_get_io_offset_src(intr);
   if (!nir_src_is_const(*offset) || nir_src_as_uint(*offset) == 0)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   sem.location += nir_src_as_uint(*offset);
   sem.num_slots = 1;
   nir_intrinsic_set_io_semantics(intr, sem);

   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(offset, nir_imm_int(b, 0));
   return true;
}

static nir_shader *
kk_create_passthrough_gs(struct kk_device *dev, nir_shader *prev,
                         const struct vk_graphics_pipeline_state *state)
{
   const nir_xfb_info *xfb = prev->xfb_info;
   struct poly_passthrough_gs_key *key =
      calloc(1, poly_passthrough_gs_key_size(xfb->output_count));
   if (key == NULL)
      return NULL;

   key->outputs = prev->info.outputs_written;
   kk_gather_output_types(prev, key);
   key->clip_distance_array_size = prev->info.clip_distance_array_size;
   key->cull_distance_array_size = prev->info.cull_distance_array_size;
   memcpy(key->xfb_stride, prev->info.xfb_stride, sizeof(key->xfb_stride));
   memcpy(&key->xfb_info, xfb, nir_xfb_info_size(xfb->output_count));

   if (prev->info.stage == MESA_SHADER_TESS_EVAL) {
      if (prev->info.tess.point_mode)
         key->prim = MESA_PRIM_POINTS;
      else if (prev->info.tess._primitive_mode == TESS_PRIMITIVE_ISOLINES)
         key->prim = MESA_PRIM_LINES;
      else
         key->prim = MESA_PRIM_TRIANGLES;
   } else {
      key->prim = kk_assembled_prim(state);
   }

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY,
      kk_get_nir_options(&kk_device_physical(dev)->vk, MESA_SHADER_GEOMETRY,
                         NULL),
      "kk passthrough gs");
   poly_nir_passthrough_gs(&b, key);
   free(key);

   nir_shader *gs = b.shader;
   gs->info.io_lowered = true;
   nir_shader_gather_info(gs, nir_shader_get_entrypoint(gs));
   NIR_PASS(_, gs, nir_shader_intrinsics_pass, kk_fold_io_offset,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, gs, nir_io_add_intrinsic_xfb_info);
   return gs;
}

/* Whether the pipeline draws triangles with VK_POLYGON_MODE_POINT, which is
 * static state here. Only the stages before a GS are looked at, the caller
 * checks for a GS. */
static bool
kk_draws_polygons_as_points(const struct vk_graphics_pipeline_state *state,
                            const struct vk_shader_compile_info *infos,
                            uint32_t count)
{
   if (!state->rs || state->rs->polygon_mode != VK_POLYGON_MODE_POINT)
      return false;

   enum tess_primitive_mode mode = TESS_PRIMITIVE_UNSPECIFIED;
   bool tess = false, point_mode = false;
   for (uint32_t i = 0; i < count; i++) {
      const nir_shader *nir = infos[i].nir;
      if (nir->info.stage == MESA_SHADER_TESS_CTRL ||
          nir->info.stage == MESA_SHADER_TESS_EVAL) {
         tess = true;
         if (nir->info.tess._primitive_mode != TESS_PRIMITIVE_UNSPECIFIED)
            mode = nir->info.tess._primitive_mode;
         point_mode |= nir->info.tess.point_mode;
      }
   }

   if (tess)
      return mode != TESS_PRIMITIVE_ISOLINES && !point_mode;

   return state->ia && u_reduced_prim(kk_assembled_prim(state)) ==
                          MESA_PRIM_TRIANGLES;
}

/* VK_POLYGON_MODE_POINT, which Metal does not have: a GS after the last
 * vertex stage emits the vertices of each triangle as points, with their
 * PointSize or 1.0. The triangle is culled first, by its facing in window
 * coordinates, from the sign of the determinant of its (x, y, w), which also
 * gives the facing of the part in front of the eye when it crosses w = 0, and
 * the cull mode and front face of struct kk_raster_data. Flat outputs come
 * from the triangle's provoking vertex, as Vulkan takes them for all of its
 * points. The fragment shader's flat inputs say which are flat.
 *
 * Depth bias is not applied to the points, which Metal only applies to
 * triangles.
 */
static nir_shader *
kk_create_polygon_point_gs(struct kk_device *dev, nir_shader *prev,
                           nir_shader *fs)
{
   struct poly_passthrough_gs_key *key =
      calloc(1, poly_passthrough_gs_key_size(0));
   if (key == NULL)
      return NULL;
   kk_gather_output_types(prev, key);

   uint8_t flat[NUM_TOTAL_VARYING_SLOTS] = {0};
   if (fs)
      kk_gather_flat_inputs(fs, flat);

   nir_builder bld = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY,
      kk_get_nir_options(&kk_device_physical(dev)->vk, MESA_SHADER_GEOMETRY,
                         NULL),
      "kk polygon point gs");
   nir_builder *b = &bld;
   nir_shader *s = b->shader;

   uint64_t outputs = prev->info.outputs_written &
                      ~(VARYING_BIT_BOUNDING_BOX0 | VARYING_BIT_BOUNDING_BOX1);
   s->info.inputs_read = outputs;
   s->info.clip_distance_array_size = prev->info.clip_distance_array_size;
   s->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   s->info.gs.output_primitive = MESA_PRIM_POINTS;
   s->info.gs.vertices_in = 3;
   s->info.gs.vertices_out = 3;
   s->info.gs.invocations = 1;
   s->info.gs.active_stream_mask = 1;

   nir_def *pos[3];
   for (unsigned i = 0; i < 3; i++) {
      pos[i] = nir_load_per_vertex_input(
         b, 4, 32, nir_imm_int(b, i), nir_imm_int(b, 0),
         .io_semantics.location = VARYING_SLOT_POS,
         .io_semantics.num_slots = 1, .dest_type = nir_type_float32);
   }

   nir_def *viewport = nir_imm_int(b, 0);
   if (outputs & VARYING_BIT_VIEWPORT) {
      viewport = nir_load_per_vertex_input(
         b, 1, 32, nir_imm_int(b, 0), nir_imm_int(b, 0),
         .io_semantics.location = VARYING_SLOT_VIEWPORT,
         .io_semantics.num_slots = 1, .dest_type = nir_type_uint32);
      viewport = nir_umin(b, viewport, nir_imm_int(b, KK_MAX_VIEWPORTS - 1));
   }
   nir_def *scale = kk_load_raster_data(
      b, 2, offsetof(struct kk_raster_data, viewport_xform),
      nir_imul_imm(b, viewport, 4 * sizeof(float)));

   /* det(x, y, w) is the window area times w0 w1 w2 / (sx sy) */
   nir_def *x[3], *y[3], *w[3];
   for (unsigned i = 0; i < 3; i++) {
      x[i] = nir_channel(b, pos[i], 0);
      y[i] = nir_channel(b, pos[i], 1);
      w[i] = nir_channel(b, pos[i], 3);
   }
   nir_def *det = nir_fadd(
      b,
      nir_fsub(b,
               nir_fmul(b, x[0], nir_fsub(b, nir_fmul(b, y[1], w[2]),
                                          nir_fmul(b, y[2], w[1]))),
               nir_fmul(b, y[0], nir_fsub(b, nir_fmul(b, x[1], w[2]),
                                          nir_fmul(b, x[2], w[1])))),
      nir_fmul(b, w[0], nir_fsub(b, nir_fmul(b, x[1], y[2]),
                                 nir_fmul(b, x[2], y[1]))));
   nir_def *area = nir_fmul(
      b, det, nir_fmul(b, nir_channel(b, scale, 0), nir_channel(b, scale, 1)));

   /* The spec's a = -area / 2: counter-clockwise for area < 0. A triangle
    * without area counts as front-facing. */
   nir_def *front_ccw = nir_ine_imm(
      b, kk_load_raster_data(b, 1, offsetof(struct kk_raster_data, front_ccw),
                             NULL),
      0);
   nir_def *ccw = nir_flt_imm(b, area, 0.0f);
   nir_def *front =
      nir_ior(b, nir_feq_imm(b, area, 0.0f), nir_ieq(b, ccw, front_ccw));
   nir_def *cull = kk_load_raster_data(
      b, 1, offsetof(struct kk_raster_data, cull_mode), NULL);
   nir_def *culled = nir_bcsel(b, front,
                               nir_test_mask(b, cull, VK_CULL_MODE_FRONT_BIT),
                               nir_test_mask(b, cull, VK_CULL_MODE_BACK_BIT));

   /* Clip and cull distances are compact arrays, each in its own slots, or
    * the cull distances after the clip distances in the clip slots when the
    * two arrays were combined. A triangle with all three vertices on the
    * negative side of one cull plane is culled, and the points get no cull
    * distances: Vulkan culls the triangle, not its points. */
   const unsigned clip = prev->info.clip_distance_array_size;
   const unsigned cull_count = prev->info.cull_distance_array_size;
   const bool combined =
      cull_count > 0 &&
      !(outputs & (VARYING_BIT_CULL_DIST0 | VARYING_BIT_CULL_DIST1));
   const unsigned clip_in_slots = combined ? clip + cull_count : clip;
   for (unsigned j = 0; j < cull_count; j++) {
      unsigned e = (combined ? clip : 0) + j;
      nir_def *all_out = nir_imm_true(b);
      for (unsigned i = 0; i < 3; i++) {
         nir_def *d = nir_load_per_vertex_input(
            b, 1, 32, nir_imm_int(b, i), nir_imm_int(b, e / 4),
            .component = e % 4,
            .io_semantics.location =
               combined ? VARYING_SLOT_CLIP_DIST0 : VARYING_SLOT_CULL_DIST0,
            .io_semantics.num_slots = combined ? clip_in_slots : cull_count,
            .dest_type = nir_type_float32);
         all_out = nir_iand(b, all_out, nir_flt_imm(b, d, 0.0f));
      }
      culled = nir_ior(b, culled, all_out);
   }

   uint64_t copied =
      outputs & ~(VARYING_BIT_CULL_DIST0 | VARYING_BIT_CULL_DIST1);
   if (clip <= 4)
      copied &= ~VARYING_BIT_CLIP_DIST1;
   if (clip == 0)
      copied &= ~VARYING_BIT_CLIP_DIST0;
   s->info.outputs_written = copied | VARYING_BIT_PSIZ;
   s->info.cull_distance_array_size = 0;

   nir_def *provoking = nir_bcsel(b, nir_ine_imm(b, nir_load_provoking_last(b), 0),
                                  nir_imm_int(b, 2), nir_imm_int(b, 0));

   nir_push_if(b, nir_inot(b, culled));
   for (unsigned i = 0; i < 3; i++) {
      u_foreach_bit64(loc, copied) {
         nir_io_semantics in_sem = {
            .location = loc,
            .num_slots = 1,
         };
         nir_io_semantics out_sem = in_sem;
         nir_def *offset = nir_imm_int(b, 0);
         unsigned comps = key->output_components[loc];

         /* The clip distances alone, from the combined input array */
         if (loc == VARYING_SLOT_CLIP_DIST0 || loc == VARYING_SLOT_CLIP_DIST1) {
            unsigned slot = loc - VARYING_SLOT_CLIP_DIST0;
            in_sem.location = out_sem.location = VARYING_SLOT_CLIP_DIST0;
            in_sem.num_slots = clip_in_slots;
            out_sem.num_slots = clip;
            offset = nir_imm_int(b, slot);
            comps = MIN2(clip - slot * 4, 4);
         }

         nir_alu_type type = key->output_types[loc];
         unsigned bit_size = nir_alu_type_get_type_size(type);
         nir_def *vertex = flat[loc] ? provoking : nir_imm_int(b, i);
         nir_def *val = nir_load_per_vertex_input(
            b, comps, bit_size, vertex, offset, .io_semantics = in_sem,
            .dest_type = type);
         for (unsigned c = 0; c < comps; ++c) {
            nir_store_output(b, nir_channel(b, val, c), offset,
                             .io_semantics = out_sem, .src_type = type,
                             .component = c);
         }
      }

      if (!(outputs & VARYING_BIT_PSIZ)) {
         nir_store_output(b, nir_imm_float(b, 1.0f), nir_imm_int(b, 0),
                          .io_semantics.location = VARYING_SLOT_PSIZ,
                          .io_semantics.num_slots = 1,
                          .src_type = nir_type_float32);
      }
      nir_emit_vertex(b, 0);
   }
   nir_pop_if(b, NULL);
   free(key);

   s->info.io_lowered = true;
   nir_shader_gather_info(s, nir_shader_get_entrypoint(s));
   NIR_PASS(_, s, nir_shader_intrinsics_pass, kk_fold_io_offset,
            nir_metadata_control_flow, NULL);
   return s;
}

/* Whether the pipeline rasterizes lines with line stipple. The stipple is
 * only allowed for Bresenham lines, which are all the stippled lines this
 * driver has. nir holds the linked stages, the fragment shader last. */
static bool
kk_rasterizes_stippled_lines(const struct vk_graphics_pipeline_state *state,
                             nir_shader **nir, uint32_t count)
{
   if (!state || !state->rs || !state->rs->line.stipple.enable || count < 2u)
      return false;

   const nir_shader *last = nir[count - 2u];
   switch (last->info.stage) {
   case MESA_SHADER_GEOMETRY:
      return u_reduced_prim(last->info.gs.output_primitive) == MESA_PRIM_LINES;
   case MESA_SHADER_TESS_EVAL: {
      enum tess_primitive_mode mode = TESS_PRIMITIVE_UNSPECIFIED;
      bool point_mode = false;
      for (uint32_t i = 0; i < count; i++) {
         if (nir[i]->info.stage == MESA_SHADER_TESS_CTRL ||
             nir[i]->info.stage == MESA_SHADER_TESS_EVAL) {
            if (nir[i]->info.tess._primitive_mode != TESS_PRIMITIVE_UNSPECIFIED)
               mode = nir[i]->info.tess._primitive_mode;
            point_mode |= nir[i]->info.tess.point_mode;
         }
      }
      return mode == TESS_PRIMITIVE_ISOLINES && !point_mode;
   }
   case MESA_SHADER_VERTEX:
      return state->ia && kk_assembled_prim(state) == MESA_PRIM_LINES;
   default:
      return false;
   }
}

static VkResult
kk_compile_shaders(struct vk_device *device, uint32_t shader_count,
                   struct vk_shader_compile_info *infos,
                   const struct vk_graphics_pipeline_state *state,
                   const struct vk_features *enabled_features,
                   const VkAllocationCallbacks *pAllocator,
                   struct vk_shader **shaders_out)
{
   VkResult result = VK_SUCCESS;
   struct kk_device *dev = container_of(device, struct kk_device, vk);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   enum kk_feature_key features = kk_make_feature_key(enabled_features, pdev);

   /* Vulkan doesn't enforce a fragment shader to build pipelines. We may need
    * to create one. */
   nir_shader *nir_shaders[shader_count + 2u];
   struct kk_shader *shaders[shader_count + 2u];

   /* The stage an internal GS follows: one that writes transform feedback, or
    * one that draws polygons as points */
   int xfb_stage = -1;
   bool point_gs = false;
   if (state) {
      bool has_gs = false;
      for (uint32_t i = 0u; i < shader_count; ++i) {
         if (infos[i].stage == MESA_SHADER_GEOMETRY)
            has_gs = true;
         else if (infos[i].stage == MESA_SHADER_VERTEX ||
                  infos[i].stage == MESA_SHADER_TESS_EVAL)
            xfb_stage = i;
      }

      bool xfb = xfb_stage >= 0 && infos[xfb_stage].nir->xfb_info &&
                 infos[xfb_stage].nir->xfb_info->output_count > 0;
      bool points = kk_draws_polygons_as_points(state, infos, shader_count);
      if (points && (has_gs || xfb)) {
         mesa_logw_once("kk: polygon mode point with a geometry shader or "
                        "transform feedback is drawn filled");
         points = false;
      }

      if (has_gs || xfb_stage < 0 || !(xfb || points)) {
         xfb_stage = -1;
      } else {
         point_gs = points;
         infos[xfb_stage].nir->info.next_stage = MESA_SHADER_GEOMETRY;
      }
   }

   /* Lower shaders, notably lowering IO. This is a prerequisite for intershader
    * optimization. */
   const struct vk_pipeline_robustness_state *vertex_robustness = &rs_none;
   struct kk_fs_runs fs_runs = {0};
   bool takes_from_queue = false;
   /* The graphics stages of a pipeline are compiled and hashed together, the
    * fragment shader last. */
   bool culls = false;
   for (uint32_t i = 0u; i < shader_count; ++i) {
      const struct vk_shader_compile_info *info = &infos[i];
      nir_shader *nir = info->nir;

      /* Stages before the tessellator or a GS run as compute */
      bool emulated_stage =
         (info->next_stage_mask & (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                                   VK_SHADER_STAGE_GEOMETRY_BIT)) ||
         (int)i == xfb_stage;

      msl_preprocess_nir_workarounds(nir, pdev->settings.disabled_workarounds);
      if (nir->info.stage == MESA_SHADER_COMPUTE)
         takes_from_queue = kk_nir_takes_from_queue(nir);
      const struct kk_fs_runs runs = kk_lower_nir(
         dev, nir, emulated_stage, culls, info->robustness,
         info->set_layout_count, info->set_layouts, state, features);
      culls |= nir->info.cull_distance_array_size > 0;
      if (nir->info.stage == MESA_SHADER_FRAGMENT)
         fs_runs = runs;

      if (nir->info.stage == MESA_SHADER_VERTEX)
         vertex_robustness = info->robustness;

      nir_shaders[i] = nir;
   }

   /* Since we don't support GPL nor shader objects and Metal render pipelines
    * require both vertex and fragment, we may need to provide a pass-through
    * fragment. */
   uint32_t total_shaders = shader_count;
   uint32_t passthrough_index = UINT32_MAX;
   if (xfb_stage >= 0) {
      passthrough_index = xfb_stage + 1u;
      for (uint32_t j = total_shaders; j > passthrough_index; j--)
         nir_shaders[j] = nir_shaders[j - 1u];
      nir_shader *fs = infos[shader_count - 1u].stage == MESA_SHADER_FRAGMENT
                          ? nir_shaders[total_shaders]
                          : NULL;
      nir_shaders[passthrough_index] =
         point_gs
            ? kk_create_polygon_point_gs(dev, nir_shaders[xfb_stage], fs)
            : kk_create_passthrough_gs(dev, nir_shaders[xfb_stage], state);
      total_shaders += 1u;

      if (nir_shaders[passthrough_index] == NULL) {
         for (uint32_t j = 0; j < total_shaders; j++)
            ralloc_free(nir_shaders[j]);
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   uint32_t empty_fs_index = UINT32_MAX;
   if (state && infos[shader_count - 1u].stage != MESA_SHADER_FRAGMENT) {
      empty_fs_index = total_shaders;
      nir_shaders[total_shaders] =
         get_empty_nir(dev, MESA_SHADER_FRAGMENT, state, features);
      total_shaders += 1u;
   }

   for (uint32_t i = 0; i < total_shaders; i++) {
      nir_shader *nir = nir_shaders[i];
      if (nir->info.stage == MESA_SHADER_GEOMETRY && nir->xfb_info &&
          i != passthrough_index) {
         NIR_PASS(_, nir, nir_shader_intrinsics_pass, kk_fold_io_offset,
                  nir_metadata_control_flow, NULL);
         NIR_PASS(_, nir, nir_io_add_intrinsic_xfb_info);
      }
   }

   /* KK_WORKAROUND_19 */
   bool apply_wa19 = false;

   /* nir_opt_varyings_bulk removes a GS primitive ID output that the FS does
    * not read as an input. The FS is last and a GS right before it. */
   if (total_shaders >= 2u &&
       nir_shaders[total_shaders - 2u]->info.stage == MESA_SHADER_GEOMETRY) {
      kk_forward_gs_primitive_id(nir_shaders[total_shaders - 2u],
                                 nir_shaders[total_shaders - 1u]);
      apply_wa19 = !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(19));
   }

   nir_opt_varyings_bulk(nir_shaders, total_shaders, true, UINT32_MAX,
                         UINT32_MAX, nir_opts, NULL, NULL);
   /* Second pass is required because some dEQP-VK.glsl.matrix.sub.dynamic.*
    * would fail otherwise due to vertex outputting vec4 while fragments reading
    * vec3 when in reality only vec3 is needed. */
   nir_opt_varyings_bulk(nir_shaders, total_shaders, true, UINT32_MAX,
                         UINT32_MAX, nir_opts, NULL, NULL);

   /* After linking, on slots the linked stages leave free */
   int stipple_start_slot = -1;
   bool fs_uses_flat = false;
   if (kk_rasterizes_stippled_lines(state, nir_shaders, total_shaders)) {
      nir_shader *last = nir_shaders[total_shaders - 2u];
      nir_shader *fs = nir_shaders[total_shaders - 1u];
      nir_shader_gather_info(last, nir_shader_get_entrypoint(last));
      nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
      fs_uses_flat = fs_uses_flat_varying(fs);

      uint64_t used = last->info.outputs_written | fs->info.inputs_read;
      int slots[2] = {-1, -1};
      for (int slot = VARYING_SLOT_VAR31, n = 0;
           slot >= VARYING_SLOT_VAR0 && n < 2; slot--) {
         if (!(used & BITFIELD64_BIT(slot)))
            slots[n++] = slot;
      }

      /* The two outputs add four input components to the fragment shader */
      if (slots[1] >= 0 &&
          kk_fs_input_components(fs) + 4u <=
             pdev->vk.properties.maxFragmentInputComponents) {
         stipple_start_slot = slots[0];
         kk_nir_lower_line_stipple_output(last, slots[0], slots[1]);
         kk_nir_lower_line_stipple_fs(
            fs, slots[0], slots[1],
            kk_needs_discard_tracking(pdev, state, true,
                                      fs_runs.may_wait_for_own_write));
      } else {
         mesa_logw("kk: no varyings left for line stipple");
      }
   }

   uint8_t flat_inputs[NUM_TOTAL_VARYING_SLOTS];
   bool vs_needs_flat =
      state && total_shaders == 2u &&
      nir_shaders[0]->info.stage == MESA_SHADER_VERTEX &&
      nir_shaders[1]->info.stage == MESA_SHADER_FRAGMENT &&
      kk_gather_flat_inputs(nir_shaders[1], flat_inputs);

   /* The line stipple start is taken from the first vertex of the segment,
    * not the provoking vertex */
   if (vs_needs_flat && stipple_start_slot >= 0) {
      flat_inputs[stipple_start_slot] = 0;
      vs_needs_flat = false;
      for (unsigned i = 0; i < NUM_TOTAL_VARYING_SLOTS; i++)
         vs_needs_flat |= flat_inputs[i] != 0;
   }

   for (uint32_t i = 0; i < total_shaders; i++) {
      struct kk_shader *prev_stage = i > 0 ? shaders[i - 1] : NULL;
      result = kk_compile_shader(
         dev, nir_shaders[i], prev_stage, vertex_robustness, state,
         i == 0 && vs_needs_flat ? flat_inputs : NULL, fs_runs.per_sample,
         pAllocator, &shaders[i], apply_wa19);

      if (result != VK_SUCCESS) {
         /* Clean up all the shaders before this point */
         for (uint32_t j = 0; j < i; j++)
            kk_shader_destroy(&dev->vk, shaders[j], pAllocator);

         /* Clean up all the NIR after this point */
         for (uint32_t j = i + 1; j < total_shaders; j++)
            ralloc_free(nir_shaders[j]);

         /* Memset the output array */
         memset(shaders_out, 0, shader_count * sizeof(*shaders_out));

         return result;
      }
   }

   /* The line stipple start alone does not need the provoking vertex
    * unrolled */
   if (stipple_start_slot >= 0) {
      shaders[total_shaders - 1u]->info.fs.uses_flat_varyings = fs_uses_flat;
      assert(shaders[0]->info.stage == MESA_SHADER_VERTEX);
      shaders[0]->info.vs.raster_data = true;
   }

   /* Compile pipeline:
    * 1. Compute pipeline
    * 2. Graphics with all stages (since we don't support GPL nor shader
    * objects for now). This will be addressed later.
    */
   if (shaders[0]->vk.stage == MESA_SHADER_COMPUTE) {
      struct kk_shader *s = shaders[0];
      s->info.cs.takes_from_queue = takes_from_queue;
   } else {
      if (empty_fs_index != UINT32_MAX) {
         struct kk_shader *empty = shaders[empty_fs_index];
         ralloc_free(empty->fs_stats.nir);
         empty->fs_stats.nir = NULL;
         empty->info.has_fs_stats = false;
      }
      gather_graphics_pipeline_create_info(state, shaders, total_shaders);
      shaders[0]->info.vs.internal_gs = passthrough_index != UINT32_MAX;
      shaders[0]->info.vs.raster_data |= point_gs;

      uint32_t out = 0;
      for (uint32_t i = 0; i < total_shaders; i++) {
         if (i == passthrough_index || i == empty_fs_index)
            kk_shader_destroy(&dev->vk, shaders[i], pAllocator);
         else
            shaders[out++] = shaders[i];
      }
   }

   kk_shader_queue_compile(dev, shaders[0]);
   memcpy(shaders_out, shaders, shader_count * sizeof(*shaders_out));

   return VK_SUCCESS;
}

/* A GS and the VS holding its pipeline also carry the GS compute pass. */
static bool
kk_has_gs_main(const struct kk_shader_info *info)
{
   return info->stage == MESA_SHADER_GEOMETRY ||
          (info->stage == MESA_SHADER_VERTEX &&
           (info->vs.additional_stages_bits &
            BITFIELD_BIT(MESA_SHADER_GEOMETRY)));
}

/* A stage whose text moved into its vertex shader writes an empty one, which
 * nothing reads: deserializing compiles only vertex and compute shaders. */
static void
kk_msl_serialize(const struct msl_compile_data *data, struct blob *blob)
{
   uint32_t code_size = data->code ? data->code_size : 0;
   blob_write_uint32(blob, code_size);
   blob_write_uint32(blob, code_size ? data->uncompressed_size : 0);
   blob_write_uint32(blob, code_size ? data->language_version : 0);
   blob_write_bytes(blob, data->code, code_size);
}

static void
kk_fs_stats_serialize(const struct kk_fs_stats *stats, struct blob *blob)
{
   blob_write_bytes(blob, &stats->info, sizeof(stats->info));
   blob_write_bytes(blob, stats->nir, stats->info.nir_size);
}

static bool
kk_shader_serialize(struct vk_device *vk_dev, const struct vk_shader *vk_shader,
                    struct blob *blob)
{
   struct kk_shader *shader = container_of(vk_shader, struct kk_shader, vk);

   /* The hash of all that follows, see kk_deserialize_shader() */
   uint64_t hash = 0;
   blob_write_uint64(blob, hash);
   const size_t start = blob->size;

   blob_write_bytes(blob, &shader->info, sizeof(shader->info));
   kk_msl_serialize(&shader->msl_data[shader->info.stage], blob);
   if (shader->info.stage == MESA_SHADER_VERTEX) {
      u_foreach_bit(stage, shader->info.vs.additional_stages_bits) {
         kk_msl_serialize(&shader->msl_data[stage], blob);
      }
   }
   if (kk_has_gs_main(&shader->info))
      kk_msl_serialize(&shader->gs_main, blob);

   const struct poly_gs_info *gs = kk_shader_gs_info(&shader->info);
   if (gs && gs->count_words && !gs->materialize)
      kk_msl_serialize(&shader->gs_count, blob);
   if (gs && gs->xfb)
      kk_msl_serialize(&shader->gs_pre, blob);
   if (shader->info.has_fs_stats)
      kk_fs_stats_serialize(&shader->fs_stats, blob);

   if (blob->out_of_memory)
      return false;

   /* A blob without data only takes the size */
   if (blob->data) {
      hash = XXH64(blob->data + start, blob->size - start, 0);
      blob_overwrite_bytes(blob, start - sizeof(hash), &hash, sizeof(hash));
   }
   return true;
}

static VkResult
kk_fs_stats_deserialize(struct blob_reader *blob, struct kk_fs_stats *stats)
{
   blob_copy_bytes(blob, &stats->info, sizeof(stats->info));
   const uint32_t nir_size = stats->info.nir_size;
   stats->nir = ralloc_memdup(NULL, blob_read_bytes(blob, nir_size), nir_size);
   return stats->nir ? VK_SUCCESS : VK_ERROR_OUT_OF_HOST_MEMORY;
}

static VkResult
kk_msl_deserialize(struct blob_reader *blob, struct msl_compile_data *data)
{
   const uint32_t code_size = blob_read_uint32(blob);
   const uint32_t uncompressed_size = blob_read_uint32(blob);
   const uint32_t language_version = blob_read_uint32(blob);
   const char *code = blob_read_bytes(blob, code_size);
   if (code_size == 0)
      return VK_SUCCESS;

   data->code = ralloc_memdup(NULL, code, code_size);
   if (data->code == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   data->code_size = code_size;
   data->uncompressed_size = uncompressed_size;
   data->language_version = language_version;

   return VK_SUCCESS;
}

static VkResult
kk_deserialize_shader(struct vk_device *vk_dev, struct blob_reader *blob,
                      uint32_t binary_version,
                      const VkAllocationCallbacks *pAllocator,
                      struct vk_shader **shader_out)
{
   struct kk_device *dev = container_of(vk_dev, struct kk_device, vk);

   /* A program keeps the data of its VkPipelineCache itself, without a
    * checksum, so it can be damaged. What follows trusts the data, as do
    * nir_deserialize() and Metal, which aborts at a value it does not know. */
   const uint64_t hash = blob_read_uint64(blob);
   if (blob->overrun ||
       XXH64(blob->current, blob->end - blob->current, 0) != hash)
      return vk_error(dev, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   struct kk_shader_info info;
   blob_copy_bytes(blob, &info, sizeof(info));

   struct kk_shader *shader = vk_shader_zalloc(
      &dev->vk, &kk_shader_ops, info.stage, pAllocator, sizeof(*shader));
   if (shader == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = kk_msl_deserialize(blob, &shader->msl_data[info.stage]);
   if (result != VK_SUCCESS)
      goto fail;

   shader->info = info;

   if (shader->info.stage == MESA_SHADER_VERTEX) {
      u_foreach_bit(stage, shader->info.vs.additional_stages_bits) {
         result = kk_msl_deserialize(blob, &shader->msl_data[stage]);
         if (result != VK_SUCCESS)
            goto fail;
      }
   }

   if (kk_has_gs_main(&info)) {
      result = kk_msl_deserialize(blob, &shader->gs_main);
      if (result != VK_SUCCESS)
         goto fail;
   }

   const struct poly_gs_info *gs = kk_shader_gs_info(&info);
   if (gs && gs->count_words && !gs->materialize) {
      result = kk_msl_deserialize(blob, &shader->gs_count);
      if (result != VK_SUCCESS)
         goto fail;
   }

   if (gs && gs->xfb) {
      result = kk_msl_deserialize(blob, &shader->gs_pre);
      if (result != VK_SUCCESS)
         goto fail;
   }

   if (info.has_fs_stats) {
      result = kk_fs_stats_deserialize(blob, &shader->fs_stats);
      if (result != VK_SUCCESS)
         goto fail;
   }

   kk_device_lock_atomic64(dev, shader->info.atomic64_locked);

   if (info.stage == MESA_SHADER_COMPUTE || info.stage == MESA_SHADER_VERTEX)
      kk_shader_queue_compile(dev, shader);

   *shader_out = &shader->vk;

   return VK_SUCCESS;

fail:
   kk_shader_destroy(&dev->vk, shader, pAllocator);
   return vk_error(dev, result);
}

void
kk_cmd_bind_compute_shader(struct kk_cmd_buffer *cmd, struct kk_shader *shader)
{
   cmd->state.shaders[MESA_SHADER_COMPUTE] = shader;
}

static void
kk_cmd_bind_graphics_shader(struct kk_cmd_buffer *cmd,
                            const mesa_shader_stage stage,
                            struct kk_shader *shader)
{
   cmd->state.shaders[stage] = shader;
   cmd->state.dirty_shaders |= BITFIELD_BIT(stage);

   /* Relevant pipeline data is only stored in vertex shaders */
   if (stage != MESA_SHADER_VERTEX)
      return;

   bool requires_dynamic_depth_stencil = shader->pipeline.gfx.ds_handle == NULL;
   if (cmd->state.gfx.is_depth_stencil_dynamic) {
      /* If we are switching from dynamic to static, we need to clean up
       * temporary state. Otherwise, leave the existing dynamic state
       * untouched.
       */
      if (!requires_dynamic_depth_stencil) {
         mtl_release(cmd->state.gfx.depth_stencil_state);
         cmd->state.gfx.depth_stencil_state = shader->pipeline.gfx.ds_handle;
      }
   } else
      cmd->state.gfx.depth_stencil_state = shader->pipeline.gfx.ds_handle;
   cmd->state.gfx.is_depth_stencil_dynamic = requires_dynamic_depth_stencil;
   cmd->state.gfx.dirty |= KK_DIRTY_VB;

   cmd->state.gfx.pipeline_sample_count = shader->info.vs.sample_count;
}

static void
kk_cmd_bind_shaders(struct vk_command_buffer *cmd_buffer, uint32_t stage_count,
                    const mesa_shader_stage *stages,
                    struct vk_shader **const shaders)
{
   struct kk_cmd_buffer *cmd =
      container_of(cmd_buffer, struct kk_cmd_buffer, vk);

   for (uint32_t i = 0; i < stage_count; i++) {
      struct kk_shader *shader = container_of(shaders[i], struct kk_shader, vk);

      if (stages[i] == MESA_SHADER_COMPUTE || stages[i] == MESA_SHADER_KERNEL)
         kk_cmd_bind_compute_shader(cmd, shader);
      else
         kk_cmd_bind_graphics_shader(cmd, stages[i], shader);
   }
}

static VkResult
kk_shader_get_executable_properties(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t *executable_count, VkPipelineExecutablePropertiesKHR *properties)
{
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out, properties,
                          executable_count);

   return vk_outarray_status(&out);
}

static VkResult
kk_shader_get_executable_statistics(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *statistic_count,
   VkPipelineExecutableStatisticKHR *statistics)
{
   /* TODO_KOSMICKRISP */
   return VK_SUCCESS;
}

static VkResult
kk_shader_get_executable_internal_representations(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *internal_representation_count,
   VkPipelineExecutableInternalRepresentationKHR *internal_representations)
{
   /* TODO_KOSMICKRISP */
   return VK_SUCCESS;
}

static void
kk_vk_shader_destroy(struct vk_device *vk_dev, struct vk_shader *vk_shader,
                     const VkAllocationCallbacks *pAllocator)
{
   kk_shader_destroy(vk_dev, container_of(vk_shader, struct kk_shader, vk),
                     pAllocator);
}

static const struct vk_shader_ops kk_shader_ops = {
   .destroy = kk_vk_shader_destroy,
   .serialize = kk_shader_serialize,
   .get_executable_properties = kk_shader_get_executable_properties,
   .get_executable_statistics = kk_shader_get_executable_statistics,
   .get_executable_internal_representations =
      kk_shader_get_executable_internal_representations,
};

const struct vk_device_shader_ops kk_device_shader_ops = {
   .get_nir_options = kk_get_nir_options,
   .get_spirv_options = kk_get_spirv_options,
   .preprocess_nir = kk_preprocess_nir,
   .hash_state = kk_hash_graphics_state,
   .compile =
      kk_compile_shaders, /* This will only generate the MSL string we need
                             to use for actual library generation */
   .deserialize = kk_deserialize_shader,
   .cmd_set_dynamic_graphics_state = vk_cmd_set_dynamic_graphics_state,
   .cmd_bind_shaders = kk_cmd_bind_shaders,
};
