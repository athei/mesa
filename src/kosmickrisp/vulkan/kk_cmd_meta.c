/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_private.h"

#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_physical_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "nir_builder.h"

#include "kk_entrypoints.h"

static VkResult
kk_cmd_bind_map_buffer(struct vk_command_buffer *vk_cmd,
                       struct vk_meta_device *meta, VkBuffer _buffer,
                       void **map_out)
{
   struct kk_cmd_buffer *cmd = container_of(vk_cmd, struct kk_cmd_buffer, vk);
   VK_FROM_HANDLE(kk_buffer, buffer, _buffer);

   assert(buffer->vk.size < UINT_MAX);
   struct kk_ptr buf = kk_pool_alloc(cmd, buffer->vk.size, 16u);
   if (unlikely(!buf.gpu))
      return VK_ERROR_OUT_OF_POOL_MEMORY;

   /* Need to retain since VkBuffers release the metal.handle too */
   mtl_retain(buf.buffer);
   buffer->metal.handle = buf.buffer;
   buffer->vk.device_address = buf.gpu;
   *map_out = buf.cpu;

   return VK_SUCCESS;
}

VkResult
kk_device_init_meta(struct kk_device *dev)
{
   VkResult result = vk_meta_device_init(&dev->vk, &dev->meta);
   if (result != VK_SUCCESS)
      return result;

   dev->meta.use_gs_for_layer = false;
   dev->meta.use_stencil_export = true;
   dev->meta.use_rect_list_pipeline = true;
   dev->meta.cmd_bind_map_buffer = kk_cmd_bind_map_buffer;
   dev->meta.max_bind_map_buffer_size_B = 64 * 1024;

   for (unsigned i = 0; i < VK_META_BUFFER_CHUNK_SIZE_COUNT; ++i) {
      dev->meta.buffer_access.optimal_wg_size[i] = 64;
   }

   return VK_SUCCESS;
}

void
kk_device_finish_meta(struct kk_device *dev)
{
   vk_meta_device_finish(&dev->vk, &dev->meta);
}

struct kk_meta_save {
   struct vk_vertex_input_state _dynamic_vi;
   struct vk_sample_locations_state _dynamic_sl;
   struct vk_dynamic_graphics_state dynamic;
   struct kk_shader *shaders[MESA_SHADER_STAGES];
   struct {
      union {
         struct {
            mtl_render_pipeline_state *ps;
            mtl_depth_stencil_state *ds;
            enum mtl_visibility_result_mode occlusion;
            bool is_ds_dynamic;
         } gfx;
      };
   } pipeline;
   struct kk_conditional_rendering_state cond_render;
   struct kk_stats_state stats;
   struct kk_descriptor_set *desc0;
   struct kk_push_descriptor_set *push_desc0;
   struct kk_addr_range vb0;
   struct kk_buffer_address desc0_set_addr;
   bool has_push_desc0;
   uint8_t push[KK_MAX_PUSH_SIZE];
};

static void
kk_meta_begin(struct kk_cmd_buffer *cmd, struct kk_meta_save *save,
              VkPipelineBindPoint bind_point, const char *debug_label)
{
   struct kk_descriptor_state *desc = kk_get_descriptors_state(cmd, bind_point);

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      save->dynamic = cmd->vk.dynamic_graphics_state;
      save->_dynamic_vi = cmd->state.gfx._dynamic_vi;
      save->_dynamic_sl = cmd->state.gfx._dynamic_sl;

      for (uint32_t stage = 0u; stage < MESA_SHADER_COMPUTE; ++stage) {
         save->shaders[stage] = cmd->state.shaders[stage];
      }

      save->pipeline.gfx.ds = cmd->state.gfx.depth_stencil_state;
      save->pipeline.gfx.occlusion = cmd->state.gfx.occlusion.mode;
      save->pipeline.gfx.is_ds_dynamic =
         cmd->state.gfx.is_depth_stencil_dynamic;

      cmd->state.gfx.is_depth_stencil_dynamic = false;
      cmd->state.gfx.depth_stencil_state = NULL;
      cmd->state.gfx.occlusion.mode = MTL_VISIBILITY_RESULT_MODE_DISABLED;
      cmd->state.gfx.dirty |= KK_DIRTY_OCCLUSION;
      desc->root_dirty = true;
   } else {
      save->shaders[MESA_SHADER_COMPUTE] =
         cmd->state.shaders[MESA_SHADER_COMPUTE];
   }

   save->cond_render = cmd->state.cond_render;
   cmd->state.cond_render.enabled = false;

   save->stats = cmd->state.stats;
   memset(&cmd->state.stats, 0, sizeof(cmd->state.stats));

   save->vb0 = cmd->state.gfx.vb.addr_range[0];

   save->desc0 = desc->sets[0];
   save->has_push_desc0 = desc->push[0];
   if (save->has_push_desc0)
      save->push_desc0 = desc->push[0];

   static_assert(sizeof(save->push) == sizeof(desc->root.push),
                 "Size mismatch for push in meta_save");
   memcpy(save->push, desc->root.push, sizeof(save->push));

   if (kk_device_physical(kk_cmd_buffer_device(cmd))
          ->settings.gpu_capture_enabled) {
      VkDebugUtilsLabelEXT label_info = {.pLabelName = debug_label};
      kk_CmdBeginDebugUtilsLabelEXT(kk_cmd_buffer_to_handle(cmd), &label_info);
   }
}

static void
kk_meta_end(struct kk_cmd_buffer *cmd, struct kk_meta_save *save,
            VkPipelineBindPoint bind_point)
{
   struct kk_descriptor_state *desc = kk_get_descriptors_state(cmd, bind_point);
   desc->root_dirty = true;

   if (kk_device_physical(kk_cmd_buffer_device(cmd))
          ->settings.gpu_capture_enabled) {
      kk_CmdEndDebugUtilsLabelEXT(kk_cmd_buffer_to_handle(cmd));
   }

   if (save->desc0) {
      desc->sets[0] = save->desc0;
      desc->root.sets[0] = save->desc0->addr;
      desc->set_sizes[0] = save->desc0->size;
      desc->push_dirty &= ~BITFIELD_BIT(0);
   } else if (save->has_push_desc0) {
      desc->push[0] = save->push_desc0;
      desc->push_dirty |= BITFIELD_BIT(0);
   }

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      /* Restore the dynamic state */
      assert(save->dynamic.vi == &cmd->state.gfx._dynamic_vi);
      assert(save->dynamic.ms.sample_locations == &cmd->state.gfx._dynamic_sl);
      cmd->vk.dynamic_graphics_state = save->dynamic;
      cmd->state.gfx._dynamic_vi = save->_dynamic_vi;
      cmd->state.gfx._dynamic_sl = save->_dynamic_sl;
      memcpy(cmd->vk.dynamic_graphics_state.dirty,
             cmd->vk.dynamic_graphics_state.set,
             sizeof(cmd->vk.dynamic_graphics_state.set));

      for (uint32_t stage = 0u; stage < MESA_SHADER_COMPUTE; ++stage) {
         cmd->state.shaders[stage] = save->shaders[stage];
      }
      cmd->state.dirty_shaders |= BITFIELD_MASK(MESA_SHADER_COMPUTE);

      if (cmd->state.gfx.is_depth_stencil_dynamic)
         mtl_release(cmd->state.gfx.depth_stencil_state);
      cmd->state.gfx.depth_stencil_state = save->pipeline.gfx.ds;
      cmd->state.gfx.is_depth_stencil_dynamic =
         save->pipeline.gfx.is_ds_dynamic;

      cmd->state.gfx.vb.addr_range[0] = save->vb0;
      cmd->state.gfx.dirty |= KK_DIRTY_VB;

      cmd->state.gfx.occlusion.mode = save->pipeline.gfx.occlusion;
      cmd->state.gfx.dirty |= KK_DIRTY_OCCLUSION;

      desc->root_dirty = true;
   } else {
      kk_cmd_bind_compute_shader(cmd, save->shaders[MESA_SHADER_COMPUTE]);
   }

   cmd->state.cond_render = save->cond_render;
   cmd->state.stats = save->stats;

   memcpy(desc->root.push, save->push, sizeof(save->push));
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdFillMemoryKHR(VkCommandBuffer commandBuffer,
                    const VkDeviceAddressRangeKHR *dstRange,
                    VkAddressCommandFlagsKHR dstFlags, uint32_t data)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   struct kk_meta_save save;
   kk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE,
                 "meta:vkCmdFillMemoryKHR");
   vk_meta_fill_memory(&cmd->vk, &dev->meta, dstRange, dstFlags, data);
   kk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdUpdateMemoryKHR(VkCommandBuffer commandBuffer,
                      const VkDeviceAddressRangeKHR *pDstRange,
                      VkAddressCommandFlagsKHR dstFlags, VkDeviceSize dataSize,
                      const void *pData)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   struct kk_meta_save save;
   kk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE,
                 "meta:vkCmdUpdateMemoryKHR");
   vk_meta_update_memory(&cmd->vk, &dev->meta, pDstRange, dstFlags, dataSize,
                         pData);
   kk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBlitImage2(VkCommandBuffer commandBuffer,
                 const VkBlitImageInfo2 *pBlitImageInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   struct kk_meta_save save;
   kk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS,
                 "meta:vkCmdBlitImage2");
   vk_meta_blit_image2(&cmd->vk, &dev->meta, pBlitImageInfo);
   kk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdResolveImage2(VkCommandBuffer commandBuffer,
                    const VkResolveImageInfo2 *pResolveImageInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   struct kk_meta_save save;
   kk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS,
                 "meta:vkCmdResolveImage2");
   vk_meta_resolve_image2(&cmd->vk, &dev->meta, pResolveImageInfo);
   kk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
}

static void
kk_meta_init_render(struct kk_cmd_buffer *cmd,
                    struct vk_meta_rendering_info *info)
{
   const struct kk_rendering_state *render = &cmd->state.gfx.render;

   *info = (struct vk_meta_rendering_info){
      .samples = MAX2(render->samples, 1),
      .view_mask = render->view_mask,
      .color_attachment_count = render->color_att_count,
      .depth_attachment_format = render->depth_att.vk_format,
      .stencil_attachment_format = render->stencil_att.vk_format,
   };
   for (uint32_t a = 0; a < render->color_att_count; a++) {
      info->color_attachment_formats[a] = render->color_att[a].vk_format;
      info->color_attachment_write_masks[a] =
         VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdClearAttachments(VkCommandBuffer commandBuffer, uint32_t attachmentCount,
                       const VkClearAttachment *pAttachments,
                       uint32_t rectCount, const VkClearRect *pRects)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   struct vk_meta_rendering_info render_info;
   kk_meta_init_render(cmd, &render_info);

   uint32_t view_mask = cmd->state.gfx.render.view_mask;
   uint32_t layer_ids[KK_MAX_MULTIVIEW_VIEW_COUNT] = {};
   mtl_set_vertex_amplification_count(cs_get_render(cmd), layer_ids, 1u);

   /* Preserve conditional rendering state for clearing attachments */
   struct kk_conditional_rendering_state cond_render = cmd->state.cond_render;

   struct kk_meta_save save;
   kk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS,
                 "meta:vkCmdClearAttachments");
   cmd->state.cond_render = cond_render;
   vk_meta_clear_attachments(&cmd->vk, &dev->meta, &render_info,
                             attachmentCount, pAttachments, rectCount, pRects);
   kk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);

   uint32_t count = 0u;
   u_foreach_bit(id, view_mask)
      layer_ids[count++] = id;
   if (view_mask == 0u) {
      layer_ids[count++] = 0;
   }
   mtl_set_vertex_amplification_count(cs_get_render(cmd), layer_ids, count);
}

void
kk_meta_resolve_rendering(struct kk_cmd_buffer *cmd,
                          const VkRenderingInfo *pRenderingInfo)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   struct kk_meta_save save;
   kk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS,
                 "meta:resolve_rendering");
   vk_meta_resolve_rendering(&cmd->vk, &dev->meta, pRenderingInfo);
   kk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
}

/* Copies of one aspect of a multisampled depth/stencil image. Metal copies
 * both aspects between textures, and has no copy between multisampled textures
 * and buffers. A compute shader reads the samples of the aspect into a buffer,
 * and a render pass with only that aspect attached writes them. The buffer
 * makes copies within one subresource work, which a pass cannot sample and
 * render to at once. */

/* Limits the buffer. Larger regions are copied in bands of rows. */
#define KK_MS_COPY_MAX_BUFFER_SIZE_B (32u * 1024u * 1024u)
#define KK_MS_COPY_WG_SIZE           8u

enum kk_meta_object_key_type {
   KK_META_OBJECT_KEY_MS_COPY_READ = VK_META_OBJECT_KEY_DRIVER_OFFSET,
   KK_META_OBJECT_KEY_MS_COPY_WRITE,
};

struct kk_ms_copy_key {
   enum kk_meta_object_key_type key_type;
   VkImageAspectFlagBits aspect;
   VkFormat format;
   uint32_t samples;
};

struct kk_ms_copy_push {
   uint64_t buffer;
   /* Of the band, in the image the shader reads or writes */
   uint32_t offset[2];
   uint32_t extent[2];
};

struct kk_ms_copy_band {
   uint64_t buffer;
   VkOffset2D src_offset;
   VkOffset2D dst_offset;
   VkExtent2D extent;
   uint32_t src_layer;
   uint32_t dst_layer;
};

#define load_push(b, comps, bits, field)                                       \
   nir_load_push_constant(                                                     \
      b, comps, bits, nir_imm_int(b, offsetof(struct kk_ms_copy_push, field)))

static nir_def *
kk_ms_copy_sample_address(nir_builder *b, const struct kk_ms_copy_key *key,
                          nir_def *coord, nir_def *sample)
{
   nir_def *index = nir_iadd(
      b, nir_imul(b, nir_channel(b, coord, 1), load_push(b, 1, 32, extent[0])),
      nir_channel(b, coord, 0));
   index = nir_iadd(b, nir_imul_imm(b, index, key->samples), sample);
   return nir_iadd(b, load_push(b, 1, 64, buffer),
                   nir_u2u64(b, nir_imul_imm(b, index, sizeof(uint32_t))));
}

static nir_shader *
kk_build_ms_copy_read(const struct kk_ms_copy_key *key)
{
   nir_builder build = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, NULL,
                                                      "kk-meta-ms-copy-read");
   nir_builder *b = &build;
   b->shader->info.workgroup_size[0] = KK_MS_COPY_WG_SIZE;
   b->shader->info.workgroup_size[1] = KK_MS_COPY_WG_SIZE;
   b->shader->info.workgroup_size[2] = 1;

   const bool stencil = key->aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   nir_variable *texture = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_MS, false, true,
                        stencil ? GLSL_TYPE_UINT : GLSL_TYPE_FLOAT),
      "src_tex");
   texture->data.descriptor_set = 0;
   texture->data.binding = 0;
   nir_deref_instr *deref = nir_build_deref_var(b, texture);

   nir_def *coord = nir_trim_vector(b, nir_load_global_invocation_id(b, 32), 2);
   nir_push_if(b, nir_ball(b, nir_ult(b, coord, load_push(b, 2, 32, extent))));
   {
      nir_def *src = nir_iadd(b, coord, load_push(b, 2, 32, offset));
      src = nir_vec3(b, nir_channel(b, src, 0), nir_channel(b, src, 1),
                     nir_imm_int(b, 0));
      for (uint32_t s = 0u; s < key->samples; s++) {
         nir_def *sample = nir_imm_int(b, s);
         nir_def *value = nir_txf_ms(b, src, sample, .texture_deref = deref);
         nir_store_global(b, nir_channel(b, value, 0),
                          kk_ms_copy_sample_address(b, key, coord, sample),
                          .align_mul = sizeof(uint32_t));
      }
   }
   nir_pop_if(b, NULL);

   return b->shader;
}

static nir_shader *
kk_build_ms_copy_write(const struct kk_ms_copy_key *key)
{
   nir_builder build = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, NULL, "kk-meta-ms-copy-write");
   nir_builder *b = &build;
   b->shader->info.fs.uses_sample_shading = true;

   nir_def *coord = nir_f2u32(b, nir_trim_vector(b, nir_load_frag_coord(b), 2));
   coord = nir_isub(b, coord, load_push(b, 2, 32, offset));
   nir_def *value = nir_load_global(
      b, 1, 32,
      kk_ms_copy_sample_address(b, key, coord, nir_load_sample_id(b)));

   const bool stencil = key->aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   nir_variable *out =
      nir_variable_create(b->shader, nir_var_shader_out,
                          stencil ? glsl_uint_type() : glsl_float_type(),
                          stencil ? "gl_FragStencilRef" : "gl_FragDepth");
   out->data.location = stencil ? FRAG_RESULT_STENCIL : FRAG_RESULT_DEPTH;
   nir_store_var(b, out, value, 0x1);

   return b->shader;
}

static VkResult
kk_get_ms_copy_read_pipeline(struct kk_device *dev,
                             const struct kk_ms_copy_key *key,
                             VkPipelineLayout *layout, VkPipeline *pipeline)
{
   const VkDescriptorSetLayoutBinding binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   const VkDescriptorSetLayoutCreateInfo set_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
      .bindingCount = 1,
      .pBindings = &binding,
   };
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(struct kk_ms_copy_push),
   };
   VkResult result = vk_meta_get_pipeline_layout(
      &dev->vk, &dev->meta, &set_info, &push_range, &key->key_type,
      sizeof(key->key_type), layout);
   if (result != VK_SUCCESS)
      return result;

   *pipeline = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (*pipeline != VK_NULL_HANDLE)
      return VK_SUCCESS;

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = kk_build_ms_copy_read(key),
   };
   const VkComputePipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage =
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = &nir_info,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .pName = "main",
         },
      .layout = *layout,
   };
   result = vk_meta_create_compute_pipeline(&dev->vk, &dev->meta, &info, key,
                                            sizeof(*key), pipeline);
   ralloc_free(nir_info.nir);
   return result;
}

static VkResult
kk_get_ms_copy_write_pipeline(struct kk_device *dev,
                              const struct kk_ms_copy_key *key,
                              VkPipelineLayout *layout, VkPipeline *pipeline)
{
   const VkPushConstantRange push_range = {
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .size = sizeof(struct kk_ms_copy_push),
   };
   VkResult result = vk_meta_get_pipeline_layout(&dev->vk, &dev->meta, NULL,
                                                 &push_range, &key->key_type,
                                                 sizeof(key->key_type), layout);
   if (result != VK_SUCCESS)
      return result;

   *pipeline = vk_meta_lookup_pipeline(&dev->meta, key, sizeof(*key));
   if (*pipeline != VK_NULL_HANDLE)
      return VK_SUCCESS;

   const VkPipelineShaderStageNirCreateInfoMESA nir_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_NIR_CREATE_INFO_MESA,
      .nir = kk_build_ms_copy_write(key),
   };
   const VkPipelineShaderStageCreateInfo stage_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &nir_info,
      .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
      .pName = "main",
   };
   const bool stencil = key->aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   const VkStencilOpState stencil_state = {
      .compareOp = VK_COMPARE_OP_ALWAYS,
      .passOp = VK_STENCIL_OP_REPLACE,
      .compareMask = ~0u,
      .writeMask = ~0u,
   };
   const VkPipelineDepthStencilStateCreateInfo ds_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = !stencil,
      .depthWriteEnable = !stencil,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
      .stencilTestEnable = stencil,
      .front = stencil_state,
      .back = stencil_state,
   };
   const VkGraphicsPipelineCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 1,
      .pStages = &stage_info,
      .pDepthStencilState = &ds_info,
      .layout = *layout,
   };
   const struct vk_meta_rendering_info render = {
      .samples = key->samples,
      .depth_attachment_format = stencil ? VK_FORMAT_UNDEFINED : key->format,
      .stencil_attachment_format = stencil ? key->format : VK_FORMAT_UNDEFINED,
   };
   result = vk_meta_create_graphics_pipeline(
      &dev->vk, &dev->meta, &info, &render, key, sizeof(*key), pipeline);
   ralloc_free(nir_info.nir);
   return result;
}

static VkResult
kk_create_ms_copy_view(struct kk_cmd_buffer *cmd, struct kk_image *image,
                       VkImageAspectFlagBits aspect, uint32_t layer,
                       VkImageUsageFlags usage, VkImageView *view)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   const VkImageViewUsageCreateInfo usage_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
      .usage = usage,
   };
   const VkImageViewCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = &usage_info,
      .flags = VK_IMAGE_VIEW_CREATE_DRIVER_INTERNAL_BIT_MESA,
      .image = vk_image_to_handle(&image->vk),
      .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
      .format = image->vk.format,
      .subresourceRange =
         {
            .aspectMask = aspect,
            .levelCount = 1,
            .baseArrayLayer = layer,
            .layerCount = 1,
         },
   };
   return vk_meta_create_image_view(&cmd->vk, &dev->meta, &info, view);
}

static VkResult
kk_ms_copy_read(struct kk_cmd_buffer *cmd, struct kk_image *src,
                VkImageAspectFlagBits aspect,
                const struct kk_ms_copy_band *band)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   VkCommandBuffer handle = kk_cmd_buffer_to_handle(cmd);
   const struct kk_ms_copy_key key = {
      .key_type = KK_META_OBJECT_KEY_MS_COPY_READ,
      .aspect = aspect,
      .format = src->vk.format,
      .samples = src->vk.samples,
   };

   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkResult result =
      kk_get_ms_copy_read_pipeline(dev, &key, &layout, &pipeline);
   if (result != VK_SUCCESS)
      return result;

   VkImageView view;
   result = kk_create_ms_copy_view(cmd, src, aspect, band->src_layer,
                                   VK_IMAGE_USAGE_SAMPLED_BIT, &view);
   if (result != VK_SUCCESS)
      return result;

   const VkDescriptorImageInfo image_info = {
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };
   const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
      .pImageInfo = &image_info,
   };
   const struct kk_ms_copy_push push = {
      .buffer = band->buffer,
      .offset = {band->src_offset.x, band->src_offset.y},
      .extent = {band->extent.width, band->extent.height},
   };
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   disp->CmdPushDescriptorSetKHR(handle, VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                                 0, 1, &write);
   disp->CmdPushConstants(handle, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                          sizeof(push), &push);
   disp->CmdDispatch(handle,
                     DIV_ROUND_UP(band->extent.width, KK_MS_COPY_WG_SIZE),
                     DIV_ROUND_UP(band->extent.height, KK_MS_COPY_WG_SIZE), 1);
   return VK_SUCCESS;
}

static VkResult
kk_ms_copy_write(struct kk_cmd_buffer *cmd, struct kk_image *dst,
                 VkImageAspectFlagBits aspect,
                 const struct kk_ms_copy_band *band)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   VkCommandBuffer handle = kk_cmd_buffer_to_handle(cmd);
   const struct kk_ms_copy_key key = {
      .key_type = KK_META_OBJECT_KEY_MS_COPY_WRITE,
      .aspect = aspect,
      .format = dst->vk.format,
      .samples = dst->vk.samples,
   };

   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkResult result =
      kk_get_ms_copy_write_pipeline(dev, &key, &layout, &pipeline);
   if (result != VK_SUCCESS)
      return result;

   VkImageView view;
   result = kk_create_ms_copy_view(cmd, dst, aspect, band->dst_layer,
                                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                   &view);
   if (result != VK_SUCCESS)
      return result;

   const VkRenderingAttachmentInfo attachment = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const bool stencil = aspect == VK_IMAGE_ASPECT_STENCIL_BIT;
   const VkRenderingInfo render = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {band->dst_offset, band->extent},
      .layerCount = 1,
      .pDepthAttachment = stencil ? NULL : &attachment,
      .pStencilAttachment = stencil ? &attachment : NULL,
   };
   const struct vk_meta_rect rect = {
      .x0 = band->dst_offset.x,
      .y0 = band->dst_offset.y,
      .x1 = band->dst_offset.x + band->extent.width,
      .y1 = band->dst_offset.y + band->extent.height,
   };
   const struct kk_ms_copy_push push = {
      .buffer = band->buffer,
      .offset = {band->dst_offset.x, band->dst_offset.y},
      .extent = {band->extent.width, band->extent.height},
   };
   const struct vk_device_dispatch_table *disp = &dev->vk.dispatch_table;
   disp->CmdBeginRendering(handle, &render);
   disp->CmdBindPipeline(handle, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
   disp->CmdPushConstants(handle, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                          sizeof(push), &push);
   dev->meta.cmd_draw_rects(&cmd->vk, &dev->meta, 1, &rect);
   disp->CmdEndRendering(handle);
   return VK_SUCCESS;
}

static VkResult
kk_ms_copy_band(struct kk_cmd_buffer *cmd, struct kk_image *src,
                struct kk_image *dst, VkImageAspectFlagBits aspect,
                const struct kk_ms_copy_band *band)
{
   struct kk_descriptor_state *desc = &cmd->state.cs.descriptors;
   struct kk_meta_save save;

   /* The read pushes a descriptor. Give it a push set of its own, so that it
    * leaves the descriptors the application pushed alone. */
   struct kk_push_descriptor_set *app_push = desc->push[0];
   desc->push[0] = NULL;

   /* The application's barriers cover the stage of Metal's copies, which
    * neither of the two halves runs in. */
   kk_cmd_barrier(cmd, MTL_STAGE_ALL, MTL_STAGE_DISPATCH);
   kk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE,
                 "meta:copy_multisampled_aspect_read");
   VkResult result = kk_ms_copy_read(cmd, src, aspect, band);
   kk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_COMPUTE);

   vk_free(&cmd->vk.pool->alloc, desc->push[0]);
   desc->push[0] = app_push;
   if (app_push && !desc->sets[0])
      desc->push_dirty |= BITFIELD_BIT(0);
   else
      desc->push_dirty &= ~BITFIELD_BIT(0);

   if (result != VK_SUCCESS)
      return result;

   kk_cmd_barrier(cmd, MTL_STAGE_ALL, MTL_STAGE_FRAGMENT);
   kk_meta_begin(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS,
                 "meta:copy_multisampled_aspect_write");
   result = kk_ms_copy_write(cmd, dst, aspect, band);
   kk_meta_end(cmd, &save, VK_PIPELINE_BIND_POINT_GRAPHICS);
   kk_cmd_barrier(cmd, MTL_STAGE_FRAGMENT, MTL_STAGE_ALL);
   return result;
}

void
kk_meta_copy_multisampled_aspect(struct kk_cmd_buffer *cmd,
                                 struct kk_image *src, struct kk_image *dst,
                                 const VkImageCopy2 *region)
{
   const VkImageAspectFlagBits aspect = region->srcSubresource.aspectMask;
   const uint32_t layer_count =
      vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
   const uint32_t row_size_B =
      region->extent.width * src->vk.samples * sizeof(uint32_t);
   const uint32_t rows =
      MIN2(region->extent.height, KK_MS_COPY_MAX_BUFFER_SIZE_B / row_size_B);

   struct kk_ptr buffer =
      kk_pool_alloc(cmd, rows * row_size_B, sizeof(uint32_t));
   if (unlikely(!buffer.gpu))
      return;

   for (uint32_t l = 0u; l < layer_count; l++) {
      for (uint32_t y = 0u; y < region->extent.height; y += rows) {
         const struct kk_ms_copy_band band = {
            .buffer = buffer.gpu,
            .src_offset = {region->srcOffset.x, region->srcOffset.y + y},
            .dst_offset = {region->dstOffset.x, region->dstOffset.y + y},
            .extent = {region->extent.width,
                       MIN2(rows, region->extent.height - y)},
            .src_layer = region->srcSubresource.baseArrayLayer + l,
            .dst_layer = region->dstSubresource.baseArrayLayer + l,
         };
         VkResult result = kk_ms_copy_band(cmd, src, dst, aspect, &band);
         if (unlikely(result != VK_SUCCESS)) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }
      }
   }
}
