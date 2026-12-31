/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_entrypoints.h"

#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_cmd_dgc.h"
#include "kk_debug.h"
#include "kk_format.h"
#include "kk_icb.h"
#include "kk_image_view.h"
#include "kk_physical_device.h"
#include "kk_query_pool.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "kosmickrisp/libkk/kk_tessellator.h"

#include "poly/geometry.h"
#include "poly/tessellator.h"

#include "vulkan/runtime/vk_render_pass.h"
#include "vulkan/util/vk_format.h"

static void
kk_cmd_buffer_dirty_render_pass(struct kk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   /* These depend on color attachment count */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_COLOR_WRITE_ENABLES);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_ENABLES);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_BLEND_EQUATIONS);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_CB_WRITE_MASKS);

   /* These depend on the depth/stencil format */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_DEPTH_BOUNDS_TEST_ENABLE);
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE);

   /* This may depend on render targets for ESO */
   BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);
}

static void
kk_attachment_init(struct kk_attachment *att,
                   const VkRenderingAttachmentInfo *info)
{
   if (info == NULL || info->imageView == VK_NULL_HANDLE) {
      *att = (struct kk_attachment){
         .iview = NULL,
      };
      return;
   }

   VK_FROM_HANDLE(kk_image_view, iview, info->imageView);
   *att = (struct kk_attachment){
      .flags = vk_get_rendering_attachment_flags(info),
      .vk_format = iview->vk.format,
      .iview = iview,
   };

   if (info->resolveMode != VK_RESOLVE_MODE_NONE) {
      VK_FROM_HANDLE(kk_image_view, res_iview, info->resolveImageView);
      att->resolve_mode = info->resolveMode;
      att->resolve_iview = res_iview;
   }

   att->store_op = info->storeOp;
   att->load_op = info->loadOp;
   att->clear_value = info->clearValue;
}

VKAPI_ATTR void VKAPI_CALL
kk_GetRenderingAreaGranularityKHR(
   VkDevice device, const VkRenderingAreaInfoKHR *pRenderingAreaInfo,
   VkExtent2D *pGranularity)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   *pGranularity = (VkExtent2D){
      .width = pdev->info.rendering_tile_width,
      .height = pdev->info.rendering_tile_height,
   };
}

static void
kk_merge_render_iview(VkExtent2D *extent, struct kk_image_view *iview)
{
   if (iview) {
      /* TODO: is this right for ycbcr? */
      unsigned level = iview->vk.base_mip_level;
      unsigned width = u_minify(iview->vk.image->extent.width, level);
      unsigned height = u_minify(iview->vk.image->extent.height, level);

      extent->width = MAX2(extent->width, width);
      extent->height = MAX2(extent->height, height);
   }
}

static void
kk_clear_common_attachment_description(
   mtl_render_pass_attachment_descriptor *descriptor)
{
   mtl_render_pass_attachment_descriptor_set_texture(descriptor, NULL);
   mtl_render_pass_attachment_descriptor_set_load_action(
      descriptor, MTL_LOAD_ACTION_DONT_CARE);
   mtl_render_pass_attachment_descriptor_set_store_action(
      descriptor, MTL_STORE_ACTION_UNKNOWN);
   mtl_render_pass_attachment_descriptor_set_resolve_texture(descriptor, NULL);
}

static enum mtl_load_action
kk_get_attachment_load_action(const struct kk_attachment *info, bool force_load)
{
   /* STORE_OP_NONE behaves like DONT_CARE if there are writes
    * (CLEAR or DONT_CARE are writes).
    * If there are no writes, we need to preserve the contents. */
   force_load |= (info->load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
                  info->load_op == VK_ATTACHMENT_LOAD_OP_NONE) &&
                 info->store_op == VK_ATTACHMENT_STORE_OP_NONE;

   return force_load ? MTL_LOAD_ACTION_LOAD
                     : vk_attachment_load_op_to_mtl_load_action(info->load_op);
}

static bool
kk_loads_attachments(const struct kk_rendering_state *render, bool force_load)
{
   const struct kk_attachment *atts[KK_MAX_RTS + 2u];
   uint32_t att_count = 0u;

   for (uint32_t i = 0u; i < render->color_att_count; i++)
      atts[att_count++] = &render->color_att[i];
   atts[att_count++] = &render->depth_att;
   atts[att_count++] = &render->stencil_att;

   for (uint32_t i = 0u; i < att_count; i++) {
      if (atts[i]->iview && kk_get_attachment_load_action(
                               atts[i], force_load) == MTL_LOAD_ACTION_LOAD)
         return true;
   }
   return false;
}

static void
kk_fill_common_attachment_description(
   mtl_render_pass_attachment_descriptor *descriptor,
   const struct kk_attachment *info, bool force_attachment_load,
   bool attach_resolve_texture)
{
   const struct kk_image_view *iview = info->iview;
   assert(iview->plane_count ==
          1); /* TODO_KOSMICKRISP Handle multiplanar images? */
   mtl_render_pass_attachment_descriptor_set_texture(
      descriptor, iview->planes[0].mtl_handle_render);
   /* If a view is being used e.g. for format change, it already points to the
    * required slice and level */
   bool depth_plane = iview->planes[0].render_depth_plane;
   if (!iview->planes[0].render_is_view) {
      mtl_render_pass_attachment_descriptor_set_level(descriptor,
                                                      iview->vk.base_mip_level);
      mtl_render_pass_attachment_descriptor_set_slice(
         descriptor, depth_plane ? 0u : iview->vk.base_array_layer);
   } else {
      mtl_render_pass_attachment_descriptor_set_level(descriptor, 0u);
      mtl_render_pass_attachment_descriptor_set_slice(descriptor, 0u);
   }
   mtl_render_pass_attachment_descriptor_set_depth_plane(
      descriptor, depth_plane ? iview->vk.base_array_layer : 0u);

   mtl_render_pass_attachment_descriptor_set_load_action(
      descriptor, kk_get_attachment_load_action(info, force_attachment_load));
   mtl_render_pass_attachment_descriptor_set_store_action(
      descriptor, MTL_STORE_ACTION_UNKNOWN);

   if (attach_resolve_texture) {
      mtl_render_pass_attachment_descriptor_set_resolve_texture(
         descriptor, info->resolve_iview->planes[0].mtl_handle_render);

      if (!info->resolve_iview->planes[0].render_is_view) {
         mtl_render_pass_attachment_descriptor_set_resolve_level(
            descriptor, info->resolve_iview->vk.base_mip_level);
         mtl_render_pass_attachment_descriptor_set_resolve_slice(
            descriptor, info->resolve_iview->vk.base_array_layer);
      }
   }
}

/* For the encoders the pass goes on in: they load the attachment, and leave out
 * a resolve that an encoder with loads must not do. */
static void
kk_continue_attachment_description(
   mtl_render_pass_attachment_descriptor *descriptor,
   const struct kk_attachment *info)
{
   mtl_render_pass_attachment_descriptor_set_load_action(descriptor,
                                                         MTL_LOAD_ACTION_LOAD);
   if (kk_attachment_needs_shader_resolve(info))
      mtl_render_pass_attachment_descriptor_set_resolve_texture(descriptor,
                                                                NULL);
}

static struct mtl_clear_color
vk_clear_color_value_to_mtl_clear_color(union VkClearColorValue color,
                                        enum pipe_format format)
{
   struct mtl_clear_color value;
   if (util_format_is_pure_sint(format)) {
      value.red = color.int32[0];
      value.green = color.int32[1];
      value.blue = color.int32[2];
      value.alpha = color.int32[3];
   } else if (util_format_is_pure_uint(format)) {
      value.red = color.uint32[0];
      value.green = color.uint32[1];
      value.blue = color.uint32[2];
      value.alpha = color.uint32[3];
   } else {
      value.red = color.float32[0];
      value.green = color.float32[1];
      value.blue = color.float32[2];
      value.alpha = color.float32[3];
   }

   /* Apply swizzle to color since Metal does not allow swizzle for renderable
    * textures, but we need to support that for formats like
    * VK_FORMAT_B4G4R4A4_UNORM_PACK16 */
   const struct kk_va_format *supported_format = kk_get_va_format(format);
   struct mtl_clear_color swizzled_color;
   for (uint32_t i = 0u; i < 4; ++i)
      swizzled_color.channel[supported_format->unswizzle.channels[i]] =
         value.channel[i];

   return swizzled_color;
}

static void
kk_set_color_attachments(mtl_render_pass_descriptor *pass_descriptor,
                         struct kk_rendering_state *render,
                         const struct vk_dynamic_graphics_state *dyn,
                         bool force_attachment_load)
{
   for (uint32_t i = 0; i < ARRAY_SIZE(render->color_att); i++) {
      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_color_attachment(pass_descriptor, i);
      kk_clear_common_attachment_description(attachment_descriptor);
   }
   memset(render->color_formats, 0, sizeof(render->color_formats));
   for (uint32_t i = 0; i < ARRAY_SIZE(render->color_att); i++) {
      struct kk_attachment *color_att = &render->color_att[i];
      const struct kk_image_view *iview = color_att->iview;
      uint8_t logical_index = dyn->cal.color_map[i];
      render->color_map[i] = logical_index;

      if (!iview || logical_index == MESA_VK_ATTACHMENT_UNUSED) {
         continue;
      }
      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_color_attachment(pass_descriptor,
                                                         logical_index);
      render->color_formats[logical_index] =
         kk_get_va_format(iview->planes[0].format)->mtl_pixel_format;

      assert(iview->plane_count ==
             1); /* TODO_KOSMICKRISP Handle multiplanar images? */
      const struct kk_image *image =
         container_of(iview->vk.image, struct kk_image, vk);
      render->samples = MAX2(render->samples, image->vk.samples);

      bool renderpass_resolve = kk_attachment_do_renderpass_resolve(
         render, &render->color_att[i], VK_IMAGE_ASPECT_COLOR_BIT);

      kk_fill_common_attachment_description(attachment_descriptor, color_att,
                                            force_attachment_load,
                                            renderpass_resolve);

      struct mtl_clear_color clear_color =
         vk_clear_color_value_to_mtl_clear_color(color_att->clear_value.color,
                                                 iview->planes[0].format);
      mtl_render_pass_attachment_descriptor_set_clear_color(
         attachment_descriptor, clear_color);
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginRendering(VkCommandBuffer commandBuffer,
                     const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   struct kk_rendering_state *render = &cmd->state.gfx.render;

   memset(render, 0, sizeof(*render));

   render->flags = pRenderingInfo->flags;
   render->area = pRenderingInfo->renderArea;
   render->view_mask = pRenderingInfo->viewMask;
   render->layer_count = pRenderingInfo->layerCount;
   render->samples = 0;
   render->color_att_count = pRenderingInfo->colorAttachmentCount;

   const uint32_t layer_count = render->view_mask
                                   ? util_last_bit(render->view_mask)
                                   : render->layer_count;

   VkExtent2D framebuffer_extent = {.width = 0u, .height = 0u};
   bool does_any_attachment_clear = false;
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      kk_attachment_init(&render->color_att[i],
                         &pRenderingInfo->pColorAttachments[i]);
      kk_merge_render_iview(&framebuffer_extent, render->color_att[i].iview);
      does_any_attachment_clear |=
         (pRenderingInfo->pColorAttachments[i].loadOp ==
          VK_ATTACHMENT_LOAD_OP_CLEAR);
   }
   if (pRenderingInfo->pDepthAttachment)
      does_any_attachment_clear |= (pRenderingInfo->pDepthAttachment->loadOp ==
                                    VK_ATTACHMENT_LOAD_OP_CLEAR);
   if (pRenderingInfo->pStencilAttachment)
      does_any_attachment_clear |=
         (pRenderingInfo->pStencilAttachment->loadOp ==
          VK_ATTACHMENT_LOAD_OP_CLEAR);

   kk_attachment_init(&render->depth_att, pRenderingInfo->pDepthAttachment);
   kk_attachment_init(&render->stencil_att, pRenderingInfo->pStencilAttachment);
   kk_merge_render_iview(&framebuffer_extent,
                         render->depth_att.iview ?: render->stencil_att.iview);

   const VkRenderingFragmentShadingRateAttachmentInfoKHR *fsr_att_info =
      vk_find_struct_const(pRenderingInfo->pNext,
                           RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR);
   if (fsr_att_info != NULL && fsr_att_info->imageView != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(kk_image_view, iview, fsr_att_info->imageView);
      render->fsr_att = (struct kk_attachment){
         .vk_format = iview->vk.format,
         .iview = iview,
         .store_op = VK_ATTACHMENT_STORE_OP_NONE,
      };
   }

   const VkRenderingAttachmentLocationInfoKHR ral_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR,
      .colorAttachmentCount = pRenderingInfo->colorAttachmentCount,
   };
   vk_cmd_set_rendering_attachment_locations(&cmd->vk, &ral_info);

   kk_cmd_buffer_dirty_render_pass(cmd);
   mtl_render_pass_descriptor *pass_descriptor =
      mtl_new_render_pass_descriptor();

   /* Framebufferless rendering, need to set pass_descriptors
    * renderTargetWidth/Height to non-0 values and defaultRasterSampleCount.
    * However, since the sample count will only be known at first pipeline bind,
    * we need to delay the start of the pass until then since Metal will ignore
    * bound pipeline's sample count. */
   bool no_framebuffer =
      framebuffer_extent.width == 0u && framebuffer_extent.height == 0u;
   if (no_framebuffer) {
      framebuffer_extent.width = render->area.extent.width;
      framebuffer_extent.height = render->area.extent.height;
      mtl_render_pass_descriptor_set_render_target_width(
         pass_descriptor, framebuffer_extent.width);
      mtl_render_pass_descriptor_set_render_target_height(
         pass_descriptor, framebuffer_extent.height);
      /* Applications may set maximal extents for attachment-less rendering, for
       * example DXVK. This can cause device loss from exceeding memory limits.
       * We can get around this by ignoring the layer count, without any known
       * impact on the resulting fragment invocations and side effects. */
      mtl_render_pass_descriptor_set_render_target_array_length(pass_descriptor,
                                                                0u);

      mtl_render_pass_descriptor_set_default_raster_sample_count(
         pass_descriptor, 1u);
   } else {
      mtl_render_pass_descriptor_set_render_target_width(
         pass_descriptor, render->area.extent.width + render->area.offset.x);
      mtl_render_pass_descriptor_set_render_target_height(
         pass_descriptor, render->area.extent.height + render->area.offset.y);

      /* Render targets are always arrays */
      mtl_render_pass_descriptor_set_render_target_array_length(
         pass_descriptor, layer_count ? layer_count : 1u);
   }

   /* Check if we are rendering to the whole framebuffer. Required to understand
    * if we need to load to avoid clearing all attachment when loading.
    */
   bool is_whole_framebuffer =
      framebuffer_extent.width == render->area.extent.width &&
      framebuffer_extent.height == render->area.extent.height &&
      render->area.offset.x == 0u && render->area.offset.y == 0u &&
      (render->view_mask == 0u ||
       render->view_mask == BITFIELD64_MASK(render->layer_count));

   render->rendering_to_whole_framebuffer = is_whole_framebuffer;

   if (!is_whole_framebuffer) {
      /* Vulkan allows overlapping render passes with the same images as long
       * as their render areas don't overlap.
       * Metal does not.
       * The render pass can also overlap with other work if that's outside
       * the render area so we need a barrier for all stages unfortunately. */
      cmd->barrier.pending.after |= MTL_STAGE_ALL;
      cmd->barrier.pending.before |= MTL_STAGE_FRAGMENT;
   }

   /* renderTargetWidth/Height doesn't seem to guarantee
    * that the attachments won't get touched outside the area
    * so just checking for offset = 0 doesn't cut it. */
   bool force_attachment_load =
      !is_whole_framebuffer || (render->flags & VK_RENDERING_RESUMING_BIT);

   render->force_attachment_store =
      !is_whole_framebuffer || (render->flags & VK_RENDERING_SUSPENDING_BIT);

   render->loads_attachments =
      kk_loads_attachments(render, force_attachment_load);

   kk_set_color_attachments(pass_descriptor, render, dyn,
                            force_attachment_load);

   if (render->depth_att.iview) {
      const struct kk_image_view *iview = render->depth_att.iview;
      const struct kk_image *image =
         container_of(iview->vk.image, struct kk_image, vk);
      render->samples = image->vk.samples;

      bool renderpass_resolve = kk_attachment_do_renderpass_resolve(
         render, &render->depth_att, VK_IMAGE_ASPECT_DEPTH_BIT);

      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_depth_attachment(pass_descriptor);
      kk_fill_common_attachment_description(
         attachment_descriptor, &render->depth_att, force_attachment_load,
         renderpass_resolve);

      /* clearValue.depthStencil.depth could have invalid values such as NaN
       * which will trigger a Metal validation error. Ensure we only use this
       * value if the attachment is actually cleared. */
      if (pRenderingInfo->pDepthAttachment->loadOp ==
          VK_ATTACHMENT_LOAD_OP_CLEAR) {
         double depth =
            pRenderingInfo->pDepthAttachment->clearValue.depthStencil.depth;
         if (vk_format_to_pipe_format(iview->vk.format) ==
             PIPE_FORMAT_Z16_UNORM) {
            depth = rint(CLAMP(depth, 0.0, 1.0) * 65535.0);
            depth = MIN2((depth + 0.25) / 65535.0, 1.0);
         }
         mtl_render_pass_attachment_descriptor_set_clear_depth(
            attachment_descriptor, depth);
      }

      if (renderpass_resolve)
         mtl_render_pass_attachment_descriptor_set_depth_resolve_filter(
            attachment_descriptor, vk_resolve_mode_to_mtl_depth_resolve_filter(
                                      render->depth_att.resolve_mode));
   }
   if (render->stencil_att.iview) {
      const struct kk_image_view *iview = render->stencil_att.iview;
      const struct kk_image *image =
         container_of(iview->vk.image, struct kk_image, vk);
      render->samples = image->vk.samples;

      bool renderpass_resolve = kk_attachment_do_renderpass_resolve(
         render, &render->stencil_att, VK_IMAGE_ASPECT_STENCIL_BIT);

      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_stencil_attachment(pass_descriptor);
      kk_fill_common_attachment_description(
         attachment_descriptor, &render->stencil_att, force_attachment_load,
         renderpass_resolve);
      mtl_render_pass_attachment_descriptor_set_clear_stencil(
         attachment_descriptor,
         pRenderingInfo->pStencilAttachment->clearValue.depthStencil.stencil);

      if (renderpass_resolve)
         mtl_render_pass_attachment_descriptor_set_stencil_resolve_filter(
            attachment_descriptor,
            vk_resolve_mode_to_mtl_stencil_resolve_filter(
               render->stencil_att.resolve_mode));
   }

   /* Set global visibility buffer */
   mtl_render_pass_descriptor_set_visibility_buffer(
      pass_descriptor, dev->occlusion_queries.bo->map);

   // TODO_KOSMICKRISP Fragment shading rate support goes here if Metal supports
   // it

   /* Rendering with no attachments requires pushing the start of the render
    * pass to first pipeline binding to know sample count. */
   cmd->state.gfx.render_pass_descriptor = pass_descriptor;
   kk_cmd_order_render_pass(cmd);
   if (!no_framebuffer)
      cs_start_render(cmd);

   /* Store descriptor in case we need to restart the pass at pipeline barrier,
    * but force loads */
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      const struct kk_image_view *iview = render->color_att[i].iview;
      if (!iview)
         continue;
      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_color_attachment(pass_descriptor, i);
      kk_continue_attachment_description(attachment_descriptor,
                                         &render->color_att[i]);
   }
   if (render->depth_att.iview) {
      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_depth_attachment(pass_descriptor);
      kk_continue_attachment_description(attachment_descriptor,
                                         &render->depth_att);
   }
   if (render->stencil_att.iview) {
      mtl_render_pass_attachment_descriptor *attachment_descriptor =
         mtl_render_pass_descriptor_get_stencil_attachment(pass_descriptor);
      kk_continue_attachment_description(attachment_descriptor,
                                         &render->stencil_att);
   }
   cmd->state.gfx.need_to_start_render_pass = no_framebuffer;

   kk_cmd_buffer_dirty_all_gfx(cmd);

   if (render->flags & VK_RENDERING_RESUMING_BIT)
      return;

   /* Clear attachments if we forced a load and there's a clear */
   if (!force_attachment_load || !does_any_attachment_clear)
      return;

   uint32_t clear_count = 0;
   VkClearAttachment clear_att[KK_MAX_RTS + 1];
   for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
      const VkRenderingAttachmentInfo *att_info =
         &pRenderingInfo->pColorAttachments[i];
      if (att_info->imageView == VK_NULL_HANDLE ||
          att_info->loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR)
         continue;

      clear_att[clear_count++] = (VkClearAttachment){
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .colorAttachment = i,
         .clearValue = att_info->clearValue,
      };
   }

   clear_att[clear_count] = (VkClearAttachment){
      .aspectMask = 0,
   };
   if (pRenderingInfo->pDepthAttachment != NULL &&
       pRenderingInfo->pDepthAttachment->imageView != VK_NULL_HANDLE &&
       pRenderingInfo->pDepthAttachment->loadOp ==
          VK_ATTACHMENT_LOAD_OP_CLEAR) {
      clear_att[clear_count].aspectMask |= VK_IMAGE_ASPECT_DEPTH_BIT;
      clear_att[clear_count].clearValue.depthStencil.depth =
         pRenderingInfo->pDepthAttachment->clearValue.depthStencil.depth;
   }
   if (pRenderingInfo->pStencilAttachment != NULL &&
       pRenderingInfo->pStencilAttachment->imageView != VK_NULL_HANDLE &&
       pRenderingInfo->pStencilAttachment->loadOp ==
          VK_ATTACHMENT_LOAD_OP_CLEAR) {
      clear_att[clear_count].aspectMask |= VK_IMAGE_ASPECT_STENCIL_BIT;
      clear_att[clear_count].clearValue.depthStencil.stencil =
         pRenderingInfo->pStencilAttachment->clearValue.depthStencil.stencil;
   }
   if (clear_att[clear_count].aspectMask != 0)
      clear_count++;

   if (clear_count > 0) {
      const VkClearRect clear_rect = {
         .rect = render->area,
         .baseArrayLayer = 0,
         .layerCount = render->view_mask ? 1 : render->layer_count,
      };

      kk_CmdClearAttachments(kk_cmd_buffer_to_handle(cmd), clear_count,
                             clear_att, 1, &clear_rect);
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdEndRendering2KHR(VkCommandBuffer commandBuffer,
                       UNUSED const VkRenderingEndInfoKHR *pRenderingEndInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_rendering_state *render = &cmd->state.gfx.render;
   bool need_meta_resolve = false;

   /* Translate render state back to VK for meta */
   VkRenderingAttachmentInfo vk_color_att[KK_MAX_RTS];
   VkRenderingAttachmentFlagsInfoKHR vk_color_att_flags[KK_MAX_RTS];
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      bool attachment_meta_resolve =
         render->color_att[i].resolve_mode != VK_RESOLVE_MODE_NONE &&
         !kk_attachment_do_renderpass_resolve(render, &render->color_att[i],
                                              VK_IMAGE_ASPECT_COLOR_BIT);
      need_meta_resolve |= attachment_meta_resolve;

      vk_color_att_flags[i] = (VkRenderingAttachmentFlagsInfoKHR){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
         .flags = render->color_att[i].flags,
      };
      vk_color_att[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
         .pNext = &vk_color_att_flags[i],
         .imageView = kk_image_view_to_handle(render->color_att[i].iview),
         .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .resolveMode = attachment_meta_resolve
                           ? render->color_att[i].resolve_mode
                           : VK_RESOLVE_MODE_NONE,
         .resolveImageView =
            attachment_meta_resolve
               ? kk_image_view_to_handle(render->color_att[i].resolve_iview)
               : VK_NULL_HANDLE,
         .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
      };
   }

   bool depth_meta_resolve =
      render->depth_att.resolve_mode != VK_RESOLVE_MODE_NONE &&
      !kk_attachment_do_renderpass_resolve(render, &render->depth_att,
                                           VK_IMAGE_ASPECT_DEPTH_BIT);
   need_meta_resolve |= depth_meta_resolve;

   const VkRenderingAttachmentFlagsInfoKHR vk_depth_att_flags = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
      .flags = render->depth_att.flags,
   };
   const VkRenderingAttachmentInfo vk_depth_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .pNext = &vk_depth_att_flags,
      .imageView = kk_image_view_to_handle(render->depth_att.iview),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .resolveMode = depth_meta_resolve ? render->depth_att.resolve_mode
                                        : VK_RESOLVE_MODE_NONE,
      .resolveImageView =
         depth_meta_resolve
            ? kk_image_view_to_handle(render->depth_att.resolve_iview)
            : VK_NULL_HANDLE,
      .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };

   bool stencil_meta_resolve =
      render->stencil_att.resolve_mode != VK_RESOLVE_MODE_NONE &&
      !kk_attachment_do_renderpass_resolve(render, &render->stencil_att,
                                           VK_IMAGE_ASPECT_STENCIL_BIT);
   need_meta_resolve |= stencil_meta_resolve;

   const VkRenderingAttachmentFlagsInfoKHR vk_stencil_att_flags = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR,
      .flags = render->stencil_att.flags,
   };
   const VkRenderingAttachmentInfo vk_stencil_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .pNext = &vk_stencil_att_flags,
      .imageView = kk_image_view_to_handle(render->stencil_att.iview),
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .resolveMode = stencil_meta_resolve ? render->stencil_att.resolve_mode
                                          : VK_RESOLVE_MODE_NONE,
      .resolveImageView =
         stencil_meta_resolve
            ? kk_image_view_to_handle(render->stencil_att.resolve_iview)
            : VK_NULL_HANDLE,
      .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
   };

   const VkRenderingInfo vk_render = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = render->area,
      .layerCount = render->layer_count,
      .viewMask = render->view_mask,
      .colorAttachmentCount = render->color_att_count,
      .pColorAttachments = vk_color_att,
      .pDepthAttachment = &vk_depth_att,
      .pStencilAttachment = &vk_stencil_att,
   };

   kk_apply_attachment_store_ops(cmd, false);

   bool suspending = render->flags & VK_RENDERING_SUSPENDING_BIT;
   bool in_encoder = cmd->metal.render != NULL;
   if (suspending && in_encoder) {
      /* We assume suspending render passes are at the end of the command buffer
       * so avoid adding pending stages which would force us to create a compute
       * encoder. Hopefully we'll be able to properly support suspend+resume at
       * some point which will make this barrier obsolete. */
      mtl_barrier_after_stages(cmd->metal.render, MTL_STAGE_FRAGMENT,
                               MTL_STAGE_FRAGMENT,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   /* Clean up previous encoder */
   cs_end(cmd);
   mtl_release(cmd->state.gfx.render_pass_descriptor);
   cmd->state.gfx.render_pass_descriptor = NULL;

   if (render->flags &
       (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_CUSTOM_RESOLVE_BIT_EXT))
      need_meta_resolve = false;

   if (need_meta_resolve ||
       (render->flags & VK_RENDERING_CUSTOM_RESOLVE_BIT_EXT)) {
      cmd->barrier.pending.after |= MTL_STAGE_FRAGMENT;
      cmd->barrier.pending.before |= MTL_STAGE_FRAGMENT;
   }

   /* A custom resolve reads attachments that are no targets of its own, also
    * after a barrier inside it. */
   if (render->custom_resolve)
      cmd->barrier.targets_known = false;

   bool rendering_to_whole_framebuffer = render->rendering_to_whole_framebuffer;
   memset(render, 0, sizeof(*render));

   if (need_meta_resolve) {
      kk_meta_resolve_rendering(cmd, &vk_render);
      /* It has sampled the attachments, which are no targets of it. */
      cmd->barrier.targets_known = false;
   }

   /* Only the pass that resumes this one can follow, and that one has the
    * barriers below when it ends. */
   if (suspending) {
      if (!in_encoder) {
         /* Other work has ended the encoder of the pass, and cs_end the one of
          * that work. */
         cmd->barrier.pending.after |= MTL_STAGE_FRAGMENT;
         cmd->barrier.pending.before |= MTL_STAGE_FRAGMENT;
      }
      return;
   }

   if (!rendering_to_whole_framebuffer) {
      /* The render pass could overlap with other work as long as the render
       * area doesn't overlap with read/writes from that work.
       * We need a barrier in Metal. */
      cmd->barrier.pending.after |= MTL_STAGE_FRAGMENT;
      cmd->barrier.pending.before |= MTL_STAGE_ALL;
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginCustomResolveEXT(
   VkCommandBuffer commandBuffer,
   UNUSED const VkBeginCustomResolveInfoEXT *pBeginCustomResolveInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_rendering_state *render = &cmd->state.gfx.render;

   VkRenderingAttachmentInfo color_atts[KK_MAX_RTS];
   for (uint32_t i = 0; i < render->color_att_count; i++) {
      color_atts[i] = (VkRenderingAttachmentInfo){
         .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      };

      if (render->color_att[i].resolve_mode != VK_RESOLVE_MODE_CUSTOM_BIT_EXT)
         continue;

      struct kk_image_view *iview = render->color_att[i].resolve_iview;

      color_atts[i].imageView = kk_image_view_to_handle(iview);
      color_atts[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   }

   VkRenderingAttachmentInfo depth_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
   };
   if (render->depth_att.resolve_mode == VK_RESOLVE_MODE_CUSTOM_BIT_EXT) {
      struct kk_image_view *iview = render->depth_att.resolve_iview;

      depth_att.imageView = kk_image_view_to_handle(iview);
      depth_att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   }

   VkRenderingAttachmentInfo stencil_att = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
   };
   if (render->stencil_att.resolve_mode == VK_RESOLVE_MODE_CUSTOM_BIT_EXT) {
      struct kk_image_view *iview = render->stencil_att.resolve_iview;

      stencil_att.imageView = kk_image_view_to_handle(iview);
      stencil_att.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   }

   VkRenderingInfo rendering_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = VK_RENDERING_LOCAL_READ_CONCURRENT_ACCESS_CONTROL_BIT_KHR,
      .renderArea = render->area,
      .layerCount = render->layer_count,
      .viewMask = render->view_mask,
      .colorAttachmentCount = render->color_att_count,
      .pColorAttachments = color_atts,
      .pDepthAttachment = &depth_att,
      .pStencilAttachment = &stencil_att,
   };

   const VkRenderingEndInfoKHR end_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_END_INFO_KHR,
   };

   kk_CmdEndRendering2KHR(commandBuffer, &end_info);
   kk_CmdBeginRendering(commandBuffer, &rendering_info);
   render->custom_resolve = true;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBindIndexBuffer3KHR(VkCommandBuffer commandBuffer,
                          const VkBindIndexBuffer3InfoKHR *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   cmd->state.gfx.index.gpu.addr = pInfo->addressRange.address;
   cmd->state.gfx.index.gpu.range = pInfo->addressRange.size;
   cmd->state.gfx.index.bytes_per_index =
      vk_index_type_to_bytes(pInfo->indexType);
   vk_cmd_set_index_buffer_type(&cmd->vk, pInfo->indexType);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBindVertexBuffers3KHR(VkCommandBuffer commandBuffer,
                            uint32_t firstBinding, uint32_t bindingCount,
                            const VkBindVertexBuffer3InfoKHR *pBindingInfos)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   vk_cmd_set_vertex_binding_strides2(&cmd->vk, firstBinding, bindingCount,
                                      pBindingInfos);

   for (uint32_t i = 0; i < bindingCount; i++) {
      const VkStridedDeviceAddressRangeKHR range =
         pBindingInfos[i].addressRange;
      struct kk_addr_range *vb_range =
         &cmd->state.gfx.vb.addr_range[firstBinding + i];
      vb_range->addr = range.address;
      vb_range->range = range.size;
      cmd->state.gfx.dirty |= KK_DIRTY_VB;
   }
}

/* Metal's driver stores the scissors that the draws of a render encoder with
 * more than one viewport have set, and calls abort() in the draw that fills
 * the store: at 65536 entries on an M5 Max. A set takes as many entries as the
 * encoder has viewports, also a set of a single scissor. A barrier inside the
 * encoder takes none. The store of the viewports is larger, and they are set
 * together with the scissors.
 *
 * Keeps room free for the state of a draw, which sets the scissors twice at
 * most, and for a third set, as some passes take an entry more than their sets
 * account for. */
#define KK_MAX_ENCODER_SCISSORS (65535u - 3u * KK_MAX_VIEWPORTS)

static void
kk_set_scissor_rects(struct kk_cmd_buffer *cmd, mtl_render_encoder *enc,
                     struct mtl_scissor_rect *rects, uint32_t count)
{
   cmd->metal.render_viewports = MAX2(cmd->metal.render_viewports, count);
   cmd->metal.render_scissors += cmd->metal.render_viewports;
   mtl_set_scissor_rects(enc, rects, count);
}

/* Whether the state of the next draw may not fit into the render encoder */
static bool
kk_encoder_scissors_full(const struct kk_cmd_buffer *cmd)
{
   uint32_t viewports = MAX2(cmd->metal.render_viewports,
                             cmd->vk.dynamic_graphics_state.vp.viewport_count);

   return cmd->metal.render_scissors > KK_MAX_ENCODER_SCISSORS &&
          viewports > 1u;
}

static void
kk_flush_vp_state(struct kk_cmd_buffer *cmd)
{
   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   /* We always need at least 1 viewport for the hardware. With rasterizer
    * discard the app may not supply any, but we can just program garbage.
    */
   unsigned count = MAX2(dyn->vp.scissor_count, 1);

   /* Need to clamp scissor rectangles to render area, otherwise Metal doesn't
    * like it */
   struct mtl_scissor_rect rects[KK_MAX_VIEWPORTS] = {0};
   VkOffset2D origin = cmd->state.gfx.render.area.offset;
   VkOffset2D end = {.x = origin.x + cmd->state.gfx.render.area.extent.width,
                     .y = origin.y + cmd->state.gfx.render.area.extent.height};
   for (uint32_t i = 0; i < dyn->vp.scissor_count; i++) {
      const VkRect2D *rect = &dyn->vp.scissors[i];

      size_t x0 = CLAMP(rect->offset.x, origin.x, end.x);
      size_t x1 = CLAMP(rect->offset.x + rect->extent.width, origin.x, end.x);
      size_t y0 = CLAMP(rect->offset.y, origin.y, end.y);
      size_t y1 = CLAMP(rect->offset.y + rect->extent.height, origin.y, end.y);
      size_t minx = MIN2(x0, x1);
      size_t miny = MIN2(y0, y1);
      size_t maxx = MAX2(x0, x1);
      size_t maxy = MAX2(y0, y1);
      rects[i].x = minx;
      rects[i].y = miny;
      rects[i].width = maxx - minx;
      rects[i].height = maxy - miny;
   }

   mtl_render_encoder *encoder = cs_get_render(cmd);
   kk_set_scissor_rects(cmd, encoder, rects, count);

   count = MAX2(dyn->vp.viewport_count, 1);

   struct mtl_viewport viewports[KK_MAX_VIEWPORTS] = {0};

   /* NDC in Metal is pointing downwards. Vulkan is pointing upwards. Account
    * for that here */
   for (uint32_t i = 0; i < dyn->vp.viewport_count; i++) {
      const VkViewport *vp = &dyn->vp.viewports[i];

      viewports[i].originX = vp->x;
      viewports[i].originY = vp->y + vp->height;
      viewports[i].width = vp->width;
      viewports[i].height = -vp->height;

      bool clip = vk_rasterization_state_depth_clip_enable(&dyn->rs);
      if (dyn->rs.depth_clamp_enable || clip) {
         double offset = clip ? cmd->state.gfx.depth_bias_offset : 0.0;
         viewports[i].znear = vp->minDepth + offset;
         viewports[i].zfar = vp->maxDepth + offset;
      } else {
         /* When clamp and clip are disabled, we set the viewport Z range to
          * [0, 1] to disable hardware clamping. The viewport transform will be
          * applied in shader */
         viewports[i].znear = 0.f;
         viewports[i].zfar = 1.f;
      }
   }

   mtl_set_viewports(encoder, viewports, count);
}

static inline uint32_t
kk_calculate_vbo_clamp(uint64_t vbuf, uint64_t sink, enum pipe_format format,
                       uint32_t size_B, uint32_t stride_B, uint32_t offset_B,
                       uint64_t *vbuf_out)
{
   unsigned elsize_B = util_format_get_blocksize(format);
   unsigned subtracted_B = offset_B + elsize_B;

   /* If at least one index is valid, determine the max. Otherwise, direct reads
    * to zero.
    */
   if (size_B >= subtracted_B) {
      *vbuf_out = vbuf + offset_B;

      /* If stride is zero, do not clamp, everything is valid. */
      if (stride_B)
         return ((size_B - subtracted_B) / stride_B);
      else
         return UINT32_MAX;
   } else {
      *vbuf_out = sink;
      return 0;
   }
}

static const struct poly_gs_info *
kk_gs_info(struct kk_cmd_buffer *cmd)
{
   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   if (vs && (vs->info.vs.additional_stages_bits &
              BITFIELD_BIT(MESA_SHADER_GEOMETRY)))
      return &vs->info.vs.gs;

   return NULL;
}

static bool
kk_gs_is_passthrough(struct kk_cmd_buffer *cmd)
{
   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   return vs && vs->info.vs.internal_gs;
}

static uint64_t
kk_stats_fs_counter(struct kk_cmd_buffer *cmd)
{
   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   if (!vs || !vs->info.has_fs_stats)
      return 0u;

   return cmd->state.stats.addr[KK_STAT_FS_INVOCATIONS];
}

static bool
kk_stats_real_gs(struct kk_cmd_buffer *cmd)
{
   return kk_gs_info(cmd) && !kk_gs_is_passthrough(cmd);
}

static bool
kk_stats_gs_counts(struct kk_cmd_buffer *cmd)
{
   struct kk_stats_state *stats = &cmd->state.stats;
   return kk_stats_real_gs(cmd) && (stats->addr[KK_STAT_GS_PRIMITIVES] ||
                                    stats->addr[KK_STAT_C_INVOCATIONS] ||
                                    stats->addr[KK_STAT_C_PRIMITIVES]);
}

/* The output primitive of the GS or else the tessellator if one is bound,
 * otherwise the input topology */
static enum mesa_prim
kk_rast_prim(struct kk_cmd_buffer *cmd)
{
   const struct poly_gs_info *gs = kk_gs_info(cmd);
   if (gs)
      return gs->mode;
   if (cmd->state.shaders[MESA_SHADER_TESS_EVAL])
      return cmd->state.gfx.tess.prim;

   return vk_topology_to_mesa(
      cmd->vk.dynamic_graphics_state.ia.primitive_topology);
}

static void
set_empty_scissor(struct kk_cmd_buffer *cmd, mtl_render_encoder *enc)
{
   struct mtl_scissor_rect rect = {.x = 0u, .y = 0u, .width = 0u, .height = 0u};
   kk_set_scissor_rects(cmd, enc, &rect, 1);
}

#define IS_DIRTY(bit) BITSET_TEST(dyn->dirty, MESA_VK_DYNAMIC_##bit)
#define IS_SHADER_DIRTY(bit)                                                   \
   (cmd->state.dirty_shaders & BITFIELD_BIT(MESA_SHADER_##bit))

static bool
kk_flush_sample_locations(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_rendering_state *render = &gfx->render;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   bool needs_update = false;

   /* Determine if the user-provided custom sample locations have changed */
   if (IS_DIRTY(MS_SAMPLE_LOCATIONS_ENABLE) || IS_DIRTY(MS_SAMPLE_LOCATIONS)) {
      needs_update |=
         render->sample_locations_enable != dyn->ms.sample_locations_enable;
      render->sample_locations_enable = dyn->ms.sample_locations_enable;

      if (render->sample_locations_enable) {
         struct vk_sample_locations_state *sample_locations =
            dyn->ms.sample_locations;

         uint32_t count = sample_locations->per_pixel *
                          sample_locations->grid_size.width *
                          sample_locations->grid_size.height;
         needs_update |= render->sample_locations_count != count;
         needs_update |= memcmp(render->sample_locations,
                                dyn->ms.sample_locations->locations,
                                count * sizeof(VkSampleLocationEXT)) != 0;

         render->sample_locations_count = count;
         typed_memcpy(render->sample_locations,
                      dyn->ms.sample_locations->locations, count);
      }
   }

   /* Determine if we have switched to or from multisampled bresenham lines */
   if (IS_DIRTY(IA_PRIMITIVE_TOPOLOGY) || IS_DIRTY(RS_LINE_MODE)) {
      bool was_ms_bresenham_lines = render->ms_bresenham_lines;
      render->ms_bresenham_lines =
         u_reduced_prim(vk_topology_to_mesa(dyn->ia.primitive_topology)) ==
            MESA_PRIM_LINES &&
         dyn->rs.line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM &&
         render->samples > 1;

      needs_update |= was_ms_bresenham_lines != render->ms_bresenham_lines;
   }

   if (needs_update) {
      if (render->sample_locations_enable) {
         /* Prioritize user-provided sample locations */
         struct mtl_sample_position sample_positions[KK_MAX_SAMPLES];
         for (uint32_t i = 0; i < KK_MAX_SAMPLES; i++) {
            VkSampleLocationEXT sl = render->sample_locations[i];
            sample_positions[i] = (struct mtl_sample_position){
               /* Metal asserts if values are out of range. Vulkan spec says
                * values are clamped, and dynamic state CTS tests hit this */
               .x = CLAMP(sl.x, KK_MIN_SAMPLE_LOCATION, KK_MAX_SAMPLE_LOCATION),
               .y = CLAMP(sl.y, KK_MIN_SAMPLE_LOCATION, KK_MAX_SAMPLE_LOCATION),
            };
         }

         mtl_render_pass_descriptor_set_sample_positions(
            gfx->render_pass_descriptor, sample_positions,
            render->sample_locations_count);
      } else if (render->ms_bresenham_lines) {
         /* For default sample locations with bresenham lines, set all to center
          * to provide correct rasterization */
         static const struct mtl_sample_position center = {0.5f, 0.5f};
         static const struct mtl_sample_position center_all[KK_MAX_SAMPLES] = {
            center, center, center, center, center, center, center, center};
         mtl_render_pass_descriptor_set_sample_positions(
            gfx->render_pass_descriptor, center_all, gfx->render.samples);
      } else {
         /* If custom sample locations are not needed, reset them */
         mtl_render_pass_descriptor_set_sample_positions(
            gfx->render_pass_descriptor, NULL, 0);
      }
   }

   return needs_update;
}

static void
kk_flush_render_pass(struct kk_cmd_buffer *cmd)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct kk_rendering_state *render = &cmd->state.gfx.render;
   bool needs_restart = kk_flush_sample_locations(cmd);
   bool color_attachment_map_changed = false;

   if (IS_DIRTY(COLOR_ATTACHMENT_MAP)) {
      if (memcmp(render->color_map, dyn->cal.color_map,
                 render->color_att_count * sizeof(render->color_map[0])) != 0) {
         assert(cmd->state.gfx.render_pass_descriptor);

         /* Apply the store ops before the new color map is stored. */
         kk_apply_attachment_store_ops(cmd, true);

         kk_set_color_attachments(cmd->state.gfx.render_pass_descriptor, render,
                                  dyn, true);
         needs_restart = true;
         color_attachment_map_changed = true;
      }
   }
   /* If render pass state changes and the pass is currently active, end the
    * current encoder and prepare to restart it */
   bool active_render = cmd->metal.render != NULL;
   bool full = active_render && kk_encoder_scissors_full(cmd);
   if ((needs_restart || full) && active_render) {
      if (!color_attachment_map_changed) {
         /* The color attachment map didn't change. */
         kk_apply_attachment_store_ops(cmd, true);
      }

      /* A barrier inside the pass can have ordered the draws of the encoder
       * that starts after the vertex work of this one. */
      if (full)
         mtl_barrier_after_stages(cmd->metal.render, MTL_STAGE_VERTEX,
                                  MTL_STAGE_VERTEX | MTL_STAGE_FRAGMENT,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      mtl_barrier_after_stages(cmd->metal.render, MTL_STAGE_FRAGMENT,
                               MTL_STAGE_FRAGMENT,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      cs_end(cmd);
      kk_cmd_buffer_dirty_all_gfx(cmd);
      cmd->state.gfx.need_to_start_render_pass = true;
   }
}

static void
kk_flush_pipeline(struct kk_cmd_buffer *cmd)
{
   struct kk_device *device = kk_cmd_buffer_device(cmd);
   mtl_render_encoder *enc = cs_get_render(cmd);
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   bool pass_has_depth = gfx->render.depth_att.iview != NULL;
   bool pass_has_stencil = gfx->render.stencil_att.iview != NULL;

   /* Depth/stencil state may be dynamic, handle it as part of the pipeline. */
   if (cmd->state.gfx.is_depth_stencil_dynamic &&
       (IS_DIRTY(DS_DEPTH_TEST_ENABLE) | IS_DIRTY(DS_DEPTH_WRITE_ENABLE) |
        IS_DIRTY(DS_DEPTH_COMPARE_OP) | IS_DIRTY(DS_STENCIL_TEST_ENABLE) |
        IS_DIRTY(DS_STENCIL_OP) | IS_DIRTY(DS_STENCIL_COMPARE_MASK) |
        IS_DIRTY(DS_STENCIL_WRITE_MASK) | IS_DIRTY(RP_ATTACHMENTS))) {
      kk_cmd_release_dynamic_ds_state(cmd);

      bool has_depth =
         pass_has_depth &&
         (dyn->rp.attachments & MESA_VK_RP_ATTACHMENT_DEPTH_BIT);
      bool has_stencil =
         pass_has_stencil &&
         (dyn->rp.attachments & MESA_VK_RP_ATTACHMENT_STENCIL_BIT);
      gfx->depth_stencil_state = kk_compile_depth_stencil_state(
         device, &dyn->ds, has_depth, has_stencil);
      mtl_set_depth_stencil_state(enc, gfx->depth_stencil_state);
   }

   bool fs_stats = kk_stats_fs_counter(cmd) != 0u;
   if (IS_SHADER_DIRTY(VERTEX) || fs_stats != gfx->fs_stats_bound) {
      struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
      mtl_render_pipeline_state *render = vs->pipeline.gfx.render;
      gfx->icb_bound = vs->pipeline.gfx.render_icb;
      if (fs_stats ||
          !kk_shader_has_color_slots(vs, gfx->render.color_formats)) {
         const struct kk_render_variant *variant = kk_shader_get_render_variant(
            device, vs, gfx->render.color_formats, fs_stats);
         /* Without the variant nothing draws any more, see kk_dispatch_draw:
          * the pipeline itself would write into other attachments. */
         if (!variant)
            vk_command_buffer_set_error(&cmd->vk,
                                        VK_ERROR_OUT_OF_DEVICE_MEMORY);
         render = variant ? variant->render : NULL;
         gfx->icb_bound = variant && variant->icb;
      }
      if (render)
         mtl_render_set_pipeline_state(enc, render);
      gfx->fs_stats_bound = fs_stats;
      if (!gfx->is_depth_stencil_dynamic)
         gfx->depth_stencil_state = kk_shader_get_ds_state(
            device, vs, pass_has_depth, pass_has_stencil);
      if (gfx->depth_stencil_state)
         mtl_set_depth_stencil_state(enc, gfx->depth_stencil_state);
      for (uint32_t i = MESA_SHADER_VERTEX; i <= MESA_SHADER_FRAGMENT; i++) {
         if (cmd->state.shaders[i])
            kk_cmd_use_shader(cmd, cmd->state.shaders[i]);
      }
   }

   /* Merge tess info before GS construction since that depends on
    * gfx->tess.prim
    */
   if ((IS_SHADER_DIRTY(TESS_CTRL) || IS_SHADER_DIRTY(TESS_EVAL)) &&
       cmd->state.shaders[MESA_SHADER_TESS_CTRL]) {
      struct kk_shader *tesc = cmd->state.shaders[MESA_SHADER_TESS_CTRL];
      struct kk_shader *tese = cmd->state.shaders[MESA_SHADER_TESS_EVAL];

      gfx->tess.info =
         kk_tess_info_merge(tese->info.tess.info, tesc->info.tess.info);

      /* Determine primitive based on the merged state */
      if (gfx->tess.info.points) {
         gfx->tess.prim = MESA_PRIM_POINTS;
      } else if (gfx->tess.info.mode == TESS_PRIMITIVE_ISOLINES) {
         gfx->tess.prim = MESA_PRIM_LINES;
      } else {
         gfx->tess.prim = MESA_PRIM_TRIANGLES;
      }
   }
}

#define KK_HEAP_SIZE_B (128u * 1024u * 1024u)

static void
kk_init_heap(const void *data)
{
   struct kk_cmd_buffer *cmd = (struct kk_cmd_buffer *)data;
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   size_t size = KK_HEAP_SIZE_B;
   kk_alloc_bo(dev, &dev->vk.base, size, 0, &dev->heap);

   struct poly_heap *map = (struct poly_heap *)dev->heap->cpu;

   /* TODO_KOSMICKRISP Self-contained until we have rodata at the device. */
   *map = (struct poly_heap){
      .base = dev->heap->gpu + sizeof(struct poly_heap),
      .size = size - sizeof(struct poly_heap),
   };
}

static uint64_t
kk_heap(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   util_call_once_data(&dev->heap_init_once, kk_init_heap, cmd);

   /* We need to free all allocations after each command buffer execution */
   if (!cmd->uses_heap) {
      /* Wait for the stages that use the heap in other command buffers. */
      struct mtl_compute_encoder *enc = cs_get_compute(cmd);
      mtl_barrier_after_queue_stages(enc, MTL_STAGE_DISPATCH | MTL_STAGE_VERTEX,
                                     MTL_STAGE_DISPATCH,
                                     MTL_VISIBILITY_OPTION_DEVICE);

      enum mtl_stages used_stages = mtl_compute_used_stages(enc);
      if (used_stages & MTL_STAGE_DISPATCH)
         mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                          MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_DEVICE);

      uint64_t addr = dev->heap->gpu;

      /* Zeroing the allocated index frees everything. Force compute encoder
       * since this path is only taken by tessellation, GS and unroll, which
       * already force a compute encoder break */
      libkk_write_u32(cmd, kk_grid_1d(1), true,
                      addr + offsetof(struct poly_heap, bottom), 0u);

      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_DEVICE);

      /* Ensure heap is set to 0 before we allocate anything. */
      mtl_barrier_after_stages(enc, MTL_STAGE_DISPATCH,
                               MTL_STAGE_DISPATCH | MTL_STAGE_VERTEX,
                               MTL_VISIBILITY_OPTION_DEVICE);

      cmd->uses_heap = true;
   }

   return dev->heap->gpu;
}

/* GPU-generated indices are allocated from the heap, past its header */
static struct kk_addr_range
kk_heap_indices(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   uint64_t heap = kk_heap(cmd);

   /* TODO_KOSMICKRISP Self-contained until we have rodata at the device. */
   return (struct kk_addr_range){
      .addr = heap + sizeof(struct poly_heap),
      .range = dev->heap->size_B - sizeof(struct poly_heap),
   };
}

enum kk_predicate_op : uint16_t {
   /* value > draw_id */
   KK_PREDICATE_GT_DRAW_ID,
   /* value == 0 */
   KK_PREDICATE_EQ_ZERO,
   /* value != 0 */
   KK_PREDICATE_NEQ_ZERO,
};

struct kk_draw_command {
   enum mesa_prim prim;
   /* Mask of stages that need per-draw data uploaded */
   uint32_t upload_mask;
   struct kk_addr_range index_buffer;
   uint32_t restart_index;
   uint8_t index_buffer_el_size_B;
   bool indirect;
   bool indexed;
   bool restart;
   bool flatshade_first;
   bool unrolled;
   bool provoking_ids;
   uint8_t pad_;
   uint32_t predicate_count;
   enum kk_predicate_op predicate_op[2];
   uint32_t draw_count;
   uint64_t predicate_addr[2];

   union {
      struct {
         uint64_t addr;
         uint32_t stride;
      } indirect_command;
      /* These arrays will be >1 when draw_count is >1 as this struct is
       * dynamically allocated. */
      VkDrawIndirectCommand draws[1];
      VkDrawIndexedIndirectCommand indexed_draws[1];
   };
};
static_assert(sizeof(struct kk_draw_command) == 88u, "Packed struct");

struct kk_draw_data {
   /* For non-indirect, 0 is vertex/index count, 1 instance count and 2 first
    * instance */
   struct kk_grid grid;
   struct {
      struct kk_addr_range gpu;
      uint32_t el_size_B;
   } index;
   uint32_t vertex_offset;
   enum mtl_primitive_type primitive_type;
   bool provoking_ids;
};

static uint64_t
kk_upload_vertex_params(struct kk_cmd_buffer *cmd,
                        const struct kk_draw_data *data)
{
   /* Threadgroup size of indirect-local dispatches */
   const uint32_t wg_size[3] = {KK_POLY_WG_SIZE, 1, 1};

   struct poly_vertex_params params;
   poly_vertex_params_init(&params, 0, wg_size);

   /* XXX: We should deduplicate this logic */
   bool indirect = kk_grid_is_indirect(data->grid);

   if (!indirect)
      poly_vertex_params_set_draw(&params, data->grid.size.x,
                                  data->grid.size.y);

   if (data->index.el_size_B) {
      params.index_buffer = data->index.gpu.addr;
      params.index_buffer_range_el =
         data->index.gpu.range / data->index.el_size_B;
   }

   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   params.outputs = vs->info.outputs_written;

   if (!indirect) {
      uint32_t verts = data->grid.size.x, instances = data->grid.size.y;
      unsigned vb_size =
         poly_tcs_in_size(verts * instances, vs->info.outputs_written);

      /* Allocate if there are any outputs, or use the null sink to trap
       * reads if there aren't. Those reads are undefined but should not
       * fault. Affects:
       *
       *    dEQP-VK.pipeline.monolithic.no_position.explicit_declarations.basic.single_view.v0_g1
       */
      if (vb_size)
         params.output_buffer = kk_pool_alloc(cmd, vb_size, 4).gpu;
      else
         params.output_buffer = 0u;
   }

   cmd->state.gfx.per_draw_data.vertex_outputs = params.outputs;

   return kk_pool_upload(cmd, &params, sizeof(params), 8).gpu;
}

static void
kk_upload_tess_params(struct kk_cmd_buffer *cmd, struct poly_tess_params *out,
                      const struct kk_draw_data *draw)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_shader *tcs = cmd->state.shaders[MESA_SHADER_TESS_CTRL];

   enum poly_tess_partitioning partitioning =
      gfx->tess.info.spacing == TESS_SPACING_EQUAL
         ? POLY_TESS_PARTITIONING_INTEGER
      : gfx->tess.info.spacing == TESS_SPACING_FRACTIONAL_ODD
         ? POLY_TESS_PARTITIONING_FRACTIONAL_ODD
         : POLY_TESS_PARTITIONING_FRACTIONAL_EVEN;

   gfx->tess.statistic = 0u;
   if (cmd->state.stats.addr[KK_STAT_TES_INVOCATIONS]) {
      struct kk_ptr counter = kk_pool_alloc(cmd, sizeof(uint32_t), 4u);
      if (counter.cpu) {
         *(uint32_t *)counter.cpu = 0u;
         gfx->tess.statistic = counter.gpu;
      }
   }

   struct poly_tess_params args = {
      .heap = kk_heap(cmd),
      .tcs_stride_el = tcs->info.tess.tcs_output_stride / 4,
      .statistic = gfx->tess.statistic,
      .input_patch_size = dyn->ts.patch_control_points,
      .output_patch_size = tcs->info.tess.tcs_output_patch_size,
      .tcs_patch_constants = tcs->info.tess.tcs_nr_patch_outputs,
      .tcs_per_vertex_outputs = tcs->info.tess.tcs_per_vertex_outputs,
      .partitioning = partitioning,
      .points_mode = gfx->tess.info.points,
      .isolines = gfx->tess.info.mode == TESS_PRIMITIVE_ISOLINES,
   };

   if (!args.points_mode && gfx->tess.info.mode != TESS_PRIMITIVE_ISOLINES) {
      args.ccw = gfx->tess.info.ccw;
      args.ccw ^=
         dyn->ts.domain_origin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
   }

   uint32_t draw_stride_el = 5;
   size_t draw_stride_B = draw_stride_el * sizeof(uint32_t);

   /* heap is allocated by kk_heap */
   /* TODO_KOSMICKRISP Self-contained until we have rodata at the device. */
   args.patch_coord_buffer = dev->heap->gpu + sizeof(struct poly_heap);

   if (!kk_grid_is_indirect(draw->grid)) {
      unsigned in_patches = draw->grid.size.x / args.input_patch_size;
      unsigned unrolled_patches = in_patches * draw->grid.size.y;

      uint32_t alloc = 0;
      uint32_t tcs_out_offs = alloc;
      alloc += unrolled_patches * args.tcs_stride_el * sizeof(uint32_t);

      uint32_t patch_coord_offs = alloc;
      alloc += unrolled_patches * sizeof(uint32_t);

      uint32_t count_offs = alloc;
      alloc += unrolled_patches * sizeof(uint32_t);

      /* Single API draw */
      uint32_t draw_offs = alloc;
      alloc += draw_stride_B;

      struct kk_ptr ptr = kk_pool_alloc(cmd, alloc, 4);
      gfx->tess.out_draws_addr = ptr.gpu + draw_offs;
      uint64_t addr = ptr.gpu;
      args.tcs_buffer = addr + tcs_out_offs;
      args.patches_per_instance = in_patches;
      args.coord_allocs = addr + patch_coord_offs;
      args.nr_patches = unrolled_patches;
      args.out_draws = addr + draw_offs;
      args.counts = addr + count_offs;
   } else {
      /* Allocate 3x indirect global+local grids for VS/TCS/tess */
      gfx->tess.indirect_ptr = kk_pool_alloc(cmd, sizeof(uint32_t) * 15, 4);

      struct kk_ptr ptr = kk_pool_alloc(cmd, draw_stride_B, 4);
      gfx->tess.out_draws_addr = ptr.gpu;
      args.out_draws = ptr.gpu;
   }

   memcpy(out, &args, sizeof(args));
}

static enum mesa_prim
kk_gs_in_prim(struct kk_cmd_buffer *cmd)
{
   if (cmd->state.shaders[MESA_SHADER_TESS_EVAL])
      return cmd->state.gfx.tess.prim;

   enum mesa_prim prim =
      vk_topology_to_mesa(cmd->vk.dynamic_graphics_state.ia.primitive_topology);
   if (kk_gs_is_passthrough(cmd) && mesa_prim_has_adjacency(prim))
      return u_reduced_prim(prim);

   return prim;
}

static uint64_t
kk_upload_geometry_params(struct kk_cmd_buffer *cmd,
                          const struct kk_draw_data *draw, bool restart)
{
   /* The tessellator output always feeds the GS indirectly */
   bool indirect = kk_grid_is_indirect(draw->grid) ||
                   cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   const struct poly_gs_info *gs = kk_gs_info(cmd);
   enum poly_gs_shape shape = gs->shape;
   uint32_t max_indices = gs->max_indices;

   enum mesa_prim mode = kk_gs_in_prim(cmd);
   if (restart)
      mode = u_decomposed_prim(mode);

   const uint32_t wg_size[3] = {KK_POLY_WG_SIZE, 1, 1};

   struct poly_geometry_params params;
   poly_geometry_params_init(&params, mode, wg_size);

   if (gs->prefix_sum) {
      params.count_buffer_stride = gs->count_words * sizeof(uint32_t);
   } else if (gs->count_words && kk_stats_gs_counts(cmd)) {
      uint32_t size_B = gs->count_words * sizeof(uint32_t);
      struct kk_ptr counts = kk_pool_alloc(cmd, size_B, 4u);
      if (counts.cpu) {
         memset(counts.cpu, 0, size_B);
         params.count_buffer = counts.gpu;
      }
   }

   uint64_t sink = gfx->per_draw_data.sink;
   bool xfb_active = gfx->xfb.offsets != 0;
   for (uint32_t i = 0; i < POLY_MAX_VERTEX_STREAMS; i++) {
      uint64_t query = xfb_active ? gfx->xfb.queries[i] : 0;
      params.xfb_prims_generated_counter[i] = query ? query : sink;
      params.prims_generated_counter[i] =
         query ? query + sizeof(uint64_t) : sink;
      params.xfb_overflow[i] = sink;
   }
   params.xfb_any_overflow = sink;

   for (uint32_t i = 0; i < POLY_MAX_SO_BUFFERS; i++) {
      struct kk_addr_range buffer = gfx->xfb.buffers[i];
      if (xfb_active && buffer.range) {
         params.xfb_base_original[i] = buffer.addr;
         params.xfb_size[i] = buffer.range;
         params.xfb_offs_ptrs[i] =
            gfx->xfb.offsets + i * sizeof(uint32_t);
      } else {
         params.xfb_offs_ptrs[i] = sink + KK_SINK_RO_OFFSET;
      }
   }

   if (indirect) {
      /* The indirect setup kernel writes the draw and allocates from the
       * heap, including the index buffer */
      if (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED)
         gfx->gs.index = kk_heap_indices(cmd);
   } else {
      poly_geometry_params_set_draw(&params, mode, shape, max_indices,
                                    draw->grid.size.x, draw->grid.size.y);

      gfx->gs.index_count = params.draw.index_count;
      gfx->gs.instance_count = params.draw.instance_count;

      if (gs->prefix_sum) {
         params.count_buffer =
            kk_pool_alloc(cmd,
                          MAX2(params.input_primitives *
                                  params.count_buffer_stride, 4u),
                          4).gpu;
      }

      if (shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
         uint32_t size_B = gfx->gs.index_count * sizeof(uint32_t);
         params.output_index_buffer = kk_pool_alloc(cmd, size_B, 4).gpu;
         gfx->gs.index.addr = params.output_index_buffer;
         gfx->gs.index.range = size_B;
      }

      if (gs->materialize) {
         params.vertex_buffer =
            kk_pool_alloc(cmd,
                          MAX2(params.input_primitives *
                                  gs->vertex_buffer_stride, 4u),
                          4).gpu;
      }
   }

   if (shape == POLY_GS_SHAPE_STATIC_INDEXED) {
      /* Metal has no 8-bit indices and restarts 16-bit ones at 0xFFFF */
      uint16_t indices[ARRAY_SIZE(gs->topology)];
      for (uint32_t i = 0u; i < max_indices; ++i) {
         uint8_t index = gs->topology[i];
         indices[i] = index == UINT8_MAX ? UINT16_MAX : index;
      }

      uint32_t size_B = max_indices * sizeof(uint16_t);
      gfx->gs.index.addr = kk_pool_upload(cmd, indices, size_B, 4).gpu;
      gfx->gs.index.range = size_B;
   }

   return kk_pool_upload(cmd, &params, sizeof(params), 8).gpu;
}

/* Metal counts the constant factor in units of the depth format, and on
 * D32_SFLOAT the unit follows the exponent of the primitive's largest depth.
 * The unit of a forced UNORM bias is the same for every depth, so its constant
 * part is an offset to the depth range of the viewports. Clip mode clips before
 * the viewport transform, so it does not see the moved range, and shaders write
 * depth without it.
 *
 * With depth clip off, Metal clamps to the depth range of the viewport, which
 * then has to stay. The vertex stage adds the offset to the position instead
 * (msl_nir_lower_vs_depth_bias).
 */
static void
kk_flush_depth_bias(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   VkFormat format = gfx->render.depth_att.vk_format;
   float constant = 0.0f, slope = 0.0f, clamp = 0.0f, offset = 0.0f;

   if (dyn->rs.depth_bias.enable) {
      constant = dyn->rs.depth_bias.constant_factor;
      slope = dyn->rs.depth_bias.slope_factor;
      clamp = dyn->rs.depth_bias.clamp;
   }

   /* Metal does not bias points and lines */
   if (dyn->rs.depth_bias.representation ==
          VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT &&
       (format == VK_FORMAT_D32_SFLOAT ||
        format == VK_FORMAT_D32_SFLOAT_S8_UINT) &&
       u_reduced_prim(kk_rast_prim(cmd)) == MESA_PRIM_TRIANGLES) {
      /* The smallest D24 value above 0, as D3D has it. Vulkan allows any unit
       * up to 2^-23 without depthBiasExact. */
      offset = CLAMP(constant, -FLT_MAX, FLT_MAX) * (1.0f / 0xffffff);
      constant = 0.0f;

      /* The clamp applies to the sum of both parts */
      if (clamp > 0.0f || clamp < 0.0f) {
         bool positive = clamp > 0.0f;
         float rest = clamp - offset;
         if (positive ? rest > 0.0f : rest < 0.0f) {
            clamp = rest;
         } else {
            /* The constant part is past the clamp by itself. A slope that
             * leads back is added unclamped, which goes too far by what the
             * constant part exceeds the clamp at most: Metal has no clamp of
             * the other sign. */
            if (!(positive ? slope < 0.0f : slope > 0.0f)) {
               offset = clamp;
               slope = 0.0f;
            }
            clamp = 0.0f;
         }
      }
   }

   mtl_set_depth_bias(cs_get_render(cmd), constant, slope, clamp);

   if (gfx->depth_bias_offset != offset) {
      gfx->depth_bias_offset = offset;
      BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORTS);
   }
}

static void
kk_flush_dynamic_state(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_descriptor_state *desc = &gfx->descriptors;
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   mtl_render_encoder *enc = cs_get_render(cmd);

   if (IS_DIRTY(VI_BINDING_STRIDES)) {
      u_foreach_bit(ndx, dyn->vi->bindings_valid) {
         desc->root.draw.buffer_strides[ndx] = dyn->vi_binding_strides[ndx];
      }
      desc->root_dirty = true;
   }

   if (IS_DIRTY(RS_RASTERIZER_DISCARD_ENABLE)) {
      if (dyn->rs.rasterizer_discard_enable) {
         set_empty_scissor(cmd, enc);
      } else {
         /* Enforce setting the correct scissors */
         BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT);
      }
   }

   bool rast_prim_dirty =
      IS_DIRTY(IA_PRIMITIVE_TOPOLOGY) || IS_SHADER_DIRTY(TESS_CTRL) ||
      IS_SHADER_DIRTY(TESS_EVAL) || IS_SHADER_DIRTY(GEOMETRY);

   /* Before the viewports, which take a part of the bias */
   if (IS_DIRTY(RS_DEPTH_BIAS_FACTORS) || IS_DIRTY(RS_DEPTH_BIAS_ENABLE) ||
       IS_DIRTY(RS_DEPTH_CLAMP_ENABLE) || IS_DIRTY(RS_DEPTH_CLIP_ENABLE) ||
       rast_prim_dirty)
      kk_flush_depth_bias(cmd);

   if (IS_DIRTY(RS_CULL_MODE) || rast_prim_dirty) {
      /* Only disable rendering if primitive type is culled. */
      gfx->is_cull_front_and_back =
         dyn->rs.cull_mode == VK_CULL_MODE_FRONT_AND_BACK &&
         u_reduced_prim(kk_rast_prim(cmd)) == MESA_PRIM_TRIANGLES;
      if (gfx->is_cull_front_and_back) {
         set_empty_scissor(cmd, enc);
      } else {
         mtl_set_cull_mode(enc,
                           vk_front_face_to_mtl_cull_mode(dyn->rs.cull_mode));
         /* Enforce setting the correct scissors */
         BITSET_SET(dyn->dirty, MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT);
      }
   }

   /* We enable raster discard by setting scissor to size (0, 0) */
   if (!(dyn->rs.rasterizer_discard_enable || gfx->is_cull_front_and_back) &&
       (IS_DIRTY(VP_VIEWPORT_COUNT) || IS_DIRTY(VP_VIEWPORTS) ||
        IS_DIRTY(VP_SCISSOR_COUNT) || IS_DIRTY(VP_SCISSORS) ||
        IS_DIRTY(RS_DEPTH_CLAMP_ENABLE) || IS_DIRTY(RS_DEPTH_CLIP_ENABLE)))
      kk_flush_vp_state(cmd);

   struct kk_shader *raster_vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   if (raster_vs && raster_vs->info.vs.raster_data &&
       (IS_SHADER_DIRTY(VERTEX) || IS_SHADER_DIRTY(TESS_CTRL) ||
        IS_SHADER_DIRTY(TESS_EVAL) || IS_DIRTY(VP_VIEWPORT_COUNT) ||
        IS_DIRTY(VP_VIEWPORTS) || IS_DIRTY(RS_LINE_STIPPLE) ||
        IS_DIRTY(RS_CULL_MODE) || IS_DIRTY(RS_FRONT_FACE) ||
        IS_DIRTY(TS_DOMAIN_ORIGIN))) {
      /* The winding the render pipeline is given below */
      bool front_ccw = dyn->rs.front_face != VK_FRONT_FACE_CLOCKWISE;
      if (cmd->state.shaders[MESA_SHADER_TESS_EVAL]) {
         front_ccw ^= gfx->tess.info.ccw;
         front_ccw ^=
            dyn->ts.domain_origin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
      }
      struct kk_raster_data data = {
         .stipple = ((uint32_t)dyn->rs.line.stipple.factor << 16) |
                    dyn->rs.line.stipple.pattern,
         .cull_mode = dyn->rs.cull_mode,
         .front_ccw = front_ccw,
      };
      for (uint32_t i = 0; i < dyn->vp.viewport_count; i++) {
         const VkViewport *vp = &dyn->vp.viewports[i];
         float *xform = &data.viewport_xform[i * 4];
         xform[0] = vp->width * 0.5f;
         xform[1] = vp->height * 0.5f;
         xform[2] = vp->x + vp->width * 0.5f;
         xform[3] = vp->y + vp->height * 0.5f;
      }
      desc->root.draw.raster_data =
         kk_pool_upload(cmd, &data, sizeof(data), 16u).gpu;
      desc->root_dirty = true;
   }

   /* VK_POLYGON_MODE_POINT is a geometry shader the pipeline has, see
    * kk_create_polygon_point_gs */
   if (IS_DIRTY(RS_POLYGON_MODE))
      mtl_set_triangle_fill_mode(enc,
                                 dyn->rs.polygon_mode == VK_POLYGON_MODE_LINE);

   if (IS_DIRTY(VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE)) {
      desc->root.draw.clip_z_coeff =
         dyn->vp.depth_clip_negative_one_to_one ? 0.5f : 0.0f;
      desc->root_dirty = true;
   }

   if (IS_DIRTY(RS_FRONT_FACE) || IS_DIRTY(TS_DOMAIN_ORIGIN) ||
       IS_SHADER_DIRTY(TESS_CTRL) || IS_SHADER_DIRTY(TESS_EVAL)) {
      bool front_face_ccw = dyn->rs.front_face != VK_FRONT_FACE_CLOCKWISE;
      if (cmd->state.shaders[MESA_SHADER_TESS_EVAL]) {
         front_face_ccw ^= gfx->tess.info.ccw;
         front_face_ccw ^=
            dyn->ts.domain_origin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
      }
      mtl_set_front_face_winding(enc, front_face_ccw
                                         ? MTL_WINDING_COUNTER_CLOCKWISE
                                         : MTL_WINDING_CLOCKWISE);
   }

   if (IS_DIRTY(RS_DEPTH_CLAMP_ENABLE) || IS_DIRTY(RS_DEPTH_CLIP_ENABLE) ||
       IS_DIRTY(VP_VIEWPORT_COUNT) || IS_DIRTY(VP_VIEWPORTS)) {
      /* Mapping of Vulkan clamp/clip combinations to Metal:
       * - Clamp Off, Clip Off:
       *     Use Metal's clamp mode with the viewport depth range set to [0, 1],
       *     effectively disabling both clip and clamp. Emulate the viewport Z
       *     transform in the vertex shader.
       * - Clamp Off, Clip On:
       *     Exact match to Metal's clip mode.
       * - Clamp On, Clip Off:
       *     Exact match to Metal's clamp mode.
       * - Clamp On, Clip On:
       *     Use Metal's clip mode, and emulate clamp in the fragment shader.
       */
      bool clamp = dyn->rs.depth_clamp_enable;
      bool clip = vk_rasterization_state_depth_clip_enable(&dyn->rs);

      enum mtl_depth_clip_mode mode =
         clip ? MTL_DEPTH_CLIP_MODE_CLIP : MTL_DEPTH_CLIP_MODE_CLAMP;
      mtl_set_depth_clip_mode(enc, mode);

      desc->root.draw.emulate_depth_clamp = clamp && clip;
      desc->root.draw.emulate_viewport_z = !clamp && !clip;
      if (desc->root.draw.emulate_depth_clamp ||
          desc->root.draw.emulate_viewport_z) {
         /* Ensure viewport depth ranges are up to date now, since we are
          * dirtying root anyway. */
         for (uint32_t i = 0; i < dyn->vp.viewport_count; i++) {
            const VkViewport *vp = &dyn->vp.viewports[i];

            /* These are mutually exclusive. Clamp expects the actual minimum
             * and maximum values, viewport transform supports inverted depth */
            if (desc->root.draw.emulate_depth_clamp) {
               desc->root.draw.viewport_z_range[i * 2] =
                  MIN2(vp->minDepth, vp->maxDepth);
               desc->root.draw.viewport_z_range[i * 2 + 1] =
                  MAX2(vp->minDepth, vp->maxDepth);
            } else {
               /* An empty range drops z, and the depth bias with it */
               float bias = vp->minDepth == vp->maxDepth ? gfx->depth_bias_offset
                                                         : 0.0f;
               desc->root.draw.viewport_z_range[i * 2] = vp->minDepth + bias;
               desc->root.draw.viewport_z_range[i * 2 + 1] =
                  vp->maxDepth + bias;
            }
         }
      }
      for (uint32_t i = 0; i < dyn->vp.viewport_count; i++) {
         const VkViewport *vp = &dyn->vp.viewports[i];
         float range = vp->maxDepth - vp->minDepth;
         desc->root.depth_bias_offset[i] =
            clip || range == 0.0f ? 0.0f : gfx->depth_bias_offset / range;
      }
      desc->root_dirty = true;
   }

   if ((IS_DIRTY(DS_DEPTH_BOUNDS_TEST_ENABLE) ||
        IS_DIRTY(DS_DEPTH_BOUNDS_TEST_BOUNDS)) &&
       kk_gpu_supports_depth_bounds(&pdev->info)) {
      /* Metal does not expose a separate flag for enabling the depth bounds
       * test. Instead, it treats [0, 1] as disabled. */
      bool bounds_enable = dyn->ds.depth.bounds_test.enable &&
                           gfx->render.depth_att.iview != NULL;
      float bounds_min = bounds_enable ? dyn->ds.depth.bounds_test.min : 0.0f;
      float bounds_max = bounds_enable ? dyn->ds.depth.bounds_test.max : 1.0f;
      mtl_set_depth_test_bounds(enc, bounds_min, bounds_max);
   }

   if (IS_DIRTY(DS_STENCIL_REFERENCE))
      mtl_set_stencil_references(
         enc, cmd->vk.dynamic_graphics_state.ds.stencil.front.reference,
         cmd->vk.dynamic_graphics_state.ds.stencil.back.reference);

   if (IS_DIRTY(CB_BLEND_CONSTANTS)) {
      static_assert(sizeof(desc->root.draw.blend_constant) ==
                       sizeof(dyn->cb.blend_constants),
                    "common size");

      memcpy(desc->root.draw.blend_constant, dyn->cb.blend_constants,
             sizeof(dyn->cb.blend_constants));
      desc->root_dirty = true;

      /* For the attachment the render pipeline blends with alpha to
       * coverage */
      mtl_set_blend_color(enc, dyn->cb.blend_constants);
   }

   if (IS_DIRTY(VI) || IS_DIRTY(VI_BINDINGS_VALID) ||
       IS_DIRTY(VI_BINDING_STRIDES) || gfx->dirty & KK_DIRTY_VB) {
      struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
      unsigned slot = 0;
      u_foreach_bit(i, vs->info.vs.attribs_read) {
         if (dyn->vi->attributes_valid & BITFIELD_BIT(i)) {
            struct vk_vertex_attribute_state attr = dyn->vi->attributes[i];
            struct kk_addr_range vb = gfx->vb.addr_range[attr.binding];

            desc->root.draw.attrib_clamps[slot] = kk_calculate_vbo_clamp(
               vb.addr, 0, vk_format_to_pipe_format(attr.format), vb.range,
               dyn->vi_binding_strides[attr.binding], attr.offset,
               &desc->root.draw.attrib_base[slot]);
            desc->root.draw.buffer_strides[attr.binding] =
               dyn->vi_binding_strides[attr.binding];
         }
         slot++;
      }
      desc->root_dirty = true;
   }

   if (desc->root_dirty)
      kk_upload_descriptor_root(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);

   if (desc->root.addr) {
      kk_cmd_bind_root_to_argument_table(cmd, desc->root.addr);
   }

   if (gfx->dirty & KK_DIRTY_OCCLUSION) {
      mtl_set_visibility_result_mode(enc, gfx->occlusion.mode,
                                     gfx->occlusion.index * sizeof(uint64_t));
   }
}

static void
kk_flush_gfx_state(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_descriptor_state *desc = &gfx->descriptors;

   kk_flush_render_pass(cmd);
   kk_flush_pipeline(cmd);

   if (desc->push_dirty)
      kk_cmd_buffer_flush_push_descriptors(cmd, desc);

   kk_flush_dynamic_state(cmd);

   cmd->state.dirty_shaders = 0u;
   cmd->state.gfx.dirty = 0u;
   vk_dynamic_graphics_state_clear_dirty(&cmd->vk.dynamic_graphics_state);
}
#undef IS_SHADER_DIRTY
#undef IS_DIRTY

/* Returns true if the draw was successfully converted. */
static bool
kk_convert_to_indirect_draw(struct kk_cmd_buffer *cmd,
                            struct kk_draw_command *data)
{
   if (data->indirect)
      return true;

   uint32_t draw_stride = data->indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                        : sizeof(VkDrawIndirectCommand);
   struct kk_ptr indirect_draw =
      kk_pool_upload(cmd, &data->draws[0], data->draw_count * draw_stride, 4u);

   if (unlikely(!indirect_draw.gpu))
      return false;

   data->indirect_command.addr = indirect_draw.gpu;
   data->indirect_command.stride = draw_stride;
   data->indirect = true;

   return true;
}

/* Returns true if the call succeeds. */
static bool
kk_predicate_draws(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   assert(data->predicate_count);

   if (unlikely(!kk_convert_to_indirect_draw(cmd, data)))
      return false;

   assert((data->indirect_command.stride % sizeof(uint32_t)) == 0 &&
          "stride is not aligned");

   uint32_t out_stride = data->indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                       : sizeof(VkDrawIndirectCommand);
   struct kk_ptr patched =
      kk_pool_alloc(cmd, out_stride * data->draw_count, 4u);
   if (unlikely(!patched.gpu))
      return false;

   uint64_t in_addr = data->indirect_command.addr;
   uint32_t out_stride_el = out_stride / sizeof(uint32_t);
   uint32_t in_stride_el = data->indirect_command.stride / sizeof(uint32_t);

   /* TODO_KOSMICKRISP: This can be accomplished more efficiently using device
    * generated commands, constructing an indirect command buffer on the GPU
    * which only contains the commands to run if the condition is true. For the
    * time being, we apply predicates by zeroing out disabled indirect data */
   struct kk_grid grid = kk_grid_1d(data->draw_count);
   for (uint32_t i = 0; i < data->predicate_count; i++) {
      uint64_t addr = data->predicate_addr[i];
      switch (data->predicate_op[i]) {
      case KK_PREDICATE_GT_DRAW_ID:
         libkk_predicate_indirect_gt_draw_id(cmd, grid, true, patched.gpu,
                                             in_addr, addr, out_stride_el,
                                             in_stride_el);
         break;
      case KK_PREDICATE_EQ_ZERO:
         libkk_predicate_indirect_eq_zero(cmd, grid, true, patched.gpu, in_addr,
                                          addr, out_stride_el, in_stride_el);
         break;
      case KK_PREDICATE_NEQ_ZERO:
         libkk_predicate_indirect_neq_zero(cmd, grid, true, patched.gpu,
                                           in_addr, addr, out_stride_el,
                                           in_stride_el);
         break;
      default:
         UNREACHABLE("Unsupported indirect draw predicate");
      }

      if (i == 0) {
         /* Further predicates will operate on previous patched data */
         in_addr = patched.gpu;
         in_stride_el = out_stride_el;
      }

      /* Make the indirect commands visible for future compute work.
       * There will be a future barrier that makes it visible for the vertex
       * stage. */
      mtl_barrier_after_encoder_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_DEVICE);
   }

   data->indirect_command.addr = patched.gpu;
   data->indirect_command.stride = out_stride;
   data->predicate_count = 0;

   return true;
}

/* Points the draw at the 32-bit heap indices an unroll kernel wrote */
static void
kk_set_unrolled_draw(struct kk_cmd_buffer *cmd, struct kk_draw_command *data,
                     enum mesa_prim prim, uint64_t out_draws)
{
   data->prim = prim;
   data->index_buffer = kk_heap_indices(cmd);
   data->restart_index = UINT32_MAX;
   data->index_buffer_el_size_B = 4u;
   data->indirect = true;
   data->indexed = true;
   data->restart = false;
   data->flatshade_first = true;
   data->indirect_command.addr = out_draws;
   data->indirect_command.stride = sizeof(VkDrawIndexedIndirectCommand);
}

/* Unrolling will always be done through indirect rendering, so if this is
 * called from non-indirect calls, we will fake it. */
static bool
kk_unroll_geometry(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   if (unlikely(!kk_convert_to_indirect_draw(cmd, data)))
      return false;

   assert((data->indirect_command.stride % sizeof(uint32_t)) == 0 &&
          "stride is not aligned");

   struct kk_ptr out_draws = kk_pool_alloc(
      cmd, data->draw_count * sizeof(VkDrawIndexedIndirectCommand), 4u);
   if (unlikely(!out_draws.gpu))
      return false;

   struct kk_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   bool flat_varyings = fs && fs->info.fs.uses_flat_varyings;

   struct libkk_unroll_geometry_args info = {
      .index_buffer = data->index_buffer.addr,
      .heap = kk_heap(cmd),
      .in_draw = data->indirect_command.addr,
      .out_draw = out_draws.gpu,
      .in_draw_stride_el = data->indirect_command.stride / sizeof(uint32_t),
      /* Handle primitive restart disable by forcing index to UINT32_MAX */
      .restart_index = !data->restart ? UINT32_MAX : data->restart_index,
      .index_buffer_size_el =
         data->indexed ? data->index_buffer.range / data->index_buffer_el_size_B
                       : 0u,
      .in_el_size_B = data->index_buffer_el_size_B,
      .out_el_size_B = 4u,
      .flatshade_first = data->flatshade_first || !flat_varyings,
      .mode = data->prim,
   };

   libkk_unroll_geometry_struct(cmd, kk_grid_1d(1024 * data->draw_count), true,
                                info);

   kk_set_unrolled_draw(cmd, data, u_decomposed_prim(data->prim),
                        out_draws.gpu);

   /* Intra-encoder barrier in case there's more pre-draw compute work after
    * this. */
   if (!cmd->metal.pre_render_active || mesa_prim_has_adjacency(data->prim)) {
      mtl_barrier_after_encoder_stages(cs_get_compute(cmd), MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   return true;
}

/* Metal has no adjacency topologies, so draws without a GS draw the lines or
 * triangles they rasterize instead. */
static bool
kk_unroll_adjacency(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   if (unlikely(!kk_convert_to_indirect_draw(cmd, data)))
      return false;

   struct kk_ptr out_draws = kk_pool_alloc(
      cmd, data->draw_count * sizeof(VkDrawIndexedIndirectCommand), 4u);
   if (unlikely(!out_draws.gpu))
      return false;

   struct kk_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   bool flat_varyings = fs && fs->info.fs.uses_flat_varyings;

   struct libkk_unroll_adjacency_args info = {
      .index_buffer = data->index_buffer.addr,
      .heap = kk_heap(cmd),
      .in_draw = data->indirect_command.addr,
      .out_draw = out_draws.gpu,
      .in_draw_stride_el = data->indirect_command.stride / sizeof(uint32_t),
      .index_buffer_size_el =
         data->indexed ? data->index_buffer.range / data->index_buffer_el_size_B
                       : 0u,
      .in_el_size_B = data->index_buffer_el_size_B,
      /* As in kk_unroll_geometry, the vertices are reordered for a last
       * provoking vertex only for flat inputs, which keeps the first vertex
       * of each line its start for line stipple */
      .flatshade_first = data->flatshade_first || !flat_varyings,
      .mode = data->prim,
   };

   libkk_unroll_adjacency_struct(cmd, kk_grid_1d(1024 * data->draw_count), true,
                                 info);

   kk_set_unrolled_draw(cmd, data, u_reduced_prim(data->prim), out_draws.gpu);

   /* Intra-encoder barrier in case there's more pre-draw compute work after
    * this. */
   if (!cmd->metal.pre_render_active) {
      mtl_barrier_after_encoder_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   return true;
}

static enum mtl_primitive_type
mesa_prim_to_mtl_primitive_type(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return MTL_PRIMITIVE_TYPE_POINT;
   case MESA_PRIM_LINES:
      return MTL_PRIMITIVE_TYPE_LINE;
   case MESA_PRIM_LINE_STRIP:
      return MTL_PRIMITIVE_TYPE_LINE_STRIP;
   case MESA_PRIM_TRIANGLES:
      return MTL_PRIMITIVE_TYPE_TRIANGLE;
   case MESA_PRIM_TRIANGLE_STRIP:
      return MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP;
   default:
      UNREACHABLE("Unsupported primitive type");
   }
}

static uint32_t
build_per_draw_upload_mask(struct kk_cmd_buffer *cmd)
{
   uint32_t mask = 0;

   struct kk_shader *vertex = cmd->state.shaders[MESA_SHADER_VERTEX];
   if (vertex && vertex->info.uses_per_draw_data) {
      mask |= BITFIELD_BIT(MESA_SHADER_VERTEX);
   }

   /* Tessellation will always require per draw data to be submitted. */
   struct kk_shader *tese = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   if (tese) {
      mask |= BITFIELD_BIT(MESA_SHADER_TESS_EVAL);
   }

   /* So does a GS */
   if (kk_gs_info(cmd)) {
      mask |= BITFIELD_BIT(MESA_SHADER_GEOMETRY);
   }

   struct kk_shader *fragment = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   if ((fragment && fragment->info.uses_per_draw_data) ||
       kk_stats_fs_counter(cmd)) {
      mask |= BITFIELD_BIT(MESA_SHADER_FRAGMENT);
   }

   return mask;
}

static struct kk_addr_range
kk_sanitize_index_range(struct kk_cmd_buffer *cmd, struct kk_addr_range range)
{
   /* Metal does not support an index buffer address or size of 0. Cache a pool
    * allocation of the maximum index size, filled with 0, and use it to handle
    * these cases. Robustness will handle over-reads.
    *
    * Note that we only need to do this at draw dispatch as our other draw logic
    * for unrolling, tessellation, etc. will properly handle these cases. */
   if (range.addr == 0u || range.range == 0u) {
      struct kk_graphics_state *gfx = &cmd->state.gfx;

      if (!gfx->index.null_addr) {
         struct kk_ptr null_alloc =
            kk_pool_alloc(cmd, sizeof(uint32_t), sizeof(uint32_t));
         *(uint32_t *)null_alloc.cpu = 0u;

         gfx->index.null_addr = null_alloc.gpu;
      }

      range.addr = gfx->index.null_addr;
      range.range = sizeof(uint32_t);
   }

   /* KK_WORKAROUND_12: macOS 26 requires addr + range to be 4 byte aligned due
    * to a known bug where Metal drops the last index if addr + range is not 4
    * byte aligned. The extra bytes will not be read. The issue is not present
    * in macOS 27.
    */
   struct kk_physical_device *pdev =
      kk_device_physical(kk_cmd_buffer_device(cmd));
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(12)))
      range.range = align64(range.addr + range.range, 4u) - range.addr;

   return range;
}

static void
kk_dispatch_draw(struct kk_cmd_buffer *cmd, struct kk_draw_data data)
{
   mtl_render_encoder *enc = cs_get_render(cmd);

   /* The render pipeline may be missing, and the command buffer is invalid */
   if (vk_command_buffer_has_error(&cmd->vk))
      return;

   if (kk_grid_is_indirect(data.grid)) {
      if (data.index.el_size_B) {
         struct kk_addr_range index_range =
            kk_sanitize_index_range(cmd, data.index.gpu);
         mtl_draw_indexed_primitives_indirect(
            enc, data.primitive_type,
            index_size_in_bytes_to_mtl_index_type(data.index.el_size_B),
            index_range.addr, index_range.range, data.grid.addr);
      } else {
         mtl_draw_primitives_indirect(enc, data.primitive_type, data.grid.addr);
      }
   } else {
      if (data.index.el_size_B) {
         struct kk_addr_range index_range =
            kk_sanitize_index_range(cmd, data.index.gpu);
         mtl_draw_indexed_primitives(
            enc, data.primitive_type, data.grid.size.x,
            index_size_in_bytes_to_mtl_index_type(data.index.el_size_B),
            index_range.addr, index_range.range, data.grid.size.y,
            data.vertex_offset, data.grid.size.z);
      } else {
         /* Avoid Metal validation error. Empty draws from tessellation will
          * have values set to 0. */
         if (data.grid.size.x != 0 && data.grid.size.y != 0)
            mtl_draw_primitives(enc, data.primitive_type, data.vertex_offset,
                                data.grid.size.x, data.grid.size.y,
                                data.grid.size.z);
      }
   }
}

static bool
requires_unroll_index_promotion(const struct kk_draw_command *data)
{
   if (!data->indexed)
      return false;

   /* uint8_t indices must be promoted since they are not natively supported. */
   if (data->index_buffer_el_size_B == sizeof(uint8_t))
      return true;

   /* For primitive types that support primitive restart, if restart is disabled
    * and the index size is less than uint32_t, we need to make sure to perform
    * unrolling as it automatically promotes the type to uint32_t, preventing
    * valid indices from being treated as restarts. For uint32_t indices with
    * restart disabled, we realistically will never have enough vertices for the
    * restart index to be valid anyway. */
   switch (data->prim) {
   case MESA_PRIM_LINE_STRIP:
   case MESA_PRIM_TRIANGLE_STRIP:
   case MESA_PRIM_TRIANGLE_FAN:
      return (!data->restart &&
              data->index_buffer_el_size_B < sizeof(uint32_t));
   default:
      return false;
   }
}

static bool
requires_unroll_robustness(struct kk_cmd_buffer *cmd,
                           const struct kk_draw_command *data)
{
   /* No need for robustness if the draw does not use an index buffer */
   if (!data->indexed)
      return false;

   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   /* KK_WORKAROUND_12, KK_WORKAROUND_13 */
   bool workaround_12 =
      !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(12));
   bool workaround_13 =
      !(pdev->settings.disabled_workarounds & BITFIELD64_BIT(13));

   /* Do nothing if both workarounds are disabled */
   if (!workaround_12 && !workaround_13)
      return false;

   /* KK_WORKAROUND_12: Need to handle null descriptor case here as we can't
    * rely on hardware robustness */
   if (workaround_12 &&
       (data->index_buffer.addr == 0u || data->index_buffer.range == 0u))
      return true;

   /* No need to handle robustness if not enabled
    * TODO_KOSMICKRISP: Narrow pipeline robustness to vertex input only */
   if (!dev->vk.enabled_features.robustBufferAccess2 &&
       !dev->vk.enabled_features.pipelineRobustness)
      return false;

   /* Only need to handle case where index buffer is not aligned to 4 bytes.
    * KK_WORKAROUND_12: Need to handle all alignments. */
   if (!workaround_12 && (data->index_buffer.addr & 3u) == 0u &&
       (data->index_buffer.range & 3u) == 0u)
      return false;

   /* We can't tell if the draw over-reads up-front with indirect draws, so we
    * always have to handle it */
   if (data->indirect)
      return true;

   /* For direct draws, we can check now if any over-read the index buffer */
   for (uint32_t i = 0; i < data->draw_count; i++) {
      const VkDrawIndexedIndirectCommand *draw = &data->indexed_draws[i];
      if ((draw->firstIndex + draw->indexCount) * data->index_buffer_el_size_B >
          data->index_buffer.range)
         return true;
   }

   return false;
}

static bool
requires_unroll_restart(struct kk_cmd_buffer *cmd,
                        const struct kk_draw_command *data)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   if (!data->restart || !data->indexed)
      return false;

   /* The adjacency rewrite reads restart-free input */
   if (mesa_prim_has_adjacency(data->prim))
      return true;

   switch (data->prim) {
   case MESA_PRIM_POINTS:
   case MESA_PRIM_LINES:
   case MESA_PRIM_TRIANGLES:
      /* Unroll list restart only if the user requests it, to avoid associated
       * cost otherwise. Some applications unintentionally leave the primitive
       * restart flag enabled while using list primitives without any restarts,
       * and in these cases we can avoid the cost of unroll, even though they
       * are technically against spec. */
      return dev->vk.enabled_features.primitiveTopologyListRestart;
   default:
      break;
   }

   /* For topologies that natively support restart, unroll if unusual primitive
    * restart index is set by user */
   uint32_t default_idx = BITFIELD_RANGE(0, data->index_buffer_el_size_B * 8);
   return data->restart_index != default_idx;
}

static bool
requires_unroll_flatshade(struct kk_cmd_buffer *cmd,
                          struct kk_draw_command *data)
{
   struct kk_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];

   /* If the last vertex is provoking and the fragment shader uses flat inputs,
    * we need to unroll to correct the vertex order */
   return !data->flatshade_first && fs && fs->info.fs.uses_flat_varyings;
}

static bool
kk_draw_uses_provoking_ids(struct kk_cmd_buffer *cmd,
                           struct kk_draw_command *data)
{
   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   return vs && vs->info.vs.provoking_ids &&
          !mesa_prim_has_adjacency(data->prim) &&
          requires_unroll_flatshade(cmd, data);
}

static bool
kk_unroll_provoking(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   if (unlikely(!kk_convert_to_indirect_draw(cmd, data)))
      return false;

   const uint32_t out_stride_B = 5u * sizeof(uint32_t);
   struct kk_ptr out_draws =
      kk_pool_alloc(cmd, data->draw_count * out_stride_B, 4u);
   if (unlikely(!out_draws.gpu))
      return false;

   libkk_unroll_provoking(
      cmd, kk_grid_1d(1024 * data->draw_count), true, data->index_buffer.addr,
      kk_heap(cmd), data->indirect_command.addr, out_draws.gpu,
      data->indirect_command.stride / sizeof(uint32_t),
      !data->restart ? UINT32_MAX : data->restart_index,
      data->indexed ? data->index_buffer.range / data->index_buffer_el_size_B
                    : 0u,
      data->indexed ? data->index_buffer_el_size_B : 0u, data->prim);

   data->prim = u_decomposed_prim(data->prim);
   data->index_buffer = (struct kk_addr_range){0};
   data->restart_index = UINT32_MAX;
   data->index_buffer_el_size_B = 0u;
   data->indirect = true;
   data->indexed = false;
   data->restart = false;
   data->flatshade_first = true;
   data->unrolled = true;
   data->provoking_ids = true;
   data->indirect_command.addr = out_draws.gpu;
   data->indirect_command.stride = out_stride_B;

   /* Intra-encoder barrier in case there's more pre-draw compute work after
    * this. */
   if (!cmd->metal.pre_render_active) {
      mtl_barrier_after_encoder_stages(cmd->metal.compute, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }
   return true;
}

static bool
requires_unroll(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   if (data->unrolled)
      return false;

   /* No need to unroll for tessellation. Robustness is handled by tessellator,
    * restart is not supported for patch lists, and flat-shading does not have a
    * well-defined vertex used when tessellating. A GS reads any index size and
    * topology through poly's bounds-checked input assembly, and
    * kk_draw_without_restart unrolls restart before it runs. */
   bool tess = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   bool geom = kk_gs_info(cmd);
   if (tess || geom)
      return false;

   /* Metal does not support triangle fans */
   if (data->prim == MESA_PRIM_TRIANGLE_FAN)
      return true;

   /* Check for remaining unroll conditions */
   return requires_unroll_index_promotion(data) ||
          requires_unroll_robustness(cmd, data) ||
          requires_unroll_restart(cmd, data) ||
          requires_unroll_flatshade(cmd, data);
}

static uint64_t
upload_base_vertex(struct kk_cmd_buffer *cmd, const struct kk_draw_data *data)
{
   if (data->provoking_ids)
      return data->grid.addr + 4u * sizeof(uint32_t);

   if (kk_grid_is_indirect(data->grid)) {
      uint64_t first_vertex_offset =
         data->index.el_size_B
            ? offsetof(VkDrawIndexedIndirectCommand, vertexOffset)
            : offsetof(VkDrawIndirectCommand, firstVertex);
      return data->grid.addr + first_vertex_offset;
   } else {
      return kk_pool_upload(cmd, &data->vertex_offset,
                            sizeof(data->vertex_offset), 4u)
         .gpu;
   }
}

static uint64_t
upload_base_instance(struct kk_cmd_buffer *cmd, const struct kk_draw_data *data)
{
   if (kk_grid_is_indirect(data->grid)) {
      uint64_t base_instance_offset =
         data->index.el_size_B
            ? offsetof(VkDrawIndexedIndirectCommand, firstInstance)
            : offsetof(VkDrawIndirectCommand, firstInstance);
      return data->grid.addr + base_instance_offset;
   } else {
      return kk_pool_upload(cmd, &data->grid.size.z, sizeof(data->grid.size.z),
                            4u)
         .gpu;
   }
}

/* Prepares emulation data for stages like tessellation. It also upload system
 * values not present in Metal such as drawID. gs_restart is set when a GS draw
 * unrolls primitive restart. */
static void
kk_upload_per_draw_data(struct kk_cmd_buffer *cmd, uint32_t upload_mask,
                        uint32_t draw_id, const struct kk_draw_data *draw,
                        bool gs_restart)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   gfx->per_draw_data.draw_id = draw_id;
   gfx->per_draw_data.fs_invocations = kk_stats_fs_counter(cmd);
   gfx->per_draw_data.provoking_ids = draw->provoking_ids ? kk_heap(cmd) : 0u;
   if (draw->provoking_ids)
      gfx->per_draw_data.base_vertex_addr = upload_base_vertex(cmd, draw);

   /* Prepare emulation data for tessellation and GS. */
   bool tess = upload_mask & BITFIELD_BIT(MESA_SHADER_TESS_EVAL);
   bool geom = upload_mask & BITFIELD_BIT(MESA_SHADER_GEOMETRY);
   if (tess || geom) {
      struct kk_ptr sink = kk_pool_alloc(cmd, KK_SINK_SIZE, 16);
      if (sink.cpu)
         memset(sink.cpu, 0, KK_SINK_SIZE);
      gfx->per_draw_data.sink = sink.gpu;
      gfx->per_draw_data.index_size = draw->index.el_size_B;
      gfx->per_draw_data.base_vertex_addr = upload_base_vertex(cmd, draw);
      gfx->per_draw_data.base_instance_addr = upload_base_instance(cmd, draw);
      gfx->per_draw_data.vertex_params = kk_upload_vertex_params(cmd, draw);
   }

   if (tess) {
      struct kk_ptr tess_args =
         kk_pool_alloc(cmd, sizeof(struct poly_tess_params), 4);
      gfx->per_draw_data.tess_params = tess_args.gpu;
      if (tess_args.gpu) {
         kk_upload_tess_params(cmd, tess_args.cpu, draw);
      }
   }

   if (geom) {
      gfx->per_draw_data.geometry_params =
         kk_upload_geometry_params(cmd, draw, gs_restart);

      const struct vk_dynamic_graphics_state *dyn =
         &cmd->vk.dynamic_graphics_state;
      gfx->per_draw_data.provoking_last =
         dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
      gfx->per_draw_data.rasterization_stream = dyn->rs.rasterization_stream;
   }

   struct kk_ptr shader_data_gpu =
      kk_pool_upload(cmd, &gfx->per_draw_data, sizeof(gfx->per_draw_data), 8u);
   if (unlikely(!shader_data_gpu.gpu))
      return;

   mtl_set_address(cmd->argument_table, shader_data_gpu.gpu, 2u);
}

static void
kk_dispatch_compute(mtl_compute_encoder *enc, struct kk_grid grid,
                    struct mtl_size local_size)
{
   if (grid.mode == KK_GRID_DIRECT)
      mtl_dispatch_threads(enc, grid.size, local_size);
   else
      mtl_dispatch_threadgroups_with_indirect_buffer(enc, grid.addr,
                                                     local_size);
}

static struct kk_draw_data
kk_launch_tess(struct kk_cmd_buffer *cmd, struct kk_draw_data draw)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_grid grid_vs, grid_tcs, grid_tess;

   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   struct kk_shader *tcs = cmd->state.shaders[MESA_SHADER_TESS_CTRL];

   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   uint32_t input_patch_size = dyn->ts.patch_control_points;
   uint64_t state = gfx->per_draw_data.tess_params;
   struct kk_tess_info info = gfx->tess.info;

   mtl_compute_encoder *enc = cs_get_compute(cmd);

   /* Setup grids */
   if (kk_grid_is_indirect(draw.grid)) {
      struct libkk_tess_setup_indirect_args args = {
         .p = state,
         .grids = gfx->tess.indirect_ptr.gpu,
         .indirect = draw.grid.addr,
         .vp = gfx->per_draw_data.vertex_params,
         .vertex_outputs = vs->info.outputs_written,
         .tcs_statistic = 0,
         .vs_wg_size = KK_POLY_WG_SIZE,
      };

      if (draw.index.el_size_B) {
         args.in_index_buffer = draw.index.gpu.addr;
         args.in_index_size_B = draw.index.el_size_B;
         args.in_index_buffer_range_el =
            draw.index.gpu.range / args.in_index_size_B;
      }

      libkk_tess_setup_indirect_struct(cmd, kk_grid_1d(1), true, args);
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      uint64_t grids = gfx->tess.indirect_ptr.gpu;
      grid_vs = kk_grid_indirect(grids);
      grid_tcs = kk_grid_indirect(grids + 6u * sizeof(uint32_t));
      grid_tess = kk_grid_indirect(grids + 12u * sizeof(uint32_t));
   } else {
      uint32_t patches = draw.grid.size.x / input_patch_size;
      grid_vs = grid_tcs = kk_grid_2d(draw.grid.size.x, draw.grid.size.y);

      grid_tcs.size.x = patches * tcs->info.tess.tcs_output_patch_size;
      grid_tess = kk_grid_1d(patches * draw.grid.size.y);
   }

   /* First launch the VS and TCS */
   {
      mtl_compute_pipeline_state *pipeline = vs->pipeline.gfx.pre_render[0];
      struct mtl_size local_size = {KK_POLY_WG_SIZE, 1, 1};
      mtl_compute_set_pipeline_state(enc, pipeline);
      kk_dispatch_compute(enc, grid_vs, local_size);
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }
   {
      mtl_compute_pipeline_state *pipeline = vs->pipeline.gfx.pre_render[1];
      struct mtl_size local_size = {tcs->info.tess.tcs_output_patch_size, 1, 1};
      /* Avoid Metal validation error by trying to launch empty compute. Return
       * empty data. We set restart to true to avoid unroll. */
      if (grid_tcs.mode == KK_GRID_DIRECT && grid_tcs.size.x == 0u)
         return (struct kk_draw_data){.grid = kk_grid_1d(0u)};

      mtl_compute_set_pipeline_state(enc, pipeline);
      kk_dispatch_compute(enc, grid_tcs, local_size);
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   /* First generate counts, then prefix sum them, and then tessellate. */
   libkk_tessellate(cmd, grid_tess, true, info.mode, POLY_TESS_MODE_COUNT,
                    state);
   mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   libkk_prefix_sum_tess(cmd, kk_grid_1d(1024u), true, state);
   mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   libkk_tessellate(cmd, grid_tess, true, info.mode, POLY_TESS_MODE_WITH_COUNTS,
                    state);

   struct kk_stats_state *stats = &cmd->state.stats;
   bool clip = !kk_stats_real_gs(cmd);
   uint64_t c_invocations = clip ? stats->addr[KK_STAT_C_INVOCATIONS] : 0u;
   uint64_t c_primitives = clip ? stats->addr[KK_STAT_C_PRIMITIVES] : 0u;
   if (gfx->tess.statistic || c_invocations || c_primitives) {
      uint32_t verts_per_prim = mesa_vertices_per_prim(gfx->tess.prim);
      /* After the tessellator's draw and the statistics added before */
      kk_cmd_barrier(cmd, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH);
      libkk_tess_stats(cmd, kk_grid_1d(1), true, gfx->tess.out_draws_addr,
                       gfx->tess.statistic, verts_per_prim,
                       stats->addr[KK_STAT_TES_INVOCATIONS], c_invocations,
                       c_primitives);
   }

   draw.grid = kk_grid_indirect(gfx->tess.out_draws_addr);

   draw.index.gpu = kk_heap_indices(cmd);
   draw.index.el_size_B = 4u;
   draw.primitive_type = mesa_prim_to_mtl_primitive_type(gfx->tess.prim);
   return draw;
}

/* A GS assembles its input in software, which cannot follow restarts, so the
 * draw is unrolled to lists first. */
static struct kk_draw_data
kk_draw_without_restart(struct kk_cmd_buffer *cmd,
                        const struct kk_draw_command *data,
                        struct kk_draw_data draw)
{
   assert(kk_grid_is_indirect(draw.grid));

   struct kk_ptr out_draw =
      kk_pool_alloc(cmd, sizeof(VkDrawIndexedIndirectCommand), 4u);

   struct libkk_unroll_restart_args args = {
      .index_buffer = draw.index.gpu.addr,
      .heap = kk_heap(cmd),
      .in_draw = draw.grid.addr,
      .out_draw = out_draw.gpu,
      .restart_index = data->restart_index,
      .index_buffer_size_el = draw.index.gpu.range / draw.index.el_size_B,
      .index_size_B = draw.index.el_size_B,
      .flatshade_first = data->flatshade_first,
      .mode = data->prim,
   };
   libkk_unroll_restart_struct(cmd, kk_grid_1d(1024u), true, args);

   draw.grid = kk_grid_indirect(out_draw.gpu);
   draw.index.gpu = kk_heap_indices(cmd);
   return draw;
}

/* Runs the stage feeding the GS and the GS compute pass, returning the draw
 * that rasterizes its output. */
static struct kk_draw_data
kk_launch_gs_prerast(struct kk_cmd_buffer *cmd,
                     const struct kk_draw_command *data,
                     struct kk_draw_data draw, bool restart)
{
   struct kk_physical_device *pdev =
      kk_device_physical(kk_cmd_buffer_device(cmd));
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   struct kk_shader *tes = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   const struct poly_gs_info *gs = kk_gs_info(cmd);
   uint64_t vertex_params = gfx->per_draw_data.vertex_params;
   uint64_t geometry_params = gfx->per_draw_data.geometry_params;
   enum poly_gs_shape shape = gs->shape;
   struct kk_grid grid_vs, grid_gs;

   enum mesa_prim mode = kk_gs_in_prim(cmd);

   mtl_compute_encoder *enc = cs_get_compute(cmd);

   if (restart) {
      if (!data->unrolled)
         draw = kk_draw_without_restart(cmd, data, draw);
      mode = u_decomposed_prim(mode);

      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   if (kk_grid_is_indirect(draw.grid)) {
      struct libkk_gs_setup_indirect_args args = {
         .index_buffer = draw.index.gpu.addr,
         .draw = draw.grid.addr,
         .vp = vertex_params,
         .p = geometry_params,
         .heap = kk_heap(cmd),
         .vs_outputs = (tes ? tes : vs)->info.outputs_written,
         .prim = mode,
         .max_indices = gs->max_indices,
         .shape = shape,
         .prefix_sum = gs->prefix_sum,
         .vertex_buffer_stride =
            gs->materialize ? gs->vertex_buffer_stride : 0,
      };

      if (draw.index.el_size_B) {
         args.index_size_B = draw.index.el_size_B;
         args.index_buffer_range_el =
            draw.index.gpu.range / draw.index.el_size_B;
      }

      libkk_gs_setup_indirect_struct(cmd, kk_grid_1d(1u), true, args);

      grid_vs = kk_grid_indirect(
         vertex_params + offsetof(struct poly_vertex_params, groups));
      grid_gs = kk_grid_indirect(
         geometry_params + offsetof(struct poly_geometry_params, groups));
   } else {
      grid_vs = grid_gs = kk_grid_2d(draw.grid.size.x, draw.grid.size.y);
      grid_gs.size.x = u_decomposed_prims_for_vertices(mode, draw.grid.size.x);

      /* Avoid Metal validation errors from empty dispatches and draws */
      if (grid_gs.size.x == 0u)
         return (struct kk_draw_data){.grid = kk_grid_1d(0u)};
   }

   /* The stage feeding the GS and its compute pass are the last two pre-render
    * pipelines */
   uint32_t pre_render_count = vs->pipeline.gfx.pre_render_count;
   struct mtl_size local_size = {KK_POLY_WG_SIZE, 1, 1};

   /* KK_WORKAROUND_19 */
   if (!(pdev->settings.disabled_workarounds & BITFIELD64_BIT(19)))
      mtl_set_threadgroup_memory_length(enc, 16u, 0u);

   mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   mtl_compute_set_pipeline_state(
      enc, vs->pipeline.gfx.pre_render[pre_render_count - 2u]);
   kk_dispatch_compute(enc, grid_vs, local_size);

   bool stats_counts = kk_stats_gs_counts(cmd);
   if (gs->materialize) {
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      mtl_compute_set_pipeline_state(
         enc, vs->pipeline.gfx.pre_render[pre_render_count - 1u]);
      kk_dispatch_compute(enc, grid_gs, local_size);
   } else if (gs->prefix_sum || (gs->count_words && stats_counts)) {
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      mtl_compute_set_pipeline_state(enc, vs->pipeline.gfx.gs_count);
      kk_dispatch_compute(enc, grid_gs, local_size);
   }

   if (gs->prefix_sum) {
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      libkk_prefix_sum_geom(cmd, kk_grid_1d(1024u * gs->count_words), true,
                            geometry_params);
   }

   if (gs->xfb) {
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      mtl_compute_set_pipeline_state(enc, vs->pipeline.gfx.gs_pre);
      kk_dispatch_compute(enc, kk_grid_1d(1u), (struct mtl_size){1, 1, 1});
   }

   if (!gs->materialize) {
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      mtl_compute_set_pipeline_state(
         enc, vs->pipeline.gfx.pre_render[pre_render_count - 1u]);
      kk_dispatch_compute(enc, grid_gs, local_size);
   }

   struct kk_stats_state *stats = &cmd->state.stats;
   if (!kk_gs_is_passthrough(cmd) &&
       (stats->addr[KK_STAT_GS_INVOCATIONS] || stats_counts)) {
      const struct vk_dynamic_graphics_state *dyn =
         &cmd->vk.dynamic_graphics_state;
      /* After the geometry shader's counts and the statistics added before */
      kk_cmd_barrier(cmd, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH);
      libkk_gs_stats(cmd, kk_grid_1d(1), true, geometry_params,
                     gs->invocations, gs->count_words, gs->prefix_sum,
                     dyn->rs.rasterization_stream, gs->static_count[0],
                     gs->static_count[1], gs->static_count[2],
                     gs->static_count[3], gs->count_index[0],
                     gs->count_index[1], gs->count_index[2],
                     gs->count_index[3], stats->addr[KK_STAT_GS_INVOCATIONS],
                     stats->addr[KK_STAT_GS_PRIMITIVES],
                     stats->addr[KK_STAT_C_INVOCATIONS],
                     stats->addr[KK_STAT_C_PRIMITIVES]);
   }

   struct kk_draw_data rast = {
      .primitive_type = mesa_prim_to_mtl_primitive_type(gs->mode),
   };

   if (poly_gs_indexed(shape)) {
      rast.index.gpu = gfx->gs.index;
      rast.index.el_size_B = shape == POLY_GS_SHAPE_DYNAMIC_INDEXED
                                ? sizeof(uint32_t)
                                : sizeof(uint16_t);
   }

   if (kk_grid_is_indirect(draw.grid)) {
      rast.grid = kk_grid_indirect(geometry_params +
                                   offsetof(struct poly_geometry_params, draw));
   } else {
      rast.grid = kk_grid_3d(gfx->gs.index_count, gfx->gs.instance_count, 0u);
   }

   return rast;
}

/* Get modifiable per draw data. */
static struct kk_draw_data
build_draw_data(struct kk_cmd_buffer *cmd, struct kk_draw_command *data,
                uint32_t draw_id)
{
   /* Emulated stages rasterize a primitive of their own */
   bool emulated = cmd->state.shaders[MESA_SHADER_TESS_EVAL] ||
                   kk_gs_info(cmd);
   struct kk_draw_data draw = {
      .index.gpu = data->index_buffer,
      .index.el_size_B = data->index_buffer_el_size_B,
      .primitive_type =
         emulated ? 0u : mesa_prim_to_mtl_primitive_type(data->prim),
      .provoking_ids = data->provoking_ids,
   };

   if (data->indirect) {
      uint64_t addr =
         data->indirect_command.addr + draw_id * data->indirect_command.stride;
      draw.grid = kk_grid_indirect(addr);
   } else if (data->indexed) {
      VkDrawIndexedIndirectCommand draw_cmd = data->indexed_draws[draw_id];
      draw.grid = kk_grid_3d(draw_cmd.indexCount, draw_cmd.instanceCount,
                             draw_cmd.firstInstance);
      draw.vertex_offset = draw_cmd.vertexOffset;

      uint64_t index_offset =
         draw_cmd.firstIndex * data->index_buffer_el_size_B;
      draw.index.gpu.addr += index_offset;
      draw.index.gpu.range = index_offset < draw.index.gpu.range
                                ? draw.index.gpu.range - index_offset
                                : 0u;
   } else {
      VkDrawIndirectCommand draw_cmd = data->draws[draw_id];
      draw.grid = kk_grid_3d(draw_cmd.vertexCount, draw_cmd.instanceCount,
                             draw_cmd.firstInstance);
      draw.vertex_offset = draw_cmd.firstVertex;
   }

   return draw;
}

struct kk_draw_roots {
   uint64_t base;
   uint32_t stride_B;
};

static void
kk_stats_draw(struct kk_cmd_buffer *cmd, const struct kk_draw_command *data)
{
   struct kk_stats_state *stats = &cmd->state.stats;
   bool tess = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   bool clip = !tess && !kk_stats_real_gs(cmd);
   uint32_t patch_size =
      tess ? cmd->vk.dynamic_graphics_state.ts.patch_control_points : 0u;

   struct kk_stats_op op = {
      .counter =
         {
            stats->addr[KK_STAT_IA_VERTICES],
            stats->addr[KK_STAT_IA_PRIMITIVES],
            stats->addr[KK_STAT_VS_INVOCATIONS],
            clip ? stats->addr[KK_STAT_C_INVOCATIONS] : 0u,
            clip ? stats->addr[KK_STAT_C_PRIMITIVES] : 0u,
            tess ? stats->addr[KK_STAT_TCS_PATCHES] : 0u,
         },
      .prim = data->prim,
      .patch_size = patch_size,
   };

   bool any = false;
   for (uint32_t i = 0; i < ARRAY_SIZE(op.counter); i++)
      any |= op.counter[i] != 0;
   if (!any)
      return;

   if (data->indexed && data->restart && !patch_size) {
      op.index_buffer = data->index_buffer.addr;
      op.index_buffer_size_el =
         data->index_buffer.range / data->index_buffer_el_size_B;
      op.index_size_B = data->index_buffer_el_size_B;
      op.restart_index = data->restart_index;
      op.count = data->draw_count;

      if (data->indirect) {
         op.draws = data->indirect_command.addr;
         op.stride_el = data->indirect_command.stride / sizeof(uint32_t);
      } else {
         size_t size_B =
            data->draw_count * sizeof(VkDrawIndexedIndirectCommand);
         struct kk_ptr draws = kk_pool_alloc(cmd, size_B, 4u);
         if (!draws.cpu)
            return;
         memcpy(draws.cpu, data->indexed_draws, size_B);
         op.draws = draws.gpu;
         op.stride_el = sizeof(VkDrawIndexedIndirectCommand) / sizeof(uint32_t);
      }
      kk_cmd_stats_op(cmd, &op);
      return;
   }

   if (data->indirect) {
      op.draws = data->indirect_command.addr;
      op.stride_el = data->indirect_command.stride / sizeof(uint32_t);
      op.count = data->draw_count;
      kk_cmd_stats_op(cmd, &op);
      return;
   }

   for (uint32_t i = 0; i < data->draw_count; i++) {
      uint32_t count = data->indexed ? data->indexed_draws[i].indexCount
                                     : data->draws[i].vertexCount;
      uint32_t instances = data->indexed ? data->indexed_draws[i].instanceCount
                                         : data->draws[i].instanceCount;
      uint64_t vertices = (uint64_t)count * instances;
      uint64_t prims =
         (uint64_t)(patch_size
                       ? count / patch_size
                       : u_decomposed_prims_for_vertices(data->prim, count)) *
         instances;

      stats->pending[KK_STAT_IA_VERTICES] += vertices;
      stats->pending[KK_STAT_IA_PRIMITIVES] += prims;
      stats->pending[KK_STAT_VS_INVOCATIONS] += vertices;
      if (clip) {
         stats->pending[KK_STAT_C_INVOCATIONS] += prims;
         stats->pending[KK_STAT_C_PRIMITIVES] += prims;
      }
      if (tess)
         stats->pending[KK_STAT_TCS_PATCHES] += prims;
   }
}

/* Indirect-count draws with at least this many slots run from an indirect
 * command buffer, which a kernel fills with the draws below the count, rather
 * than as one Metal draw per slot. Measured on an M5 Max, GPU time:
 * - Such a call costs about 48 us with 32 draws below the count, 12 to 15 us
 *   more than the per-slot path, and 117 ns for each further draw. That holds
 *   up to 4096 slots: the kernel runs a threadgroup per slot, so a call of
 *   65536 slots with 32 draws costs 85 us.
 * - The per-slot path costs 35 ns per empty slot of an indexed call (20 ns
 *   non-indexed) and 26 to 68 ns more for a slot that draws.
 * - With few draws below the count the paths meet near 540 slots for
 *   indexed draws and 830 for the others, hence this threshold.
 * - The more of its slots draw, the less the indirect command buffer wins:
 *   an indexed call costs the same on both paths when 25 % of 1024 slots
 *   draw, 37 % of 2048 or 42 % of 4096, and 34 to 38 % more from the
 *   indirect command buffer when all draw. The count is not known when the
 *   call is recorded, so the driver cannot choose by it. */
#define KK_ICB_MIN_DRAWS 1024u
/* Bounds the memory of an indirect command buffer, about 750 B per slot */
#define KK_ICB_MAX_DRAWS 65536u

static bool
kk_can_draw_icb(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   uint32_t min_draws = KK_DEBUG(FORCE_ICB) ? 1u : KK_ICB_MIN_DRAWS;

   if (data->predicate_count == 0 ||
       data->predicate_op[0] != KK_PREDICATE_GT_DRAW_ID ||
       data->draw_count < min_draws || data->draw_count > KK_ICB_MAX_DRAWS)
      return false;

   /* The bound pipeline has to support indirect command buffers. Statistics
    * use another pipeline. */
   if (!vs || !cmd->state.gfx.icb_bound ||
       cmd->state.stats.active || kk_stats_fs_counter(cmd))
      return false;

   return !cmd->state.shaders[MESA_SHADER_TESS_EVAL] && !kk_gs_info(cmd) &&
          !cmd->state.gfx.render.view_mask &&
          !mesa_prim_has_adjacency(data->prim) &&
          !requires_unroll(cmd, data) && kk_icb_fill_pipeline(dev);
}

/* Runs an indirect-count draw from an indirect command buffer. Returns false,
 * before encoding anything, when the draw has to take the per-slot path. */
static bool
kk_draw_icb(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_graphics_state *gfx = &cmd->state.gfx;

   if (!kk_can_draw_icb(cmd, data))
      return false;

   gfx->per_draw_data.draw_id = 0u;
   gfx->per_draw_data.fs_invocations = 0u;
   gfx->per_draw_data.provoking_ids = 0u;
   struct kk_ptr per_draw =
      kk_pool_upload(cmd, &gfx->per_draw_data, sizeof(gfx->per_draw_data), 8u);
   struct kk_ptr range = kk_pool_alloc(cmd, 2u * sizeof(uint32_t), 4u);
   struct kk_ptr per_draw_out = {0};
   if (data->upload_mask)
      per_draw_out = kk_pool_alloc(
         cmd, data->draw_count * sizeof(struct kk_per_draw_data), 8u);

   if (!per_draw.gpu || !range.gpu || (data->upload_mask && !per_draw_out.gpu))
      return false;

   struct kk_icb *icb = kk_cmd_get_icb(cmd, data->draw_count);
   if (icb == NULL)
      return false;

   struct kk_icb_fill_args args = {
      .icb = icb->resource_id,
      .draws = data->indirect_command.addr,
      .count = data->predicate_addr[0],
      .cond = data->predicate_count > 1 ? data->predicate_addr[1] : 0u,
      .range = range.gpu,
      .root = gfx->descriptors.root.addr,
      .samplers = dev->samplers.table.bo->gpu,
      .per_draw = per_draw.gpu,
      .per_draw_out = per_draw_out.gpu,
      .max_draws = data->draw_count,
      .stride_el = data->indirect_command.stride / sizeof(uint32_t),
      .prim = mesa_prim_to_mtl_primitive_type(data->prim),
      .cond_inverted = data->predicate_count > 1 &&
                       data->predicate_op[1] == KK_PREDICATE_EQ_ZERO,
      .per_draw_size_B = sizeof(struct kk_per_draw_data),
   };
   if (data->indexed) {
      args.index_buffer = data->index_buffer.addr;
      args.index_range_el = MIN2(
         data->index_buffer.range / data->index_buffer_el_size_B, UINT32_MAX);
      args.index_size_B = data->index_buffer_el_size_B;
      args.heap = kk_heap(cmd);
   }

   mtl_compute_encoder *enc = cs_get_compute(cmd);
   /* The kernel overwrites the commands that the render encoder of the
    * command buffer's draw before this one executed */
   mtl_barrier_after_queue_stages(enc, MTL_STAGE_VERTEX | MTL_STAGE_FRAGMENT,
                                  MTL_STAGE_DISPATCH,
                                  MTL_VISIBILITY_OPTION_DEVICE);
   struct kk_ptr args_gpu = kk_pool_upload(cmd, &args, sizeof(args), 8u);
   if (unlikely(!args_gpu.gpu))
      return true;
   mtl_set_address(cmd->argument_table, args_gpu.gpu, 0u);
   mtl_compute_set_pipeline_state(enc, dev->icbs.fill);
   mtl_dispatch_threads(
      enc, (struct mtl_size){data->draw_count * KK_ICB_FILL_LANES, 1u, 1u},
      (struct mtl_size){KK_ICB_FILL_LANES, 1u, 1u});
   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);
   /* The render encoder executes what the kernel wrote */
   mtl_barrier_after_stages(enc, MTL_STAGE_DISPATCH,
                            MTL_STAGE_VERTEX | MTL_STAGE_FRAGMENT,
                            MTL_VISIBILITY_OPTION_DEVICE);
   mtl_set_address(cmd->argument_table, cmd->state.root_addr, 0u);

   /* The kernel split the render encoder */
   kk_flush_gfx_state(cmd);
   mtl_render_encoder *render = cs_get_render(cmd);
   /* The draws read their index copies in the geometry heap. A kernel after
    * the render encoder that resets the heap waits for them (kk_heap), and
    * the pre-render command buffer, which runs before the encoder, does not
    * reset it under them (render_heap_read). */
   if (data->indexed)
      cmd->metal.render_heap_read = true;
   mtl_execute_commands_in_buffer(render, icb->handle, range.gpu);

   if (cmd->state.shaders[MESA_SHADER_FRAGMENT])
      kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_FRAGMENT);
   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_VERTEX);

   return true;
}

/* Upper bound of the geometry heap bytes that `kernels` unroll kernels
 * allocate for the draw: each reserves the unrolled size of a draw without
 * restarts, at most 8 B per vertex (libkk_unroll_provoking), and 16 B for
 * alignment (poly_heap_alloc_offs). UINT64_MAX when the vertex count is not
 * bounded on the CPU, as for a non-indexed indirect draw. */
static uint64_t
kk_unroll_heap_bound(struct kk_cmd_buffer *cmd,
                     const struct kk_draw_command *data, uint32_t kernels)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   /* Any count above this is past half of the heap */
   const uint64_t max_count = KK_HEAP_SIZE_B / 8u;
   uint64_t bound_B = 0u;

   /* An indexed indirect draw reads at most the bound index buffer. Under
    * robustness and for a null index buffer (KK_WORKAROUND_12) the draw may
    * read past it, and the kernels size their output from the GPU's
    * indexCount, which the CPU does not know. */
   bool range_bounds_indirect =
      data->indexed && data->index_buffer_el_size_B &&
      data->index_buffer.range != 0u &&
      !dev->vk.enabled_features.robustBufferAccess2 &&
      !dev->vk.enabled_features.pipelineRobustness;

   for (uint32_t i = 0u; i < data->draw_count; i++) {
      uint64_t count;
      if (!data->indirect)
         count = data->indexed ? data->indexed_draws[i].indexCount
                               : data->draws[i].vertexCount;
      else if (range_bounds_indirect)
         count = data->index_buffer.range / data->index_buffer_el_size_B;
      else
         return UINT64_MAX;

      if (count > max_count)
         return UINT64_MAX;

      uint64_t verts =
         (uint64_t)u_decomposed_prims_for_vertices(data->prim, (int)count) *
         mesa_vertices_per_prim(data->prim);
      bound_B += kernels * (verts * 8u + 16u);
   }

   return bound_B;
}

/* Whether the `kernels` unroll kernels of a draw go into the pre-render
 * command buffer of the render encoder (kk_cmd_pre_render_begin), which
 * leaves the encoder open. Otherwise the render encoder ends for them, which
 * on a tile-based GPU stores and loads the attachments. */
static bool
kk_draw_use_pre_render(struct kk_cmd_buffer *cmd,
                       const struct kk_draw_command *data, uint32_t kernels,
                       bool emulated, bool predicated)
{
   /* Tessellation and geometry shaders run more compute work per draw, which
    * ends the render encoder anyway. */
   if (cmd->metal.render == NULL || kernels == 0u || emulated)
      return false;

   cmd->wants_pre_render = true;

   /* The pre-render command buffer runs before the render encoder, so it
    * cannot see what the encoder wrote before a barrier inside it. Predicates
    * and statistics run compute work of their own. */
   if (!cmd->metal.render_cb_fresh || predicated || cmd->state.stats.active ||
       cmd->state.gfx.render.seen_barrier)
      return false;

   /* The first heap use after a render encoder starts resets the heap
    * (kk_heap; kk_cmd_buffer_dirty_all_gfx clears uses_heap unless keep_heap
    * is set). In the pre-render command buffer that reset would free data the
    * encoder's draws read, so when they do, a draw unrolls there only once
    * the heap is in use again. */
   if (cmd->metal.render_heap_read && !cmd->uses_heap)
      return false;

   /* The unrolled indices of a render encoder stay in the heap until it ends.
    * Past half of the heap, end the encoder, which frees it. */
   uint64_t bound_B = kk_unroll_heap_bound(cmd, data, kernels);
   if (bound_B > KK_HEAP_SIZE_B / 2u - cmd->metal.pre_render_heap_B)
      return false;

   if (!kk_cmd_pre_render_begin(cmd))
      return false;

   cmd->metal.pre_render_heap_B += bound_B;
   return true;
}

static void
kk_draw_flushed(struct kk_cmd_buffer *cmd, struct kk_draw_command *data,
                const struct kk_draw_roots *roots)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   if (!roots && kk_draw_icb(cmd, data))
      return;

   /* Convert to indirect and process predicates. Skip draw if we fail. */
   bool draw_was_predicated = data->predicate_count > 0;
   if (data->predicate_count > 0 && !kk_predicate_draws(cmd, data))
      return;

   if (cmd->state.stats.active && !roots)
      kk_stats_draw(cmd, data);

   bool tess = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   bool geom = kk_gs_info(cmd);
   bool fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];

   bool draw_requires_unroll = requires_unroll(cmd, data);
   bool needs_adjacency_unroll =
      (!geom || kk_gs_is_passthrough(cmd)) &&
      mesa_prim_has_adjacency(data->prim);
   /* DGC's index copies are in the geometry heap already */
   bool heap_input = data->unrolled;
   bool use_pre_render = kk_draw_use_pre_render(
      cmd, data, draw_requires_unroll + needs_adjacency_unroll, tess || geom,
      draw_was_predicated);
   /* The draw reads geometry heap data that compute work before its render
    * encoder wrote */
   bool reads_heap = tess || geom || heap_input ||
                     (!use_pre_render &&
                      (draw_requires_unroll || needs_adjacency_unroll));

   if (!use_pre_render &&
       (draw_requires_unroll || mesa_prim_has_adjacency(data->prim) || tess ||
        geom)) {
      /* Do a barrier here because the vertex shader is now executed as a
       * compute shader or relies on work that comes from a compute shader.
       * We want to avoid emitting MTL_STAGE_DISPATCH for regular
       * VK_PIPELINE_STAGE_VERTEX_SHADER and
       * VK_PIPELINE_STAGE_VERTEX_ATTRIBUTE_BIT barriers. Make sure any changes
       * to the vertex/index buffers are visible to compute shaders. We can use
       * the emulated dependency chains here. */

      /* Make sure we have interrupted the render pass. */
      struct mtl_compute_encoder *enc = cs_get_compute(cmd);

      enum mtl_stages stages =
         MTL_STAGE_VERTEX |
         cmd->barrier.chained_stages[mtl_stage_to_index(MTL_STAGE_VERTEX)];
      mtl_barrier_after_queue_stages(enc, stages, MTL_STAGE_DISPATCH,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      enum mtl_stages used_stages = mtl_compute_used_stages(cmd->metal.compute);
      if (stages & used_stages) {
         /* Compute or copy was in the chained stages, and we had compute/copy
          * work in the encoder. */
         mtl_barrier_after_encoder_stages(enc, stages & used_stages,
                                          MTL_STAGE_DISPATCH,
                                          MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }
   }

   /* Unroll geometry. Skip draw if we fail. */
   if (draw_requires_unroll) {
      bool unrolled = kk_draw_uses_provoking_ids(cmd, data)
                         ? kk_unroll_provoking(cmd, data)
                         : kk_unroll_geometry(cmd, data);
      if (!unrolled) {
         if (use_pre_render)
            kk_cmd_pre_render_end(cmd);
         return;
      }
   }

   if (needs_adjacency_unroll && !kk_unroll_adjacency(cmd, data)) {
      if (use_pre_render)
         kk_cmd_pre_render_end(cmd);
      return;
   }

   if (use_pre_render) {
      kk_cmd_pre_render_end(cmd);
   } else if (draw_requires_unroll || mesa_prim_has_adjacency(data->prim) ||
              draw_was_predicated) {
      /* Make the unrolled geometry or the indirect command visible to the
       * vertex stage. Do this even when TESS/GS is active because that might
       * execute as a Metal VS. */
      struct mtl_compute_encoder *enc = cs_get_compute(cmd);
      mtl_barrier_after_stages(enc, MTL_STAGE_DISPATCH,
                               MTL_STAGE_VERTEX | MTL_STAGE_DISPATCH,
                               MTL_VISIBILITY_OPTION_DEVICE);
      /* There might be more compute work because of tess or geometry shaders. */
      mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_DEVICE);
   }

   /* Patch lists do not restart, so only a GS fed by the input assembly needs
    * its restarts unrolled. The unroll kernel reads an indirect draw. */
   bool gs_restart = geom && !tess && data->restart && data->indexed;
   if (gs_restart && !kk_convert_to_indirect_draw(cmd, data))
      return;

   if (fs)
      kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_FRAGMENT);

   /* Only clear VERTEX chain stages after unroll and emulated stage barrier.
    * So we can use the chained stages there. */
   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_VERTEX);

   bool keep_heap = cmd->keep_heap;
   cmd->keep_heap |= cmd->uses_heap;

   for (uint32_t i = 0; i < data->draw_count; i++) {
      struct kk_draw_data draw_data = build_draw_data(cmd, data, i);
      uint64_t root = roots && roots->base ? roots->base + i * roots->stride_B : 0;

      if (root)
         kk_cmd_bind_root_to_argument_table(cmd, root);

      if (data->upload_mask)
         kk_upload_per_draw_data(cmd, data->upload_mask, roots ? 0 : i,
                                 &draw_data, gs_restart);

      if (tess)
         draw_data = kk_launch_tess(cmd, draw_data);
      if (geom)
         draw_data = kk_launch_gs_prerast(cmd, data, draw_data, gs_restart);

      if (tess || geom) {
         mtl_compute_encoder *enc = cs_get_compute(cmd);
         mtl_barrier_after_stages(enc, MTL_STAGE_DISPATCH,
                                  kk_enabled_stages(dev),
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }

      /* TODO_KOSMICKRISP Remove this once unroll, tess and any compute does not
       * split render pass */
      if (cmd->state.gfx.need_to_start_render_pass) {
         kk_flush_gfx_state(cmd);
         if (root)
            kk_cmd_bind_root_to_argument_table(cmd, root);
      }

      kk_dispatch_draw(cmd, draw_data);
      /* After the draw, which may have started the render encoder */
      if (reads_heap)
         cmd->metal.render_heap_read = true;
   }

   cmd->keep_heap = keep_heap;
}

static void
kk_set_draw_state(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;

   data->restart = dyn->ia.primitive_restart_enable;
   data->restart_index = dyn->ia.primitive_restart_index;
   data->flatshade_first =
      dyn->rs.provoking_vertex == VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT;
}

/* False when Metal refused the pipeline, whose draws are left out */
static bool
kk_finish_draw_pipeline(struct kk_cmd_buffer *cmd)
{
   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   return !vs || kk_shader_finish_compile(kk_cmd_buffer_device(cmd), vs);
}

static void
kk_draw(struct kk_cmd_buffer *cmd, struct kk_draw_command *data)
{
   if (!kk_finish_draw_pipeline(cmd))
      return;

   kk_flush_gfx_state(cmd);
   kk_set_draw_state(cmd, data);
   kk_draw_flushed(cmd, data, NULL);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount,
           uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
{
   /* Metal validation dislikes empty calls */
   if (instanceCount == 0 || vertexCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = 1,
      .predicate_addr[0] = cmd->state.cond_render.address,
      .draws[0] = {
         .vertexCount = vertexCount,
         .instanceCount = instanceCount,
         .firstVertex = firstVertex,
         .firstInstance = firstInstance,
      }};

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawMultiEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                   const VkMultiDrawInfoEXT *pVertexInfo,
                   uint32_t instanceCount, uint32_t firstInstance,
                   uint32_t stride)
{
   /* Metal validation dislikes empty calls */
   if (drawCount == 0 || instanceCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   /* Build final draw list from parameters */
   struct kk_draw_command *data =
      rzalloc_size(NULL, sizeof(struct kk_draw_command) +
                            sizeof(VkDrawIndirectCommand) * (drawCount - 1u));
   if (!data) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   *data = (struct kk_draw_command){
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .predicate_addr[0] = cmd->state.cond_render.address,
   };

   for (uint32_t i = 0; i < drawCount; ++i) {
      /* Metal validation dislikes empty calls */
      if (pVertexInfo->vertexCount > 0) {
         data->draws[data->draw_count] = (VkDrawIndirectCommand){
            .vertexCount = pVertexInfo->vertexCount,
            .instanceCount = instanceCount,
            .firstVertex = pVertexInfo->firstVertex,
            .firstInstance = firstInstance,
         };
         data->draw_count += 1u;
      }

      pVertexInfo = ((void *)pVertexInfo) + stride;
   }

   if (data->draw_count > 0)
      kk_draw(cmd, data);

   ralloc_free(data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount,
                  uint32_t instanceCount, uint32_t firstIndex,
                  int32_t vertexOffset, uint32_t firstInstance)
{
   /* Metal validation dislikes empty calls */
   if (instanceCount == 0 || indexCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .index_buffer = cmd->state.gfx.index.gpu,
      .index_buffer_el_size_B = cmd->state.gfx.index.bytes_per_index,
      .indexed = true,
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = 1,
      .predicate_addr[0] = cmd->state.cond_render.address,
      .indexed_draws[0] =
         {
            .indexCount = indexCount,
            .instanceCount = instanceCount,
            .firstIndex = firstIndex,
            .vertexOffset = vertexOffset,
            .firstInstance = firstInstance,
         },
   };

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawMultiIndexedEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                          const VkMultiDrawIndexedInfoEXT *pIndexInfo,
                          uint32_t instanceCount, uint32_t firstInstance,
                          uint32_t stride, const int32_t *pVertexOffset)
{
   /* Metal validation dislikes empty calls */
   if (drawCount == 0 || instanceCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   /* Build final draw list from parameters */
   struct kk_draw_command *data = ralloc_size(
      NULL, sizeof(struct kk_draw_command) +
               sizeof(VkDrawIndexedIndirectCommand) * (drawCount - 1u));
   if (!data) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   *data = (struct kk_draw_command){
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .index_buffer = cmd->state.gfx.index.gpu,
      .index_buffer_el_size_B = cmd->state.gfx.index.bytes_per_index,
      .indexed = true,
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .predicate_addr[0] = cmd->state.cond_render.address,
   };

   for (uint32_t i = 0; i < drawCount; ++i) {
      /* Metal validation dislikes empty calls */
      if (pIndexInfo->indexCount > 0) {
         data->indexed_draws[data->draw_count] = (VkDrawIndexedIndirectCommand){
            .indexCount = pIndexInfo->indexCount,
            .instanceCount = instanceCount,
            .firstIndex = pIndexInfo->firstIndex,
            .vertexOffset = pVertexOffset != NULL ? *pVertexOffset
                                                  : pIndexInfo->vertexOffset,
            .firstInstance = firstInstance,
         };
         data->draw_count += 1u;
      }

      pIndexInfo = ((void *)pIndexInfo) + stride;
   }

   if (data->draw_count > 0)
      kk_draw(cmd, data);

   ralloc_free(data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndirect2KHR(VkCommandBuffer commandBuffer,
                       const VkDrawIndirect2InfoKHR *pInfo)
{
   if (pInfo->drawCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .indirect = true,
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = pInfo->drawCount,
      .predicate_addr[0] = cmd->state.cond_render.address,
      .indirect_command.addr = pInfo->addressRange.address,
      .indirect_command.stride = pInfo->addressRange.stride,
   };

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndirectByteCountEXT(VkCommandBuffer commandBuffer,
                               uint32_t instanceCount, uint32_t firstInstance,
                               VkBuffer counterBuffer,
                               VkDeviceSize counterBufferOffset,
                               uint32_t counterOffset, uint32_t vertexStride)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_buffer, counter, counterBuffer);

   struct kk_ptr draw = kk_pool_alloc(cmd, sizeof(VkDrawIndirectCommand), 4u);
   if (unlikely(!draw.gpu))
      return;

   libkk_draw_byte_count(cmd, kk_grid_1d(1), true, draw.gpu,
                         vk_buffer_address(&counter->vk, counterBufferOffset),
                         counterOffset, vertexStride, instanceCount,
                         firstInstance);

   /* The draw reads its arguments in the vertex stage, or in compute work
    * that predicates, unrolls or emulates it. */
   mtl_compute_encoder *enc = cs_get_compute(cmd);
   mtl_barrier_after_encoder_stages(enc, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH,
                                    MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   mtl_barrier_after_stages(enc, MTL_STAGE_DISPATCH,
                            MTL_STAGE_VERTEX | MTL_STAGE_DISPATCH,
                            MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .indirect = true,
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = 1,
      .predicate_addr[0] = cmd->state.cond_render.address,
      .indirect_command.addr = draw.gpu,
      .indirect_command.stride = sizeof(VkDrawIndirectCommand),
   };

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndexedIndirect2KHR(VkCommandBuffer commandBuffer,
                              const VkDrawIndirect2InfoKHR *pInfo)
{
   if (pInfo->drawCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .index_buffer = cmd->state.gfx.index.gpu,
      .index_buffer_el_size_B = cmd->state.gfx.index.bytes_per_index,
      .indirect = true,
      .indexed = true,
      .predicate_count = cmd->state.cond_render.enabled ? 1u : 0u,
      .predicate_op[0] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = pInfo->drawCount,
      .predicate_addr[0] = cmd->state.cond_render.address,
      .indirect_command.addr = pInfo->addressRange.address,
      .indirect_command.stride = pInfo->addressRange.stride,
   };

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndirectCount2KHR(VkCommandBuffer commandBuffer,
                            const VkDrawIndirectCount2InfoKHR *pInfo)
{
   if (pInfo->maxDrawCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .indirect = true,
      .predicate_count = cmd->state.cond_render.enabled ? 2u : 1u,
      .predicate_op[0] = KK_PREDICATE_GT_DRAW_ID,
      .predicate_op[1] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = pInfo->maxDrawCount,
      .predicate_addr[0] = pInfo->countAddressRange.address,
      .predicate_addr[1] = cmd->state.cond_render.address,
      .indirect_command.addr = pInfo->addressRange.address,
      .indirect_command.stride = pInfo->addressRange.stride,
   };

   kk_draw(cmd, &data);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdDrawIndexedIndirectCount2KHR(VkCommandBuffer commandBuffer,
                                   const VkDrawIndirectCount2InfoKHR *pInfo)
{
   if (pInfo->maxDrawCount == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   const struct vk_dynamic_graphics_state *dyn =
      &cmd->vk.dynamic_graphics_state;

   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .index_buffer = cmd->state.gfx.index.gpu,
      .index_buffer_el_size_B = cmd->state.gfx.index.bytes_per_index,
      .indirect = true,
      .indexed = true,
      .predicate_count = cmd->state.cond_render.enabled ? 2u : 1u,
      .predicate_op[0] = KK_PREDICATE_GT_DRAW_ID,
      .predicate_op[1] = cmd->state.cond_render.inverted
                            ? KK_PREDICATE_EQ_ZERO
                            : KK_PREDICATE_NEQ_ZERO,
      .draw_count = pInfo->maxDrawCount,
      .predicate_addr[0] = pInfo->countAddressRange.address,
      .predicate_addr[1] = cmd->state.cond_render.address,
      .indirect_command.addr = pInfo->addressRange.address,
      .indirect_command.stride = pInfo->addressRange.stride,
   };

   kk_draw(cmd, &data);
}

void
kk_cmd_draw_generated(struct kk_cmd_buffer *cmd,
                      const struct kk_indirect_commands_layout *layout,
                      const VkGeneratedCommandsInfoEXT *info)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct vk_dynamic_graphics_state *dyn = &cmd->vk.dynamic_graphics_state;
   struct kk_graphics_state *gfx = &cmd->state.gfx;
   struct kk_descriptor_state *desc = &gfx->descriptors;
   const struct vk_indirect_command_layout *vk = &layout->vk;

   if (!kk_finish_draw_pipeline(cmd))
      return;

   struct libkk_dgc_params params;
   struct kk_dgc_buffers bufs;
   if (!kk_dgc_prepare(cmd, layout, info, &params, &bufs))
      return;

   kk_flush_gfx_state(cmd);
   params.template_root = desc->root.addr;

   struct kk_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   if (vs && (vk->dgc_info & BITFIELD_BIT(MESA_VK_DGC_VB))) {
      uint32_t slot = 0;
      u_foreach_bit(i, vs->info.vs.attribs_read) {
         if (slot == LIBKK_DGC_MAX_ATTRIBS)
            break;
         if (dyn->vi->attributes_valid & BITFIELD_BIT(i)) {
            struct vk_vertex_attribute_state attr = dyn->vi->attributes[i];
            params.attribs[slot] = (struct libkk_dgc_attrib){
               .binding = attr.binding,
               .offset_B = attr.offset,
               .size_B = util_format_get_blocksize(
                  vk_format_to_pipe_format(attr.format)),
               .valid = 1,
            };
         }
         slot++;
      }
      params.attrib_count = slot;
   }

   kk_dgc_process(cmd, &params);

   bool indexed = vk->dgc_info & BITFIELD_BIT(MESA_VK_DGC_DRAW_INDEXED);
   struct kk_draw_command data = {
      .prim = vk_topology_to_mesa(dyn->ia.primitive_topology),
      .upload_mask = build_per_draw_upload_mask(cmd),
      .index_buffer = indexed ? gfx->index.gpu : (struct kk_addr_range){0},
      .index_buffer_el_size_B = indexed ? gfx->index.bytes_per_index : 0,
      .indirect = true,
      .indexed = indexed,
      .draw_count = info->maxSequenceCount,
      .indirect_command.addr = bufs.cmds,
      .indirect_command.stride = bufs.cmd_stride_B,
   };
   kk_set_draw_state(cmd, &data);

   if (cmd->state.stats.active)
      kk_stats_draw(cmd, &data);

   if (params.has_ib && data.indexed) {
      bool tess = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
      bool emulated = tess || kk_gs_info(cmd);
      bool gs_restart = emulated && !tess && data.restart;
      bool copy = emulated && !gs_restart;

      libkk_dgc_unroll(cmd, kk_grid_1d(1024 * info->maxSequenceCount), true,
                       kk_heap(cmd), bufs.cmds, bufs.unrolled, bufs.ib_info,
                       bufs.cmd_stride_B / 4, data.restart,
                       copy ? 1 : data.flatshade_first, !gs_restart,
                       copy ? MESA_PRIM_POINTS : data.prim);

      if (!emulated)
         data.prim = u_decomposed_prim(data.prim);
      data.index_buffer.addr = dev->heap->gpu + sizeof(struct poly_heap);
      data.index_buffer.range = dev->heap->size_B - sizeof(struct poly_heap);
      data.index_buffer_el_size_B = 4u;
      data.restart_index = UINT32_MAX;
      data.restart = gs_restart;
      if (!emulated)
         data.flatshade_first = true;
      data.unrolled = true;
      data.indirect_command.addr = bufs.unrolled;
      data.indirect_command.stride = sizeof(VkDrawIndexedIndirectCommand);

      mtl_barrier_after_encoder_stages(cs_get_compute(cmd), MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   /* The draws read the roots, the commands and the unrolled indices. */
   mtl_barrier_after_stages(cs_get_compute(cmd), MTL_STAGE_DISPATCH,
                            MTL_STAGE_VERTEX | MTL_STAGE_FRAGMENT,
                            MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   struct kk_draw_roots roots = {
      .base = bufs.roots,
      .stride_B = bufs.root_stride_B,
   };
   kk_draw_flushed(cmd, &data, &roots);

   if (desc->root.addr)
      kk_cmd_bind_root_to_argument_table(cmd, desc->root.addr);
}
