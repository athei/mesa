/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_cmd_buffer.h"

#include "kk_bo.h"
#include "kk_buffer.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_physical_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "util/format/u_format.h"
#include "util/u_math.h"

#include "vk_format.h"

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyBuffer2(VkCommandBuffer commandBuffer,
                  const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_buffer, src, pCopyBufferInfo->srcBuffer);
   VK_FROM_HANDLE(kk_buffer, dst, pCopyBufferInfo->dstBuffer);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   for (uint32_t i = 0; i < pCopyBufferInfo->regionCount; i++) {
      const VkBufferCopy2 *region = &pCopyBufferInfo->pRegions[i];
      mtl_copy_from_buffer_to_buffer(
         encoder, src->metal.handle,
         kk_buffer_mtl_offset(src, region->srcOffset), dst->metal.handle,
         kk_buffer_mtl_offset(dst, region->dstOffset), region->size);
   }
}

/* A copy in Metal's blit stage, like kk_CmdCopyBuffer2, and not the runtime's
 * compute dispatch: Vulkan has this command in the CLEAR stage, but programs
 * also synchronize it as COPY, which waits for the blit stage only. */
VKAPI_ATTR void VKAPI_CALL
kk_CmdUpdateBuffer(VkCommandBuffer commandBuffer, VkBuffer dstBuffer,
                   VkDeviceSize dstOffset, VkDeviceSize dataSize,
                   const void *pData)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_buffer, dst, dstBuffer);

   struct kk_ptr src = kk_pool_upload(cmd, pData, dataSize, 4u);
   if (unlikely(!src.gpu))
      return;

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

   mtl_copy_from_buffer_to_buffer(
      cs_get_compute(cmd), src.buffer, src.offset, dst->metal.handle,
      kk_buffer_mtl_offset(dst, dstOffset), dataSize);
}

struct kk_buffer_image_copy_info {
   struct mtl_buffer_image_copy mtl_data;
   size_t buffer_slice_size_B;
};

static struct kk_buffer_image_copy_info
vk_buffer_image_copy_to_mtl_buffer_image_copy(
   const VkBufferImageCopy2 *region, const struct kk_image_plane *plane)
{
   struct kk_buffer_image_copy_info copy;
   enum pipe_format p_format = plane->layout.format.pipe;
   if (region->imageSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT) {
      copy.mtl_data.options = MTL_BLIT_OPTION_DEPTH_FROM_DEPTH_STENCIL;
      p_format = util_format_get_depth_only(p_format);
   } else if (region->imageSubresource.aspectMask ==
              VK_IMAGE_ASPECT_STENCIL_BIT) {
      copy.mtl_data.options = MTL_BLIT_OPTION_STENCIL_FROM_DEPTH_STENCIL;
      p_format = PIPE_FORMAT_S8_UINT;
   } else
      copy.mtl_data.options = MTL_BLIT_OPTION_NONE;

   const uint32_t buffer_width = region->bufferRowLength
                                    ? region->bufferRowLength
                                    : region->imageExtent.width;
   const uint32_t buffer_height = region->bufferImageHeight
                                     ? region->bufferImageHeight
                                     : region->imageExtent.height;

   const uint32_t buffer_stride_B =
      util_format_get_stride(p_format, buffer_width);
   const uint32_t buffer_size_2d_B =
      util_format_get_2d_size(p_format, buffer_stride_B, buffer_height);

   /* Metal requires this value to be 0 for 2D images, otherwise the number of
    * bytes between each 2D image of a 3D texture */
   copy.mtl_data.buffer_2d_image_size_B =
      plane->layout.depth_px == 1u ? 0u : buffer_size_2d_B;
   copy.mtl_data.buffer_stride_B = buffer_stride_B;
   copy.mtl_data.image_size = vk_extent_3d_to_mtl_size(&region->imageExtent);
   copy.mtl_data.image_origin =
      vk_offset_3d_to_mtl_origin(&region->imageOffset);
   copy.mtl_data.image_level = region->imageSubresource.mipLevel;
   copy.buffer_slice_size_B = buffer_size_2d_B;

   return copy;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                         const VkCopyBufferToImageInfo2 *pCopyBufferToImageInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_buffer, buffer, pCopyBufferToImageInfo->srcBuffer);
   VK_FROM_HANDLE(kk_image, image, pCopyBufferToImageInfo->dstImage);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   for (int r = 0; r < pCopyBufferToImageInfo->regionCount; r++) {
      const VkBufferImageCopy2 *region = &pCopyBufferToImageInfo->pRegions[r];
      const uint8_t plane_index = kk_image_memory_aspects_to_plane(
         image, region->imageSubresource.aspectMask);
      struct kk_image_plane *plane = &image->planes[plane_index];
      struct kk_buffer_image_copy_info info =
         vk_buffer_image_copy_to_mtl_buffer_image_copy(region, plane);
      info.mtl_data.buffer = buffer->metal.handle;
      info.mtl_data.image = plane->mtl_handle;
      size_t buffer_offset = kk_buffer_mtl_offset(buffer, region->bufferOffset);

      kk_foreach_slice(slice, image, imageSubresource)
      {
         info.mtl_data.image_slice = slice;
         info.mtl_data.buffer_offset_B = buffer_offset;
         mtl_copy_from_buffer_to_texture(encoder, &info.mtl_data);
         buffer_offset += info.buffer_slice_size_B;
      }
   }
}

/* Metal's copies write nothing for a level of a sparse compressed texture past
 * the last one of its grid of blocks when the level has no memory, where other
 * levels give zeros. Such a level is one block. */
static bool
copy_skips_nonresident_level(const struct kk_image *image,
                             const struct kk_image_plane *plane, uint32_t level)
{
   const enum pipe_format format = plane->layout.format.pipe;

   if (!image->sparse || !util_format_is_compressed(format))
      return false;

   const uint32_t blocks =
      MAX2(util_format_get_nblocksx(format, plane->layout.width_px),
           util_format_get_nblocksy(format, plane->layout.height_px));
   return level > util_logbase2(blocks);
}

static void
copy_texture_to_buffer(mtl_compute_encoder *encoder,
                       const struct kk_image *image,
                       const struct kk_image_plane *plane,
                       struct mtl_buffer_image_copy *copy)
{
   /* residencyNonResidentStrict wants zeros */
   if (copy_skips_nonresident_level(image, plane, copy->image_level)) {
      mtl_fill_buffer(encoder, copy->buffer, copy->buffer_offset_B,
                      util_format_get_blocksize(plane->layout.format.pipe), 0u);
      mtl_barrier_after_encoder_stages(encoder, MTL_STAGE_BLIT, MTL_STAGE_BLIT,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   mtl_copy_from_texture_to_buffer(encoder, copy);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                         const VkCopyImageToBufferInfo2 *pCopyImageToBufferInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_image, image, pCopyImageToBufferInfo->srcImage);
   VK_FROM_HANDLE(kk_buffer, buffer, pCopyImageToBufferInfo->dstBuffer);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   for (unsigned r = 0; r < pCopyImageToBufferInfo->regionCount; r++) {
      const VkBufferImageCopy2 *region = &pCopyImageToBufferInfo->pRegions[r];
      const uint8_t plane_index = kk_image_memory_aspects_to_plane(
         image, region->imageSubresource.aspectMask);
      struct kk_image_plane *plane = &image->planes[plane_index];
      struct kk_buffer_image_copy_info info =
         vk_buffer_image_copy_to_mtl_buffer_image_copy(region, plane);
      info.mtl_data.buffer = buffer->metal.handle;
      info.mtl_data.image = plane->mtl_handle;
      size_t buffer_offset = kk_buffer_mtl_offset(buffer, region->bufferOffset);

      kk_foreach_slice(slice, image, imageSubresource)
      {
         info.mtl_data.image_slice = slice;
         info.mtl_data.buffer_offset_B = buffer_offset;
         copy_texture_to_buffer(encoder, image, plane, &info.mtl_data);
         buffer_offset += info.buffer_slice_size_B;
      }
   }
}

/* Alignment of each region in the buffer images are copied through. Metal wants
 * offsets that are a multiple of the texel or block size, and 16 bytes is the
 * largest of either. Regions can differ in it, as the depth and the stencil of
 * an image do. */
#define KK_COPY_BUFFER_ALIGN_B 16u

/* Format of the data a copy of the given aspects of a plane has in a buffer */
static enum pipe_format
get_aspect_format(const struct kk_image_plane *plane,
                  VkImageAspectFlags aspects)
{
   enum pipe_format format = plane->layout.format.pipe;
   if (aspects == VK_IMAGE_ASPECT_DEPTH_BIT)
      return util_format_get_depth_only(format);
   if (aspects == VK_IMAGE_ASPECT_STENCIL_BIT)
      return PIPE_FORMAT_S8_UINT;
   return format;
}

static enum mtl_blit_options
get_aspect_blit_options(VkImageAspectFlags aspects)
{
   if (aspects == VK_IMAGE_ASPECT_DEPTH_BIT)
      return MTL_BLIT_OPTION_DEPTH_FROM_DEPTH_STENCIL;
   if (aspects == VK_IMAGE_ASPECT_STENCIL_BIT)
      return MTL_BLIT_OPTION_STENCIL_FROM_DEPTH_STENCIL;
   return MTL_BLIT_OPTION_NONE;
}

/* Copies images by doing a texture->buffer->texture transfer. Returns the new
 * buffer offset for subsequent copies. */
static size_t
copy_through_buffer(struct kk_cmd_buffer *cmd, struct kk_image *src,
                    uint32_t src_index, struct kk_image *dst,
                    uint32_t dst_index, mtl_buffer *buffer,
                    size_t buffer_offset, const VkImageCopy2 *region)
{
   struct kk_image_plane *src_plane = &src->planes[src_index];
   struct kk_image_plane *dst_plane = &dst->planes[dst_index];

   /* Handle depth/stencil for copies to/from compatible color formats */
   const VkImageAspectFlags src_aspects = region->srcSubresource.aspectMask;
   const VkImageAspectFlags dst_aspects = region->dstSubresource.aspectMask;
   enum pipe_format src_format = get_aspect_format(src_plane, src_aspects);
   enum pipe_format dst_format = get_aspect_format(dst_plane, dst_aspects);

   bool is_src_compressed = util_format_is_compressed(src_format);
   bool is_dst_compressed = util_format_is_compressed(dst_format);

   mtl_compute_encoder *encoder = cs_get_compute(cmd);

   const uint32_t buffer_stride_B =
      util_format_get_stride(src_format, region->extent.width);
   const uint32_t buffer_size_2d_B = util_format_get_2d_size(
      src_format, buffer_stride_B, region->extent.height);

   struct kk_buffer_image_copy_info info;

   info.mtl_data.buffer_stride_B = buffer_stride_B;
   info.mtl_data.buffer = buffer;

   struct mtl_size src_size = vk_extent_3d_to_mtl_size(&region->extent);
   struct mtl_size dst_size = vk_extent_3d_to_mtl_size(&region->extent);
   /* Need to adjust size to block dimensions */
   if (is_src_compressed) {
      dst_size.x = util_format_get_nblocksx(src_format, dst_size.x);
      dst_size.y = util_format_get_nblocksy(src_format, dst_size.y);
      dst_size.z = util_format_get_nblocksz(src_format, dst_size.z);
   }
   if (is_dst_compressed) {
      dst_size.x *= util_format_get_blockwidth(dst_format);
      dst_size.y *= util_format_get_blockheight(dst_format);
      dst_size.z *= util_format_get_blockdepth(dst_format);

      /* Metal wants a size that ends at the edge of the level where a block
       * reaches past it */
      const uint32_t level = region->dstSubresource.mipLevel;
      dst_size.x =
         MIN2(dst_size.x, u_minify(dst_plane->layout.width_px, level) -
                             region->dstOffset.x);
      dst_size.y =
         MIN2(dst_size.y, u_minify(dst_plane->layout.height_px, level) -
                             region->dstOffset.y);
   }

   /* After adjusting for compression, sanitize destination extents for 1D/2D */
   if (dst_plane->layout.height_px == 1)
      dst_size.y = 1;
   if (dst_plane->layout.depth_px == 1)
      dst_size.z = 1;

   struct mtl_origin src_origin =
      vk_offset_3d_to_mtl_origin(&region->srcOffset);
   struct mtl_origin dst_origin =
      vk_offset_3d_to_mtl_origin(&region->dstOffset);

   uint32_t layer_count =
      vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
   const uint32_t dst_layer_count =
      vk_image_subresource_layer_count(&dst->vk, &region->dstSubresource);
   size_t src_slice = region->srcSubresource.baseArrayLayer;
   size_t dst_slice = region->dstSubresource.baseArrayLayer;
   size_t *src_increase = &src_slice;
   size_t *dst_increase = &dst_slice;

   if (layer_count < dst_layer_count) {
      layer_count = dst_layer_count;
      src_increase = &src_origin.z;
      src_size.z = 1u;
      dst_size.z = 1u;
   } else if (dst_layer_count < layer_count) {
      dst_increase = &dst_origin.z;
      src_size.z = 1u;
      dst_size.z = 1u;
   }

   const size_t src_2d_image_size_B =
      src_plane->layout.depth_px == 1u ? 0u : buffer_size_2d_B;
   const size_t dst_2d_image_size_B =
      dst_plane->layout.depth_px == 1u ? 0u : buffer_size_2d_B;
   info.buffer_slice_size_B = buffer_size_2d_B * src_size.z;

   for (uint32_t l = 0; l < layer_count;
        ++l, ++(*src_increase), ++(*dst_increase)) {
      info.mtl_data.image = src_plane->mtl_handle;
      info.mtl_data.image_size = src_size;
      info.mtl_data.image_origin = src_origin;
      info.mtl_data.image_slice = src_slice;
      info.mtl_data.image_level = region->srcSubresource.mipLevel;
      info.mtl_data.buffer_offset_B = buffer_offset;
      info.mtl_data.buffer_2d_image_size_B = src_2d_image_size_B;
      info.mtl_data.options = get_aspect_blit_options(src_aspects);
      copy_texture_to_buffer(encoder, src, src_plane, &info.mtl_data);

      mtl_barrier_after_encoder_stages(encoder, MTL_STAGE_BLIT, MTL_STAGE_BLIT,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      info.mtl_data.image = dst_plane->mtl_handle;
      info.mtl_data.image_size = dst_size;
      info.mtl_data.image_origin = dst_origin;
      info.mtl_data.image_slice = dst_slice;
      info.mtl_data.image_level = region->dstSubresource.mipLevel;
      info.mtl_data.buffer_2d_image_size_B = dst_2d_image_size_B;
      info.mtl_data.options = get_aspect_blit_options(dst_aspects);
      mtl_copy_from_buffer_to_texture(encoder, &info.mtl_data);

      buffer_offset += info.buffer_slice_size_B;
   }

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

   return buffer_offset;
}

static bool
copies_all_aspects(const struct kk_image *image, VkImageAspectFlags aspects)
{
   const VkImageAspectFlags depth_stencil =
      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
   return (image->vk.aspects & depth_stencil) != depth_stencil ||
          aspects == depth_stencil;
}

static bool
can_do_image_to_image_copy(struct kk_image *src, uint32_t src_index,
                           struct kk_image *dst, uint32_t dst_index,
                           const VkImageCopy2 *region)
{
   struct kk_image_plane *src_plane = &src->planes[src_index];
   struct kk_image_plane *dst_plane = &dst->planes[dst_index];
   enum pipe_format src_format = src_plane->layout.format.pipe;
   enum pipe_format dst_format = dst_plane->layout.format.pipe;

   /* Metal validation fails for image-to-image copies if the dimension is
    * relevant to the image type and not a multiple of the block dimension.
    * Since 1D textures are emulated as 2D, this causes problems with
    * compressed 1D textures.
    *
    * However, Metal documentation also states:
    *
    *    If the block extends outside the bounds of the texture, clamp
    *    sourceSize to the edge of the texture.
    *
    * So this may be a bug in the validation layer. Routing to the buffer copy
    * path avoids it.
    */
   if (src->vk.image_type == VK_IMAGE_TYPE_1D &&
       util_format_is_compressed(src_format))
      return false;

   /* The depth and stencil of a combined format are one Metal texture, and
    * Metal's image-to-image copy always copies both. Only copies from and to
    * buffers can select one of them. */
   if (!copies_all_aspects(src, region->srcSubresource.aspectMask) ||
       !copies_all_aspects(dst, region->dstSubresource.aspectMask))
      return false;

   if (copy_skips_nonresident_level(src, src_plane,
                                    region->srcSubresource.mipLevel))
      return false;

   return src_format == dst_format && src_plane->layout.sample_count_sa ==
                                         dst_plane->layout.sample_count_sa;
}

/* Metal has no copy between multisampled images and buffers, so one aspect of a
 * multisampled image takes shaders. */
static bool
needs_multisampled_aspect_copy(const struct kk_image *src,
                               const struct kk_image *dst,
                               const VkImageCopy2 *region)
{
   return src->vk.samples > 1u && src->vk.format == dst->vk.format &&
          src->vk.samples == dst->vk.samples &&
          !copies_all_aspects(src, region->srcSubresource.aspectMask);
}

/* Metal copies only between textures of the same format, and has no copy between
 * multisampled textures and buffers. Depth and stencil formats have no view in
 * a color format, so copies between those and color still go to the buffer. */
static bool
needs_multisampled_format_copy(const struct kk_image *src,
                               const struct kk_image *dst)
{
   return src->vk.samples > 1u &&
          src->planes[0].layout.format.pipe !=
             dst->planes[0].layout.format.pipe &&
          !vk_format_is_depth_or_stencil(src->vk.format) &&
          !vk_format_is_depth_or_stencil(dst->vk.format);
}

/* Metal does not hold the copy of a multisampled texture back for a queue
 * barrier with ResourceAlias visibility, not even together with Device. The
 * barriers of the command buffer have that visibility, so add one with Device
 * alone. */
static void
barrier_before_multisampled_copy(mtl_compute_encoder *encoder)
{
   mtl_barrier_after_queue_stages(encoder, MTL_STAGE_FRAGMENT | MTL_STAGE_BLIT,
                                  MTL_STAGE_BLIT, MTL_VISIBILITY_OPTION_DEVICE);
}

/* Copies images through Metal's texture->texture copy mechanism */
static void
copy_image(struct kk_cmd_buffer *cmd, struct kk_image *src, uint32_t src_index,
           struct kk_image *dst, uint32_t dst_index, const VkImageCopy2 *region)
{
   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   struct kk_image_plane *src_plane = &src->planes[src_index];
   struct kk_image_plane *dst_plane = &dst->planes[dst_index];

   if (src_plane->layout.sample_count_sa > 1u)
      barrier_before_multisampled_copy(encoder);

   /* From the Vulkan 1.3.217 spec:
    *
    *    "When copying between compressed and uncompressed formats the
    *    extent members represent the texel dimensions of the source image
    *    and not the destination."
    */
   const VkExtent3D extent_px =
      vk_image_sanitize_extent(&src->vk, region->extent);

   size_t src_slice = region->srcSubresource.baseArrayLayer;
   size_t src_level = region->srcSubresource.mipLevel;
   struct mtl_origin src_origin =
      vk_offset_3d_to_mtl_origin(&region->srcOffset);
   struct mtl_size size = {.x = extent_px.width,
                           .y = extent_px.height,
                           .z = extent_px.depth};
   size_t dst_slice = region->dstSubresource.baseArrayLayer;
   size_t dst_level = region->dstSubresource.mipLevel;
   struct mtl_origin dst_origin =
      vk_offset_3d_to_mtl_origin(&region->dstOffset);

   /* When copying 3D to 2D layered or vice-versa, we need to change the 3D
    * size to 2D and iterate on the layer count of the 2D image (which is the
    * same as the depth of the 3D) and adjust origin and slice accordingly */
   uint32_t layer_count =
      vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
   const uint32_t dst_layer_count =
      vk_image_subresource_layer_count(&dst->vk, &region->dstSubresource);
   size_t *src_increase = &src_slice;
   size_t *dst_increase = &dst_slice;

   if (layer_count < dst_layer_count) { /* 3D to 2D layered */
      layer_count = dst_layer_count;
      src_increase = &src_origin.z;
      size.z = 1u;
   } else if (dst_layer_count < layer_count) { /* 2D layered to 3D */
      dst_increase = &dst_origin.z;
      size.z = 1u;
   }
   for (uint32_t l = 0; l < layer_count;
        ++l, ++(*src_increase), ++(*dst_increase)) {
      mtl_copy_from_texture_to_texture(
         encoder, src_plane->mtl_handle, src_slice, src_level, src_origin, size,
         dst_plane->mtl_handle, dst_slice, dst_level, dst_origin);
   }
}

/* The most sample data the temporary texture of a copy between multisampled
 * formats holds. Larger regions are copied in bands of rows. */
#define KK_MS_COPY_MAX_TEMP_SIZE_B (32u * 1024u * 1024u)

/* Creates a multisampled texture of the source's format and a view of it in
 * the destination's format. The command buffer owns both. */
static bool
create_format_copy_texture(struct kk_cmd_buffer *cmd,
                           const struct kk_image_layout *src,
                           const struct kk_image_layout *dst, uint32_t width,
                           uint32_t height, mtl_texture **texture_out,
                           mtl_texture **view_out)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_image_layout layout = {
      .width_px = width,
      .height_px = height,
      .depth_px = 1u,
      .layers = 1u,
      .levels = 1u,
      .type = MTL_TEXTURE_TYPE_2D_MULTISAMPLE,
      .sample_count_sa = src->sample_count_sa,
      .usage = MTL_TEXTURE_USAGE_SHADER_READ |
               MTL_TEXTURE_USAGE_PIXEL_FORMAT_VIEW,
      .format = {.pipe = src->format.pipe, .mtl = src->format.mtl},
   };
   const struct kk_view_layout view_layout = {
      .view_type = VK_IMAGE_VIEW_TYPE_2D,
      .sample_count_sa = src->sample_count_sa,
      .format = {.pipe = dst->format.pipe, .mtl = dst->format.mtl},
      .array_len = 1u,
      .num_levels = 1u,
   };
   uint64_t size_B, align_B;
   mtl_heap_texture_size_and_align_with_descriptor(dev->mtl_handle, &layout,
                                                   &size_B, &align_B);

   struct kk_bo *bo;
   VkResult result = kk_alloc_bo(dev, &cmd->vk.base, size_B, align_B, &bo);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return false;
   }
   util_dynarray_append(&cmd->large_bos, bo);

   *texture_out = mtl_new_texture_with_descriptor(bo->mtl_handle, &layout, 0u);
   if (*texture_out) {
      util_dynarray_append(&cmd->textures, *texture_out);
      *view_out = mtl_new_texture_view_with(*texture_out, &view_layout, false);
      if (*view_out) {
         util_dynarray_append(&cmd->textures, *view_out);
         return true;
      }
   }

   vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   return false;
}

/* Copies between multisampled images of different formats of the same size.
 * The bits go to a texture of the source's format first, and from a view of it
 * in the destination's format to the destination. */
static void
copy_multisampled_formats(struct kk_cmd_buffer *cmd, struct kk_image *src,
                          struct kk_image *dst, const VkImageCopy2 *region)
{
   const struct kk_image_plane *src_plane = &src->planes[0];
   const struct kk_image_plane *dst_plane = &dst->planes[0];
   const uint32_t layer_count =
      vk_image_subresource_layer_count(&src->vk, &region->srcSubresource);
   const uint32_t row_size_B =
      util_format_get_stride(src_plane->layout.format.pipe,
                             region->extent.width) *
      src->vk.samples;
   const uint32_t rows =
      MIN2(region->extent.height, KK_MS_COPY_MAX_TEMP_SIZE_B / row_size_B);

   mtl_texture *texture, *view;
   if (unlikely(!create_format_copy_texture(
          cmd, &src_plane->layout, &dst_plane->layout, region->extent.width,
          rows, &texture, &view)))
      return;

   mtl_compute_encoder *encoder = cs_get_compute(cmd);
   barrier_before_multisampled_copy(encoder);

   const struct mtl_origin origin = {0};
   for (uint32_t l = 0u; l < layer_count; l++) {
      for (uint32_t y = 0u; y < region->extent.height; y += rows) {
         const struct mtl_size size = {
            .x = region->extent.width,
            .y = MIN2(rows, region->extent.height - y),
            .z = 1u,
         };
         struct mtl_origin src_origin =
            vk_offset_3d_to_mtl_origin(&region->srcOffset);
         struct mtl_origin dst_origin =
            vk_offset_3d_to_mtl_origin(&region->dstOffset);
         src_origin.y += y;
         dst_origin.y += y;

         mtl_copy_from_texture_to_texture(
            encoder, src_plane->mtl_handle,
            region->srcSubresource.baseArrayLayer + l,
            region->srcSubresource.mipLevel, src_origin, size, texture, 0u, 0u,
            origin);
         mtl_barrier_after_encoder_stages(encoder, MTL_STAGE_BLIT,
                                          MTL_STAGE_BLIT,
                                          MTL_VISIBILITY_OPTION_DEVICE);
         mtl_copy_from_texture_to_texture(
            encoder, view, 0u, 0u, origin, size, dst_plane->mtl_handle,
            region->dstSubresource.baseArrayLayer + l,
            region->dstSubresource.mipLevel, dst_origin);
         mtl_barrier_after_encoder_stages(encoder, MTL_STAGE_BLIT,
                                          MTL_STAGE_BLIT,
                                          MTL_VISIBILITY_OPTION_DEVICE);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdCopyImage2(VkCommandBuffer commandBuffer,
                 const VkCopyImageInfo2 *pCopyImageInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(kk_image, src, pCopyImageInfo->srcImage);
   VK_FROM_HANDLE(kk_image, dst, pCopyImageInfo->dstImage);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_BLIT);

   size_t buffer_size = 0u;

   /* Copy as much as we can through Metal's image to image copy that only
    * supports same format and sample count while getting the required buffer
    * size for image->buffer->image copy. */
   for (uint32_t i = 0u; i < pCopyImageInfo->regionCount; ++i) {
      const VkImageCopy2 *region = &pCopyImageInfo->pRegions[i];
      uint8_t src_index =
         kk_image_aspects_to_plane(src, region->srcSubresource.aspectMask);
      uint8_t dst_index =
         kk_image_aspects_to_plane(dst, region->dstSubresource.aspectMask);

      if (can_do_image_to_image_copy(src, src_index, dst, dst_index, region))
         copy_image(cmd, src, src_index, dst, dst_index, region);
      else if (needs_multisampled_format_copy(src, dst))
         copy_multisampled_formats(cmd, src, dst, region);
      else if (!needs_multisampled_aspect_copy(src, dst, region)) {
         struct kk_image_plane *src_plane = &src->planes[src_index];
         enum pipe_format src_format =
            get_aspect_format(src_plane, region->srcSubresource.aspectMask);
         const uint32_t buffer_stride_B =
            util_format_get_stride(src_format, region->extent.width);
         const uint32_t buffer_size_2d_B = util_format_get_2d_size(
            src_format, buffer_stride_B, region->extent.height);
         const uint32_t layer_count = MAX2(
            vk_image_subresource_layer_count(&src->vk, &region->srcSubresource),
            vk_image_subresource_layer_count(&dst->vk,
                                             &region->dstSubresource));
         const uint32_t depth =
            src_plane->layout.depth_px == 1u ||
                  dst->planes[dst_index].layout.depth_px == 1u
               ? 1u
               : region->extent.depth;
         buffer_size = align_uintptr(buffer_size, KK_COPY_BUFFER_ALIGN_B) +
                       (size_t)buffer_size_2d_B * layer_count * depth;
      }
   }

   /* Copy source image to buffer then to the destination image for those
    * regions that image to image was not possible. */
   if (buffer_size) {
      struct kk_ptr buf =
         kk_pool_alloc(cmd, buffer_size, KK_COPY_BUFFER_ALIGN_B);
      if (unlikely(!buf.gpu))
         return;

      size_t buffer_offset = buf.offset;
      for (uint32_t i = 0u; i < pCopyImageInfo->regionCount; ++i) {
         const VkImageCopy2 *region = &pCopyImageInfo->pRegions[i];
         uint8_t src_index =
            kk_image_aspects_to_plane(src, region->srcSubresource.aspectMask);
         uint8_t dst_index =
            kk_image_aspects_to_plane(dst, region->dstSubresource.aspectMask);
         if (!can_do_image_to_image_copy(src, src_index, dst, dst_index,
                                         region) &&
             !needs_multisampled_format_copy(src, dst) &&
             !needs_multisampled_aspect_copy(src, dst, region))
            buffer_offset = copy_through_buffer(
               cmd, src, src_index, dst, dst_index, buf.buffer,
               align_uintptr(buffer_offset, KK_COPY_BUFFER_ALIGN_B), region);
      }
   }

   for (uint32_t i = 0u; i < pCopyImageInfo->regionCount; ++i) {
      const VkImageCopy2 *region = &pCopyImageInfo->pRegions[i];
      if (needs_multisampled_aspect_copy(src, dst, region))
         kk_meta_copy_multisampled_aspect(cmd, src, dst, region);
   }
}
