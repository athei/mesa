/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "mtl_compiler.h"
#include "mtl_format.h"

#include <Metal/MTL4ComputePipeline.h>
#include <Metal/MTL4LibraryDescriptor.h>
#include <Metal/MTL4LibraryFunctionDescriptor.h>
#include <Metal/MTL4RenderPipeline.h>
#include <Metal/MTLDevice.h>

#include <objc/runtime.h>

#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "util/log.h"

#define XXH_INLINE_ALL
#include "util/xxhash.h"

/* All compiles of a process share one compiler service. A shader that crashes
 * it interrupts the compiles beside it, and Metal gives a compile up after
 * four interruptions. An interrupted compile gets one more try while no other
 * compile runs, so that only the shader that crashes the service fails.
 *
 * Metal remembers the failure of an interrupted compile for the life of the
 * process and returns it for the same text without another compile, also from
 * a new library or compiler. A comment more in the text makes it compile again.
 *
 * Compiles hold the lock shared, retries exclusively. It covers one
 * synchronous call into Metal and the use of given_up, and nothing that waits
 * for another thread of the process. */
static pthread_rwlock_t compile_lock = PTHREAD_RWLOCK_INITIALIZER;

/* The names of what was interrupted in its retry too, and so does not stop the
 * other compiles again. Changed with the lock held exclusively. */
static NSMutableSet<NSString *> *given_up;

static bool
was_interrupted(NSError *error)
{
   /* Pipelines: the domain ends in the name of the GPU. A refusal for too much
    * threadgroup memory has code 3. Should another refusal have code 2, it
    * costs one more compile and then fails as well. */
   if ([error.domain hasPrefix:@"AGXMetal"] && error.code == 2)
      return true;

   /* Libraries, whose code is that of any other compile error */
   return [error.localizedDescription containsString:@"XPC_ERROR_CONNECTION_INTERRUPTED"];
}

/* get_name names the source and all options of the compile. compile gets true
 * for the retry, which must not use a text that Metal has seen before. */
static id
compile_with_retry(NSString * (^get_name)(void), NSError **error, id (^compile)(NSError **, bool))
{
   pthread_rwlock_rdlock(&compile_lock);
   id result = compile(error, false);
   pthread_rwlock_unlock(&compile_lock);

   if (result != nil || !was_interrupted(*error))
      return result;

   NSString *name = get_name();
   pthread_rwlock_rdlock(&compile_lock);
   bool retry = ![given_up containsObject:name];
   pthread_rwlock_unlock(&compile_lock);
   if (!retry)
      return nil;

   const char *outcome = "it compiled on its own";
   pthread_rwlock_wrlock(&compile_lock);
   /* Another thread may have given it up in the meantime */
   retry = ![given_up containsObject:name];
   if (retry) {
      result = compile(error, true);
      if (result == nil && was_interrupted(*error)) {
         outcome = "it was on its own too";
         if (given_up == nil)
            given_up = [NSMutableSet new];
         [given_up addObject:name];
      } else if (result == nil) {
         outcome = "on its own it has another error";
      }
   }
   pthread_rwlock_unlock(&compile_lock);

   if (retry)
      mesa_logw("Metal's compiler was interrupted at the %s; %s", [name UTF8String], outcome);

   return result;
}

/* The key of a library's hash of its source and options */
static const char library_hash_key;

static uint64_t
function_hash(MTL4FunctionDescriptor *function)
{
   id<MTLLibrary> lib = ((MTL4LibraryFunctionDescriptor *)function).library;
   return [objc_getAssociatedObject(lib, &library_hash_key) unsignedLongLongValue];
}

/* The key of the descriptor that a library was compiled from. The retry of a
 * pipeline adds to its text, also when the library is from a retry itself. */
static const char library_desc_key;

static id<MTLLibrary>
new_library(id<MTL4Compiler> compiler, MTL4LibraryDescriptor *desc, bool retry, NSError **error)
{
   if (retry) {
      MTL4LibraryDescriptor *again = [[MTL4LibraryDescriptor new] autorelease];
      again.source = [desc.source stringByAppendingString:@"\n// retry\n"];
      again.options = desc.options;
      desc = again;
   }
   id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:desc error:error];
   if (lib != nil)
      objc_setAssociatedObject(lib, &library_desc_key, desc, OBJC_ASSOCIATION_RETAIN);
   return lib;
}

/* The function from a library made for the retry, nil when that failed */
static MTL4FunctionDescriptor *
retry_function(id<MTL4Compiler> compiler, MTL4FunctionDescriptor *function, NSError **error)
{
   MTL4LibraryFunctionDescriptor *old = (MTL4LibraryFunctionDescriptor *)function;
   id<MTLLibrary> lib = new_library(
      compiler, objc_getAssociatedObject(old.library, &library_desc_key), true, error);
   if (lib == nil)
      return nil;

   MTL4LibraryFunctionDescriptor *desc = [[MTL4LibraryFunctionDescriptor new] autorelease];
   desc.name = old.name;
   desc.library = [lib autorelease];
   return desc;
}

/* Compiler */
mtl_compiler *
mtl_new_compiler(mtl_device *device)
{
   @autoreleasepool {
      id<MTLDevice> dev = (id<MTLDevice>)device;

      MTL4CompilerDescriptor *desc = [[MTL4CompilerDescriptor new] autorelease];

      NSError *error;
      id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:desc error:&error];

      if (compiler == nil) {
         fprintf(stderr, "Failed to create MTL4Compiler: %s\n", [error.localizedDescription UTF8String]);
      }

      return compiler;
   }
}

/* Library */
mtl_library *
mtl_new_library(mtl_compiler *compiler, const char *src,
                enum mtl_language_version msl_version,
                enum mtl_math_mode math_mode,
                enum mtl_math_floating_point_functions math_fp_fns,
                bool preserve_invariance)
{
   @autoreleasepool {
      id<MTL4Compiler> comp = (id<MTL4Compiler>)compiler;
      NSString *ns_src = [NSString stringWithCString:src encoding:NSASCIIStringEncoding];

      MTLCompileOptions *opts = [[MTLCompileOptions new] autorelease];
      opts.languageVersion = (MTLLanguageVersion)msl_version;
      opts.mathMode = (MTLMathMode)math_mode;
      opts.mathFloatingPointFunctions = (MTLMathFloatingPointFunctions)math_fp_fns;
      opts.preserveInvariance = preserve_invariance;

      MTL4LibraryDescriptor *desc = [[MTL4LibraryDescriptor new] autorelease];
      desc.source = ns_src;
      desc.options = opts;

      const uint32_t options[] = {msl_version, math_mode, math_fp_fns, preserve_invariance};
      uint64_t hash = XXH64(src, strlen(src), XXH64(options, sizeof(options), 0));

      NSError *error = nil;
      id<MTLLibrary> lib = compile_with_retry(
         ^{ return [NSString stringWithFormat:@"library %016" PRIx64, hash]; }, &error,
         ^id(NSError **err, bool retry) { return new_library(comp, desc, retry, err); });

      if (lib == nil) {
         fprintf(stderr, "Failed to create MTLLibrary: %s\n", [error.localizedDescription UTF8String]);

         const char *dir = getenv("MESA_KK_FAILED_MSL_DIR");
         if (dir) {
            static _Atomic uint32_t count;
            char path[PATH_MAX];
            snprintf(path, sizeof(path), "%s/%d-%u.metal", dir, getpid(), count++);
            FILE *f = fopen(path, "w");
            if (f) {
               fputs(src, f);
               fclose(f);
               fprintf(stderr, "MSL written to %s\n", path);
            }
         }
      }

      if (lib != nil)
         objc_setAssociatedObject(lib, &library_hash_key, @(hash), OBJC_ASSOCIATION_RETAIN);

      return lib;
   }
}

mtl_function_descriptor *
mtl_new_library_function_descriptor(mtl_library *library, const char *entry_point)
{
   @autoreleasepool {
      id<MTLLibrary> lib = (id<MTLLibrary>)library;
      NSString *ns_entry_point = [NSString stringWithCString:entry_point encoding:NSASCIIStringEncoding];

      MTL4LibraryFunctionDescriptor *desc = [MTL4LibraryFunctionDescriptor new];
      desc.name = ns_entry_point;
      desc.library = lib;
      return desc;
   }
}

/* Compute pipeline */
mtl_compute_pipeline_state *
mtl_new_compute_pipeline_state(mtl_compiler *compiler,
                               mtl_function_descriptor *function,
                               uint64_t max_total_threads_per_threadgroup)
{
   @autoreleasepool {
      id<MTL4Compiler> comp = (id<MTL4Compiler>)compiler;

      MTL4ComputePipelineDescriptor *desc = [[MTL4ComputePipelineDescriptor new] autorelease];
      desc.computeFunctionDescriptor = (MTL4FunctionDescriptor *)function;
      desc.maxTotalThreadsPerThreadgroup = max_total_threads_per_threadgroup;

      NSError *error = nil;
      id<MTLComputePipelineState> pipeline = compile_with_retry(
         ^{
            return [NSString stringWithFormat:@"compute pipeline of library %016" PRIx64 " for %" PRIu64 " threads",
                                              function_hash(desc.computeFunctionDescriptor),
                                              max_total_threads_per_threadgroup];
         },
         &error, ^id(NSError **err, bool retry) {
            if (retry) {
               desc.computeFunctionDescriptor =
                  retry_function(comp, desc.computeFunctionDescriptor, err);
               if (desc.computeFunctionDescriptor == nil)
                  return nil;
            }
            return [comp newComputePipelineStateWithDescriptor:desc compilerTaskOptions:nil error:err];
         });

      if (pipeline == nil) {
         fprintf(stderr, "Failed to create MTLComputePipelineState: %s\n", [error.localizedDescription UTF8String]);
      }

      return pipeline;
   }
}

uint64_t
mtl_compute_pipeline_static_threadgroup_memory(
   mtl_compute_pipeline_state *pipeline)
{
   @autoreleasepool {
      return ((id<MTLComputePipelineState>)pipeline)
         .staticThreadgroupMemoryLength;
   }
}

/* Render pipeline descriptor */
mtl_render_pipeline_descriptor *
mtl_new_render_pipeline_descriptor()
{
   @autoreleasepool {
      return [MTL4RenderPipelineDescriptor new];
   }
}

void
mtl_render_pipeline_descriptor_set_vertex_shader(mtl_render_pipeline_descriptor *descriptor,
                                                 mtl_function_descriptor *shader)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.vertexFunctionDescriptor = (MTL4FunctionDescriptor *)shader;
   }
}

void
mtl_render_pipeline_descriptor_set_fragment_shader(mtl_render_pipeline_descriptor *descriptor,
                                                   mtl_function_descriptor *shader)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.fragmentFunctionDescriptor = (MTL4FunctionDescriptor *)shader;
   }
}

void
mtl_render_pipeline_descriptor_set_input_primitive_topology(mtl_render_pipeline_descriptor *descriptor,
                                                            enum mtl_primitive_topology_class class)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.inputPrimitiveTopology = (MTLPrimitiveTopologyClass)class;
   }
}

void
mtl_render_pipeline_descriptor_set_color_attachment_format(mtl_render_pipeline_descriptor *descriptor,
                                                           uint8_t index,
                                                           enum mtl_pixel_format format)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.colorAttachments[index].pixelFormat = (MTLPixelFormat)format;
   }
}

void
mtl_render_pipeline_descriptor_set_raster_sample_count(mtl_render_pipeline_descriptor *descriptor,
                                                       uint32_t sample_count)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.rasterSampleCount = sample_count;
   }
}

void
mtl_render_pipeline_descriptor_set_alpha_to_coverage(mtl_render_pipeline_descriptor *descriptor,
                                                     bool enabled)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.alphaToCoverageState = enabled ? MTL4AlphaToCoverageStateEnabled
                                          : MTL4AlphaToCoverageStateDisabled;
   }
}

void
mtl_render_pipeline_descriptor_set_alpha_to_one(mtl_render_pipeline_descriptor *descriptor,
                                                bool enabled)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.alphaToOneState = enabled ? MTL4AlphaToOneStateEnabled
                                     : MTL4AlphaToOneStateDisabled;
   }
}

void
mtl_render_pipeline_descriptor_set_color_attachment_blend(mtl_render_pipeline_descriptor *descriptor,
                                                          uint8_t index,
                                                          const struct mtl_color_attachment_blend *blend)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      MTL4RenderPipelineColorAttachmentDescriptor *att = desc.colorAttachments[index];
      att.writeMask = (MTLColorWriteMask)blend->write_mask;
      att.blendingState = blend->blend_enable ? MTL4BlendStateEnabled
                                              : MTL4BlendStateDisabled;
      if (blend->blend_enable) {
         att.sourceRGBBlendFactor = (MTLBlendFactor)blend->src_rgb;
         att.destinationRGBBlendFactor = (MTLBlendFactor)blend->dst_rgb;
         att.rgbBlendOperation = (MTLBlendOperation)blend->rgb_op;
         att.sourceAlphaBlendFactor = (MTLBlendFactor)blend->src_alpha;
         att.destinationAlphaBlendFactor = (MTLBlendFactor)blend->dst_alpha;
         att.alphaBlendOperation = (MTLBlendOperation)blend->alpha_op;
      }
   }
}

void
mtl_render_pipeline_descriptor_set_rasterization_enabled(mtl_render_pipeline_descriptor *descriptor,
                                                         bool enabled)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.rasterizationEnabled = enabled;
   }
}

void
mtl_render_pipeline_descriptor_set_max_vertex_amplification_count(mtl_render_pipeline_descriptor *descriptor,
                                                                  uint32_t count)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.maxVertexAmplificationCount = count;
   }
}

void
mtl_render_pipeline_descriptor_set_support_indirect_command_buffers(mtl_render_pipeline_descriptor *descriptor,
                                                                    bool enabled)
{
   @autoreleasepool {
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;
      desc.supportIndirectCommandBuffers =
         enabled ? MTL4IndirectCommandBufferSupportStateEnabled
                 : MTL4IndirectCommandBufferSupportStateDisabled;
   }
}

/* Covers all that the functions above set, apart from the shaders */
static uint64_t
render_options_hash(MTL4RenderPipelineDescriptor *desc)
{
   const uint64_t options[] = {
      desc.inputPrimitiveTopology,
      desc.rasterSampleCount,
      desc.alphaToCoverageState,
      desc.alphaToOneState,
      desc.rasterizationEnabled,
      desc.maxVertexAmplificationCount,
      desc.supportIndirectCommandBuffers,
   };
   uint64_t hash = XXH64(options, sizeof(options), 0);

   for (uint32_t i = 0; i < 8; i++) {
      MTL4RenderPipelineColorAttachmentDescriptor *att = desc.colorAttachments[i];
      const uint64_t attachment[] = {
         att.pixelFormat,
         att.writeMask,
         att.blendingState,
         att.sourceRGBBlendFactor,
         att.destinationRGBBlendFactor,
         att.rgbBlendOperation,
         att.sourceAlphaBlendFactor,
         att.destinationAlphaBlendFactor,
         att.alphaBlendOperation,
      };
      hash = XXH64(attachment, sizeof(attachment), hash);
   }

   return hash;
}

/* Render pipeline */
mtl_render_pipeline_state *
mtl_new_render_pipeline(mtl_compiler *compiler, mtl_render_pass_descriptor *descriptor,
                        bool report_failure)
{
   @autoreleasepool {
      id<MTL4Compiler> comp = (id<MTL4Compiler>)compiler;
      MTL4RenderPipelineDescriptor *desc = (MTL4RenderPipelineDescriptor *)descriptor;

      NSError *error = nil;
      id<MTLRenderPipelineState> pipeline = compile_with_retry(
         ^{
            return [NSString stringWithFormat:@"render pipeline of libraries %016" PRIx64 " and %016" PRIx64
                                               " with options %016" PRIx64,
                                              function_hash(desc.vertexFunctionDescriptor),
                                              function_hash(desc.fragmentFunctionDescriptor),
                                              render_options_hash(desc)];
         },
         &error, ^id(NSError **err, bool retry) {
            MTL4RenderPipelineDescriptor *d = desc;
            if (retry) {
               d = [[desc copy] autorelease];
               d.vertexFunctionDescriptor =
                  retry_function(comp, desc.vertexFunctionDescriptor, err);
               if (d.vertexFunctionDescriptor == nil)
                  return nil;
               if (desc.fragmentFunctionDescriptor != nil) {
                  d.fragmentFunctionDescriptor =
                     retry_function(comp, desc.fragmentFunctionDescriptor, err);
                  if (d.fragmentFunctionDescriptor == nil)
                     return nil;
               }
            }
            return [comp newRenderPipelineStateWithDescriptor:d compilerTaskOptions:nil error:err];
         });

      if (pipeline == nil && report_failure) {
         fprintf(stderr, "Failed to create MTLRenderPipelineState: %s\n", [error.localizedDescription UTF8String]);
      }

      return pipeline;
   }
}
