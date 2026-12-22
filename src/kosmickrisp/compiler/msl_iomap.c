/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

/* This file primarily concerns itself with mapping from the NIR (and Vulkan)
 * model of I/O to the Metal one. */

#include "msl_private.h"
#include "nir_to_msl.h"

#include "nir_builder.h"

/* Mapping from alu type to Metal scalar type */
static const char *
alu_type_to_string(nir_alu_type type)
{
   switch (type) {
   case nir_type_uint8:
      return "uchar";
   case nir_type_uint16:
      return "ushort";
   case nir_type_uint32:
      return "uint";
   case nir_type_uint64:
      return "ulong";
   case nir_type_int8:
      return "char";
   case nir_type_int16:
      return "short";
   case nir_type_int32:
      return "int";
   case nir_type_int64:
      return "long";
   case nir_type_float16:
      return "half";
   case nir_type_float32:
      return "float";
   default:
      UNREACHABLE("Unsupported nir_alu_type");
   }
};

/* Type suffix for a vector of a given size. */
static const char *vector_suffixes[] = {
   [1] = "",
   [2] = "2",
   [3] = "3",
   [4] = "4",
};

/* The type names of the generated output structs */
static const char *VERTEX_OUTPUT_TYPE = "VertexOut";
static const char *FRAGMENT_OUTPUT_TYPE = "FragmentOut";

/* Mapping from NIR's varying slots to the generated struct member name */
static const struct {
   const char *name;
   bool user;
   bool scalarized;
} VARYING_SLOT_INFO[NUM_TOTAL_VARYING_SLOTS] = {
   [VARYING_SLOT_POS] = {"position"},
   [VARYING_SLOT_PSIZ] = {"point_size"},
   [VARYING_SLOT_PRIMITIVE_ID] = {"primitive_id"},
   [VARYING_SLOT_LAYER] = {"render_target_array_index"},
   [VARYING_SLOT_VIEWPORT] = {"viewport_array_index"},
   [VARYING_SLOT_CLIP_DIST0] = {"clip_0", .user = true, .scalarized = true},
   [VARYING_SLOT_CLIP_DIST1] = {"clip_1", .user = true, .scalarized = true},
   [VARYING_SLOT_CULL_DIST0] = {"cull_0", .user = true, .scalarized = true},
   [VARYING_SLOT_CULL_DIST1] = {"cull_1", .user = true, .scalarized = true},
   [VARYING_SLOT_CULL_PRIMITIVE] = {"cull_primitive_0", .user = true,
                                    .scalarized = true},
   /* Using cull primitive slots to emulate cull distances in fragment shader,
    * which may extend to one varying extra (which is otherwise unused) */
   [VARYING_SLOT_CULL_PRIMITIVE + 1] = {"cull_primitive_1", .user = true,
                                        .scalarized = true},
   [VARYING_SLOT_VAR0] = {"vary_00", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR1] = {"vary_01", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR2] = {"vary_02", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR3] = {"vary_03", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR4] = {"vary_04", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR5] = {"vary_05", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR6] = {"vary_06", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR7] = {"vary_07", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR8] = {"vary_08", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR9] = {"vary_09", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR10] = {"vary_10", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR11] = {"vary_11", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR12] = {"vary_12", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR13] = {"vary_13", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR14] = {"vary_14", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR15] = {"vary_15", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR16] = {"vary_16", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR17] = {"vary_17", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR18] = {"vary_18", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR19] = {"vary_19", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR20] = {"vary_20", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR21] = {"vary_21", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR22] = {"vary_22", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR23] = {"vary_23", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR24] = {"vary_24", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR25] = {"vary_25", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR26] = {"vary_26", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR27] = {"vary_27", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR28] = {"vary_28", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR29] = {"vary_29", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR30] = {"vary_30", .user = true, .scalarized = true},
   [VARYING_SLOT_VAR31] = {"vary_31", .user = true, .scalarized = true},
};

static void
varying_slot_name(struct nir_to_msl_ctx *ctx, unsigned location,
                  unsigned component)
{
   if (VARYING_SLOT_INFO[location].scalarized) {
      P(ctx, "%s_%c", VARYING_SLOT_INFO[location].name, "xyzw"[component]);
   } else {
      P(ctx, "%s", VARYING_SLOT_INFO[location].name);
   }
}

static void
varying_slot_semantic(struct nir_to_msl_ctx *ctx, unsigned location,
                      unsigned component)
{
   if (VARYING_SLOT_INFO[location].user) {
      P(ctx, "[[user(");
      varying_slot_name(ctx, location, component);
      P(ctx, ")]]");
   } else {
      P(ctx, "[[");
      varying_slot_name(ctx, location, component);
      P(ctx, "]]");
   }
}

/* Mapping from NIR fragment output slot to MSL struct member name */
static const char *FS_OUTPUT_NAME[] = {
   [FRAG_RESULT_DEPTH] = "depth_out",
   [FRAG_RESULT_STENCIL] = "stencil_out",
   [FRAG_RESULT_SAMPLE_MASK] = "sample_mask_out",
   [FRAG_RESULT_DATA0] = "color_0",
   [FRAG_RESULT_DATA1] = "color_1",
   [FRAG_RESULT_DATA2] = "color_2",
   [FRAG_RESULT_DATA3] = "color_3",
   [FRAG_RESULT_DATA4] = "color_4",
   [FRAG_RESULT_DATA5] = "color_5",
   [FRAG_RESULT_DATA6] = "color_6",
   [FRAG_RESULT_DATA7] = "color_7",
};

/* Mapping from NIR fragment output slot to MSL struct member attribute */
static const char *FS_OUTPUT_SEMANTIC[] = {
   [FRAG_RESULT_DEPTH] = "", // special case, depends on depth layout
   [FRAG_RESULT_STENCIL] = "stencil", [FRAG_RESULT_SAMPLE_MASK] = "sample_mask",
   [FRAG_RESULT_DATA0] = "color(0)",  [FRAG_RESULT_DATA1] = "color(1)",
   [FRAG_RESULT_DATA2] = "color(2)",  [FRAG_RESULT_DATA3] = "color(3)",
   [FRAG_RESULT_DATA4] = "color(4)",  [FRAG_RESULT_DATA5] = "color(5)",
   [FRAG_RESULT_DATA6] = "color(6)",  [FRAG_RESULT_DATA7] = "color(7)",
};

const char *depth_layout_arg[8] = {
   [FRAG_DEPTH_LAYOUT_ANY] = "any",
   [FRAG_DEPTH_LAYOUT_GREATER] = "greater",
   [FRAG_DEPTH_LAYOUT_LESS] = "less",
   [FRAG_DEPTH_LAYOUT_UNCHANGED] = "any",
};

/* Generate the struct definition for the vertex shader return value */
static void
vs_output_block(nir_shader *shader, struct nir_to_msl_ctx *ctx)
{
   P(ctx, "struct %s {\n", VERTEX_OUTPUT_TYPE);
   ctx->indentlevel++;
   u_foreach_bit64(location, shader->info.outputs_written) {
      struct io_slot_info info = ctx->outputs_info[location];
      if (VARYING_SLOT_INFO[location].scalarized) {
         for (unsigned c = 0; c < info.num_components; c++) {
            nir_alu_type type = info.component_mask & BITFIELD_BIT(c)
                                   ? info.components[c].type
                                   : nir_type_float32;
            P_IND(ctx, "%s ", alu_type_to_string(type));
            varying_slot_name(ctx, location, c);
            P(ctx, " ");
            varying_slot_semantic(ctx, location, c);
            P(ctx, ";\n");
         }
         continue;
      }
      P_IND(ctx, "%s%s ", alu_type_to_string(info.type),
            vector_suffixes[info.num_components]);
      varying_slot_name(ctx, location, 0);
      P(ctx, " ");
      /* Fast math can compute the same position differently in two vertex
       * shaders, and a depth prepass followed by an EQUAL depth test needs
       * them to match. The library must enable preserveInvariance too. */
      if (location == VARYING_SLOT_POS) {
         P(ctx, "[[position, invariant]]");
      } else {
         varying_slot_semantic(ctx, location, 0);
      }
      P(ctx, ";\n");
   }

   if (shader->info.clip_distance_array_size)
      P_IND(ctx, "float gl_ClipDistance [[clip_distance]] [%d];\n",
            shader->info.clip_distance_array_size);
   ctx->indentlevel--;
   P(ctx, "};\n");
}

static const char *
fs_input_interpolant_mode(const struct io_component_info *info)
{
   switch (info->interpolation) {
   case INTERP_MODE_SMOOTH:
      return "interpolation::perspective";
   case INTERP_MODE_NOPERSPECTIVE:
      return "interpolation::no_perspective";
   default:
      UNREACHABLE("Only perspective and no-perspective are allowed");
   }
}

static const char *
fs_input_qualifier(const struct io_component_info *info)
{
   switch (info->interpolation) {
   case INTERP_MODE_NOPERSPECTIVE:
      if (info->centroid)
         return "[[centroid_no_perspective]]";
      else if (info->sample)
         return "[[sample_no_perspective]]";
      else
         return "[[center_no_perspective]]";
   case INTERP_MODE_FLAT:
      return "[[flat]]";
   default:
      if (info->centroid)
         return "[[centroid_perspective]]";
      else if (info->sample)
         return "[[sample_perspective]]";
      return "";
   }
}

static void
fs_input_member(struct nir_to_msl_ctx *ctx, uint64_t location,
                unsigned component, const struct io_component_info *info,
                const char *vector_suffix)
{
   const char *type = alu_type_to_string(info->type);
   if (info->uses_interpolant) {
      P_IND(ctx, "interpolant<%s%s, %s> ", type, vector_suffix,
            fs_input_interpolant_mode(info));
      varying_slot_name(ctx, location, component);
      P(ctx, " ");
      varying_slot_semantic(ctx, location, component);
      P(ctx, ";\n");
   } else {
      P_IND(ctx, "%s%s ", type, vector_suffix);
      varying_slot_name(ctx, location, component);
      P(ctx, " ");
      varying_slot_semantic(ctx, location, component);
      P(ctx, " %s;\n", fs_input_qualifier(info));
   }
}

/* Generate the struct definition for the fragment shader input argument */
static void
fs_input_block(nir_shader *shader, struct nir_to_msl_ctx *ctx)
{
   P(ctx, "struct FragmentIn {\n");
   ctx->indentlevel++;
   u_foreach_bit64(location, shader->info.inputs_read) {
      struct io_slot_info *info = &ctx->inputs_info[location];
      if (VARYING_SLOT_INFO[location].scalarized) {
         u_foreach_bit(c, info->component_mask)
            fs_input_member(ctx, location, c, &info->components[c], "");
      } else {
         struct io_component_info slot = {
            .type = info->type,
            .interpolation = info->interpolation,
            .centroid = info->centroid,
            .sample = info->sample,
            .uses_interpolant = info->uses_interpolant,
         };
         fs_input_member(ctx, location, 0, &slot,
                         vector_suffixes[info->num_components]);
      }
   }

   /* Enable reading from framebuffer. The driver compiles the text again with
    * KK_MISSING_COLORS, a mask of color attachments, for render passes without
    * them: Metal refuses pipelines that read such an attachment. */
   u_foreach_bit64(location, shader->info.outputs_read) {
      struct io_slot_info info = ctx->outputs_info[location];
      const char *type = alu_type_to_string(info.type);
      const char *vector_suffix = vector_suffixes[info.num_components];
      const char *name = FS_OUTPUT_NAME[location];

      assert(location >= FRAG_RESULT_DATA0);
      P(ctx, "#if KK_MISSING_COLORS & %u\n",
        1u << (location - FRAG_RESULT_DATA0));
      P(ctx, "#define in_%s %s%s(0)\n", name, type, vector_suffix);
      P(ctx, "#else\n");
      P(ctx, "#define in_%s in.%s\n", name, name);
      P_IND(ctx, "%s%s %s [[%s]];\n", type, vector_suffix, name,
            FS_OUTPUT_SEMANTIC[location]);
      P(ctx, "#endif\n");
   }

   ctx->indentlevel--;
   P(ctx, "};\n");
}

/* Generate the struct definition for the fragment shader return value */
static void
fs_output_block(nir_shader *shader, struct nir_to_msl_ctx *ctx)
{
   P_IND(ctx, "struct %s {\n", FRAGMENT_OUTPUT_TYPE);
   ctx->indentlevel++;
   u_foreach_bit64(location, shader->info.outputs_written) {
      struct io_slot_info info = ctx->outputs_info[location];
      const char *type = alu_type_to_string(info.type);
      const char *vector_suffix = vector_suffixes[info.num_components];
      P_IND(ctx, "%s%s ", type, vector_suffix);
      if (location == FRAG_RESULT_DEPTH) {
         enum gl_frag_depth_layout depth_layout = shader->info.fs.depth_layout;
         assert(depth_layout_arg[depth_layout]);
         P(ctx, "%s [[depth(%s)]];\n", FS_OUTPUT_NAME[location],
           depth_layout_arg[depth_layout]);
      } else {
         // TODO: scalarized fs outputs
         P(ctx, "%s [[%s]];\n", FS_OUTPUT_NAME[location],
           FS_OUTPUT_SEMANTIC[location]);
      }
   }
   ctx->indentlevel--;
   P_IND(ctx, "};\n")
}

struct gather_ctx {
   struct io_slot_info *input;
   struct io_slot_info *output;
};

static bool
msl_nir_gather_io_info(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   struct gather_ctx *ctx = (struct gather_ctx *)data;
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_interpolated_input: {
      unsigned component = nir_intrinsic_component(intrin);
      struct nir_io_semantics io = nir_intrinsic_io_semantics(intrin);
      assert(io.num_slots == 1u && "We don't support arrays");

      unsigned location = nir_src_as_uint(intrin->src[1u]) + io.location;
      ctx->input[location].type = nir_intrinsic_dest_type(intrin);
      ctx->input[location].num_components =
         MAX2(ctx->input[location].num_components,
              intrin->num_components + component);
      assert(ctx->input[location].num_components <= 4u &&
             "Cannot have more than a vec4");

      nir_intrinsic_instr *interp_intrin =
         nir_src_as_intrinsic(intrin->src[0u]);
      ctx->input[location].interpolation =
         nir_intrinsic_interp_mode(interp_intrin);
      ctx->input[location].centroid =
         interp_intrin->intrinsic == nir_intrinsic_load_barycentric_centroid;
      ctx->input[location].sample =
         interp_intrin->intrinsic == nir_intrinsic_load_barycentric_sample;
      ctx->input[location].uses_interpolant |=
         interp_intrin->intrinsic == nir_intrinsic_load_barycentric_at_sample ||
         interp_intrin->intrinsic == nir_intrinsic_load_barycentric_at_offset;
      for (unsigned c = 0; c < intrin->num_components; c++) {
         struct io_component_info *comp =
            &ctx->input[location].components[component + c];
         comp->type = nir_intrinsic_dest_type(intrin);
         comp->interpolation = nir_intrinsic_interp_mode(interp_intrin);
         comp->centroid = interp_intrin->intrinsic ==
                          nir_intrinsic_load_barycentric_centroid;
         comp->sample =
            interp_intrin->intrinsic == nir_intrinsic_load_barycentric_sample;
         comp->uses_interpolant |=
            interp_intrin->intrinsic ==
               nir_intrinsic_load_barycentric_at_sample ||
            interp_intrin->intrinsic == nir_intrinsic_load_barycentric_at_offset;
      }
      ctx->input[location].component_mask |=
         BITFIELD_RANGE(component, intrin->num_components);
      break;
   }
   case nir_intrinsic_load_input: {
      unsigned component = nir_intrinsic_component(intrin);
      struct nir_io_semantics io = nir_intrinsic_io_semantics(intrin);
      assert(io.num_slots == 1u && "We don't support arrays");

      unsigned location = nir_src_as_uint(intrin->src[0u]) + io.location;
      ctx->input[location].type = nir_intrinsic_dest_type(intrin);
      ctx->input[location].interpolation = INTERP_MODE_FLAT;
      ctx->input[location].num_components =
         MAX2(ctx->input[location].num_components,
              intrin->num_components + component);
      assert(ctx->input[location].num_components <= 4u &&
             "Cannot have more than a vec4");
      for (unsigned c = 0; c < intrin->num_components; c++) {
         ctx->input[location].components[component + c] =
            (struct io_component_info){
               .type = nir_intrinsic_dest_type(intrin),
               .interpolation = INTERP_MODE_FLAT,
            };
      }
      ctx->input[location].component_mask |=
         BITFIELD_RANGE(component, intrin->num_components);
      break;
   }
   case nir_intrinsic_load_output: {
      unsigned component = nir_intrinsic_component(intrin);
      struct nir_io_semantics io = nir_intrinsic_io_semantics(intrin);
      assert(io.num_slots == 1u && "We don't support arrays");

      unsigned location = nir_src_as_uint(intrin->src[0u]) + io.location;
      ctx->output[location].type = nir_intrinsic_dest_type(intrin);
      ctx->output[location].num_components =
         MAX2(ctx->output[location].num_components,
              intrin->num_components + component);
      assert(ctx->output[location].num_components <= 4u &&
             "Cannot have more than a vec4");
      break;
   }
   case nir_intrinsic_store_output: {
      unsigned component = nir_intrinsic_component(intrin);
      unsigned write_mask = nir_intrinsic_write_mask(intrin);
      struct nir_io_semantics io = nir_intrinsic_io_semantics(intrin);
      assert(io.num_slots == 1u && "We don't support arrays");

      /* Due to nir_lower_blend that doesn't generate intrinsics with the same
       * num_components as destination, we need to compute current store's
       * num_components using offset and mask. */
      unsigned num_components = component + 1u;
      unsigned mask_left_most_index = 0u;
      for (unsigned i = 0u; i < intrin->num_components; ++i) {
         if ((write_mask >> i) & 1u)
            mask_left_most_index = i;
      }
      num_components += mask_left_most_index;
      unsigned location = nir_src_as_uint(intrin->src[1u]) + io.location;
      ctx->output[location].type = nir_intrinsic_src_type(intrin);
      ctx->output[location].num_components =
         MAX3(ctx->output[location].num_components, num_components,
              intrin->num_components);
      u_foreach_bit(c, write_mask) {
         if (component + c >= 4u)
            continue;
         ctx->output[location].components[component + c].type =
            nir_intrinsic_src_type(intrin);
         ctx->output[location].component_mask |= BITFIELD_BIT(component + c);
      }
      assert(ctx->output[location].num_components <= 4u &&
             "Cannot have more than a vec4");
      break;
   }
   default:
      break;
   }

   return false;
}

void
msl_gather_io_info(struct nir_to_msl_ctx *ctx,
                   struct io_slot_info *info_array_input,
                   struct io_slot_info *info_array_output)
{
   struct gather_ctx gather_ctx = {
      .input = info_array_input,
      .output = info_array_output,
   };
   nir_shader_intrinsics_pass(ctx->shader, msl_nir_gather_io_info,
                              nir_metadata_all, &gather_ctx);
}

/* Generate all the struct definitions needed for shader I/O */
void
msl_emit_io_blocks(struct nir_to_msl_ctx *ctx, nir_shader *shader)
{
   switch (ctx->shader->info.stage) {
   case MESA_SHADER_VERTEX:
      vs_output_block(shader, ctx);
      break;
   case MESA_SHADER_FRAGMENT:
      fs_input_block(shader, ctx);
      fs_output_block(shader, ctx);
      break;
   case MESA_SHADER_COMPUTE:
   case MESA_SHADER_TESS_CTRL:
      break;
   default:
      assert(0);
   }
   // TODO_KOSMICKRISP This should not exist. We need to create input structs in
   // nir that will later be translated
   P(ctx, "struct Buffer {\n");
   ctx->indentlevel++;
   P_IND(ctx, "uint64_t contents[1];\n"); // TODO_KOSMICKRISP This should not be
                                          // a cpu pointer
   ctx->indentlevel--;
   P(ctx, "};\n")

   P(ctx, "struct SamplerTable {\n");
   ctx->indentlevel++;
   P_IND(ctx, "sampler handles[%d];\n", MSL_MAX_SAMPLERS);
   ctx->indentlevel--;
   P(ctx, "};\n")
}

void
msl_emit_output_var(struct nir_to_msl_ctx *ctx, nir_shader *shader)
{
   switch (shader->info.stage) {
   case MESA_SHADER_VERTEX:
      P_IND(ctx, "%s out = {};\n", VERTEX_OUTPUT_TYPE);
      break;
   case MESA_SHADER_FRAGMENT:
      P_IND(ctx, "%s out = {};\n", FRAGMENT_OUTPUT_TYPE);

      /* Load inputs to output */
      uint64_t actual_io =
         shader->info.outputs_read & shader->info.outputs_written;
      u_foreach_bit64(location, actual_io) {
         P_IND(ctx, "out.%s = in_%s;\n", FS_OUTPUT_NAME[location],
               FS_OUTPUT_NAME[location]);
      }
      break;
   default:
      break;
   }
}

void
msl_output_name(struct nir_to_msl_ctx *ctx, unsigned location,
                unsigned component, bool load_from_input)
{
   if (load_from_input) {
      P(ctx, "in_");
   } else {
      P(ctx, "out.");
   }
   switch (ctx->shader->info.stage) {
   case MESA_SHADER_VERTEX:
      varying_slot_name(ctx, location, component);
      break;
   case MESA_SHADER_FRAGMENT:
      P(ctx, "%s", FS_OUTPUT_NAME[location]);
      break;
   default:
      UNREACHABLE("Invalid shader stage");
   }
}

void
msl_input_name(struct nir_to_msl_ctx *ctx, unsigned location,
               unsigned component)
{
   P(ctx, "in.");
   switch (ctx->shader->info.stage) {
   case MESA_SHADER_FRAGMENT:
      varying_slot_name(ctx, location, component);
      break;
   default:
      UNREACHABLE("Invalid shader stage");
   }
}

uint32_t
msl_input_num_components(struct nir_to_msl_ctx *ctx, uint32_t location)
{
   if (ctx->shader->info.stage == MESA_SHADER_FRAGMENT &&
       VARYING_SLOT_INFO[location].scalarized)
      return 1;
   else
      return ctx->inputs_info[location].num_components;
}

bool
msl_input_uses_interpolant(struct nir_to_msl_ctx *ctx, uint32_t location,
                           uint32_t component)
{
   if (VARYING_SLOT_INFO[location].scalarized)
      return ctx->inputs_info[location].components[component].uses_interpolant;
   return ctx->inputs_info[location].uses_interpolant;
}

uint32_t
msl_output_num_components(struct nir_to_msl_ctx *ctx, uint32_t location)
{
   if (ctx->shader->info.stage == MESA_SHADER_VERTEX &&
       VARYING_SLOT_INFO[location].scalarized)
      return 1;
   else
      return ctx->outputs_info[location].num_components;
}
