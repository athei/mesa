/*
 * Copyright 2026 David Andrews
 * Copyright 2026 Alexander Theißen
 * SPDX-License-Identifier: MIT
 */

#include "kk_sampler_flags.h"
#include "msl_private.h"
#include "nir.h"

/* Emulates samplers with a min or max reduction for GPUs without them. Each
 * kind of texture has a function of its own, which the samples call when the
 * sampler has a reduction. Metal takes many times longer to compile a shader
 * with the emulation written out in each sample. The functions are not marked
 * noinline: a call that stays one makes a shader up to twice as slow, also
 * with samplers that have no reduction.
 *
 * The texels a filter reads are the ones it gives a weight, and each is read
 * at its center, so that the filter of the sampler returns it as it is. A
 * sampler that reads a single texel has nothing to reduce: done is false, and
 * the sample goes on as without a reduction.
 */

struct minmax_kind {
   const char *dim;
   const char *texel;
   unsigned num_dims;
   bool is_array;
   bool is_cube;
   bool is_sparse;
   char name[32];
};

static struct minmax_kind
get_kind(const nir_tex_instr *tex)
{
   const bool half = nir_alu_type_get_type_size(tex->dest_type) == 16;
   struct minmax_kind kind = {
      .dim = tex->sampler_dim == GLSL_SAMPLER_DIM_3D     ? "3d"
             : tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE ? "cube"
                                                         : "2d",
      .texel = half ? "half" : "float",
      .num_dims = tex->sampler_dim == GLSL_SAMPLER_DIM_3D ? 3 : 2,
      .is_array = tex->is_array,
      .is_cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE,
      .is_sparse = tex->is_sparse,
   };
   snprintf(kind.name, sizeof(kind.name), "%s%s_%s%s", kind.dim,
            kind.is_array ? "_array" : "", kind.texel,
            kind.is_sparse ? "_sparse" : "");
   return kind;
}

void
msl_sampler_minmax_name(struct nir_to_msl_ctx *ctx, const nir_tex_instr *tex)
{
   P(ctx, "%s", get_kind(tex).name);
}

static const char lod_functions[] =
   "static float kk_minmax_clamp_lod(float lod, uint3 state)\n"
   "{\n"
   "#pragma METAL fp math_mode(safe)\n"
   "    return fmin(fmax(lod, float(as_type<half>(ushort(state.y)))),\n"
   "                float(as_type<half>(ushort(state.z))));\n"
   "}\n"
   /* As nir_texop_lod answers for the sampler */
   "static float kk_minmax_implicit_lod(float lod, uint levels, uint3 state)\n"
   "{\n"
   "#pragma METAL fp math_mode(safe)\n"
   "    lod = kk_minmax_clamp_lod(lod, state);\n"
   "    lod = clamp(lod, 0.0f, float(levels - 1u));\n"
   "    return state.x & %uu ? lod : ceil(lod + 0.5f) - 1.0f;\n"
   "}\n"
   "template <typename V>\n"
   "static float kk_minmax_gradient_lod(V ddx, V ddy, V size)\n"
   "{\n"
   "#pragma METAL fp math_mode(safe)\n"
   "    ddx *= size;\n"
   "    ddy *= size;\n"
   "    return 0.5f * log2(fmax(dot(ddx, ddx), dot(ddy, ddy)));\n"
   "}\n";

static const char cube_functions[] =
   "struct kk_minmax_face {\n"
   "    bool x_major, y_major;\n"
   "    float3 sign;\n"
   "};\n"
   "static float2 kk_minmax_cube_uv(float3 dir, thread kk_minmax_face &f)\n"
   "{\n"
   "#pragma METAL fp math_mode(safe)\n"
   "    const float3 a = abs(dir);\n"
   "    f.x_major = a.x >= a.y && a.x >= a.z;\n"
   "    f.y_major = !f.x_major && a.y >= a.z;\n"
   "    f.sign = sign(dir);\n"
   "    const float ma = f.x_major ? a.x : f.y_major ? a.y : a.z;\n"
   "    const float sc = f.x_major   ? -dir.z * f.sign.x\n"
   "                     : f.y_major ? dir.x\n"
   "                                 : dir.x * f.sign.z;\n"
   "    const float tc = f.y_major ? dir.z * f.sign.y : -dir.y;\n"
   "    return (float2(sc, tc) / ma + 1.0f) * 0.5f;\n"
   "}\n"
   /* A texel beyond the edge is on the next face */
   "static float3 kk_minmax_cube_dir(float2 uv, kk_minmax_face f)\n"
   "{\n"
   "#pragma METAL fp math_mode(safe)\n"
   "    float2 st = uv * 2.0f - 1.0f;\n"
   "    const float2 over = fmax(abs(st) - 1.0f, 0.0f);\n"
   "    const float major = 1.0f - (over.x + over.y);\n"
   "    st = clamp(st, -1.0f, 1.0f);\n"
   "    if (f.x_major)\n"
   "        return float3(major * f.sign.x, -st.y, -st.x * f.sign.x);\n"
   "    if (f.y_major)\n"
   "        return float3(st.x, major * f.sign.y, st.y * f.sign.y);\n"
   "    return float3(st.x * f.sign.z, -st.y, major * f.sign.z);\n"
   "}\n";

static void
emit_texel(struct nir_to_msl_ctx *ctx, const struct minmax_kind *kind,
           unsigned texel)
{
   static const char *const weights[] = {
      NULL,
      "weight.x > 0.0f",
      "weight.y > 0.0f",
      "weight.x > 0.0f && weight.y > 0.0f",
      "weight.z > 0.0f",
      "weight.x > 0.0f && weight.z > 0.0f",
      "weight.y > 0.0f && weight.z > 0.0f",
      "weight.x > 0.0f && weight.y > 0.0f && weight.z > 0.0f",
   };
   const char *value = kind->is_sparse ? ".value()" : "";

   P(ctx,
     "    const auto t%u = tex.%ssample(\n"
     "        smp, %s(base + float%u(%s, %s%s)) / size%s%s, level(mip));\n",
     texel, kind->is_sparse ? "sparse_" : "",
     kind->is_cube ? "kk_minmax_cube_dir(" : "", kind->num_dims,
     texel & 1u ? "1.5f" : "0.5f", texel & 2u ? "1.5f" : "0.5f",
     kind->num_dims < 3 ? "" : texel & 4u ? ", 1.5f" : ", 0.5f",
     kind->is_cube ? ", face)" : "", kind->is_array ? ", layer" : "");

   if (texel == 0u) {
      P(ctx, "    res.value = t0%s;\n", value);
      if (kind->is_sparse)
         P(ctx, "    res.code = t0.resident() ? 0u : 1u;\n");
      return;
   }

   P(ctx,
     "    const bool used%u = %s;\n"
     "    res.value = select(res.value,\n"
     "                       select(fmax(res.value, t%u%s),\n"
     "                              fmin(res.value, t%u%s), bool4(is_min)),\n"
     "                       bool4(used%u));\n",
     texel, weights[texel], texel, value, texel, value, texel);
   if (kind->is_sparse)
      P(ctx, "    res.code |= used%u && !t%u.resident() ? 1u : 0u;\n", texel,
        texel);
}

/* In the math mode of the library, as safe math makes a sampler with a
 * reduction up to 1.6 times as slow */
static void
emit_level_function(struct nir_to_msl_ctx *ctx, const struct minmax_kind *kind)
{
   const char *name = kind->name;
   const unsigned dims = kind->num_dims;

   P(ctx,
     "static kk_minmax_%s kk_minmax_level_%s(\n"
     "    texture%s%s<%s> tex, sampler smp, float%u coord, uint layer,\n"
     "    int%u offset, float mip, bool is_min, bool linear, bool unnormalized)\n"
     "{\n"
     "    kk_minmax_%s res = {};\n"
     "    res.done = true;\n",
     name, name, kind->dim, kind->is_array ? "_array" : "", kind->texel,
     kind->is_cube ? 3u : dims, dims, name);
   P(ctx,
     "    const uint l = uint(mip);\n"
     "    const float%u size = unnormalized\n"
     "        ? float%u(1.0f)\n"
     "        : float%u(tex.get_width(l), tex.get_height(l)%s);\n",
     dims, dims, dims, dims == 3 ? ", tex.get_depth(l)" : "");
   if (kind->is_cube) {
      P(ctx, "    kk_minmax_face face;\n"
             "    float2 p = kk_minmax_cube_uv(coord, face) * size;\n");
   } else {
      P(ctx, "    float%u p = coord * size;\n", dims);
   }
   P(ctx,
     "    p += float%u(offset);\n"
     "    if (linear)\n"
     "        p -= 0.5f;\n"
     "    const float%u base = floor(p);\n"
     "    const float%u weight = linear ? p - base : float%u(0.0f);\n",
     dims, dims, dims, dims);
   for (unsigned texel = 0; texel < (1u << dims); texel++)
      emit_texel(ctx, kind, texel);
   P(ctx, "    return res;\n"
          "}\n");
}

static void
emit_sample_function(struct nir_to_msl_ctx *ctx, const struct minmax_kind *kind)
{
   const char *name = kind->name;

   P(ctx,
     "static kk_minmax_%s kk_minmax_sample_%s(\n"
     "    texture%s%s<%s> tex, sampler smp, uint3 state, float%u coord,\n"
     "    uint layer, int%u offset, float lod, float min_lod)\n"
     "{\n"
     "#pragma METAL fp math_mode(safe)\n",
     name, name, kind->dim, kind->is_array ? "_array" : "", kind->texel,
     kind->is_cube ? 3u : kind->num_dims, kind->num_dims);
   P(ctx,
     "    lod = kk_minmax_clamp_lod(lod, state);\n"
     "    const float last = float(int(tex.get_num_mip_levels()) - 1);\n"
     "    const bool is_min = (state.x & %uu) == %uu;\n"
     "    const bool unnormalized = state.x & %uu;\n"
     "    const bool linear = state.x & (lod <= 0.0f ? %uu : %uu);\n"
     "    const bool mip_linear = (state.x & %uu) && !unnormalized;\n",
     KK_SAMPLER_MINMAX_MODE_MASK, KK_SAMPLER_MINMAX_MIN,
     KK_SAMPLER_MINMAX_UNNORMALIZED, KK_SAMPLER_MINMAX_MAG_LINEAR,
     KK_SAMPLER_MINMAX_MIN_LINEAR, KK_SAMPLER_MINMAX_MIP_LINEAR);
   P(ctx,
     "    lod = unnormalized\n"
     "        ? 0.0f : fmax(fmin(fmax(lod, 0.0f), last), min_lod);\n"
     "    const float mip = fmin(floor(mip_linear ? lod : lod + 0.5f), last);\n"
     "    const float next = fmin(mip + 1.0f, last);\n"
     "    const bool two = mip_linear && mip < lod && mip < next;\n"
     "    if (!linear && !two)\n"
     "        return {};\n"
     "    kk_minmax_%s res = kk_minmax_level_%s(\n"
     "        tex, smp, coord, layer, offset, mip, is_min, linear,\n"
     "        unnormalized);\n"
     "    if (two) {\n"
     "        const kk_minmax_%s other = kk_minmax_level_%s(\n"
     "            tex, smp, coord, layer, offset, next, is_min, linear,\n"
     "            unnormalized);\n"
     "        res.value = is_min ? fmin(res.value, other.value)\n"
     "                           : fmax(res.value, other.value);\n"
     "%s"
     "    }\n"
     "    return res;\n"
     "}\n",
     name, name, name, name,
     kind->is_sparse ? "        res.code |= other.code;\n" : "");
}

/* The functions of every kind of texture the shader samples with a sampler
 * that may have a reduction, and none for a shader without such samples */
void
msl_emit_sampler_minmax_functions(struct nir_to_msl_ctx *ctx,
                                  nir_shader *shader)
{
   /* A bit for each combination of what is in the name of a kind */
   uint32_t emitted = 0u;
   bool emitted_cube = false;

   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            const nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (nir_tex_instr_src_index(tex, nir_tex_src_minmax_kk) < 0)
               continue;

            const struct minmax_kind kind = get_kind(tex);
            const unsigned dim = kind.is_cube ? 2u : kind.num_dims - 2u;
            const unsigned index =
               dim * 8u + kind.is_array * 4u + kind.is_sparse * 2u +
               (nir_alu_type_get_type_size(tex->dest_type) == 16);
            if (emitted & BITFIELD_BIT(index))
               continue;

            if (!emitted)
               P(ctx, lod_functions, KK_SAMPLER_MINMAX_MIP_LINEAR);
            if (kind.is_cube && !emitted_cube)
               P(ctx, "%s", cube_functions);
            emitted |= BITFIELD_BIT(index);
            emitted_cube |= kind.is_cube;

            P(ctx,
              "struct kk_minmax_%s {\n"
              "    %s4 value;\n"
              "%s"
              "    bool done;\n"
              "};\n",
              kind.name, kind.texel, kind.is_sparse ? "    uint code;\n" : "");
            emit_level_function(ctx, &kind);
            emit_sample_function(ctx, &kind);
         }
      }
   }
}
