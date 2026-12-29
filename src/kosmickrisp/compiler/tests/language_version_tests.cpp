/*
 * Copyright 2026 Alexander Theißen
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/tests/nir_test.h"

#include "../msl_language_version.h"

/* The values of enum msl_tex_access_flag, whose header is for C only */
enum texture_access { SAMPLE, READ, WRITE };

class language_version : public nir_test {
protected:
   language_version() : nir_test::nir_test("language_version")
   {
      address = nir_load_buffer_ptr_kk(b, 1, 64);
   }

   enum msl_language_version version(uint64_t disabled_workarounds = ~0ull)
   {
      return msl_shader_language_version(b->shader, disabled_workarounds);
   }

   void store(unsigned access = 0)
   {
      nir_store_global(b, nir_imm_int(b, 1), address,
                       .access = (gl_access_qualifier)access);
   }

   nir_def *load(unsigned access = 0)
   {
      return nir_load_global(b, 1, 32, address,
                             .access = (gl_access_qualifier)access);
   }

   void texture(nir_alu_type type, enum texture_access access)
   {
      nir_load_texture_handle_kk(b, 1, 64, address, .dest_type = type,
                                 .image_dim = GLSL_SAMPLER_DIM_2D,
                                 .flags = access);
   }

   nir_def *address;
};

TEST_F(language_version, reads_need_the_oldest)
{
   nir_iadd(b, load(), nir_load_global_constant(b, 1, 32, address));
   EXPECT_EQ(version(), MSL_VERSION_3_0);
}

TEST_F(language_version, writes_need_device_coherence)
{
   store();
   EXPECT_EQ(version(), MSL_VERSION_3_2);
}

TEST_F(language_version, coherent_reads)
{
   load(ACCESS_COHERENT);
   EXPECT_EQ(version(), MSL_VERSION_3_2);
}

TEST_F(language_version, reads_made_coherent_by_a_workaround)
{
   load();
   EXPECT_EQ(version(~BITFIELD64_BIT(6)), MSL_VERSION_3_2);
}

TEST_F(language_version, atomic_accesses)
{
   load(ACCESS_ATOMIC);
   EXPECT_EQ(version(), MSL_VERSION_NEWEST);
}

TEST_F(language_version, atomics)
{
   nir_global_atomic(b, 32, address, nir_imm_int(b, 1),
                     .atomic_op = nir_atomic_op_iadd);
   EXPECT_EQ(version(), MSL_VERSION_NEWEST);
}

TEST_F(language_version, barrier_for_threadgroup_memory)
{
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
   EXPECT_EQ(version(), MSL_VERSION_3_2);
}

TEST_F(language_version, barrier_with_a_scope)
{
   nir_barrier(
      b, .execution_scope = SCOPE_WORKGROUP, .memory_scope = SCOPE_DEVICE,
      .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_ssbo);
   EXPECT_EQ(version(), MSL_VERSION_NEWEST);
}

TEST_F(language_version, textures_that_are_read)
{
   texture(nir_type_float32, SAMPLE);
   texture(nir_type_uint32, READ);
   EXPECT_EQ(version(), MSL_VERSION_3_0);
}

TEST_F(language_version, textures_that_are_written)
{
   texture(nir_type_uint32, WRITE);
   EXPECT_EQ(version(), MSL_VERSION_3_2);
}

TEST_F(language_version, textures_of_64_bit_integers)
{
   texture(nir_type_uint64, READ);
   EXPECT_EQ(version(), MSL_VERSION_NEWEST);
}

TEST_F(language_version, sampled_textures_of_64_bit_integers)
{
   texture(nir_type_int64, SAMPLE);
   EXPECT_EQ(version(), MSL_VERSION_NEWEST);
}

TEST_F(language_version, unknown_instructions_need_the_newest)
{
   nir_load_ray_launch_id(b);
   EXPECT_EQ(version(), MSL_VERSION_NEWEST);
}

TEST_F(language_version, the_highest_one_wins)
{
   load(ACCESS_ATOMIC);
   store();
   load();
   EXPECT_EQ(version(), MSL_VERSION_NEWEST);
}

TEST_F(language_version, vertex_shaders_share_one)
{
   b->shader->info.stage = MESA_SHADER_VERTEX;
   EXPECT_EQ(version(), MSL_VERSION_NEWEST);
}
