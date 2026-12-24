/*
 * Copyright 2026 Alexander Theißen
 * SPDX-License-Identifier: MIT
 */

#include "compiler/nir/tests/nir_test.h"

extern "C" bool msl_nir_opt_known_branches(nir_shader *nir);

enum outcome {
   ALWAYS_FALSE,
   ALWAYS_TRUE,
   OPEN,
};

class known_branches : public nir_test {
protected:
   known_branches() : nir_test::nir_test("known_branches")
   {
      input = nir_variable_create(b->shader, nir_var_shader_in, glsl_int_type(),
                                  "input");
   }

   /* A condition the pass knows nothing about. */
   nir_def *unknown()
   {
      return nir_ine_imm(b, nir_load_var(b, input), 0);
   }

   nir_variable *variable(const glsl_type *type)
   {
      return nir_local_variable_create(b->impl, type, "state");
   }

   /* An integer that is one of two constants, chosen by a branch. */
   nir_variable *either(int64_t x, int64_t y, unsigned bit_size = 32)
   {
      nir_variable *var = variable(glsl_intN_t_type(bit_size));
      nir_push_if(b, unknown());
      nir_store_var(b, var, nir_imm_intN_t(b, x, bit_size), 1);
      nir_push_else(b, NULL);
      nir_store_var(b, var, nir_imm_intN_t(b, y, bit_size), 1);
      nir_pop_if(b, NULL);
      return var;
   }

   nir_def *equals(nir_variable *var, int64_t value)
   {
      return nir_ieq_imm(b, nir_load_var(b, var), value);
   }

   /* An empty if to look at after the pass. */
   nir_if *probe(nir_def *condition)
   {
      nir_if *nif = nir_push_if(b, condition);
      nir_pop_if(b, NULL);
      return nif;
   }

   bool run()
   {
      nir_lower_vars_to_ssa(b->shader);
      bool progress = msl_nir_opt_known_branches(b->shader);
      nir_validate_shader(b->shader, "after msl_nir_opt_known_branches");
      return progress;
   }

   static outcome result(nir_if *nif)
   {
      if (!nir_src_is_const(nif->condition))
         return OPEN;
      return nir_src_as_bool(nif->condition) ? ALWAYS_TRUE : ALWAYS_FALSE;
   }

   nir_variable *input;
};

TEST_F(known_branches, last_else_of_a_switch)
{
   nir_variable *state = variable(glsl_int_type());
   nir_store_var(b, state, nir_imm_int(b, 0), 1);
   nir_push_if(b, unknown());
   nir_store_var(b, state, nir_bcsel(b, unknown(), nir_imm_int(b, 2), nir_imm_int(b, 1)), 1);
   nir_pop_if(b, NULL);

   nir_if *is_0 = nir_push_if(b, equals(state, 0));
   nir_push_else(b, NULL);
   nir_if *is_1 = nir_push_if(b, equals(state, 1));
   nir_push_else(b, NULL);
   nir_if *is_2 = probe(equals(state, 2));
   nir_pop_if(b, is_1);
   nir_pop_if(b, is_0);

   EXPECT_TRUE(run());
   EXPECT_EQ(result(is_0), OPEN);
   EXPECT_EQ(result(is_1), OPEN);
   EXPECT_EQ(result(is_2), ALWAYS_TRUE);
}

TEST_F(known_branches, last_else_that_runs)
{
   nir_variable *state = variable(glsl_int_type());
   nir_store_var(b, state, nir_load_var(b, either(0, 1)), 1);
   nir_push_if(b, unknown());
   nir_store_var(b, state, nir_load_var(b, either(2, 3)), 1);
   nir_pop_if(b, NULL);

   nir_if *is_0 = nir_push_if(b, equals(state, 0));
   nir_push_else(b, NULL);
   nir_if *is_1 = nir_push_if(b, equals(state, 1));
   nir_push_else(b, NULL);
   nir_if *is_2 = probe(equals(state, 2));
   nir_pop_if(b, is_1);
   nir_pop_if(b, is_0);

   EXPECT_FALSE(run());
   EXPECT_EQ(result(is_0), OPEN);
   EXPECT_EQ(result(is_1), OPEN);
   EXPECT_EQ(result(is_2), OPEN);
}

TEST_F(known_branches, value_that_is_no_constant)
{
   nir_variable *state = variable(glsl_int_type());
   nir_store_var(b, state, nir_imm_int(b, 0), 1);
   nir_push_if(b, unknown());
   nir_store_var(b, state, nir_load_var(b, input), 1);
   nir_pop_if(b, NULL);
   nir_if *nif = probe(equals(state, 7));

   EXPECT_FALSE(run());
   EXPECT_EQ(result(nif), OPEN);
}

TEST_F(known_branches, undefined_value)
{
   nir_variable *state = variable(glsl_int_type());
   nir_push_if(b, unknown());
   nir_store_var(b, state, nir_imm_int(b, 0), 1);
   nir_pop_if(b, NULL);
   nir_if *is_0 = probe(equals(state, 0));
   nir_if *is_1 = probe(equals(state, 1));

   EXPECT_FALSE(run());
   EXPECT_EQ(result(is_0), OPEN);
   EXPECT_EQ(result(is_1), OPEN);
}

TEST_F(known_branches, loop_counter)
{
   nir_variable *counter = variable(glsl_int_type());
   nir_store_var(b, counter, nir_imm_int(b, 0), 1);
   nir_loop *loop = nir_push_loop(b);
   nir_if *leaves = nir_push_if(b, equals(counter, 5));
   nir_jump(b, nir_jump_break);
   nir_pop_if(b, leaves);
   nir_store_var(b, counter, nir_iadd_imm(b, nir_load_var(b, counter), 1), 1);
   nir_pop_loop(b, loop);
   nir_if *after = probe(equals(counter, 1));

   EXPECT_FALSE(run());
   EXPECT_EQ(result(leaves), OPEN);
   EXPECT_EQ(result(after), OPEN);
}

TEST_F(known_branches, loop_counter_beside_constants)
{
   nir_variable *counter = variable(glsl_int_type());
   nir_store_var(b, counter, nir_imm_int(b, 0), 1);
   nir_loop *loop = nir_push_loop(b);
   nir_break_if(b, unknown());
   nir_push_if(b, unknown());
   nir_store_var(b, counter, nir_imm_int(b, 1), 1);
   nir_push_else(b, NULL);
   nir_store_var(b, counter, nir_ishl_imm(b, nir_load_var(b, counter), 1), 1);
   nir_pop_if(b, NULL);
   nir_if *nif = probe(equals(counter, 2));
   nir_pop_loop(b, loop);

   EXPECT_FALSE(run());
   EXPECT_EQ(result(nif), OPEN);
}

TEST_F(known_branches, loop_state)
{
   nir_variable *state = variable(glsl_int_type());
   nir_store_var(b, state, nir_imm_int(b, 0), 1);
   nir_loop *loop = nir_push_loop(b);
   nir_break_if(b, unknown());
   nir_if *is_0 = probe(equals(state, 0));
   nir_if *is_1 = probe(equals(state, 1));
   nir_if *is_2 = probe(equals(state, 2));
   nir_push_if(b, unknown());
   nir_store_var(b, state, nir_imm_int(b, 1), 1);
   nir_pop_if(b, NULL);
   nir_pop_loop(b, loop);

   EXPECT_TRUE(run());
   EXPECT_EQ(result(is_0), OPEN);
   EXPECT_EQ(result(is_1), OPEN);
   EXPECT_EQ(result(is_2), ALWAYS_FALSE);
}

/* What an if says about the state of one iteration is not true of the next. */
TEST_F(known_branches, loop_state_set_under_its_own_test)
{
   nir_variable *state = variable(glsl_int_type());
   nir_store_var(b, state, nir_imm_int(b, 0), 1);
   nir_loop *loop = nir_push_loop(b);
   nir_break_if(b, unknown());
   nir_if *is_0 = nir_push_if(b, equals(state, 0));
   nir_store_var(b, state, nir_imm_int(b, 1), 1);
   nir_push_else(b, is_0);
   nir_store_var(b, state, nir_imm_int(b, 0), 1);
   nir_pop_if(b, is_0);
   nir_if *after = probe(equals(state, 0));
   nir_pop_loop(b, loop);

   EXPECT_FALSE(run());
   EXPECT_EQ(result(is_0), OPEN);
   EXPECT_EQ(result(after), OPEN);
}

TEST_F(known_branches, enclosing_if_counts_only_inside)
{
   nir_variable *state = either(0, 1);
   nir_if *outer = nir_push_if(b, equals(state, 0));
   nir_if *in_then = probe(equals(state, 0));
   nir_push_else(b, outer);
   nir_if *in_else = probe(equals(state, 0));
   nir_pop_if(b, outer);
   nir_if *after = probe(equals(state, 0));

   EXPECT_TRUE(run());
   EXPECT_EQ(result(outer), OPEN);
   EXPECT_EQ(result(in_then), ALWAYS_TRUE);
   EXPECT_EQ(result(in_else), ALWAYS_FALSE);
   EXPECT_EQ(result(after), OPEN);
}

TEST_F(known_branches, enclosing_if_of_another_value)
{
   nir_variable *state = either(0, 1);
   nir_variable *other = either(0, 1);
   nir_if *outer = nir_push_if(b, equals(other, 0));
   nir_if *inner = probe(equals(state, 0));
   nir_pop_if(b, outer);

   EXPECT_FALSE(run());
   EXPECT_EQ(result(outer), OPEN);
   EXPECT_EQ(result(inner), OPEN);
}

TEST_F(known_branches, inverted_comparisons)
{
   nir_variable *state = either(0, 1);
   nir_if *outer = nir_push_if(b, nir_ine_imm(b, nir_load_var(b, state), 0));
   nir_if *in_then = probe(equals(state, 1));
   nir_push_else(b, outer);
   nir_if *in_else = probe(nir_inot(b, equals(state, 1)));
   nir_pop_if(b, outer);
   nir_if *neither = probe(nir_inot(b, equals(state, 2)));

   EXPECT_TRUE(run());
   EXPECT_EQ(result(outer), OPEN);
   EXPECT_EQ(result(in_then), ALWAYS_TRUE);
   EXPECT_EQ(result(in_else), ALWAYS_TRUE);
   EXPECT_EQ(result(neither), ALWAYS_TRUE);
}

TEST_F(known_branches, one_bit)
{
   nir_def *open = nir_bcsel(b, unknown(), nir_imm_true(b), nir_imm_false(b));
   nir_def *set = nir_bcsel(b, unknown(), nir_imm_true(b), nir_imm_true(b));
   nir_if *open_true = probe(nir_ieq(b, open, nir_imm_true(b)));
   nir_if *open_false = probe(nir_ieq(b, open, nir_imm_false(b)));
   nir_if *set_true = probe(nir_ieq(b, set, nir_imm_true(b)));
   nir_if *set_false = probe(nir_ieq(b, set, nir_imm_false(b)));

   EXPECT_TRUE(run());
   EXPECT_EQ(result(open_true), OPEN);
   EXPECT_EQ(result(open_false), OPEN);
   EXPECT_EQ(result(set_true), ALWAYS_TRUE);
   EXPECT_EQ(result(set_false), ALWAYS_FALSE);
}

TEST_F(known_branches, high_half_of_64_bits)
{
   nir_variable *state = either(1, 1ll << 32 | 1, 64);
   nir_if *is_1 = probe(equals(state, 1));
   nir_if *is_0 = probe(equals(state, 1ll << 32));

   EXPECT_TRUE(run());
   EXPECT_EQ(result(is_1), OPEN);
   EXPECT_EQ(result(is_0), ALWAYS_FALSE);
}

TEST_F(known_branches, vector_components)
{
   nir_variable *state = variable(glsl_vector_type(GLSL_TYPE_INT, 2));
   nir_push_if(b, unknown());
   nir_store_var(b, state, nir_imm_ivec2(b, 0, 5), 3);
   nir_push_else(b, NULL);
   nir_store_var(b, state, nir_imm_ivec2(b, 1, 5), 3);
   nir_pop_if(b, NULL);

   nir_def *value = nir_load_var(b, state);
   nir_if *outer = nir_push_if(b, nir_ieq_imm(b, nir_channel(b, value, 0), 0));
   nir_if *x_is_1 = probe(nir_ieq_imm(b, nir_channel(b, value, 0), 1));
   nir_if *y_is_5 = probe(nir_ieq_imm(b, nir_channel(b, value, 1), 5));
   nir_if *y_is_0 = probe(nir_ieq_imm(b, nir_channel(b, value, 1), 0));
   nir_pop_if(b, outer);

   EXPECT_TRUE(run());
   EXPECT_EQ(result(outer), OPEN);
   EXPECT_EQ(result(x_is_1), ALWAYS_FALSE);
   EXPECT_EQ(result(y_is_5), ALWAYS_TRUE);
   EXPECT_EQ(result(y_is_0), ALWAYS_FALSE);
}

TEST_F(known_branches, as_many_values_as_fit)
{
   nir_def *state = nir_imm_int(b, 0);
   for (int i = 1; i < 8; i++)
      state = nir_bcsel(b, unknown(), nir_imm_int(b, i), state);
   nir_if *nif = probe(nir_ieq_imm(b, state, 100));

   EXPECT_TRUE(run());
   EXPECT_EQ(result(nif), ALWAYS_FALSE);
}

TEST_F(known_branches, too_many_values)
{
   nir_def *state = nir_imm_int(b, 0);
   for (int i = 1; i < 9; i++)
      state = nir_bcsel(b, unknown(), nir_imm_int(b, i), state);
   nir_if *nif = probe(nir_ieq_imm(b, state, 100));

   EXPECT_FALSE(run());
   EXPECT_EQ(result(nif), OPEN);
}

/* Few values, but the one that is no constant is behind more selects than the
 * pass follows. */
TEST_F(known_branches, too_many_selects)
{
   nir_def *state = nir_load_var(b, input);
   for (int i = 0; i < 40; i++)
      state = nir_bcsel(b, unknown(), nir_imm_int(b, i % 2), state);
   nir_if *nif = probe(nir_ieq_imm(b, state, 100));

   EXPECT_FALSE(run());
   EXPECT_EQ(result(nif), OPEN);
}

class known_branches_signs : public known_branches,
                             public ::testing::WithParamInterface<unsigned> {
};

TEST_P(known_branches_signs, signed_and_unsigned)
{
   const unsigned bit_size = GetParam();
   nir_def *negative = nir_load_var(b, either(-1, -2, bit_size));
   nir_def *mixed = nir_load_var(b, either(-1, 1, bit_size));
   nir_def *zero = nir_imm_intN_t(b, 0, bit_size);
   nir_def *hundred = nir_imm_intN_t(b, 100, bit_size);

   nir_if *negative_ilt = probe(nir_ilt(b, negative, zero));
   nir_if *negative_ult = probe(nir_ult(b, negative, hundred));
   nir_if *negative_uge = probe(nir_uge(b, negative, hundred));
   nir_if *zero_ige = probe(nir_ige(b, zero, negative));
   nir_if *mixed_ilt = probe(nir_ilt(b, mixed, zero));
   nir_if *mixed_ult = probe(nir_ult(b, mixed, hundred));
   nir_if *mixed_ige = probe(nir_ige(b, hundred, mixed));
   nir_if *mixed_minus_1 = probe(nir_ieq_imm(b, mixed, -1));
   nir_if *mixed_2 = probe(nir_ieq_imm(b, mixed, 2));

   EXPECT_TRUE(run());
   EXPECT_EQ(result(negative_ilt), ALWAYS_TRUE);
   EXPECT_EQ(result(negative_ult), ALWAYS_FALSE);
   EXPECT_EQ(result(negative_uge), ALWAYS_TRUE);
   EXPECT_EQ(result(zero_ige), ALWAYS_TRUE);
   EXPECT_EQ(result(mixed_ilt), OPEN);
   EXPECT_EQ(result(mixed_ult), OPEN);
   EXPECT_EQ(result(mixed_ige), ALWAYS_TRUE);
   EXPECT_EQ(result(mixed_minus_1), OPEN);
   EXPECT_EQ(result(mixed_2), ALWAYS_FALSE);
}

INSTANTIATE_TEST_SUITE_P(bit_sizes, known_branches_signs,
                         ::testing::Values(8, 16, 32, 64));
