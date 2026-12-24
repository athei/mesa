/*
 * Copyright 2026 Alexander Theißen
 * SPDX-License-Identifier: MIT
 */

#include "msl_private.h"
#include "nir_builder.h"
#include "nir_constant_expressions.h"

/* Enough for the states of a switch or a loop that the shader leaves early. */
#define MAX_VALUES 8
#define MAX_VISITED 32

/* The constants an integer can be. */
struct known_values {
   uint64_t value[MAX_VALUES];
   unsigned count;

   nir_scalar visited[MAX_VISITED];
   unsigned visited_count;
};

/* A condition that compares an integer with a constant. */
struct comparison {
   nir_op op;
   nir_scalar src[2];
   unsigned variable;
   bool inverted;
};

/* The branch of an if that the code being visited is in. */
struct branch {
   const struct branch *outer;
   nir_if *nif;
   bool taken;
};

static bool
add_value(struct known_values *known, uint64_t value)
{
   for (unsigned i = 0; i < known->count; i++) {
      if (known->value[i] == value)
         return true;
   }
   if (known->count == MAX_VALUES)
      return false;

   known->value[known->count++] = value;
   return true;
}

/* Collects the constants that selects and phis choose between. A phi of a loop
 * may lead back to itself, which adds no value. */
static bool
gather_values(struct known_values *known, nir_scalar s)
{
   s = nir_scalar_chase_movs(s);
   if (nir_scalar_is_const(s))
      return add_value(known, nir_scalar_as_uint(s));

   for (unsigned i = 0; i < known->visited_count; i++) {
      if (nir_scalar_equal(known->visited[i], s))
         return true;
   }
   if (known->visited_count == MAX_VISITED)
      return false;
   known->visited[known->visited_count++] = s;

   if (nir_def_is_phi(s.def)) {
      nir_foreach_phi_src(src, nir_def_as_phi(s.def)) {
         if (!gather_values(known, nir_get_scalar(src->src.ssa, s.comp)))
            return false;
      }
      return true;
   }

   return nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_bcsel &&
          gather_values(known, nir_scalar_chase_alu_src(s, 1)) &&
          gather_values(known, nir_scalar_chase_alu_src(s, 2));
}

static bool
parse_comparison(struct comparison *cmp, nir_def *condition)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(condition, 0));

   cmp->inverted = false;
   while (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_inot) {
      cmp->inverted = !cmp->inverted;
      s = nir_scalar_chase_alu_src(s, 0);
   }
   if (!nir_scalar_is_alu(s))
      return false;

   cmp->op = nir_scalar_alu_op(s);
   switch (cmp->op) {
   case nir_op_ieq:
   case nir_op_ine:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ult:
   case nir_op_uge:
      break;
   default:
      return false;
   }

   cmp->src[0] = nir_scalar_chase_alu_src(s, 0);
   cmp->src[1] = nir_scalar_chase_alu_src(s, 1);
   cmp->variable = nir_scalar_is_const(cmp->src[0]) ? 1 : 0;
   return nir_scalar_is_const(cmp->src[!cmp->variable]);
}

static bool
compare(const struct comparison *cmp, uint64_t value)
{
   const unsigned bit_size = cmp->src[0].def->bit_size;
   nir_const_value variable = nir_const_value_for_raw_uint(value, bit_size);
   nir_const_value constant =
      nir_scalar_as_const_value(cmp->src[!cmp->variable]);
   nir_const_value *src[2];
   src[cmp->variable] = &variable;
   src[!cmp->variable] = &constant;

   nir_const_value result;
   uint16_t poison = 0;
   nir_eval_const_opcode(cmp->op, &result, &poison, 1, bit_size, src, 0);
   return result.b != cmp->inverted;
}

static bool
opt_if(nir_builder *b, nir_if *nif, const struct branch *branch)
{
   struct comparison cmp;
   struct known_values known = {0};
   if (!parse_comparison(&cmp, nif->condition.ssa) ||
       !gather_values(&known, cmp.src[cmp.variable]))
      return false;

   bool can_be[2] = {false, false};
   for (unsigned i = 0; i < known.count; i++) {
      bool possible = true;
      for (const struct branch *o = branch; o && possible; o = o->outer) {
         struct comparison outer;
         if (parse_comparison(&outer, o->nif->condition.ssa) &&
             nir_scalar_equal(outer.src[outer.variable], cmp.src[cmp.variable]))
            possible = compare(&outer, known.value[i]) == o->taken;
      }
      if (possible)
         can_be[compare(&cmp, known.value[i])] = true;
   }
   if (can_be[false] == can_be[true])
      return false;

   b->cursor = nir_before_cf_node(&nif->cf_node);
   nir_src_rewrite(&nif->condition, nir_imm_bool(b, can_be[true]));
   return true;
}

static bool
opt_cf_list(nir_builder *b, struct exec_list *list, const struct branch *branch)
{
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         progress |= opt_cf_list(b, &nir_cf_node_as_loop(node)->body, branch);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= opt_if(b, nif, branch);
         progress |= opt_cf_list(b, &nif->then_list,
                                 &(struct branch){branch, nif, true});
         progress |= opt_cf_list(b, &nif->else_list,
                                 &(struct branch){branch, nif, false});
      }
   }
   return progress;
}

/* Resolves ifs that compare an integer with a constant when every constant the
 * integer can be, after the ifs around it, gives the same answer. The last else
 * of a switch over a state the shader sets itself is such a branch. */
bool
msl_nir_opt_known_branches(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      progress |= nir_progress(opt_cf_list(&b, &impl->body, NULL), impl,
                               nir_metadata_control_flow);
   }
   return progress;
}
