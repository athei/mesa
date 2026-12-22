/*
 * Copyright 2026 Alexander Theißen
 * SPDX-License-Identifier: MIT
 */

#include "msl_private.h"
#include "nir_builder.h"

/* The MSL compiler rejects a function with more than 256 nested braces. Half
 * of them leaves room for the braces that are not control flow, and keeps the
 * text of all but extreme shaders. */
#define MAX_NESTING 128

/* The ifs a loop body may nest, however deep the loop itself is. */
#define MIN_NESTING 8

/* An if in the body of a loop or function whose branches are too deep. */
struct outer_if {
   nir_cf_node *node;
   /* Where the next piece taken out of its branches goes. */
   nir_cursor after;
};

static bool split_body(nir_builder *b, struct exec_list *body, unsigned depth);

/* Moves the end of a list, from a cursor on, behind the outer if. A flag that
 * is set where the moved code was says which threads run it. */
static void
move_out(nir_builder *b, struct outer_if *outer, nir_cursor from,
         struct exec_list *list)
{
   nir_def *flag = nir_decl_reg(b, 1, 1, 0);

   /* In a loop the flag may still be set from the previous iteration. */
   b->cursor = nir_before_cf_node(outer->node);
   nir_store_reg(b, nir_imm_false(b), flag);

   b->cursor = from;
   nir_store_reg(b, nir_imm_true(b), flag);

   nir_cf_list rest;
   nir_cf_extract(&rest, b->cursor, nir_after_cf_list(list));

   b->cursor = outer->after;
   nir_if *piece = nir_push_if(b, nir_load_reg(b, flag));
   nir_pop_if(b, piece);
   nir_cf_reinsert(&rest, nir_before_cf_list(&piece->then_list));
   outer->after = nir_after_cf_node(&piece->cf_node);
}

static bool
is_last_code(nir_cf_node *node)
{
   nir_block *next = nir_cf_node_as_block(nir_cf_node_next(node));
   return nir_cf_node_is_last(&next->cf_node) &&
          exec_list_is_empty(&next->instr_list);
}

/* Returns whether code was moved out of the list. Whatever follows that code
 * has to run after it, so it is moved out too, up to the outer if. */
static bool
split_branch(nir_builder *b, struct outer_if *outer, struct exec_list *list,
             unsigned depth, unsigned max_depth, bool *progress)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         *progress |=
            split_body(b, &nir_cf_node_as_loop(node)->body, depth + 1);
      } else if (node->type == nir_cf_node_if) {
         if (depth >= max_depth) {
            move_out(b, outer, nir_before_cf_node(node), list);
            *progress = true;
            return true;
         }

         nir_if *nif = nir_cf_node_as_if(node);
         bool moved = split_branch(b, outer, &nif->then_list, depth + 1,
                                   max_depth, progress);
         moved |= split_branch(b, outer, &nif->else_list, depth + 1,
                               max_depth, progress);
         if (moved) {
            if (!is_last_code(node))
               move_out(b, outer, nir_after_cf_node(node), list);
            return true;
         }
      }
   }
   return false;
}

/* The pieces go into the body itself: a break or continue in them still means
 * the same loop, and they are visited, and split again, after their if. */
static bool
split_body(nir_builder *b, struct exec_list *body, unsigned depth)
{
   const unsigned max_depth = MAX2(MAX_NESTING, depth + MIN_NESTING);
   bool progress = false;

   foreach_list_typed(nir_cf_node, node, node, body) {
      if (node->type == nir_cf_node_loop) {
         progress |=
            split_body(b, &nir_cf_node_as_loop(node)->body, depth + 1);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         struct outer_if outer = {node, nir_after_cf_node(node)};

         split_branch(b, &outer, &nif->then_list, depth + 1, max_depth,
                      &progress);
         split_branch(b, &outer, &nif->else_list, depth + 1, max_depth,
                      &progress);
      }
   }
   return progress;
}

/* Cuts ifs that nest deeper than MAX_NESTING into pieces that run one after
 * the other. Phis must be registers already. Afterwards values may be used
 * where their definition does not dominate, which nir_to_msl does not mind
 * because it declares them all first, but NIR validation rejects. So this has
 * to come last, and not through NIR_PASS, which validates. */
bool
msl_nir_lower_nesting(nir_shader *nir)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      nir_builder b = nir_builder_create(impl);
      progress |= nir_progress(split_body(&b, &impl->body, 0), impl,
                               nir_metadata_none);
   }
   return progress;
}
