/*
 * Copyright 2026 Alexander Theißen
 * SPDX-License-Identifier: MIT
 */

#include "kk_resident_workgroups.h"

#include "util/macros.h"

/* A budget for the workgroups on one core, not what a core can hold: at most a
 * third of what finished in every run, see KK_WORKAROUND_28. */
#define CORE_THREADS 256u
#define CORE_THREADGROUP_MEMORY_B (32u * 1024u)

#define UNKNOWN_CORE_COUNT 8u

uint32_t
kk_resident_workgroups(uint32_t threads_per_group,
                       uint32_t threadgroup_memory_B, uint32_t core_count)
{
   uint32_t per_core = CORE_THREADS / MAX2(threads_per_group, 1u);

   if (threadgroup_memory_B > 0u)
      per_core =
         MIN2(per_core, CORE_THREADGROUP_MEMORY_B / threadgroup_memory_B);

   /* A group over the budget still runs, alone on its core. */
   per_core = MAX2(per_core, 1u);

   return per_core * (core_count > 0u ? core_count : UNKNOWN_CORE_COUNT);
}
