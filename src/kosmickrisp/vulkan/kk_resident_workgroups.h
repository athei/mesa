/*
 * Copyright 2026 Alexander Theißen
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_RESIDENT_WORKGROUPS_H
#define KK_RESIDENT_WORKGROUPS_H 1

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Number of workgroups of a compute shader to start at one time on the whole
 * GPU, so that those that wait leave room for one that has work
 * (KK_WORKAROUND_28). A budget with a margin, at least one per core. A
 * core_count of 0 means unknown. */
uint32_t kk_resident_workgroups(uint32_t threads_per_group,
                                uint32_t threadgroup_memory_B,
                                uint32_t core_count);

#ifdef __cplusplus
}
#endif

#endif /* KK_RESIDENT_WORKGROUPS_H */
