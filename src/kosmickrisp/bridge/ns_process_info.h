/*
 * Copyright 2026 LunarG, Inc.
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef NS_PROCESS_INFO_H
#define NS_PROCESS_INFO_H 1

#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>

bool ns_is_os_version_at_least(uint32_t major, uint32_t minor, uint32_t patch);

/* The build of macOS, such as 26A5388g, which betas of one version differ in */
bool ns_get_os_build(char *build, size_t size);

#endif /* NS_PROCESS_INFO_H */
