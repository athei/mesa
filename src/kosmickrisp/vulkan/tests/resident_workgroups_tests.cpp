/*
 * Copyright 2026 Alexander Theißen
 * SPDX-License-Identifier: MIT
 */

#include <gtest/gtest.h>

#include "kk_resident_workgroups.h"

TEST(resident_workgroups, threads_limit)
{
   EXPECT_EQ(kk_resident_workgroups(64, 0, 1), 4u);
   EXPECT_EQ(kk_resident_workgroups(1, 0, 1), 256u);
   EXPECT_EQ(kk_resident_workgroups(256, 0, 1), 1u);
}

TEST(resident_workgroups, partial_group_does_not_count)
{
   EXPECT_EQ(kk_resident_workgroups(100, 0, 1), 2u);
   EXPECT_EQ(kk_resident_workgroups(129, 0, 1), 1u);
   EXPECT_EQ(kk_resident_workgroups(1, 12 * 1024, 1), 2u);
}

TEST(resident_workgroups, memory_limit)
{
   EXPECT_EQ(kk_resident_workgroups(64, 8 * 1024, 1), 4u);
   EXPECT_EQ(kk_resident_workgroups(64, 8 * 1024 + 4, 1), 3u);
   EXPECT_EQ(kk_resident_workgroups(64, 16 * 1024, 1), 2u);
   EXPECT_EQ(kk_resident_workgroups(64, 32 * 1024, 1), 1u);
}

TEST(resident_workgroups, smaller_limit_wins)
{
   EXPECT_EQ(kk_resident_workgroups(128, 4 * 1024, 1), 2u);
   EXPECT_EQ(kk_resident_workgroups(32, 16 * 1024, 1), 2u);
}

TEST(resident_workgroups, at_least_one_per_core)
{
   EXPECT_EQ(kk_resident_workgroups(1024, 0, 10), 10u);
   EXPECT_EQ(kk_resident_workgroups(1, 64 * 1024, 10), 10u);
   EXPECT_EQ(kk_resident_workgroups(UINT32_MAX, UINT32_MAX, 10), 10u);
}

TEST(resident_workgroups, all_cores)
{
   EXPECT_EQ(kk_resident_workgroups(64, 0, 40), 160u);
   EXPECT_EQ(kk_resident_workgroups(64, 16 * 1024, 40), 80u);
}

TEST(resident_workgroups, unknown_core_count)
{
   EXPECT_EQ(kk_resident_workgroups(64, 0, 0), 32u);
   EXPECT_EQ(kk_resident_workgroups(1024, 0, 0), 8u);
}

TEST(resident_workgroups, no_threads)
{
   EXPECT_EQ(kk_resident_workgroups(0, 0, 1), 256u);
}
