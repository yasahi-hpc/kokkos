// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TEST_TPU_HPP
#define KOKKOS_TEST_TPU_HPP

#include <gtest/gtest.h>

#define TEST_CATEGORY tpu
#define TEST_CATEGORY_NUMBER 10
#define TEST_CATEGORY_DEATH tpu_DeathTest
#define TEST_EXECSPACE Kokkos::Experimental::TPU
#define TEST_CATEGORY_FIXTURE(name) tpu_##name

#endif
