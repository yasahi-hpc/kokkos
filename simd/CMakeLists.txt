# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

if(NOT Kokkos_INSTALL_TESTING)
  add_subdirectory(src)
endif()

# FIXME_NEXTSILICON: unimplemented
# FIXME_TPU: unimplemented
if(NOT (KOKKOS_ENABLE_NEXTSILICON OR KOKKOS_ENABLE_TPU))
  kokkos_add_test_directories(unit_tests)
  kokkos_add_benchmark_directories(perf_tests)
endif()
