# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

if(NOT Kokkos_INSTALL_TESTING)
  add_subdirectory(src)
endif()

# FIXME_OPENACC: temporarily disabled due to unimplemented features
# FIXME_NEXTSILICON: unimplemented features
# FIXME_TPU: unimplemented features
if(NOT (KOKKOS_ENABLE_OPENACC OR KOKKOS_ENABLE_NEXTSILICON OR KOKKOS_ENABLE_TPU))
  kokkos_add_test_directories(unit_tests)
  kokkos_add_test_directories(performance_tests)
endif()
