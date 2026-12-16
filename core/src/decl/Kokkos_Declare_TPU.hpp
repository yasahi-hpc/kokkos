// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_DECLARE_TPU_HPP
#define KOKKOS_DECLARE_TPU_HPP

#if defined(KOKKOS_ENABLE_TPU)
#include <TPU/Kokkos_TPU.hpp>
#include <TPU/Kokkos_TPU_Space.hpp>
#include <TPU/Kokkos_TPU_DeepCopy.hpp>
#include <TPU/Kokkos_TPU_ZeroMemset.hpp>
#include <TPU/Kokkos_TPU_StableHLO.hpp>
#include <TPU/Kokkos_TPU_Trace.hpp>
#include <TPU/Kokkos_TPU_ViewOps.hpp>
#include <TPU/Kokkos_TPU_ParallelFor_Range.hpp>
#include <TPU/Kokkos_TPU_MDRangePolicy.hpp>
#include <TPU/Kokkos_TPU_ParallelReduce_Range.hpp>
#include <TPU/Kokkos_TPU_ParallelScan_Range.hpp>
#include <TPU/Kokkos_TPU_MatMul.hpp>
#include <TPU/Kokkos_TPU_Team.hpp>
#endif

#endif  // KOKKOS_DECLARE_TPU_HPP
