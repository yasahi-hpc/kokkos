// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_IMPL_PUBLIC_INCLUDE
#include <Kokkos_Macros.hpp>
static_assert(false,
              "Including non-public Kokkos header files is not allowed.");
#endif

#ifndef KOKKOS_TPU_STABLEHLO_HPP
#define KOKKOS_TPU_STABLEHLO_HPP

#include <TPU/Kokkos_TPU.hpp>

#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace Kokkos::Experimental {

enum class TPUDtype {
  PRED,
  U8,
  BF16,
  S32,
  U32,
  S64,
  U64,
  F32,
  F64,
};

// Trivially copyable IEEE-754 bfloat16 (2 bytes) matching PJRT_Buffer_Type_BF16
// and StableHLO `bf16` for native TPU v5e MXU/VPU execution in C++20.
struct tpu_bfloat16_t {
  uint16_t bits;

  constexpr tpu_bfloat16_t() = default;

  static inline tpu_bfloat16_t from_bits(uint16_t raw) noexcept {
    tpu_bfloat16_t v;
    v.bits = raw;
    return v;
  }

  inline tpu_bfloat16_t(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
      // Quiet NaN
      bits = static_cast<uint16_t>((u >> 16) | 0x0040u);
    } else {
      // Round-to-nearest-even
      const uint32_t lsb = (u >> 16) & 1u;
      const uint32_t rounding_bias = 0x7FFFu + lsb;
      bits = static_cast<uint16_t>((u + rounding_bias) >> 16);
    }
  }

  inline explicit tpu_bfloat16_t(double d) noexcept
      : tpu_bfloat16_t(static_cast<float>(d)) {}

  inline operator float() const noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f          = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
  }

  inline tpu_bfloat16_t operator-() const noexcept {
    return from_bits(static_cast<uint16_t>(bits ^ 0x8000u));
  }

  inline tpu_bfloat16_t& operator+=(tpu_bfloat16_t rhs) noexcept {
    *this = tpu_bfloat16_t(static_cast<float>(*this) + static_cast<float>(rhs));
    return *this;
  }
  inline tpu_bfloat16_t& operator*=(tpu_bfloat16_t rhs) noexcept {
    *this = tpu_bfloat16_t(static_cast<float>(*this) * static_cast<float>(rhs));
    return *this;
  }

  friend inline tpu_bfloat16_t operator+(tpu_bfloat16_t a,
                                         tpu_bfloat16_t b) noexcept {
    return tpu_bfloat16_t(static_cast<float>(a) + static_cast<float>(b));
  }
  friend inline tpu_bfloat16_t operator-(tpu_bfloat16_t a,
                                         tpu_bfloat16_t b) noexcept {
    return tpu_bfloat16_t(static_cast<float>(a) - static_cast<float>(b));
  }
  friend inline tpu_bfloat16_t operator*(tpu_bfloat16_t a,
                                         tpu_bfloat16_t b) noexcept {
    return tpu_bfloat16_t(static_cast<float>(a) * static_cast<float>(b));
  }
  friend inline tpu_bfloat16_t operator/(tpu_bfloat16_t a,
                                         tpu_bfloat16_t b) noexcept {
    return tpu_bfloat16_t(static_cast<float>(a) / static_cast<float>(b));
  }
  friend inline bool operator==(tpu_bfloat16_t a, tpu_bfloat16_t b) noexcept {
    return static_cast<float>(a) == static_cast<float>(b);
  }
  friend inline bool operator!=(tpu_bfloat16_t a, tpu_bfloat16_t b) noexcept {
    return static_cast<float>(a) != static_cast<float>(b);
  }
  friend inline bool operator<(tpu_bfloat16_t a, tpu_bfloat16_t b) noexcept {
    return static_cast<float>(a) < static_cast<float>(b);
  }
  friend inline bool operator<=(tpu_bfloat16_t a, tpu_bfloat16_t b) noexcept {
    return static_cast<float>(a) <= static_cast<float>(b);
  }
  friend inline bool operator>(tpu_bfloat16_t a, tpu_bfloat16_t b) noexcept {
    return static_cast<float>(a) > static_cast<float>(b);
  }
  friend inline bool operator>=(tpu_bfloat16_t a, tpu_bfloat16_t b) noexcept {
    return static_cast<float>(a) >= static_cast<float>(b);
  }
};

static_assert(sizeof(tpu_bfloat16_t) == 2);
static_assert(std::is_trivially_copyable_v<tpu_bfloat16_t>);
static_assert(std::is_trivially_default_constructible_v<tpu_bfloat16_t>);

struct TPUTensorArg {
  void* ptr       = nullptr;
  TPUDtype dtype  = TPUDtype::F32;
  std::vector<int64_t> dims;
  bool is_host    = false;
};

/**
 * \brief Compile (with per-instance caching) and execute a StableHLO MLIR
 * module on the given TPU execution space.
 *
 * Each input/output TPUTensorArg may point either to a TPUSpace device buffer
 * (`is_host == false`, e.g., `view.data()`) or to a host buffer/scalar
 * (`is_host == true`).
 */
void tpu_execute_stablehlo(TPU const& exec, std::string const& mlir_module,
                           std::vector<TPUTensorArg> const& inputs,
                           std::vector<TPUTensorArg> const& outputs);

}  // namespace Kokkos::Experimental

#endif  // KOKKOS_TPU_STABLEHLO_HPP
