// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_HIP_HALF_HPP_
#define KOKKOS_HIP_HALF_HPP_

#if !KOKKOS_HALF_T_IS_FLOAT

namespace Kokkos::Experimental {

/************************** half conversions **********************************/
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR half_t
cast_to_half(half_t val) {
  return val;
}

// FIXME_HIP: the AMDGPU back end (ROCm 6.4.3 and 7.1.1, gfx90a) folds a float
// product and its conversion to half, half(a * b), into
// v_fma_mixlo_f16 a, b, 0. The +0 addend turns a -0 product into +0
// (-0 + +0 = +0), e.g. the imaginary part of sinh(0.75 - 0i), computed in
// float. An empty asm keeps the float in a register, so that the conversion
// cannot be folded into a preceding multiplication. Remove once the back end
// uses a -0 addend (or no fold) there.
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR half_t
cast_to_half(float val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH())
    return Impl::half_constexpr_from<half_t>(val);
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("" : "+v"(val));  // run time only (after the branch above)
#endif
  return half_t(__float2half(val));
}

// double rounds once, in software (Impl::half_constexpr_from), on the host and
// the device: through float it would round twice, e.g. 2^-25 (1 + 2^-52) would
// give 0 instead of 2^-24 (as found on SYCL, Aurora job 9127596).
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR half_t
cast_to_half(double val) {
  return Impl::half_constexpr_from<half_t>(val);
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR half_t
cast_to_half(bool val) {
  return cast_to_half(static_cast<float>(val));
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR half_t
cast_to_half(short val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH())
    return Impl::half_constexpr_from<half_t>(val);
#ifdef __HIP_DEVICE_COMPILE__
  return half_t(__short2half_rn(val));
#else
  return half_t(__float2half(static_cast<float>(val)));
#endif
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR half_t
cast_to_half(unsigned short val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH())
    return Impl::half_constexpr_from<half_t>(val);
#ifdef __HIP_DEVICE_COMPILE__
  return half_t(__ushort2half_rn(val));
#else
  return half_t(__float2half(static_cast<float>(val)));
#endif
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR half_t cast_to_half(int val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH())
    return Impl::half_constexpr_from<half_t>(val);
#ifdef __HIP_DEVICE_COMPILE__
  return half_t(__int2half_rn(val));
#else
  return half_t(__float2half(static_cast<float>(val)));
#endif
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR half_t
cast_to_half(unsigned int val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH())
    return Impl::half_constexpr_from<half_t>(val);
#ifdef __HIP_DEVICE_COMPILE__
  return half_t(__uint2half_rn(val));
#else
  return half_t(__float2half(static_cast<float>(val)));
#endif
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR half_t
cast_to_half(long long val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH())
    return Impl::half_constexpr_from<half_t>(val);
#ifdef __HIP_DEVICE_COMPILE__
  return half_t(__ll2half_rn(val));
#else
  return half_t(__float2half(static_cast<float>(val)));
#endif
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR half_t
cast_to_half(unsigned long long val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH())
    return Impl::half_constexpr_from<half_t>(val);
#ifdef __HIP_DEVICE_COMPILE__
  return half_t(__ull2half_rn(val));
#else
  return half_t(__float2half(static_cast<float>(val)));
#endif
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR half_t
cast_to_half(long val) {
  return cast_to_half(static_cast<long long>(val));
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR half_t
cast_to_half(unsigned long val) {
  return cast_to_half(static_cast<unsigned long long>(val));
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, float>, T>
    cast_from_half(half_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
  return __half2float(half_t::impl_type(val));
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, double>, T>
    cast_from_half(half_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
  return static_cast<T>(__half2float(half_t::impl_type(val)));
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, bool>, T>
    cast_from_half(half_t val) {
  return static_cast<T>(cast_from_half<float>(val));
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, short>, T>
    cast_from_half(half_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
#ifdef __HIP_DEVICE_COMPILE__
  return __half2short_rz(half_t::impl_type(val));
#else
  return static_cast<T>(__half2float(half_t::impl_type(val)));
#endif
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, unsigned short>, T>
    cast_from_half(half_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
#ifdef __HIP_DEVICE_COMPILE__
  return __half2ushort_rz(half_t::impl_type(val));
#else
  return static_cast<T>(__half2float(half_t::impl_type(val)));
#endif
}
template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, int>, T>
    cast_from_half(half_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
#ifdef __HIP_DEVICE_COMPILE__
  return __half2int_rz(half_t::impl_type(val));
#else
  return static_cast<T>(__half2float(half_t::impl_type(val)));
#endif
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, unsigned>, T>
    cast_from_half(half_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
#ifdef __HIP_DEVICE_COMPILE__
  return __half2uint_rz(half_t::impl_type(val));
#else
  return static_cast<T>(__half2float(half_t::impl_type(val)));
#endif
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, long long>, T>
    cast_from_half(half_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
#ifdef __HIP_DEVICE_COMPILE__
  return __half2ll_rz(half_t::impl_type(val));
#else
  return static_cast<T>(__half2float(half_t::impl_type(val)));
#endif
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, unsigned long long>, T>
    cast_from_half(half_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
#ifdef __HIP_DEVICE_COMPILE__
  return __half2ull_rz(half_t::impl_type(val));
#else
  return static_cast<T>(__half2float(half_t::impl_type(val)));
#endif
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, long>, T>
    cast_from_half(half_t val) {
  return static_cast<T>(cast_from_half<long long>(val));
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, unsigned long>, T>
    cast_from_half(half_t val) {
  return static_cast<T>(cast_from_half<unsigned long long>(val));
}

/************************** bhalf conversions *********************************/
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR bhalf_t
cast_to_bhalf(bhalf_t val) {
  return val;
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR bhalf_t
cast_to_bhalf(float val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH())
    return Impl::half_constexpr_from<bhalf_t>(val);
  return bhalf_t::impl_type(val);
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR bhalf_t
cast_to_bhalf(bool val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH())
    return Impl::half_constexpr_from<bhalf_t>(val);
  return bhalf_t::impl_type(val);
}

// double, and the integers beyond 2^24, round once, in software
// (Impl::half_constexpr_from): through float (or double, for 64-bit
// integers) they would round twice, e.g. 2^30 + 2^22 + 1 would give 2^30
// instead of 2^30 + 2^23.
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR bhalf_t
cast_to_bhalf(double val) {
  return Impl::half_constexpr_from<bhalf_t>(val);
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR bhalf_t
cast_to_bhalf(short val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH())
    return Impl::half_constexpr_from<bhalf_t>(val);
  return bhalf_t::impl_type(val);
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR bhalf_t
cast_to_bhalf(unsigned short val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH())
    return Impl::half_constexpr_from<bhalf_t>(val);
  return bhalf_t::impl_type(val);
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR bhalf_t
cast_to_bhalf(int val) {
  return Impl::half_constexpr_from<bhalf_t>(val);
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR bhalf_t
cast_to_bhalf(unsigned int val) {
  return Impl::half_constexpr_from<bhalf_t>(val);
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR bhalf_t
cast_to_bhalf(long long val) {
  return Impl::half_constexpr_from<bhalf_t>(val);
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR bhalf_t
cast_to_bhalf(unsigned long long val) {
  return Impl::half_constexpr_from<bhalf_t>(val);
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR bhalf_t
cast_to_bhalf(long val) {
  return cast_to_bhalf(static_cast<long long>(val));
}

KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR bhalf_t
cast_to_bhalf(unsigned long val) {
  return cast_to_bhalf(static_cast<unsigned long long>(val));
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, float>, T>
    cast_from_bhalf(bhalf_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
  return static_cast<T>(bhalf_t::impl_type(val));
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, bool>, T>
    cast_from_bhalf(bhalf_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
  return static_cast<T>(bhalf_t::impl_type(val));
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, double>, T>
    cast_from_bhalf(bhalf_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
  return static_cast<T>(bhalf_t::impl_type(val));
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, short>, T>
    cast_from_bhalf(bhalf_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
  return static_cast<T>(bhalf_t::impl_type(val));
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, unsigned short>, T>
    cast_from_bhalf(bhalf_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
  return static_cast<T>(bhalf_t::impl_type(val));
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, int>, T>
    cast_from_bhalf(bhalf_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
  return static_cast<T>(bhalf_t::impl_type(val));
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, unsigned>, T>
    cast_from_bhalf(bhalf_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
  return static_cast<T>(bhalf_t::impl_type(val));
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, long long>, T>
    cast_from_bhalf(bhalf_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
  return static_cast<T>(bhalf_t::impl_type(val));
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, unsigned long long>, T>
    cast_from_bhalf(bhalf_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
  return static_cast<T>(bhalf_t::impl_type(val));
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, long>, T>
    cast_from_bhalf(bhalf_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
  return static_cast<T>(bhalf_t::impl_type(val));
}

template <class T>
KOKKOS_INLINE_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR
    std::enable_if_t<std::is_same_v<T, unsigned long>, T>
    cast_from_bhalf(bhalf_t val) {
  if (KOKKOS_IMPL_HALF_SOFTWARE_PATH()) return Impl::half_constexpr_to<T>(val);
  return static_cast<T>(bhalf_t::impl_type(val));
}

}  // namespace Kokkos::Experimental

#endif
#endif
