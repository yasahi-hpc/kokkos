// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef TESTHALFCONVERSION_HPP_
#define TESTHALFCONVERSION_HPP_

namespace Test {

template <class T>
void test_half_conversion_type() {
  // When truncating mantissa to 10bits (like f16), 3.3 becomes 3.298828125
  // 3.3 - 3.298828125 < 1.1719e-3, so conversion error should be smaller
  double epsilon = KOKKOS_HALF_T_IS_FLOAT ? 3e-7 : 1.1719e-3;
  Kokkos::Array<T, 5> test_values({T(0), T(.1), T(3.3)});
  for (T test_value : test_values) {
    Kokkos::Experimental::half_t a =
        Kokkos::Experimental::cast_to_half(test_value);
    T b = Kokkos::Experimental::cast_from_half<T>(a);
    ASSERT_NEAR(b, test_value, epsilon);
  }

  using MemorySpace = typename TEST_EXECSPACE::memory_space;

  auto test_values_device = Kokkos::create_mirror_view_and_copy(
      MemorySpace{}, Kokkos::View<T*, Kokkos::HostSpace>(test_values.data(),
                                                         test_values.size()));
  Kokkos::View<T*, MemorySpace> b_v("b_v", test_values.size());
  Kokkos::parallel_for(
      "TestHalfConversion", test_values.size(), KOKKOS_LAMBDA(int i) {
        Kokkos::Experimental::half_t d_a =
            Kokkos::Experimental::cast_to_half(test_values_device(i));
        b_v(i) = Kokkos::Experimental::cast_from_half<T>(d_a);
      });

  auto results_host = Kokkos::create_mirror_view_and_copy(b_v);
  for (unsigned int i = 0; i < test_values.size(); ++i)
    ASSERT_NEAR(results_host(i), test_values[i], epsilon);
}

template <class T>
void test_bhalf_conversion_type() {
  // When truncating mantissa to 7bits (like b16), 3.3 becomes 3.296875
  // 3.3 - 3.296875 < 3.125e-3, so conversion error should be smaller
  double epsilon = KOKKOS_BHALF_T_IS_FLOAT ? 3e-7 : 3.125e-3;
  Kokkos::Array<T, 5> test_values({T(0), T(.1), T(3.3)});
  for (T test_value : test_values) {
    Kokkos::Experimental::bhalf_t a =
        Kokkos::Experimental::cast_to_bhalf(test_value);
    T b = Kokkos::Experimental::cast_from_bhalf<T>(a);
    ASSERT_NEAR(b, test_value, epsilon);
  }

  using MemorySpace = typename TEST_EXECSPACE::memory_space;

  auto test_values_device = Kokkos::create_mirror_view_and_copy(
      MemorySpace{}, Kokkos::View<T*, Kokkos::HostSpace>(test_values.data(),
                                                         test_values.size()));
  Kokkos::View<T*, MemorySpace> b_v("b_v", test_values.size());
  Kokkos::parallel_for(
      "TestHalfConversion", test_values.size(), KOKKOS_LAMBDA(int i) {
        Kokkos::Experimental::bhalf_t d_a =
            Kokkos::Experimental::cast_to_bhalf(test_values_device(i));
        b_v(i) = Kokkos::Experimental::cast_from_bhalf<T>(d_a);
      });

  auto results_host = Kokkos::create_mirror_view_and_copy(b_v);
  for (unsigned int i = 0; i < test_values.size(); ++i)
    ASSERT_NEAR(results_host(i), test_values[i], epsilon);
}

void test_half_conversion() {
  test_half_conversion_type<float>();
  test_half_conversion_type<double>();
  test_half_conversion_type<short>();
  test_half_conversion_type<bool>();
  test_half_conversion_type<int>();
  test_half_conversion_type<long>();
  test_half_conversion_type<long long>();
  test_half_conversion_type<unsigned short>();
  test_half_conversion_type<unsigned int>();
  test_half_conversion_type<unsigned long>();
  test_half_conversion_type<unsigned long long>();
}

void test_bhalf_conversion() {
  test_bhalf_conversion_type<float>();
  test_bhalf_conversion_type<double>();
  test_bhalf_conversion_type<short>();
  test_bhalf_conversion_type<bool>();
  test_bhalf_conversion_type<int>();
  test_bhalf_conversion_type<long>();
  test_bhalf_conversion_type<long long>();
  test_bhalf_conversion_type<unsigned short>();
  test_bhalf_conversion_type<unsigned int>();
  test_bhalf_conversion_type<unsigned long>();
  test_bhalf_conversion_type<unsigned long long>();
}

// bool converts to 0 and 1, and a half value converts to bool as any
// floating-point value does: false for +-0, true otherwise (also NaN).  In
// device code this needs cast_to_half(bool), cast_from_half<bool>, and the
// bhalf_t equivalents to be defined for the backend.
template <class H>
void test_half_bool_conversion(float denorm_min) {
  // The last two values (infinity, NaN) only without -ffinite-math-only.
#if __FINITE_MATH_ONLY__
  constexpr int n = 6;
#else
  constexpr int n = 8;
#endif
  const float values[8]  = {0.f,   -0.f,       0.5f,     -2.f,
                            1e-3f, denorm_min, INFINITY, NAN};
  const bool expected[8] = {false, false, true, true, true, true, true, true};
  using MemorySpace      = typename TEST_EXECSPACE::memory_space;
  Kokkos::View<H[n], MemorySpace> in("in");
  Kokkos::View<bool[n], MemorySpace> to_bool("to_bool");
  Kokkos::View<float[2], MemorySpace> from_bool("from_bool");
  auto h_in = Kokkos::create_mirror_view(in);
  for (int i = 0; i < n; ++i) h_in(i) = H(values[i]);
  Kokkos::deep_copy(in, h_in);

  // Host.
  EXPECT_EQ(static_cast<float>(H(false)), 0.f);
  EXPECT_EQ(static_cast<float>(H(true)), 1.f);
  for (int i = 0; i < n; ++i) {
    EXPECT_EQ(static_cast<bool>(h_in(i)), expected[i]) << values[i];
  }

  // Device.
  Kokkos::parallel_for(
      "TestHalfBoolConversion", Kokkos::RangePolicy<TEST_EXECSPACE>(0, n),
      KOKKOS_LAMBDA(int i) {
        to_bool(i) = static_cast<bool>(in(i));
        if (i < 2) from_bool(i) = static_cast<float>(H(i == 1));
      });
  auto h_to_bool =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), to_bool);
  auto h_from_bool =
      Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), from_bool);
  EXPECT_EQ(h_from_bool(0), 0.f);
  EXPECT_EQ(h_from_bool(1), 1.f);
  for (int i = 0; i < n; ++i) {
    EXPECT_EQ(h_to_bool(i), expected[i]) << values[i];
  }
}

// The cast functions themselves, on the host and in a kernel.
inline void test_half_bool_cast_functions() {
  using Kokkos::Experimental::half_t;
  EXPECT_EQ(static_cast<float>(Kokkos::Experimental::cast_to_half(true)), 1.f);
  EXPECT_FALSE(Kokkos::Experimental::cast_from_half<bool>(half_t(0.f)));
  int errors = 0;
  Kokkos::parallel_reduce(
      Kokkos::RangePolicy<TEST_EXECSPACE>(0, 1),
      KOKKOS_LAMBDA(int, int& err) {
        if (!(static_cast<float>(Kokkos::Experimental::cast_to_half(true)) ==
              1.f))
          ++err;
        if (!Kokkos::Experimental::cast_from_half<bool>(half_t(0.25f))) ++err;
      },
      errors);
  EXPECT_EQ(errors, 0);
}

inline void test_bhalf_bool_cast_functions() {
  using Kokkos::Experimental::bhalf_t;
  EXPECT_EQ(static_cast<float>(Kokkos::Experimental::cast_to_bhalf(true)), 1.f);
  EXPECT_FALSE(Kokkos::Experimental::cast_from_bhalf<bool>(bhalf_t(0.f)));
  int errors = 0;
  Kokkos::parallel_reduce(
      Kokkos::RangePolicy<TEST_EXECSPACE>(0, 1),
      KOKKOS_LAMBDA(int, int& err) {
        if (!(static_cast<float>(Kokkos::Experimental::cast_to_bhalf(true)) ==
              1.f))
          ++err;
        if (!Kokkos::Experimental::cast_from_bhalf<bool>(bhalf_t(0.25f))) ++err;
      },
      errors);
  EXPECT_EQ(errors, 0);
}

// Assigning a numeric-trait constant (a BitComparisonWrapper on HIP; on the
// std backend, CUDA and SYCL a half value since B4c) goes through
// floating_point_wrapper::operator=(T), which needs
// cast_to_half(half_t)/cast_to_bhalf(bhalf_t); the std backend lacked them, so
// this failed to link. The result must have the bits of the constant.
template <class H>
void test_half_assign_trait_constants() {
  using Bits = std::conditional_t<sizeof(H) == 2, std::uint16_t, std::uint32_t>;
  constexpr int n = 4;
  // Reference: direct initialization, which takes the constant's bits as is.
  const H ref[n] = {H(Kokkos::infinity<H>::value), H(Kokkos::epsilon<H>::value),
                    H(Kokkos::finite_max<H>::value),
                    H(Kokkos::norm_min<H>::value)};
  auto assign    = [](int i) {
    H x;
    switch (i) {
      case 0: x = Kokkos::infinity<H>::value; break;
      case 1: x = Kokkos::epsilon<H>::value; break;
      case 2: x = Kokkos::finite_max<H>::value; break;
      default: x = Kokkos::norm_min<H>::value; break;
    }
    return x;
  };
  for (int i = 0; i < n; ++i) {
    EXPECT_EQ(Kokkos::bit_cast<Bits>(assign(i)), Kokkos::bit_cast<Bits>(ref[i]))
        << i;
  }

  using MemorySpace = typename TEST_EXECSPACE::memory_space;
  Kokkos::View<H[n], MemorySpace> out("out");
  Kokkos::parallel_for(
      "TestHalfAssignTraitConstants", Kokkos::RangePolicy<TEST_EXECSPACE>(0, 1),
      KOKKOS_LAMBDA(int) {
        out(0) = Kokkos::infinity<H>::value;
        out(1) = Kokkos::epsilon<H>::value;
        out(2) = Kokkos::finite_max<H>::value;
        out(3) = Kokkos::norm_min<H>::value;
      });
  auto h_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
  for (int i = 0; i < n; ++i) {
    EXPECT_EQ(Kokkos::bit_cast<Bits>(h_out(i)), Kokkos::bit_cast<Bits>(ref[i]))
        << i;
  }
}

// Every cast function declared in Kokkos_Half_FloatingPointWrapper.hpp, and
// every floating_point_wrapper operation that reaches one through
// cast_to_wrapper/cast_from_wrapper, called once with a value of 1. A backend
// that declares one of them without defining it fails to link here (H18 was
// such a case). Returns the number of wrong results.
KOKKOS_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR inline Kokkos::Experimental::half_t
cast_to(Kokkos::Experimental::half_t*, Kokkos::Experimental::half_t x) {
  return Kokkos::Experimental::cast_to_half(x);
}
template <class T>
KOKKOS_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR Kokkos::Experimental::half_t cast_to(
    Kokkos::Experimental::half_t*, T x) {
  return Kokkos::Experimental::cast_to_half(x);
}
template <class T>
KOKKOS_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR T
cast_from(Kokkos::Experimental::half_t x) {
  return Kokkos::Experimental::cast_from_half<T>(x);
}
#if !KOKKOS_BHALF_T_IS_FLOAT
KOKKOS_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR inline Kokkos::Experimental::bhalf_t
cast_to(Kokkos::Experimental::bhalf_t*, Kokkos::Experimental::bhalf_t x) {
  return Kokkos::Experimental::cast_to_bhalf(x);
}
template <class T>
KOKKOS_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR Kokkos::Experimental::bhalf_t
cast_to(Kokkos::Experimental::bhalf_t*, T x) {
  return Kokkos::Experimental::cast_to_bhalf(x);
}
template <class T>
KOKKOS_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR T
cast_from(Kokkos::Experimental::bhalf_t x) {
  return Kokkos::Experimental::cast_from_bhalf<T>(x);
}
#endif
#if KOKKOS_BHALF_T_IS_FLOAT && !KOKKOS_HALF_T_IS_FLOAT
// bhalf_t is float while half_t is not (e.g. a std backend without
// std::bfloat16_t): the bhalf casts work on float.
template <class T>
KOKKOS_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR float cast_to(float*, T x) {
  return Kokkos::Experimental::cast_to_bhalf(x);
}
template <class T>
KOKKOS_FUNCTION KOKKOS_IMPL_HALF_CONSTEXPR T cast_from(float x) {
  return Kokkos::Experimental::cast_from_bhalf<T>(x);
}
#endif

template <class H, class T>
KOKKOS_FUNCTION int check_half_cast_overloads_for() {
  int err        = 0;
  const H one    = H(1.f);
  const double d = 1.0;
  // The cast functions themselves.
  err += static_cast<double>(cast_to(static_cast<H*>(nullptr), T(1))) != d;
  err += cast_from<T>(one) != T(1);
  // Wrapper paths: constructor and operator=(T) (cast_to_wrapper), conversion
  // (cast_from_wrapper).
  H c(T(1));
  err += static_cast<double>(c) != d;
  H a;
  a = T(1);
  err += static_cast<double>(a) != d;
  err += static_cast<T>(one) != T(1);
  if constexpr (!std::is_same_v<T, bool>) {
    // Mixed binary operators.
    err += static_cast<double>(one + T(1)) != 2.0;
    err += static_cast<double>(T(1) + one) != 2.0;
    err += static_cast<double>(one - T(1)) != 0.0;
    err += static_cast<double>(T(1) - one) != 0.0;
    err += static_cast<double>(one * T(1)) != d;
    err += static_cast<double>(T(1) * one) != d;
    err += static_cast<double>(one / T(1)) != d;
    err += static_cast<double>(T(1) / one) != d;
    // Compound assignment exists only with float and double (both
    // directions); integers would be ambiguous between them.
    if constexpr (std::is_floating_point_v<T>) {
      T x = T(1);
      x += one;
      err += x != T(2);
      x -= one;
      err += x != T(1);
      x *= one;
      err += x != T(1);
      x /= one;
      err += x != T(1);
      H h = one;
      h += T(1);
      err += static_cast<double>(h) != 2.0;
    }
  }
  return err;
}

template <class H>
KOKKOS_FUNCTION int check_half_cast_overloads() {
  int err = 0;
  err += check_half_cast_overloads_for<H, bool>();
  err += check_half_cast_overloads_for<H, float>();
  err += check_half_cast_overloads_for<H, double>();
  err += check_half_cast_overloads_for<H, short>();
  err += check_half_cast_overloads_for<H, int>();
  err += check_half_cast_overloads_for<H, long>();
  err += check_half_cast_overloads_for<H, long long>();
  err += check_half_cast_overloads_for<H, unsigned short>();
  err += check_half_cast_overloads_for<H, unsigned int>();
  err += check_half_cast_overloads_for<H, unsigned long>();
  err += check_half_cast_overloads_for<H, unsigned long long>();
  // The identity casts.
  const H one = H(1.f);
  err += static_cast<double>(cast_to(static_cast<H*>(nullptr), one)) != 1.0;
  H a;
  a = one;
  err += static_cast<double>(a) != 1.0;
  return err;
}

template <class H>
void test_half_cast_overloads() {
  EXPECT_EQ(check_half_cast_overloads<H>(), 0);
  int errors = 0;
  Kokkos::parallel_reduce(
      "TestHalfCastOverloads", Kokkos::RangePolicy<TEST_EXECSPACE>(0, 1),
      KOKKOS_LAMBDA(int, int& err) { err += check_half_cast_overloads<H>(); },
      errors);
  EXPECT_EQ(errors, 0);
}

// constexpr half_t and bhalf_t on the std backend (B4a), on CUDA (B4b-CUDA)
// and on SYCL (B4b-SYCL): conversions, arithmetic, comparisons, compound
// assignment and the numeric-trait constants are constant expressions. Not on
// HIP (future work).
#ifdef KOKKOS_IMPL_HALF_IS_CONSTEXPR
template <class H>
constexpr H half_constexpr_compound() {
  H h(1);
  h += H(2);
  h *= 2.f;
  ++h;
  h -= 1.0;
  h /= H(2);
  return h;  // ((1 + 2) * 2 + 1 - 1) / 2 = 3
}

template <class H>
constexpr bool half_constexpr_checks() {
  static_assert(H(1.5) + H(2.5) == H(4));
  static_assert(H(1.5f) * H(2) == H(3.f));
  static_assert(H(3) / H(2) == H(1.5));
  static_assert(H(1) - H(3) == -H(2));
  static_assert(-H(2) < H(1) && H(1) <= H(1) && H(2) > H(1) && H(2) != H(1));
  static_assert(H(2) > 1.5f && 2.5 > H(2));
  static_assert(static_cast<int>(H(7.75)) == 7);
  static_assert(static_cast<double>(H(0.5)) == 0.5);
  static_assert(static_cast<bool>(H(0.25)) && !H(0));
  static_assert(half_constexpr_compound<H>() == H(3));
  constexpr H inf(Kokkos::Experimental::infinity_v<H>);
  constexpr H max(Kokkos::Experimental::finite_max_v<H>);
  static_assert(inf > max && max > H(0));
  static_assert(cast_to(static_cast<H*>(nullptr), 3) == H(3));
  static_assert(cast_from<double>(H(0.5)) == 0.5);
  return true;
}
#if !KOKKOS_HALF_T_IS_FLOAT
static_assert(half_constexpr_checks<Kokkos::Experimental::half_t>());
#endif
#if !KOKKOS_BHALF_T_IS_FLOAT
static_assert(half_constexpr_checks<Kokkos::Experimental::bhalf_t>());
#endif
#endif

// The conversions used during constant evaluation (Impl::half_constexpr_from,
// Impl::half_constexpr_to; the software path on CUDA and SYCL) agree with the
// run-time conversions bit for bit, on the host and in a kernel: every bit
// pattern (decoded, and encoded back), the exact midpoints between neighbours
// and the doubles next to them (where rounding through float would round
// twice), and 64-bit integers. NaNs are not compared (their bits are not
// specified). The comparison runs at run time, so it needs no constexpr
// half: it runs on every backend where half_t or bhalf_t is not float (HIP too,
// whose conversions it checks against round to nearest even, once).
#if !KOKKOS_HALF_T_IS_FLOAT || !KOKKOS_BHALF_T_IS_FLOAT
// The checks, by kind: 0 decode (half_constexpr_to<float> vs float(h)),
// 1 encode (half_constexpr_from(float(h)) vs the pattern), 2 the midpoints and
// their neighbours (vs H(double)), 3 the integers (vs H(long long), H(int)).
// detail, if given, receives the operands of the first failure of the kind
// (or of the first comparison, if none fails): {software bits, run-time bits,
// the input's bits (low, high 32)}.
template <class H>
KOKKOS_FUNCTION int check_half_constexpr_path(std::uint32_t i, int kind,
                                              std::uint32_t* detail = nullptr) {
  namespace KEI = Kokkos::Experimental::Impl;
  int err       = 0;
  bool first    = true;
  auto fail     = [&](std::uint32_t sw, std::uint32_t rt, std::uint64_t in) {
    if (detail && (first || (sw != rt && err == 0))) {
      detail[0] = sw;
      detail[1] = rt;
      detail[2] = static_cast<std::uint32_t>(in);
      detail[3] = static_cast<std::uint32_t>(in >> 32);
    }
    first = false;
    err += sw != rt;
  };
  const auto u  = static_cast<std::uint16_t>(i);
  const H h     = Kokkos::bit_cast<H>(u);
  const float f = static_cast<float>(h);
  if (f != f) return 0;
  const auto fb = Kokkos::bit_cast<std::uint32_t>(f);
  if (kind == 0)
    fail(Kokkos::bit_cast<std::uint32_t>(KEI::half_constexpr_to<float>(h)), fb,
         u);
  if (kind == 1)
    fail(Kokkos::bit_cast<std::uint16_t>(KEI::half_constexpr_from<H>(f)), u,
         fb);
  const auto u1   = static_cast<std::uint16_t>(u + 1);
  const float f1  = static_cast<float>(Kokkos::bit_cast<H>(u1));
  const bool both = (u & 0x7fff) != 0x7fff && Kokkos::isfinite(f) &&
                    Kokkos::isfinite(f1) && ((u ^ u1) & 0x8000) == 0;
  if (kind == 2 && both) {
    const double mid = (static_cast<double>(f) + static_cast<double>(f1)) / 2;
    const auto mb    = Kokkos::bit_cast<std::uint64_t>(mid);
    for (double d : {mid, Kokkos::bit_cast<double>(mb - 1),
                     Kokkos::bit_cast<double>(mb + 1)}) {
      fail(Kokkos::bit_cast<std::uint16_t>(KEI::half_constexpr_from<H>(d)),
           Kokkos::bit_cast<std::uint16_t>(H(d)),
           Kokkos::bit_cast<std::uint64_t>(d));
    }
  }
  if (kind == 3 && i < 64) {  // 64-bit integers around 2^i, low bits set
    const int k = static_cast<int>(i % 63);
    const long long v =
        static_cast<long long>((1ull << k) | (1ull << k / 2) | 1);
    for (long long w : {v, -v}) {
      fail(Kokkos::bit_cast<std::uint16_t>(KEI::half_constexpr_from<H>(w)),
           Kokkos::bit_cast<std::uint16_t>(H(w)),
           static_cast<std::uint64_t>(w));
    }
    // Just above the midpoint 2^k + 2^(k - MB - 1): rounds up. Through float
    // (24 bits) the low 1 is lost for k > 24 and the tie goes to even, down.
    constexpr int MB =
        Kokkos::Experimental::Impl::is_bfloat16<H>::value ? 7 : 10;
    if (k > MB + 1) {
      const long long t =
          static_cast<long long>((1ull << k) | (1ull << (k - MB - 1)) | 1);
      for (long long w : {t, -t}) {
        fail(Kokkos::bit_cast<std::uint16_t>(KEI::half_constexpr_from<H>(w)),
             Kokkos::bit_cast<std::uint16_t>(H(w)),
             static_cast<std::uint64_t>(w));
        if (k < 31) {
          const int w32 = static_cast<int>(w);
          fail(
              Kokkos::bit_cast<std::uint16_t>(KEI::half_constexpr_from<H>(w32)),
              Kokkos::bit_cast<std::uint16_t>(H(w32)),
              static_cast<std::uint64_t>(w));
        }
      }
    }
  }
  return err;
}

template <class H>
void test_half_constexpr_path() {
  const char* kinds[] = {"decode", "encode", "midpoints", "integers"};
  for (int kind = 0; kind < 4; ++kind) {
    int host = 0;
    for (std::uint32_t i = 0; i < 65536; ++i)
      host += check_half_constexpr_path<H>(i, kind);
    EXPECT_EQ(host, 0) << "host, " << kinds[kind];
    int device = 0;
    Kokkos::parallel_reduce(
        "TestHalfConstexprPath", Kokkos::RangePolicy<TEST_EXECSPACE>(0, 65536),
        KOKKOS_LAMBDA(int i, int& err) {
          err +=
              check_half_constexpr_path<H>(static_cast<std::uint32_t>(i), kind);
        },
        device);
    EXPECT_EQ(device, 0) << "device, " << kinds[kind];
    if (device == 0) continue;
    // The first failing pattern on the device, with the operands.
    int first = 65536;
    Kokkos::parallel_reduce(
        "TestHalfConstexprPathFirst",
        Kokkos::RangePolicy<TEST_EXECSPACE>(0, 65536),
        KOKKOS_LAMBDA(int i, int& m) {
          if (i < m &&
              check_half_constexpr_path<H>(static_cast<std::uint32_t>(i), kind))
            m = i;
        },
        Kokkos::Min<int>(first));
    Kokkos::View<std::uint32_t[4], TEST_EXECSPACE> d("detail");
    Kokkos::parallel_for(
        "TestHalfConstexprPathDetail",
        Kokkos::RangePolicy<TEST_EXECSPACE>(0, 1), KOKKOS_LAMBDA(int) {
          check_half_constexpr_path<H>(static_cast<std::uint32_t>(first), kind,
                                       d.data());
        });
    auto hd = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d);
    std::uint32_t hh[4] = {};
    check_half_constexpr_path<H>(static_cast<std::uint32_t>(first), kind, hh);
    ADD_FAILURE() << std::hex << "device, " << kinds[kind]
                  << ": first failing pattern 0x" << first << ": software 0x"
                  << hd(0) << ", run time 0x" << hd(1) << ", input 0x" << hd(3)
                  << "'" << hd(2) << " (host: software 0x" << hh[0]
                  << ", run time 0x" << hh[1] << ")";
  }
}
#endif

TEST(TEST_CATEGORY, half_constexpr_path_matches_runtime) {
#if !KOKKOS_HALF_T_IS_FLOAT
  test_half_constexpr_path<Kokkos::Experimental::half_t>();
#else
  GTEST_SKIP() << "half_t is float";
#endif
}

TEST(TEST_CATEGORY, bhalf_constexpr_path_matches_runtime) {
#if !KOKKOS_BHALF_T_IS_FLOAT
  test_half_constexpr_path<Kokkos::Experimental::bhalf_t>();
#else
  GTEST_SKIP() << "bhalf_t is float";
#endif
}

TEST(TEST_CATEGORY, half_cast_overloads) {
  test_half_cast_overloads<Kokkos::Experimental::half_t>();
}

TEST(TEST_CATEGORY, bhalf_cast_overloads) {
  test_half_cast_overloads<Kokkos::Experimental::bhalf_t>();
}

TEST(TEST_CATEGORY, half_assign_trait_constants) {
  test_half_assign_trait_constants<Kokkos::Experimental::half_t>();
}

TEST(TEST_CATEGORY, bhalf_assign_trait_constants) {
  test_half_assign_trait_constants<Kokkos::Experimental::bhalf_t>();
}

TEST(TEST_CATEGORY, half_bool_conversion) {
  test_half_bool_conversion<Kokkos::Experimental::half_t>(0x1p-24f);
  test_half_bool_cast_functions();
}

TEST(TEST_CATEGORY, bhalf_bool_conversion) {
  test_half_bool_conversion<Kokkos::Experimental::bhalf_t>(0x1p-133f);
  test_bhalf_bool_cast_functions();
}

// A float product of -0 converted to the half type keeps its sign: H(a * b)
// and h *= b, on the host and in a kernel, with the operands from a View (so
// nothing is folded at compile time). The AMDGPU back end turned
// half(a * b) into v_fma_mixlo_f16 a, b, 0, i.e. +0 (FIXME_HIP in
// Kokkos_HIP_Half_Conversion.hpp).
template <class H>
void test_half_float_product_signed_zero() {
  Kokkos::View<float[2], TEST_EXECSPACE> x("x");
  Kokkos::View<std::uint16_t[4], TEST_EXECSPACE> y("y");
  auto h_x = Kokkos::create_mirror_view(x);
  h_x(0)   = 0.75f;
  h_x(1)   = -0.0f;
  Kokkos::deep_copy(x, h_x);
  Kokkos::parallel_for(
      Kokkos::RangePolicy<TEST_EXECSPACE>(0, 1), KOKKOS_LAMBDA(int) {
        const H p = static_cast<H>(x(0) * x(1));
        H q       = static_cast<H>(x(0));
        q *= x(1);
        const H r = static_cast<H>(-x(0) * x(1));  // +0: unchanged
        H s       = static_cast<H>(x(0));
        s *= -x(1);
        y(0) = Kokkos::bit_cast<std::uint16_t>(p);
        y(1) = Kokkos::bit_cast<std::uint16_t>(q);
        y(2) = Kokkos::bit_cast<std::uint16_t>(r);
        y(3) = Kokkos::bit_cast<std::uint16_t>(s);
      });
  auto h_y = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y);
  EXPECT_EQ(h_y(0), 0x8000u) << "H(0.75f * -0.f) on the device";
  EXPECT_EQ(h_y(1), 0x8000u) << "H(0.75f) *= -0.f on the device";
  EXPECT_EQ(h_y(2), 0x0000u) << "H(-0.75f * -0.f) on the device";
  EXPECT_EQ(h_y(3), 0x0000u) << "H(0.75f) *= +0.f on the device";
  const H hp = static_cast<H>(h_x(0) * h_x(1));
  H hq       = static_cast<H>(h_x(0));
  hq *= h_x(1);
  EXPECT_EQ(Kokkos::bit_cast<std::uint16_t>(hp), 0x8000u) << "on the host";
  EXPECT_EQ(Kokkos::bit_cast<std::uint16_t>(hq), 0x8000u) << "on the host";
}

TEST(TEST_CATEGORY, half_float_product_signed_zero) {
#if KOKKOS_HALF_T_IS_FLOAT
  GTEST_SKIP() << "half_t is float";
#else
  test_half_float_product_signed_zero<Kokkos::Experimental::half_t>();
#endif
}

TEST(TEST_CATEGORY, bhalf_float_product_signed_zero) {
#if KOKKOS_BHALF_T_IS_FLOAT
  GTEST_SKIP() << "bhalf_t is float";
#else
  test_half_float_product_signed_zero<Kokkos::Experimental::bhalf_t>();
#endif
}

TEST(TEST_CATEGORY, half_conversion) { test_half_conversion(); }

TEST(TEST_CATEGORY, bhalf_conversion) { test_bhalf_conversion(); }

}  // namespace Test
#endif
