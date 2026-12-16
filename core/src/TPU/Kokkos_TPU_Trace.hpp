// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_IMPL_PUBLIC_INCLUDE
#include <Kokkos_Macros.hpp>
static_assert(false,
              "Including non-public Kokkos header files is not allowed.");
#endif

#ifndef KOKKOS_TPU_TRACE_HPP
#define KOKKOS_TPU_TRACE_HPP

#include <Kokkos_View.hpp>
#include <TPU/Kokkos_TPU.hpp>
#include <TPU/Kokkos_TPU_StableHLO.hpp>
#include <impl/Kokkos_Error.hpp>

#include <cstdint>
#include <cstring>
#include <deque>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace Kokkos::Experimental {

namespace Impl {

template <class T>
struct TPUDtypeTraits;

template <>
struct TPUDtypeTraits<float> {
  static constexpr TPUDtype dtype = TPUDtype::F32;
  static constexpr const char* mlir_type = "f32";
};

template <>
struct TPUDtypeTraits<double> {
  static constexpr TPUDtype dtype = TPUDtype::F64;
  static constexpr const char* mlir_type = "f64";
};

template <>
struct TPUDtypeTraits<int32_t> {
  static constexpr TPUDtype dtype = TPUDtype::S32;
  static constexpr const char* mlir_type = "i32";
};

template <>
struct TPUDtypeTraits<int64_t> {
  static constexpr TPUDtype dtype = TPUDtype::S64;
  static constexpr const char* mlir_type = "i64";
};

enum class TPUReduceOp {
  Add,
  Multiply,
  Maximum,
  Minimum,
};

inline const char* tpu_reduce_op_name(TPUReduceOp op) {
  switch (op) {
    case TPUReduceOp::Add: return "add";
    case TPUReduceOp::Multiply: return "multiply";
    case TPUReduceOp::Maximum: return "maximum";
    case TPUReduceOp::Minimum: return "minimum";
  }
  return "add";
}

inline std::string tpu_reduce_init_literal(TPUDtype dtype, TPUReduceOp op) {
  switch (dtype) {
    case TPUDtype::F32:
      switch (op) {
        case TPUReduceOp::Add: return "0.000000e+00";
        case TPUReduceOp::Multiply: return "1.000000e+00";
        case TPUReduceOp::Maximum: return "0xFF800000";
        case TPUReduceOp::Minimum: return "0x7F800000";
      }
      break;
    case TPUDtype::F64:
      switch (op) {
        case TPUReduceOp::Add: return "0.000000e+00";
        case TPUReduceOp::Multiply: return "1.000000e+00";
        case TPUReduceOp::Maximum: return "0xFFF0000000000000";
        case TPUReduceOp::Minimum: return "0x7FF0000000000000";
      }
      break;
    case TPUDtype::S32:
      switch (op) {
        case TPUReduceOp::Add: return "0";
        case TPUReduceOp::Multiply: return "1";
        case TPUReduceOp::Maximum: return "-2147483648";
        case TPUReduceOp::Minimum: return "2147483647";
      }
      break;
    case TPUDtype::S64:
      switch (op) {
        case TPUReduceOp::Add: return "0";
        case TPUReduceOp::Multiply: return "1";
        case TPUReduceOp::Maximum: return "-9223372036854775808";
        case TPUReduceOp::Minimum: return "9223372036854775807";
      }
      break;
    default: break;
  }
  Kokkos::Impl::throw_runtime_exception(
      "Kokkos::Experimental::TPU trace: unsupported reduction dtype");
  return "0";
}

class TPUTraceBuilder {
 public:
  TPUTraceBuilder(int64_t begin, int64_t end)
      : m_begin(begin), m_end(end), m_len(end > begin ? end - begin : 0) {}

  int64_t begin() const noexcept { return m_begin; }
  int64_t end() const noexcept { return m_end; }
  int64_t len() const noexcept { return m_len; }

  std::string tensor_type(int64_t n, const char* elem_type) const {
    return "tensor<" + std::to_string(n) + "x" + elem_type + ">";
  }

  std::string scalar_type(const char* elem_type) const {
    return std::string("tensor<") + elem_type + ">";
  }

  std::string next_ssa() { return "%" + std::to_string(m_next_ssa++); }

  void emit_line(std::string const& line) {
    m_body << "    " << line << "\n";
  }

  std::string get_or_add_view_input(void* ptr, TPUDtype dtype,
                                    const char* elem_type, int64_t extent) {
    for (size_t i = 0; i < m_inputs.size(); ++i) {
      if (!m_inputs[i].is_host && m_inputs[i].ptr == ptr &&
          m_inputs[i].dtype == dtype && m_inputs[i].dims.size() == 1 &&
          m_inputs[i].dims[0] == extent) {
        return "%arg" + std::to_string(i);
      }
    }
    const size_t idx = m_inputs.size();
    m_inputs.push_back(TPUTensorArg{ptr, dtype, {extent}, /*is_host=*/false});
    m_arg_types.push_back(tensor_type(extent, elem_type));
    return "%arg" + std::to_string(idx);
  }

  // Pass runtime host scalars as %argK: tensor<T> so varying scalar values
  // produce identical StableHLO MLIR and hit the PJRT executable cache.
  template <class T>
  std::string add_scalar_broadcast(T value) {
    using Traits = TPUDtypeTraits<T>;
    uint64_t bits = 0;
    static_assert(sizeof(T) <= sizeof(bits));
    std::memcpy(&bits, &value, sizeof(T));
    m_scalar_storage.push_back(bits);
    void* ptr = &m_scalar_storage.back();

    const size_t idx = m_inputs.size();
    m_inputs.push_back(TPUTensorArg{ptr, Traits::dtype, {}, /*is_host=*/true});
    m_arg_types.push_back(scalar_type(Traits::mlir_type));

    const std::string arg_name = "%arg" + std::to_string(idx);
    const std::string out_ssa  = next_ssa();
    emit_line(out_ssa + " = stablehlo.broadcast_in_dim " + arg_name +
              ", dims = [] : (" + scalar_type(Traits::mlir_type) + ") -> " +
              tensor_type(m_len, Traits::mlir_type));
    return out_ssa;
  }

  std::string emit_iota_i64() {
    if (!m_iota_ssa.empty()) {
      return m_iota_ssa;
    }
    const std::string base_iota = next_ssa();
    const std::string i64_ty    = tensor_type(m_len, "i64");
    emit_line(base_iota + " = stablehlo.iota dim = 0 : " + i64_ty);
    if (m_begin == 0) {
      m_iota_ssa = base_iota;
      return m_iota_ssa;
    }
    const std::string c_begin = next_ssa();
    emit_line(c_begin + " = stablehlo.constant dense<" +
              std::to_string(m_begin) + "> : " + i64_ty);
    const std::string shifted = next_ssa();
    emit_line(shifted + " = stablehlo.add " + base_iota + ", " + c_begin +
              " : " + i64_ty);
    m_iota_ssa = shifted;
    return m_iota_ssa;
  }

  std::string emit_unary(const char* op, std::string const& x_ssa,
                         const char* elem_type) {
    const std::string out = next_ssa();
    emit_line(out + " = stablehlo." + op + " " + x_ssa + " : " +
              tensor_type(m_len, elem_type));
    return out;
  }

  std::string emit_binary(const char* op, std::string const& lhs_ssa,
                          std::string const& rhs_ssa, const char* elem_type) {
    const std::string out = next_ssa();
    emit_line(out + " = stablehlo." + op + " " + lhs_ssa + ", " + rhs_ssa +
              " : " + tensor_type(m_len, elem_type));
    return out;
  }

  std::string emit_slice(std::string const& arg_ssa, int64_t full_extent,
                         int64_t start, int64_t stop, const char* elem_type) {
    if (start < 0 || stop < start || stop > full_extent) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU trace: slice [" + std::to_string(start) +
          ":" + std::to_string(stop) + ") out of bounds for extent " +
          std::to_string(full_extent));
    }
    if (start == 0 && stop == full_extent) {
      return arg_ssa;
    }
    const std::string out = next_ssa();
    emit_line(out + " = stablehlo.slice " + arg_ssa + " [" +
              std::to_string(start) + ":" + std::to_string(stop) + "] : (" +
              tensor_type(full_extent, elem_type) + ") -> " +
              tensor_type(stop - start, elem_type));
    return out;
  }

  void record_view_output(void* ptr, TPUDtype dtype, const char* elem_type,
                          int64_t full_extent, std::string const& rhs_ssa) {
    std::string final_ssa = rhs_ssa;
    if (m_begin != 0 || m_end != full_extent) {
      // Preserve boundary elements [0, begin) and [end, full_extent) on-device.
      const std::string orig_arg =
          get_or_add_view_input(ptr, dtype, elem_type, full_extent);
      std::vector<std::string> parts;
      std::vector<std::string> part_types;
      if (m_begin > 0) {
        parts.push_back(
            emit_slice(orig_arg, full_extent, 0, m_begin, elem_type));
        part_types.push_back(tensor_type(m_begin, elem_type));
      }
      parts.push_back(rhs_ssa);
      part_types.push_back(tensor_type(m_len, elem_type));
      if (m_end < full_extent) {
        parts.push_back(
            emit_slice(orig_arg, full_extent, m_end, full_extent, elem_type));
        part_types.push_back(tensor_type(full_extent - m_end, elem_type));
      }

      std::string concat_ssa = next_ssa();
      std::string line       = concat_ssa + " = stablehlo.concatenate ";
      for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) line += ", ";
        line += parts[i];
      }
      line += ", dim = 0 : (";
      for (size_t i = 0; i < part_types.size(); ++i) {
        if (i > 0) line += ", ";
        line += part_types[i];
      }
      line += ") -> " + tensor_type(full_extent, elem_type);
      emit_line(line);
      final_ssa = concat_ssa;
    }

    // If the same view is assigned multiple times in one kernel, update its
    // latest output SSA rather than duplicating outputs.
    for (size_t i = 0; i < m_outputs.size(); ++i) {
      if (!m_outputs[i].is_host && m_outputs[i].ptr == ptr &&
          m_outputs[i].dtype == dtype && m_outputs[i].dims.size() == 1 &&
          m_outputs[i].dims[0] == full_extent) {
        m_output_ssas[i] = final_ssa;
        return;
      }
    }

    m_outputs.push_back(
        TPUTensorArg{ptr, dtype, {full_extent}, /*is_host=*/false});
    m_output_types.push_back(tensor_type(full_extent, elem_type));
    m_output_ssas.push_back(final_ssa);
  }

  void record_scalar_output(void* ptr, TPUDtype dtype, const char* elem_type,
                            bool is_host, std::string const& ssa) {
    m_outputs.push_back(TPUTensorArg{ptr, dtype, {}, is_host});
    m_output_types.push_back(scalar_type(elem_type));
    m_output_ssas.push_back(ssa);
  }

  std::string emit_reduce(std::string const& input_ssa, TPUDtype dtype,
                          const char* elem_type, TPUReduceOp op) {
    const std::string init_ssa = next_ssa();
    const std::string sc_ty    = scalar_type(elem_type);
    const std::string in_ty    = tensor_type(m_len, elem_type);
    emit_line(init_ssa + " = stablehlo.constant dense<" +
              tpu_reduce_init_literal(dtype, op) + "> : " + sc_ty);
    const std::string out_ssa = next_ssa();
    emit_line(out_ssa + " = stablehlo.reduce(" + input_ssa +
              " init: " + init_ssa + ") applies stablehlo." +
              tpu_reduce_op_name(op) + " across dimensions = [0] : (" + in_ty +
              ", " + sc_ty + ") -> " + sc_ty);
    return out_ssa;
  }

  struct PrefixScanResult {
    std::string inclusive_ssa;
    std::string exclusive_ssa;
  };

  // Hillis-Steele O(N log N) vectorized prefix scan (ceil(log2(N)) steps)
  // producing both inclusive and exclusive prefix-scan tensors on-device.
  PrefixScanResult emit_prefix_scan(std::string const& input_ssa,
                                    TPUDtype dtype, const char* elem_type,
                                    TPUReduceOp op) {
    const std::string init_lit = tpu_reduce_init_literal(dtype, op);
    const char* op_name        = tpu_reduce_op_name(op);
    const std::string full_ty  = tensor_type(m_len, elem_type);

    std::string cur = input_ssa;
    for (int64_t stride = 1; stride < m_len; stride <<= 1) {
      const std::string pad_ssa = next_ssa();
      emit_line(pad_ssa + " = stablehlo.constant dense<" + init_lit + "> : " +
                tensor_type(stride, elem_type));

      const std::string prefix_ssa =
          emit_slice(cur, m_len, 0, m_len - stride, elem_type);

      const std::string shifted_ssa = next_ssa();
      emit_line(shifted_ssa + " = stablehlo.concatenate " + pad_ssa + ", " +
                prefix_ssa + ", dim = 0 : (" + tensor_type(stride, elem_type) +
                ", " + tensor_type(m_len - stride, elem_type) + ") -> " +
                full_ty);

      cur = emit_binary(op_name, cur, shifted_ssa, elem_type);
    }

    const std::string inclusive_ssa = cur;
    std::string exclusive_ssa;
    if (m_len == 1) {
      exclusive_ssa = next_ssa();
      emit_line(exclusive_ssa + " = stablehlo.constant dense<" + init_lit +
                "> : " + full_ty);
    } else {
      const std::string pad1_ssa = next_ssa();
      emit_line(pad1_ssa + " = stablehlo.constant dense<" + init_lit + "> : " +
                tensor_type(1, elem_type));
      const std::string tail_ssa =
          emit_slice(inclusive_ssa, m_len, 0, m_len - 1, elem_type);
      exclusive_ssa = next_ssa();
      emit_line(exclusive_ssa + " = stablehlo.concatenate " + pad1_ssa + ", " +
                tail_ssa + ", dim = 0 : (" + tensor_type(1, elem_type) + ", " +
                tensor_type(m_len - 1, elem_type) + ") -> " + full_ty);
    }
    return PrefixScanResult{inclusive_ssa, exclusive_ssa};
  }

  std::string emit_extract_last_scalar(std::string const& input_ssa,
                                       const char* elem_type) {
    const std::string last1 =
        emit_slice(input_ssa, m_len, m_len - 1, m_len, elem_type);
    const std::string out = next_ssa();
    emit_line(out + " = stablehlo.reshape " + last1 + " : (" +
              tensor_type(1, elem_type) + ") -> " + scalar_type(elem_type));
    return out;
  }

  bool has_outputs() const noexcept { return !m_outputs.empty(); }

  std::string build_mlir(const char* module_name) const {
    std::ostringstream oss;
    oss << "module @" << module_name << " {\n";
    oss << "  func.func public @main(";
    for (size_t i = 0; i < m_arg_types.size(); ++i) {
      if (i > 0) oss << ", ";
      oss << "%arg" << i << ": " << m_arg_types[i];
    }
    oss << ") -> (";
    for (size_t i = 0; i < m_output_types.size(); ++i) {
      if (i > 0) oss << ", ";
      oss << m_output_types[i];
    }
    oss << ") {\n";
    oss << m_body.str();
    oss << "    return ";
    for (size_t i = 0; i < m_output_ssas.size(); ++i) {
      if (i > 0) oss << ", ";
      oss << m_output_ssas[i];
    }
    oss << " : ";
    for (size_t i = 0; i < m_output_types.size(); ++i) {
      if (i > 0) oss << ", ";
      oss << m_output_types[i];
    }
    oss << "\n  }\n}\n";
    return oss.str();
  }

  std::vector<TPUTensorArg> const& inputs() const noexcept { return m_inputs; }
  std::vector<TPUTensorArg> const& outputs() const noexcept {
    return m_outputs;
  }

 private:
  int64_t m_begin   = 0;
  int64_t m_end     = 0;
  int64_t m_len     = 0;
  size_t m_next_ssa = 0;
  std::string m_iota_ssa;
  std::ostringstream m_body;

  std::deque<uint64_t> m_scalar_storage;
  std::vector<TPUTensorArg> m_inputs;
  std::vector<std::string> m_arg_types;

  std::vector<TPUTensorArg> m_outputs;
  std::vector<std::string> m_output_types;
  std::vector<std::string> m_output_ssas;
};

struct TPUTraceIndex {
  TPUTraceBuilder* builder = nullptr;
  int64_t offset           = 0;

  TPUTraceIndex operator+(int64_t delta) const noexcept {
    return TPUTraceIndex{builder, offset + delta};
  }
  TPUTraceIndex operator-(int64_t delta) const noexcept {
    return TPUTraceIndex{builder, offset - delta};
  }
};

template <class T>
class TPUExpr {
 public:
  using value_type = T;

  TPUExpr(TPUTraceBuilder* builder, std::string ssa)
      : m_builder(builder), m_ssa(std::move(ssa)) {}

  TPUTraceBuilder* builder() const noexcept { return m_builder; }
  std::string const& ssa() const noexcept { return m_ssa; }

  TPUExpr operator-() const {
    return TPUExpr(m_builder, m_builder->emit_unary(
                                  "negate", m_ssa, TPUDtypeTraits<T>::mlir_type));
  }

 private:
  TPUTraceBuilder* m_builder = nullptr;
  std::string m_ssa;
};

template <class T>
TPUExpr<T> make_tpu_binary(const char* op, TPUExpr<T> const& lhs,
                           TPUExpr<T> const& rhs) {
  return TPUExpr<T>(lhs.builder(),
                    lhs.builder()->emit_binary(op, lhs.ssa(), rhs.ssa(),
                                               TPUDtypeTraits<T>::mlir_type));
}

template <class T>
TPUExpr<T> operator+(TPUExpr<T> const& a, TPUExpr<T> const& b) {
  return make_tpu_binary("add", a, b);
}
template <class T>
TPUExpr<T> operator-(TPUExpr<T> const& a, TPUExpr<T> const& b) {
  return make_tpu_binary("subtract", a, b);
}
template <class T>
TPUExpr<T> operator*(TPUExpr<T> const& a, TPUExpr<T> const& b) {
  return make_tpu_binary("multiply", a, b);
}
template <class T>
TPUExpr<T> operator/(TPUExpr<T> const& a, TPUExpr<T> const& b) {
  return make_tpu_binary("divide", a, b);
}

template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator+(S s, TPUExpr<T> const& b) {
  return TPUExpr<T>(b.builder(), b.builder()->add_scalar_broadcast(static_cast<T>(s))) + b;
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator+(TPUExpr<T> const& a, S s) {
  return a + TPUExpr<T>(a.builder(), a.builder()->add_scalar_broadcast(static_cast<T>(s)));
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator-(S s, TPUExpr<T> const& b) {
  return TPUExpr<T>(b.builder(), b.builder()->add_scalar_broadcast(static_cast<T>(s))) - b;
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator-(TPUExpr<T> const& a, S s) {
  return a - TPUExpr<T>(a.builder(), a.builder()->add_scalar_broadcast(static_cast<T>(s)));
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator*(S s, TPUExpr<T> const& b) {
  return TPUExpr<T>(b.builder(), b.builder()->add_scalar_broadcast(static_cast<T>(s))) * b;
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator*(TPUExpr<T> const& a, S s) {
  return a * TPUExpr<T>(a.builder(), a.builder()->add_scalar_broadcast(static_cast<T>(s)));
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator/(S s, TPUExpr<T> const& b) {
  return TPUExpr<T>(b.builder(), b.builder()->add_scalar_broadcast(static_cast<T>(s))) / b;
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator/(TPUExpr<T> const& a, S s) {
  return a / TPUExpr<T>(a.builder(), a.builder()->add_scalar_broadcast(static_cast<T>(s)));
}

class TPUTraceScanAccumAny;

template <class T>
class TPUViewElementProxy {
 public:
  TPUViewElementProxy(TPUTraceBuilder* builder, void* ptr, int64_t extent,
                      int64_t offset)
      : m_builder(builder), m_ptr(ptr), m_extent(extent), m_offset(offset) {}

  operator TPUExpr<T>() const { return read_expr(); }

  TPUViewElementProxy const& operator=(TPUExpr<T> const& rhs) const {
    if (m_offset != 0) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU trace: shifted write v(i + offset) = ... "
          "is not supported; shift the RangePolicy bounds instead");
    }
    m_builder->record_view_output(m_ptr, TPUDtypeTraits<T>::dtype,
                                  TPUDtypeTraits<T>::mlir_type, m_extent,
                                  rhs.ssa());
    return *this;
  }

  template <class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
  TPUViewElementProxy const& operator=(S scalar) const {
    return (*this = TPUExpr<T>(
                m_builder,
                m_builder->add_scalar_broadcast(static_cast<T>(scalar))));
  }

  TPUViewElementProxy const& operator=(TPUViewElementProxy const& other) const {
    return (*this = other.read_expr());
  }

  inline TPUViewElementProxy const& operator=(
      TPUTraceScanAccumAny const& acc) const;

  TPUViewElementProxy const& operator+=(TPUExpr<T> const& rhs) const {
    return (*this = read_expr() + rhs);
  }
  TPUViewElementProxy const& operator-=(TPUExpr<T> const& rhs) const {
    return (*this = read_expr() - rhs);
  }
  TPUViewElementProxy const& operator*=(TPUExpr<T> const& rhs) const {
    return (*this = read_expr() * rhs);
  }
  TPUViewElementProxy const& operator/=(TPUExpr<T> const& rhs) const {
    return (*this = read_expr() / rhs);
  }

  template <class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
  TPUViewElementProxy const& operator+=(S s) const {
    return (*this = read_expr() + s);
  }
  template <class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
  TPUViewElementProxy const& operator*=(S s) const {
    return (*this = read_expr() * s);
  }

  TPUExpr<T> read_expr() const {
    const std::string arg_ssa = m_builder->get_or_add_view_input(
        m_ptr, TPUDtypeTraits<T>::dtype, TPUDtypeTraits<T>::mlir_type,
        m_extent);
    const std::string slice_ssa = m_builder->emit_slice(
        arg_ssa, m_extent, m_builder->begin() + m_offset,
        m_builder->end() + m_offset, TPUDtypeTraits<T>::mlir_type);
    return TPUExpr<T>(m_builder, slice_ssa);
  }

  TPUExpr<T> operator-() const { return -read_expr(); }

 private:
  TPUTraceBuilder* m_builder = nullptr;
  void* m_ptr                = nullptr;
  int64_t m_extent           = 0;
  int64_t m_offset           = 0;
};

// Proxy-to-proxy, proxy-to-expr, and scalar-to-proxy arithmetic helpers.
template <class T>
TPUExpr<T> operator+(TPUViewElementProxy<T> const& a,
                     TPUViewElementProxy<T> const& b) {
  return a.read_expr() + b.read_expr();
}
template <class T>
TPUExpr<T> operator+(TPUViewElementProxy<T> const& a, TPUExpr<T> const& b) {
  return a.read_expr() + b;
}
template <class T>
TPUExpr<T> operator+(TPUExpr<T> const& a, TPUViewElementProxy<T> const& b) {
  return a + b.read_expr();
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator+(S s, TPUViewElementProxy<T> const& b) {
  return s + b.read_expr();
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator+(TPUViewElementProxy<T> const& a, S s) {
  return a.read_expr() + s;
}

template <class T>
TPUExpr<T> operator-(TPUViewElementProxy<T> const& a,
                     TPUViewElementProxy<T> const& b) {
  return a.read_expr() - b.read_expr();
}
template <class T>
TPUExpr<T> operator-(TPUViewElementProxy<T> const& a, TPUExpr<T> const& b) {
  return a.read_expr() - b;
}
template <class T>
TPUExpr<T> operator-(TPUExpr<T> const& a, TPUViewElementProxy<T> const& b) {
  return a - b.read_expr();
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator-(S s, TPUViewElementProxy<T> const& b) {
  return s - b.read_expr();
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator-(TPUViewElementProxy<T> const& a, S s) {
  return a.read_expr() - s;
}

template <class T>
TPUExpr<T> operator*(TPUViewElementProxy<T> const& a,
                     TPUViewElementProxy<T> const& b) {
  return a.read_expr() * b.read_expr();
}
template <class T>
TPUExpr<T> operator*(TPUViewElementProxy<T> const& a, TPUExpr<T> const& b) {
  return a.read_expr() * b;
}
template <class T>
TPUExpr<T> operator*(TPUExpr<T> const& a, TPUViewElementProxy<T> const& b) {
  return a * b.read_expr();
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator*(S s, TPUViewElementProxy<T> const& b) {
  return s * b.read_expr();
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator*(TPUViewElementProxy<T> const& a, S s) {
  return a.read_expr() * s;
}

template <class T>
TPUExpr<T> operator/(TPUViewElementProxy<T> const& a,
                     TPUViewElementProxy<T> const& b) {
  return a.read_expr() / b.read_expr();
}
template <class T>
TPUExpr<T> operator/(TPUViewElementProxy<T> const& a, TPUExpr<T> const& b) {
  return a.read_expr() / b;
}
template <class T>
TPUExpr<T> operator/(TPUExpr<T> const& a, TPUViewElementProxy<T> const& b) {
  return a / b.read_expr();
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator/(S s, TPUViewElementProxy<T> const& b) {
  return s / b.read_expr();
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator/(TPUViewElementProxy<T> const& a, S s) {
  return a.read_expr() / s;
}

template <class T>
class TPUTraceAccum {
 public:
  using value_type = T;

  TPUTraceAccum(TPUTraceBuilder* builder, TPUReduceOp default_op)
      : m_builder(builder), m_op(default_op) {}

  TPUTraceBuilder* builder() const noexcept { return m_builder; }
  TPUReduceOp reduce_op() const noexcept { return m_op; }
  bool has_value() const noexcept { return m_has_value; }
  std::string const& ssa() const noexcept { return m_ssa; }

  TPUTraceAccum& operator=(TPUExpr<T> const& expr) {
    m_ssa       = expr.ssa();
    m_has_value = true;
    return *this;
  }
  TPUTraceAccum& operator=(TPUViewElementProxy<T> const& proxy) {
    return (*this = proxy.read_expr());
  }
  template <class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
  TPUTraceAccum& operator=(S scalar) {
    m_ssa       = m_builder->add_scalar_broadcast(static_cast<T>(scalar));
    m_has_value = true;
    return *this;
  }

  TPUTraceAccum& operator+=(TPUExpr<T> const& expr) {
    m_op = TPUReduceOp::Add;
    if (!m_has_value) {
      m_ssa       = expr.ssa();
      m_has_value = true;
    } else {
      m_ssa = m_builder->emit_binary("add", m_ssa, expr.ssa(),
                                     TPUDtypeTraits<T>::mlir_type);
    }
    return *this;
  }
  TPUTraceAccum& operator+=(TPUViewElementProxy<T> const& proxy) {
    return (*this += proxy.read_expr());
  }
  template <class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
  TPUTraceAccum& operator+=(S scalar) {
    return (*this += TPUExpr<T>(
                m_builder,
                m_builder->add_scalar_broadcast(static_cast<T>(scalar))));
  }

  TPUTraceAccum& operator*=(TPUExpr<T> const& expr) {
    m_op = TPUReduceOp::Multiply;
    if (!m_has_value) {
      m_ssa       = expr.ssa();
      m_has_value = true;
    } else {
      m_ssa = m_builder->emit_binary("multiply", m_ssa, expr.ssa(),
                                     TPUDtypeTraits<T>::mlir_type);
    }
    return *this;
  }
  TPUTraceAccum& operator*=(TPUViewElementProxy<T> const& proxy) {
    return (*this *= proxy.read_expr());
  }
  template <class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
  TPUTraceAccum& operator*=(S scalar) {
    return (*this *= TPUExpr<T>(
                m_builder,
                m_builder->add_scalar_broadcast(static_cast<T>(scalar))));
  }

  void set_op(TPUReduceOp op) noexcept { m_op = op; }

 private:
  TPUTraceBuilder* m_builder = nullptr;
  TPUReduceOp m_op           = TPUReduceOp::Add;
  bool m_has_value           = false;
  std::string m_ssa;
};

template <class T>
class TPUTraceScanAccum {
 public:
  using value_type = T;

  TPUTraceScanAccum(TPUTraceBuilder* builder, bool is_final,
                    std::string initial_ssa = {},
                    TPUReduceOp default_op  = TPUReduceOp::Add)
      : m_builder(builder),
        m_is_final(is_final),
        m_op(default_op),
        m_has_value(!initial_ssa.empty()),
        m_ssa(std::move(initial_ssa)) {}

  TPUTraceBuilder* builder() const noexcept { return m_builder; }
  bool is_final() const noexcept { return m_is_final; }
  TPUReduceOp reduce_op() const noexcept { return m_op; }
  bool has_value() const noexcept { return m_has_value; }
  std::string const& ssa() const noexcept { return m_ssa; }

  TPUExpr<T> as_expr() const {
    if (!m_has_value) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU trace: scan accumulator read before being "
          "initialized (guard output writes with `if (final_pass)`)");
    }
    return TPUExpr<T>(m_builder, m_ssa);
  }

  operator TPUExpr<T>() const { return as_expr(); }

  TPUTraceScanAccum& operator=(TPUExpr<T> const& expr) {
    m_ssa       = expr.ssa();
    m_has_value = true;
    return *this;
  }
  TPUTraceScanAccum& operator=(TPUViewElementProxy<T> const& proxy) {
    return (*this = proxy.read_expr());
  }
  template <class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
  TPUTraceScanAccum& operator=(S scalar) {
    m_ssa       = m_builder->add_scalar_broadcast(static_cast<T>(scalar));
    m_has_value = true;
    return *this;
  }

  TPUTraceScanAccum& operator+=(TPUExpr<T> const& expr) {
    m_op = TPUReduceOp::Add;
    if (!m_has_value) {
      m_ssa       = expr.ssa();
      m_has_value = true;
    } else {
      m_ssa = m_builder->emit_binary("add", m_ssa, expr.ssa(),
                                     TPUDtypeTraits<T>::mlir_type);
    }
    return *this;
  }
  TPUTraceScanAccum& operator+=(TPUViewElementProxy<T> const& proxy) {
    return (*this += proxy.read_expr());
  }
  template <class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
  TPUTraceScanAccum& operator+=(S scalar) {
    return (*this += TPUExpr<T>(
                m_builder,
                m_builder->add_scalar_broadcast(static_cast<T>(scalar))));
  }

  TPUTraceScanAccum& operator*=(TPUExpr<T> const& expr) {
    m_op = TPUReduceOp::Multiply;
    if (!m_has_value) {
      m_ssa       = expr.ssa();
      m_has_value = true;
    } else {
      m_ssa = m_builder->emit_binary("multiply", m_ssa, expr.ssa(),
                                     TPUDtypeTraits<T>::mlir_type);
    }
    return *this;
  }
  TPUTraceScanAccum& operator*=(TPUViewElementProxy<T> const& proxy) {
    return (*this *= proxy.read_expr());
  }
  template <class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
  TPUTraceScanAccum& operator*=(S scalar) {
    return (*this *= TPUExpr<T>(
                m_builder,
                m_builder->add_scalar_broadcast(static_cast<T>(scalar))));
  }

  TPUExpr<T> operator-() const { return -as_expr(); }

  void set_op(TPUReduceOp op) noexcept { m_op = op; }

 private:
  TPUTraceBuilder* m_builder = nullptr;
  bool m_is_final            = false;
  TPUReduceOp m_op           = TPUReduceOp::Add;
  bool m_has_value           = false;
  std::string m_ssa;
};

// Arithmetic helpers for typed TPUTraceScanAccum<T>.
template <class T>
TPUExpr<T> operator+(TPUTraceScanAccum<T>& a, TPUExpr<T> const& b) {
  if (!a.is_final() && !a.has_value()) {
    a.set_op(TPUReduceOp::Add);
    return b;
  }
  return a.as_expr() + b;
}
template <class T>
TPUExpr<T> operator+(TPUTraceScanAccum<T> const& a, TPUExpr<T> const& b) {
  return a.as_expr() + b;
}
template <class T>
TPUExpr<T> operator+(TPUExpr<T> const& a, TPUTraceScanAccum<T>& b) {
  return b + a;
}
template <class T>
TPUExpr<T> operator+(TPUExpr<T> const& a, TPUTraceScanAccum<T> const& b) {
  return a + b.as_expr();
}
template <class T>
TPUExpr<T> operator+(TPUTraceScanAccum<T>& a, TPUViewElementProxy<T> const& b) {
  return a + b.read_expr();
}
template <class T>
TPUExpr<T> operator+(TPUViewElementProxy<T> const& a, TPUTraceScanAccum<T>& b) {
  return a.read_expr() + b;
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator+(TPUTraceScanAccum<T> const& a, S s) {
  return a.as_expr() + s;
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator+(S s, TPUTraceScanAccum<T> const& b) {
  return s + b.as_expr();
}

template <class T>
TPUExpr<T> operator-(TPUTraceScanAccum<T> const& a, TPUExpr<T> const& b) {
  return a.as_expr() - b;
}
template <class T>
TPUExpr<T> operator-(TPUExpr<T> const& a, TPUTraceScanAccum<T> const& b) {
  return a - b.as_expr();
}
template <class T>
TPUExpr<T> operator-(TPUTraceScanAccum<T> const& a,
                     TPUViewElementProxy<T> const& b) {
  return a.as_expr() - b.read_expr();
}
template <class T>
TPUExpr<T> operator-(TPUViewElementProxy<T> const& a,
                     TPUTraceScanAccum<T> const& b) {
  return a.read_expr() - b.as_expr();
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator-(TPUTraceScanAccum<T> const& a, S s) {
  return a.as_expr() - s;
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator-(S s, TPUTraceScanAccum<T> const& b) {
  return s - b.as_expr();
}

template <class T>
TPUExpr<T> operator*(TPUTraceScanAccum<T>& a, TPUExpr<T> const& b) {
  if (!a.is_final() && !a.has_value()) {
    a.set_op(TPUReduceOp::Multiply);
    return b;
  }
  return a.as_expr() * b;
}
template <class T>
TPUExpr<T> operator*(TPUTraceScanAccum<T> const& a, TPUExpr<T> const& b) {
  return a.as_expr() * b;
}
template <class T>
TPUExpr<T> operator*(TPUExpr<T> const& a, TPUTraceScanAccum<T>& b) {
  return b * a;
}
template <class T>
TPUExpr<T> operator*(TPUExpr<T> const& a, TPUTraceScanAccum<T> const& b) {
  return a * b.as_expr();
}
template <class T>
TPUExpr<T> operator*(TPUTraceScanAccum<T>& a, TPUViewElementProxy<T> const& b) {
  return a * b.read_expr();
}
template <class T>
TPUExpr<T> operator*(TPUViewElementProxy<T> const& a, TPUTraceScanAccum<T>& b) {
  return a.read_expr() * b;
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator*(TPUTraceScanAccum<T> const& a, S s) {
  return a.as_expr() * s;
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator*(S s, TPUTraceScanAccum<T> const& b) {
  return s * b.as_expr();
}

template <class T>
TPUExpr<T> operator/(TPUTraceScanAccum<T> const& a, TPUExpr<T> const& b) {
  return a.as_expr() / b;
}
template <class T>
TPUExpr<T> operator/(TPUExpr<T> const& a, TPUTraceScanAccum<T> const& b) {
  return a / b.as_expr();
}
template <class T>
TPUExpr<T> operator/(TPUTraceScanAccum<T> const& a,
                     TPUViewElementProxy<T> const& b) {
  return a.as_expr() / b.read_expr();
}
template <class T>
TPUExpr<T> operator/(TPUViewElementProxy<T> const& a,
                     TPUTraceScanAccum<T> const& b) {
  return a.read_expr() / b.as_expr();
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator/(TPUTraceScanAccum<T> const& a, S s) {
  return a.as_expr() / s;
}
template <class T, class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
TPUExpr<T> operator/(S s, TPUTraceScanAccum<T> const& b) {
  return s / b.as_expr();
}

// Type-erased scan accumulator for 2-argument Kokkos::parallel_scan with
// generic lambdas (`[=](auto i, auto& update, bool final_pass)`) where no
// ReturnType or Functor::value_type is declared.
class TPUTraceScanAccumAny {
 public:
  TPUTraceScanAccumAny(TPUTraceBuilder* builder, bool is_final,
                       TPUDtype dtype = TPUDtype::F32,
                       const char* mlir_type = nullptr,
                       std::string initial_ssa = {},
                       TPUReduceOp default_op  = TPUReduceOp::Add)
      : m_builder(builder),
        m_is_final(is_final),
        m_has_dtype(mlir_type != nullptr),
        m_dtype(dtype),
        m_mlir_type(mlir_type),
        m_op(default_op),
        m_has_value(!initial_ssa.empty()),
        m_ssa(std::move(initial_ssa)) {}

  TPUTraceBuilder* builder() const noexcept { return m_builder; }
  bool is_final() const noexcept { return m_is_final; }
  bool has_dtype() const noexcept { return m_has_dtype; }
  TPUDtype dtype() const noexcept { return m_dtype; }
  const char* mlir_type() const noexcept { return m_mlir_type; }
  TPUReduceOp reduce_op() const noexcept { return m_op; }
  bool has_value() const noexcept { return m_has_value; }
  std::string const& ssa() const noexcept { return m_ssa; }

  void set_op(TPUReduceOp op) noexcept { m_op = op; }

  template <class T>
  TPUExpr<T> as_expr() const {
    if (!m_has_value || !m_has_dtype) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU trace: scan accumulator read before being "
          "initialized (guard output writes with `if (final_pass)`)");
    }
    if (m_dtype != TPUDtypeTraits<T>::dtype) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU trace: scan accumulator dtype mismatch");
    }
    return TPUExpr<T>(m_builder, m_ssa);
  }

  template <class T>
  TPUTraceScanAccumAny& operator=(TPUExpr<T> const& expr) {
    ensure_dtype<T>();
    m_ssa       = expr.ssa();
    m_has_value = true;
    return *this;
  }
  template <class T>
  TPUTraceScanAccumAny& operator=(TPUViewElementProxy<T> const& proxy) {
    return (*this = proxy.read_expr());
  }

  template <class T>
  TPUTraceScanAccumAny& operator+=(TPUExpr<T> const& expr) {
    ensure_dtype<T>();
    m_op = TPUReduceOp::Add;
    if (!m_has_value) {
      m_ssa       = expr.ssa();
      m_has_value = true;
    } else {
      m_ssa = m_builder->emit_binary("add", m_ssa, expr.ssa(), m_mlir_type);
    }
    return *this;
  }
  template <class T>
  TPUTraceScanAccumAny& operator+=(TPUViewElementProxy<T> const& proxy) {
    return (*this += proxy.read_expr());
  }
  template <class S, std::enable_if_t<std::is_arithmetic_v<S>, int> = 0>
  TPUTraceScanAccumAny& operator+=(S scalar) {
    using T = std::conditional_t<
        std::is_same_v<S, float> || std::is_same_v<S, double> ||
            std::is_same_v<S, int32_t> || std::is_same_v<S, int64_t>,
        S, std::conditional_t<std::is_floating_point_v<S>, double, int64_t>>;
    if (!m_has_dtype) {
      return (*this += TPUExpr<T>(
                  m_builder,
                  m_builder->add_scalar_broadcast(static_cast<T>(scalar))));
    }
    switch (m_dtype) {
      case TPUDtype::F32:
        return (*this += TPUExpr<float>(
                    m_builder,
                    m_builder->add_scalar_broadcast(static_cast<float>(scalar))));
      case TPUDtype::F64:
        return (*this += TPUExpr<double>(
                    m_builder, m_builder->add_scalar_broadcast(
                                   static_cast<double>(scalar))));
      case TPUDtype::S32:
        return (*this += TPUExpr<int32_t>(
                    m_builder, m_builder->add_scalar_broadcast(
                                   static_cast<int32_t>(scalar))));
      case TPUDtype::S64:
        return (*this += TPUExpr<int64_t>(
                    m_builder, m_builder->add_scalar_broadcast(
                                   static_cast<int64_t>(scalar))));
      default: break;
    }
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::TPU trace: unsupported scan scalar dtype");
    return *this;
  }

  template <class T>
  TPUTraceScanAccumAny& operator*=(TPUExpr<T> const& expr) {
    ensure_dtype<T>();
    m_op = TPUReduceOp::Multiply;
    if (!m_has_value) {
      m_ssa       = expr.ssa();
      m_has_value = true;
    } else {
      m_ssa =
          m_builder->emit_binary("multiply", m_ssa, expr.ssa(), m_mlir_type);
    }
    return *this;
  }
  template <class T>
  TPUTraceScanAccumAny& operator*=(TPUViewElementProxy<T> const& proxy) {
    return (*this *= proxy.read_expr());
  }

 private:
  template <class T>
  void ensure_dtype() {
    if (!m_has_dtype) {
      m_dtype     = TPUDtypeTraits<T>::dtype;
      m_mlir_type = TPUDtypeTraits<T>::mlir_type;
      m_has_dtype = true;
    } else if (m_dtype != TPUDtypeTraits<T>::dtype) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU trace: mixed dtypes in scan accumulator");
    }
  }

  TPUTraceBuilder* m_builder = nullptr;
  bool m_is_final            = false;
  bool m_has_dtype           = false;
  TPUDtype m_dtype           = TPUDtype::F32;
  const char* m_mlir_type    = nullptr;
  TPUReduceOp m_op           = TPUReduceOp::Add;
  bool m_has_value           = false;
  std::string m_ssa;
};

template <class T>
inline TPUViewElementProxy<T> const& TPUViewElementProxy<T>::operator=(
    TPUTraceScanAccumAny const& acc) const {
  return (*this = acc.as_expr<T>());
}

// Arithmetic helpers for TPUTraceScanAccumAny.
template <class T>
TPUExpr<T> operator+(TPUTraceScanAccumAny& a, TPUExpr<T> const& b) {
  if (!a.is_final() && !a.has_value()) {
    a.set_op(TPUReduceOp::Add);
    return b;
  }
  return a.as_expr<T>() + b;
}
template <class T>
TPUExpr<T> operator+(TPUTraceScanAccumAny const& a, TPUExpr<T> const& b) {
  return a.as_expr<T>() + b;
}
template <class T>
TPUExpr<T> operator+(TPUExpr<T> const& a, TPUTraceScanAccumAny& b) {
  return b + a;
}
template <class T>
TPUExpr<T> operator+(TPUExpr<T> const& a, TPUTraceScanAccumAny const& b) {
  return a + b.as_expr<T>();
}
template <class T>
TPUExpr<T> operator+(TPUTraceScanAccumAny& a, TPUViewElementProxy<T> const& b) {
  return a + b.read_expr();
}
template <class T>
TPUExpr<T> operator+(TPUViewElementProxy<T> const& a, TPUTraceScanAccumAny& b) {
  return a.read_expr() + b;
}
template <class T, std::enable_if_t<std::is_same_v<T, float> ||
                                        std::is_same_v<T, double> ||
                                        std::is_same_v<T, int32_t> ||
                                        std::is_same_v<T, int64_t>,
                                    int> = 0>
TPUExpr<T> operator+(TPUTraceScanAccumAny const& a, T s) {
  return a.as_expr<T>() + s;
}
template <class T, std::enable_if_t<std::is_same_v<T, float> ||
                                        std::is_same_v<T, double> ||
                                        std::is_same_v<T, int32_t> ||
                                        std::is_same_v<T, int64_t>,
                                    int> = 0>
TPUExpr<T> operator+(T s, TPUTraceScanAccumAny const& b) {
  return s + b.as_expr<T>();
}

template <class T>
TPUExpr<T> operator-(TPUTraceScanAccumAny const& a, TPUExpr<T> const& b) {
  return a.as_expr<T>() - b;
}
template <class T>
TPUExpr<T> operator-(TPUExpr<T> const& a, TPUTraceScanAccumAny const& b) {
  return a - b.as_expr<T>();
}
template <class T>
TPUExpr<T> operator-(TPUTraceScanAccumAny const& a,
                     TPUViewElementProxy<T> const& b) {
  return a.as_expr<T>() - b.read_expr();
}
template <class T>
TPUExpr<T> operator-(TPUViewElementProxy<T> const& a,
                     TPUTraceScanAccumAny const& b) {
  return a.read_expr() - b.as_expr<T>();
}

template <class T>
TPUExpr<T> operator*(TPUTraceScanAccumAny& a, TPUExpr<T> const& b) {
  if (!a.is_final() && !a.has_value()) {
    a.set_op(TPUReduceOp::Multiply);
    return b;
  }
  return a.as_expr<T>() * b;
}
template <class T>
TPUExpr<T> operator*(TPUTraceScanAccumAny const& a, TPUExpr<T> const& b) {
  return a.as_expr<T>() * b;
}
template <class T>
TPUExpr<T> operator*(TPUExpr<T> const& a, TPUTraceScanAccumAny& b) {
  return b * a;
}
template <class T>
TPUExpr<T> operator*(TPUExpr<T> const& a, TPUTraceScanAccumAny const& b) {
  return a * b.as_expr<T>();
}
template <class T>
TPUExpr<T> operator*(TPUTraceScanAccumAny& a, TPUViewElementProxy<T> const& b) {
  return a * b.read_expr();
}
template <class T>
TPUExpr<T> operator*(TPUViewElementProxy<T> const& a, TPUTraceScanAccumAny& b) {
  return a.read_expr() * b;
}
template <class T, std::enable_if_t<std::is_same_v<T, float> ||
                                        std::is_same_v<T, double> ||
                                        std::is_same_v<T, int32_t> ||
                                        std::is_same_v<T, int64_t>,
                                    int> = 0>
TPUExpr<T> operator*(TPUTraceScanAccumAny const& a, T s) {
  return a.as_expr<T>() * s;
}
template <class T, std::enable_if_t<std::is_same_v<T, float> ||
                                        std::is_same_v<T, double> ||
                                        std::is_same_v<T, int32_t> ||
                                        std::is_same_v<T, int64_t>,
                                    int> = 0>
TPUExpr<T> operator*(T s, TPUTraceScanAccumAny const& b) {
  return s * b.as_expr<T>();
}

template <class T>
TPUExpr<T> operator/(TPUTraceScanAccumAny const& a, TPUExpr<T> const& b) {
  return a.as_expr<T>() / b;
}
template <class T>
TPUExpr<T> operator/(TPUExpr<T> const& a, TPUTraceScanAccumAny const& b) {
  return a / b.as_expr<T>();
}

}  // namespace Impl

/**
 * \brief Lightweight symbolic wrapper around a 1D contiguous TPUSpace View for
 * StableHLO tracing inside Kokkos::parallel_for and Kokkos::parallel_reduce.
 */
template <class T>
class TPUViewRef {
 public:
  using value_type = std::remove_const_t<T>;

  template <class DataType, class... Props>
  explicit TPUViewRef(Kokkos::View<DataType, Props...> const& view)
      : m_ptr(const_cast<void*>(static_cast<const void*>(view.data()))),
        m_extent(static_cast<int64_t>(view.extent(0))) {
    static_assert(Kokkos::View<DataType, Props...>::rank == 1,
                  "TPUViewRef currently supports rank-1 Kokkos::Views");
    static_assert(
        std::is_same_v<typename Kokkos::View<DataType, Props...>::memory_space,
                       TPUSpace>,
        "TPUViewRef requires a Kokkos::View in Kokkos::Experimental::TPUSpace");
    if (!view.span_is_contiguous()) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPUViewRef requires a contiguous 1D View");
    }
  }

  Impl::TPUViewElementProxy<value_type> operator()(
      Impl::TPUTraceIndex idx) const {
    return Impl::TPUViewElementProxy<value_type>(idx.builder, m_ptr, m_extent,
                                                 idx.offset);
  }

  int64_t extent() const noexcept { return m_extent; }
  void* data() const noexcept { return m_ptr; }

 private:
  void* m_ptr      = nullptr;
  int64_t m_extent = 0;
};

template <class DataType, class... Props>
auto tpu_view(Kokkos::View<DataType, Props...> const& view) {
  using ValueT = typename Kokkos::View<DataType, Props...>::non_const_value_type;
  return TPUViewRef<ValueT>(view);
}

template <class T>
Impl::TPUExpr<T> tpu_cast(Impl::TPUTraceIndex idx) {
  auto* b                 = idx.builder;
  std::string iota_i64    = b->emit_iota_i64();
  if (idx.offset != 0) {
    const std::string i64_ty = b->tensor_type(b->len(), "i64");
    const std::string c_off  = b->next_ssa();
    b->emit_line(c_off + " = stablehlo.constant dense<" +
                 std::to_string(idx.offset) + "> : " + i64_ty);
    const std::string shifted = b->next_ssa();
    b->emit_line(shifted + " = stablehlo.add " + iota_i64 + ", " + c_off +
                 " : " + i64_ty);
    iota_i64 = shifted;
  }
  if constexpr (std::is_same_v<T, int64_t>) {
    return Impl::TPUExpr<int64_t>(b, iota_i64);
  } else {
    const std::string conv = b->next_ssa();
    b->emit_line(conv + " = stablehlo.convert " + iota_i64 + " : (" +
                 b->tensor_type(b->len(), "i64") + ") -> " +
                 b->tensor_type(b->len(), Impl::TPUDtypeTraits<T>::mlir_type));
    return Impl::TPUExpr<T>(b, conv);
  }
}

template <class T>
Impl::TPUExpr<T> tpu_abs(Impl::TPUExpr<T> const& x) {
  return Impl::TPUExpr<T>(
      x.builder(),
      x.builder()->emit_unary("abs", x.ssa(), Impl::TPUDtypeTraits<T>::mlir_type));
}
template <class T>
Impl::TPUExpr<T> tpu_abs(Impl::TPUViewElementProxy<T> const& x) {
  return tpu_abs(x.read_expr());
}

template <class T>
Impl::TPUExpr<T> tpu_sqrt(Impl::TPUExpr<T> const& x) {
  return Impl::TPUExpr<T>(
      x.builder(),
      x.builder()->emit_unary("sqrt", x.ssa(), Impl::TPUDtypeTraits<T>::mlir_type));
}
template <class T>
Impl::TPUExpr<T> tpu_sqrt(Impl::TPUViewElementProxy<T> const& x) {
  return tpu_sqrt(x.read_expr());
}

template <class T>
Impl::TPUExpr<T> tpu_exp(Impl::TPUExpr<T> const& x) {
  return Impl::TPUExpr<T>(
      x.builder(),
      x.builder()->emit_unary("exponential", x.ssa(),
                              Impl::TPUDtypeTraits<T>::mlir_type));
}
template <class T>
Impl::TPUExpr<T> tpu_exp(Impl::TPUViewElementProxy<T> const& x) {
  return tpu_exp(x.read_expr());
}

template <class T>
Impl::TPUExpr<T> tpu_log(Impl::TPUExpr<T> const& x) {
  return Impl::TPUExpr<T>(
      x.builder(),
      x.builder()->emit_unary("log", x.ssa(), Impl::TPUDtypeTraits<T>::mlir_type));
}
template <class T>
Impl::TPUExpr<T> tpu_log(Impl::TPUViewElementProxy<T> const& x) {
  return tpu_log(x.read_expr());
}

template <class T>
Impl::TPUExpr<T> tpu_max(Impl::TPUExpr<T> const& a, Impl::TPUExpr<T> const& b) {
  return Impl::make_tpu_binary("maximum", a, b);
}
template <class T>
Impl::TPUExpr<T> tpu_max(Impl::TPUViewElementProxy<T> const& a,
                         Impl::TPUViewElementProxy<T> const& b) {
  return tpu_max(a.read_expr(), b.read_expr());
}
template <class T>
Impl::TPUExpr<T> tpu_max(Impl::TPUTraceAccum<T>& accum,
                         Impl::TPUExpr<T> const& b) {
  accum.set_op(Impl::TPUReduceOp::Maximum);
  if (!accum.has_value()) {
    return b;
  }
  return Impl::make_tpu_binary(
      "maximum", Impl::TPUExpr<T>(accum.builder(), accum.ssa()), b);
}
template <class T>
Impl::TPUExpr<T> tpu_max(Impl::TPUTraceAccum<T>& accum,
                         Impl::TPUViewElementProxy<T> const& b) {
  return tpu_max(accum, b.read_expr());
}
template <class T>
Impl::TPUExpr<T> tpu_max(Impl::TPUExpr<T> const& a,
                         Impl::TPUTraceAccum<T>& accum) {
  return tpu_max(accum, a);
}
template <class T>
Impl::TPUExpr<T> tpu_max(Impl::TPUViewElementProxy<T> const& a,
                         Impl::TPUTraceAccum<T>& accum) {
  return tpu_max(accum, a.read_expr());
}

template <class T>
Impl::TPUExpr<T> tpu_min(Impl::TPUExpr<T> const& a, Impl::TPUExpr<T> const& b) {
  return Impl::make_tpu_binary("minimum", a, b);
}
template <class T>
Impl::TPUExpr<T> tpu_min(Impl::TPUViewElementProxy<T> const& a,
                         Impl::TPUViewElementProxy<T> const& b) {
  return tpu_min(a.read_expr(), b.read_expr());
}
template <class T>
Impl::TPUExpr<T> tpu_min(Impl::TPUTraceAccum<T>& accum,
                         Impl::TPUExpr<T> const& b) {
  accum.set_op(Impl::TPUReduceOp::Minimum);
  if (!accum.has_value()) {
    return b;
  }
  return Impl::make_tpu_binary(
      "minimum", Impl::TPUExpr<T>(accum.builder(), accum.ssa()), b);
}
template <class T>
Impl::TPUExpr<T> tpu_min(Impl::TPUTraceAccum<T>& accum,
                         Impl::TPUViewElementProxy<T> const& b) {
  return tpu_min(accum, b.read_expr());
}
template <class T>
Impl::TPUExpr<T> tpu_min(Impl::TPUExpr<T> const& a,
                         Impl::TPUTraceAccum<T>& accum) {
  return tpu_min(accum, a);
}
template <class T>
Impl::TPUExpr<T> tpu_min(Impl::TPUViewElementProxy<T> const& a,
                         Impl::TPUTraceAccum<T>& accum) {
  return tpu_min(accum, a.read_expr());
}

}  // namespace Kokkos::Experimental

#endif  // KOKKOS_TPU_TRACE_HPP
