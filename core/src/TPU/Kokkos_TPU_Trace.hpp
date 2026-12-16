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

#include <algorithm>
#include <array>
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
  static constexpr TPUDtype dtype           = TPUDtype::F32;
  static constexpr const char* mlir_type    = "f32";
  static constexpr const char* compare_kind = "FLOAT";
};

template <>
struct TPUDtypeTraits<double> {
  static constexpr TPUDtype dtype           = TPUDtype::F64;
  static constexpr const char* mlir_type    = "f64";
  static constexpr const char* compare_kind = "FLOAT";
};

template <>
struct TPUDtypeTraits<tpu_bfloat16_t> {
  static constexpr TPUDtype dtype           = TPUDtype::BF16;
  static constexpr const char* mlir_type    = "bf16";
  static constexpr const char* compare_kind = "FLOAT";
};

template <>
struct TPUDtypeTraits<int32_t> {
  static constexpr TPUDtype dtype           = TPUDtype::S32;
  static constexpr const char* mlir_type    = "i32";
  static constexpr const char* compare_kind = "SIGNED";
};

template <>
struct TPUDtypeTraits<uint32_t> {
  static constexpr TPUDtype dtype           = TPUDtype::U32;
  static constexpr const char* mlir_type    = "ui32";
  static constexpr const char* compare_kind = "UNSIGNED";
};

template <>
struct TPUDtypeTraits<int64_t> {
  static constexpr TPUDtype dtype           = TPUDtype::S64;
  static constexpr const char* mlir_type    = "i64";
  static constexpr const char* compare_kind = "SIGNED";
};

template <>
struct TPUDtypeTraits<uint64_t> {
  static constexpr TPUDtype dtype           = TPUDtype::U64;
  static constexpr const char* mlir_type    = "ui64";
  static constexpr const char* compare_kind = "UNSIGNED";
};

template <>
struct TPUDtypeTraits<bool> {
  static constexpr TPUDtype dtype           = TPUDtype::PRED;
  static constexpr const char* mlir_type    = "i1";
  static constexpr const char* compare_kind = "UNSIGNED";
};

template <class S>
inline constexpr bool is_tpu_scalar_arg_v =
    std::is_arithmetic_v<std::remove_cv_t<S>> ||
    std::is_same_v<std::remove_cv_t<S>, tpu_bfloat16_t>;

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
    case TPUDtype::BF16:
      switch (op) {
        case TPUReduceOp::Add: return "0.000000e+00";
        case TPUReduceOp::Multiply: return "1.000000e+00";
        case TPUReduceOp::Maximum: return "0xFF80";
        case TPUReduceOp::Minimum: return "0x7F80";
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
    case TPUDtype::U32:
      switch (op) {
        case TPUReduceOp::Add: return "0";
        case TPUReduceOp::Multiply: return "1";
        case TPUReduceOp::Maximum: return "0";
        case TPUReduceOp::Minimum: return "4294967295";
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
    case TPUDtype::U64:
      switch (op) {
        case TPUReduceOp::Add: return "0";
        case TPUReduceOp::Multiply: return "1";
        case TPUReduceOp::Maximum: return "0";
        case TPUReduceOp::Minimum: return "18446744073709551615";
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
      : m_lower{begin},
        m_upper{end},
        m_shape{end > begin ? end - begin : 0},
        m_iota_ssas(1) {}

  TPUTraceBuilder(std::vector<int64_t> lower, std::vector<int64_t> upper)
      : m_lower(std::move(lower)),
        m_upper(std::move(upper)),
        m_shape(m_lower.size(), 0),
        m_iota_ssas(m_lower.size()) {
    for (size_t d = 0; d < m_lower.size(); ++d) {
      m_shape[d] = m_upper[d] > m_lower[d] ? (m_upper[d] - m_lower[d]) : 0;
    }
  }

  int rank() const noexcept { return static_cast<int>(m_shape.size()); }
  int64_t begin() const noexcept { return m_lower[0]; }
  int64_t end() const noexcept { return m_upper[0]; }
  int64_t len() const noexcept { return m_shape[0]; }
  int64_t lower(int axis) const noexcept { return m_lower[axis]; }
  int64_t upper(int axis) const noexcept { return m_upper[axis]; }
  int64_t dim(int axis) const noexcept { return m_shape[axis]; }
  std::vector<int64_t> const& shape() const noexcept { return m_shape; }

  std::string tensor_type(int64_t n, const char* elem_type) const {
    return "tensor<" + std::to_string(n) + "x" + elem_type + ">";
  }

  std::string tensor_type(std::vector<int64_t> const& dims,
                          const char* elem_type) const {
    std::string s = "tensor<";
    for (int64_t d : dims) {
      s += std::to_string(d);
      s += "x";
    }
    s += elem_type;
    s += ">";
    return s;
  }

  std::string work_tensor_type(const char* elem_type) const {
    return tensor_type(m_shape, elem_type);
  }

  std::string scalar_type(const char* elem_type) const {
    return std::string("tensor<") + elem_type + ">";
  }

  std::string next_ssa() { return "%" + std::to_string(m_next_ssa++); }

  void emit_line(std::string const& line) {
    m_body << "    " << line << "\n";
  }

  std::string get_or_add_nd_view_input(void* ptr, TPUDtype dtype,
                                       const char* elem_type,
                                       std::vector<int64_t> const& mem_dims) {
    // Forward intra-kernel read-after-write SSA values if this exact view was
    // already written earlier in the same traced kernel.
    for (size_t i = 0; i < m_outputs.size(); ++i) {
      if (!m_outputs[i].is_host && m_outputs[i].ptr == ptr &&
          m_outputs[i].dtype == dtype && m_outputs[i].dims == mem_dims) {
        return m_output_ssas[i];
      }
    }
    for (size_t i = 0; i < m_inputs.size(); ++i) {
      if (!m_inputs[i].is_host && m_inputs[i].ptr == ptr &&
          m_inputs[i].dtype == dtype && m_inputs[i].dims == mem_dims) {
        return "%arg" + std::to_string(i);
      }
    }
    const size_t idx = m_inputs.size();
    m_inputs.push_back(TPUTensorArg{ptr, dtype, mem_dims, /*is_host=*/false});
    m_arg_types.push_back(tensor_type(mem_dims, elem_type));
    return "%arg" + std::to_string(idx);
  }

  std::string get_or_add_view_input(void* ptr, TPUDtype dtype,
                                    const char* elem_type, int64_t extent) {
    return get_or_add_nd_view_input(ptr, dtype, elem_type, {extent});
  }

  // Pass runtime host scalars as %argK: tensor<T> so varying scalar values
  // produce identical StableHLO MLIR and hit the PJRT executable cache.
  template <class T>
  std::string add_scalar_broadcast(T value) {
    using Traits  = TPUDtypeTraits<T>;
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
              work_tensor_type(Traits::mlir_type));
    return out_ssa;
  }

  std::string emit_iota_i64(int axis = 0) {
    if (axis < 0 || axis >= rank()) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU trace: iota axis out of bounds");
    }
    if (!m_iota_ssas[axis].empty()) {
      return m_iota_ssas[axis];
    }
    const std::string base_iota = next_ssa();
    const std::string i64_ty    = work_tensor_type("i64");
    emit_line(base_iota + " = stablehlo.iota dim = " + std::to_string(axis) +
              " : " + i64_ty);
    if (m_lower[axis] == 0) {
      m_iota_ssas[axis] = base_iota;
      return m_iota_ssas[axis];
    }
    const std::string c_begin = next_ssa();
    emit_line(c_begin + " = stablehlo.constant dense<" +
              std::to_string(m_lower[axis]) + "> : " + i64_ty);
    const std::string shifted = next_ssa();
    emit_line(shifted + " = stablehlo.add " + base_iota + ", " + c_begin +
              " : " + i64_ty);
    m_iota_ssas[axis] = shifted;
    return m_iota_ssas[axis];
  }

  std::string emit_unary(const char* op, std::string const& x_ssa,
                         const char* elem_type) {
    const std::string out = next_ssa();
    emit_line(out + " = stablehlo." + op + " " + x_ssa + " : " +
              work_tensor_type(elem_type));
    return out;
  }

  std::string emit_binary(const char* op, std::string const& lhs_ssa,
                          std::string const& rhs_ssa, const char* elem_type) {
    const std::string out = next_ssa();
    emit_line(out + " = stablehlo." + op + " " + lhs_ssa + ", " + rhs_ssa +
              " : " + work_tensor_type(elem_type));
    return out;
  }

  std::string emit_compare(const char* direction, std::string const& lhs_ssa,
                           std::string const& rhs_ssa, const char* elem_type,
                           const char* compare_kind) {
    const std::string out = next_ssa();
    const std::string ty  = work_tensor_type(elem_type);
    emit_line(out + " = stablehlo.compare " + direction + ", " + lhs_ssa +
              ", " + rhs_ssa + ", " + compare_kind + " : (" + ty + ", " + ty +
              ") -> " + work_tensor_type("i1"));
    return out;
  }

  std::string emit_select(std::string const& cond_ssa,
                          std::string const& true_ssa,
                          std::string const& false_ssa, const char* elem_type) {
    const std::string out = next_ssa();
    const std::string ty  = work_tensor_type(elem_type);
    emit_line(out + " = stablehlo.select " + cond_ssa + ", " + true_ssa + ", " +
              false_ssa + " : " + work_tensor_type("i1") + ", " + ty);
    return out;
  }

  std::string emit_convert(std::string const& in_ssa,
                           const char* src_elem_type,
                           const char* dst_elem_type) {
    if (std::string(src_elem_type) == std::string(dst_elem_type)) {
      return in_ssa;
    }
    const std::string out = next_ssa();
    emit_line(out + " = stablehlo.convert " + in_ssa + " : (" +
              work_tensor_type(src_elem_type) + ") -> " +
              work_tensor_type(dst_elem_type));
    return out;
  }

  std::string emit_clamp(std::string const& min_ssa,
                         std::string const& operand_ssa,
                         std::string const& max_ssa, const char* elem_type) {
    const std::string out = next_ssa();
    emit_line(out + " = stablehlo.clamp " + min_ssa + ", " + operand_ssa +
              ", " + max_ssa + " : " + work_tensor_type(elem_type));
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

  std::string emit_nd_slice(std::string const& arg_ssa,
                            std::vector<int64_t> const& full_dims,
                            std::vector<int64_t> const& starts,
                            std::vector<int64_t> const& limits,
                            const char* elem_type) {
    bool is_full = true;
    std::vector<int64_t> out_dims(full_dims.size(), 0);
    for (size_t d = 0; d < full_dims.size(); ++d) {
      if (starts[d] < 0 || limits[d] < starts[d] || limits[d] > full_dims[d]) {
        Kokkos::Impl::throw_runtime_exception(
            "Kokkos::Experimental::TPU trace: ND slice [" +
            std::to_string(starts[d]) + ":" + std::to_string(limits[d]) +
            ") out of bounds for extent " + std::to_string(full_dims[d]));
      }
      out_dims[d] = limits[d] - starts[d];
      if (starts[d] != 0 || limits[d] != full_dims[d]) {
        is_full = false;
      }
    }
    if (is_full) {
      return arg_ssa;
    }
    const std::string out = next_ssa();
    std::string line      = out + " = stablehlo.slice " + arg_ssa + " [";
    for (size_t d = 0; d < full_dims.size(); ++d) {
      if (d > 0) line += ", ";
      line += std::to_string(starts[d]) + ":" + std::to_string(limits[d]);
    }
    line += "] : (" + tensor_type(full_dims, elem_type) + ") -> " +
            tensor_type(out_dims, elem_type);
    emit_line(line);
    return out;
  }

  std::string emit_transpose(std::string const& in_ssa,
                             std::vector<int64_t> const& in_dims,
                             std::vector<int> const& perm,
                             const char* elem_type) {
    bool is_identity = true;
    std::vector<int64_t> out_dims(perm.size(), 0);
    for (size_t d = 0; d < perm.size(); ++d) {
      if (perm[d] != static_cast<int>(d)) {
        is_identity = false;
      }
      out_dims[d] = in_dims[perm[d]];
    }
    if (is_identity) {
      return in_ssa;
    }
    const std::string out = next_ssa();
    std::string line = out + " = stablehlo.transpose " + in_ssa + ", dims = [";
    for (size_t d = 0; d < perm.size(); ++d) {
      if (d > 0) line += ", ";
      line += std::to_string(perm[d]);
    }
    line += "] : (" + tensor_type(in_dims, elem_type) + ") -> " +
            tensor_type(out_dims, elem_type);
    emit_line(line);
    return out;
  }

  std::string emit_broadcast_in_dim(std::string const& in_ssa,
                                    std::vector<int64_t> const& in_dims,
                                    std::vector<int> const& broadcast_dims,
                                    std::vector<int64_t> const& out_dims,
                                    const char* elem_type) {
    bool is_identity = (in_dims == out_dims) &&
                       (broadcast_dims.size() == out_dims.size());
    if (is_identity) {
      for (size_t d = 0; d < broadcast_dims.size(); ++d) {
        if (broadcast_dims[d] != static_cast<int>(d)) {
          is_identity = false;
          break;
        }
      }
    }
    if (is_identity) {
      return in_ssa;
    }
    const std::string out = next_ssa();
    std::string line =
        out + " = stablehlo.broadcast_in_dim " + in_ssa + ", dims = [";
    for (size_t d = 0; d < broadcast_dims.size(); ++d) {
      if (d > 0) line += ", ";
      line += std::to_string(broadcast_dims[d]);
    }
    line += "] : (" + tensor_type(in_dims, elem_type) + ") -> " +
            tensor_type(out_dims, elem_type);
    emit_line(line);
    return out;
  }

  void record_nd_view_output(void* ptr, TPUDtype dtype, const char* elem_type,
                             std::vector<int64_t> const& mem_dims,
                             std::vector<int64_t> const& mem_starts,
                             std::vector<int64_t> const& mem_limits,
                             std::vector<int> const& work_to_mem_perm,
                             std::string const& rhs_ssa) {
    const std::string rhs_mem_ssa =
        emit_transpose(rhs_ssa, m_shape, work_to_mem_perm, elem_type);

    bool is_full = true;
    std::vector<int64_t> sliced_mem_dims(mem_dims.size(), 0);
    for (size_t d = 0; d < mem_dims.size(); ++d) {
      sliced_mem_dims[d] = mem_limits[d] - mem_starts[d];
      if (mem_starts[d] != 0 || mem_limits[d] != mem_dims[d]) {
        is_full = false;
      }
    }

    std::string final_ssa = rhs_mem_ssa;
    if (!is_full) {
      // Preserve boundary / halo elements on-device via dynamic_update_slice.
      const std::string orig_arg =
          get_or_add_nd_view_input(ptr, dtype, elem_type, mem_dims);
      std::vector<std::string> start_ssas;
      start_ssas.reserve(mem_dims.size());
      for (size_t d = 0; d < mem_dims.size(); ++d) {
        const std::string c = next_ssa();
        emit_line(c + " = stablehlo.constant dense<" +
                  std::to_string(mem_starts[d]) + "> : tensor<i64>");
        start_ssas.push_back(c);
      }

      const std::string upd_ssa = next_ssa();
      std::string line = upd_ssa + " = stablehlo.dynamic_update_slice " +
                         orig_arg + ", " + rhs_mem_ssa;
      for (auto const& c : start_ssas) {
        line += ", " + c;
      }
      line += " : (" + tensor_type(mem_dims, elem_type) + ", " +
              tensor_type(sliced_mem_dims, elem_type);
      for (size_t d = 0; d < mem_dims.size(); ++d) {
        line += ", tensor<i64>";
      }
      line += ") -> " + tensor_type(mem_dims, elem_type);
      emit_line(line);
      final_ssa = upd_ssa;
    }

    // If the same view is assigned multiple times in one kernel, update its
    // latest output SSA rather than duplicating outputs.
    for (size_t i = 0; i < m_outputs.size(); ++i) {
      if (!m_outputs[i].is_host && m_outputs[i].ptr == ptr &&
          m_outputs[i].dtype == dtype && m_outputs[i].dims == mem_dims) {
        m_output_ssas[i] = final_ssa;
        return;
      }
    }

    m_outputs.push_back(TPUTensorArg{ptr, dtype, mem_dims, /*is_host=*/false});
    m_output_types.push_back(tensor_type(mem_dims, elem_type));
    m_output_ssas.push_back(final_ssa);
  }

  void record_view_output(void* ptr, TPUDtype dtype, const char* elem_type,
                          int64_t full_extent, std::string const& rhs_ssa) {
    record_nd_view_output(ptr, dtype, elem_type, {full_extent}, {m_lower[0]},
                          {m_upper[0]}, {0}, rhs_ssa);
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
    const std::string in_ty    = work_tensor_type(elem_type);
    emit_line(init_ssa + " = stablehlo.constant dense<" +
              tpu_reduce_init_literal(dtype, op) + "> : " + sc_ty);
    const std::string out_ssa = next_ssa();
    std::string dims_str;
    for (int d = 0; d < rank(); ++d) {
      if (d > 0) dims_str += ", ";
      dims_str += std::to_string(d);
    }
    emit_line(out_ssa + " = stablehlo.reduce(" + input_ssa +
              " init: " + init_ssa + ") applies stablehlo." +
              tpu_reduce_op_name(op) + " across dimensions = [" + dims_str +
              "] : (" + in_ty + ", " + sc_ty + ") -> " + sc_ty);
    return out_ssa;
  }

  std::pair<std::string, std::string> emit_reduce_val_loc(
      std::string const& val_ssa, std::string const& loc_ssa,
      TPUDtype val_dtype, const char* val_mlir, const char* val_cmp_kind,
      TPUDtype loc_dtype, const char* loc_mlir, const char* loc_cmp_kind,
      bool is_max) {
    const std::string init_v = next_ssa();
    const std::string init_i = next_ssa();
    const std::string sc_v   = scalar_type(val_mlir);
    const std::string sc_i   = scalar_type(loc_mlir);
    const std::string in_v   = work_tensor_type(val_mlir);
    const std::string in_i   = work_tensor_type(loc_mlir);

    emit_line(init_v + " = stablehlo.constant dense<" +
              tpu_reduce_init_literal(val_dtype, is_max ? TPUReduceOp::Maximum
                                                        : TPUReduceOp::Minimum) +
              "> : " + sc_v);
    emit_line(init_i + " = stablehlo.constant dense<" +
              tpu_reduce_init_literal(loc_dtype, TPUReduceOp::Minimum) +
              "> : " + sc_i);

    std::string dims_str;
    for (int d = 0; d < rank(); ++d) {
      if (d > 0) dims_str += ", ";
      dims_str += std::to_string(d);
    }

    const std::string res_base = next_ssa();
    const std::string lhs_v    = "%lv_" + std::to_string(m_next_ssa);
    const std::string rhs_v    = "%rv_" + std::to_string(m_next_ssa);
    const std::string lhs_i    = "%li_" + std::to_string(m_next_ssa);
    const std::string rhs_i    = "%ri_" + std::to_string(m_next_ssa);
    const std::string c_better = next_ssa();
    const std::string c_eq     = next_ssa();
    const std::string c_idx    = next_ssa();
    const std::string c_tie    = next_ssa();
    const std::string c_take   = next_ssa();
    const std::string o_v      = next_ssa();
    const std::string o_i      = next_ssa();

    emit_line(res_base + ":2 = stablehlo.reduce(" + val_ssa +
              " init: " + init_v + "), (" + loc_ssa + " init: " + init_i +
              ") across dimensions = [" + dims_str + "] : (" + in_v + ", " +
              in_i + ", " + sc_v + ", " + sc_i + ") -> (" + sc_v + ", " + sc_i +
              ")");
    emit_line("  reducer(" + lhs_v + ": " + sc_v + ", " + rhs_v + ": " + sc_v +
              ") (" + lhs_i + ": " + sc_i + ", " + rhs_i + ": " + sc_i + ") {");
    emit_line("    " + c_better + " = stablehlo.compare " +
              (is_max ? "GT" : "LT") + ", " + lhs_v + ", " + rhs_v + ", " +
              val_cmp_kind + " : (" + sc_v + ", " + sc_v + ") -> tensor<i1>");
    emit_line("    " + c_eq + " = stablehlo.compare EQ, " + lhs_v + ", " +
              rhs_v + ", " + val_cmp_kind + " : (" + sc_v + ", " + sc_v +
              ") -> tensor<i1>");
    emit_line("    " + c_idx + " = stablehlo.compare LT, " + lhs_i + ", " +
              rhs_i + ", " + loc_cmp_kind + " : (" + sc_i + ", " + sc_i +
              ") -> tensor<i1>");
    emit_line("    " + c_tie + " = stablehlo.and " + c_eq + ", " + c_idx +
              " : tensor<i1>");
    emit_line("    " + c_take + " = stablehlo.or " + c_better + ", " + c_tie +
              " : tensor<i1>");
    emit_line("    " + o_v + " = stablehlo.select " + c_take + ", " + lhs_v +
              ", " + rhs_v + " : tensor<i1>, " + sc_v);
    emit_line("    " + o_i + " = stablehlo.select " + c_take + ", " + lhs_i +
              ", " + rhs_i + " : tensor<i1>, " + sc_i);
    emit_line("    stablehlo.return " + o_v + ", " + o_i + " : " + sc_v + ", " +
              sc_i);
    emit_line("  }");
    return {res_base + "#0", res_base + "#1"};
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
    const int64_t n            = m_shape[0];
    const std::string init_lit = tpu_reduce_init_literal(dtype, op);
    const char* op_name        = tpu_reduce_op_name(op);
    const std::string full_ty  = tensor_type(n, elem_type);

    std::string cur = input_ssa;
    for (int64_t stride = 1; stride < n; stride <<= 1) {
      const std::string pad_ssa = next_ssa();
      emit_line(pad_ssa + " = stablehlo.constant dense<" + init_lit + "> : " +
                tensor_type(stride, elem_type));

      const std::string prefix_ssa =
          emit_slice(cur, n, 0, n - stride, elem_type);

      const std::string shifted_ssa = next_ssa();
      emit_line(shifted_ssa + " = stablehlo.concatenate " + pad_ssa + ", " +
                prefix_ssa + ", dim = 0 : (" + tensor_type(stride, elem_type) +
                ", " + tensor_type(n - stride, elem_type) + ") -> " + full_ty);

      cur = emit_binary(op_name, cur, shifted_ssa, elem_type);
    }

    const std::string inclusive_ssa = cur;
    std::string exclusive_ssa;
    if (n == 1) {
      exclusive_ssa = next_ssa();
      emit_line(exclusive_ssa + " = stablehlo.constant dense<" + init_lit +
                "> : " + full_ty);
    } else {
      const std::string pad1_ssa = next_ssa();
      emit_line(pad1_ssa + " = stablehlo.constant dense<" + init_lit + "> : " +
                tensor_type(1, elem_type));
      const std::string tail_ssa =
          emit_slice(inclusive_ssa, n, 0, n - 1, elem_type);
      exclusive_ssa = next_ssa();
      emit_line(exclusive_ssa + " = stablehlo.concatenate " + pad1_ssa + ", " +
                tail_ssa + ", dim = 0 : (" + tensor_type(1, elem_type) + ", " +
                tensor_type(n - 1, elem_type) + ") -> " + full_ty);
    }
    return PrefixScanResult{inclusive_ssa, exclusive_ssa};
  }

  std::string emit_extract_last_scalar(std::string const& input_ssa,
                                       const char* elem_type) {
    const int64_t n = m_shape[0];
    const std::string last1 =
        emit_slice(input_ssa, n, n - 1, n, elem_type);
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
  std::vector<int64_t> m_lower;
  std::vector<int64_t> m_upper;
  std::vector<int64_t> m_shape;
  size_t m_next_ssa = 0;
  std::vector<std::string> m_iota_ssas;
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
  int axis                 = 0;

  TPUTraceIndex operator+(int64_t delta) const noexcept {
    return TPUTraceIndex{builder, offset + delta, axis};
  }
  TPUTraceIndex operator-(int64_t delta) const noexcept {
    return TPUTraceIndex{builder, offset - delta, axis};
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

template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<T> operator+(S s, TPUExpr<T> const& b) {
  return TPUExpr<T>(b.builder(), b.builder()->add_scalar_broadcast(static_cast<T>(s))) + b;
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<T> operator+(TPUExpr<T> const& a, S s) {
  return a + TPUExpr<T>(a.builder(), a.builder()->add_scalar_broadcast(static_cast<T>(s)));
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<T> operator-(S s, TPUExpr<T> const& b) {
  return TPUExpr<T>(b.builder(), b.builder()->add_scalar_broadcast(static_cast<T>(s))) - b;
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<T> operator-(TPUExpr<T> const& a, S s) {
  return a - TPUExpr<T>(a.builder(), a.builder()->add_scalar_broadcast(static_cast<T>(s)));
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<T> operator*(S s, TPUExpr<T> const& b) {
  return TPUExpr<T>(b.builder(), b.builder()->add_scalar_broadcast(static_cast<T>(s))) * b;
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<T> operator*(TPUExpr<T> const& a, S s) {
  return a * TPUExpr<T>(a.builder(), a.builder()->add_scalar_broadcast(static_cast<T>(s)));
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<T> operator/(S s, TPUExpr<T> const& b) {
  return TPUExpr<T>(b.builder(), b.builder()->add_scalar_broadcast(static_cast<T>(s))) / b;
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<T> operator/(TPUExpr<T> const& a, S s) {
  return a / TPUExpr<T>(a.builder(), a.builder()->add_scalar_broadcast(static_cast<T>(s)));
}

// Comparison and logical predicate operators on TPUExpr<T> -> TPUExpr<bool>.
template <class T>
TPUExpr<bool> make_tpu_compare(const char* dir, TPUExpr<T> const& lhs,
                               TPUExpr<T> const& rhs) {
  return TPUExpr<bool>(
      lhs.builder(),
      lhs.builder()->emit_compare(dir, lhs.ssa(), rhs.ssa(),
                                  TPUDtypeTraits<T>::mlir_type,
                                  TPUDtypeTraits<T>::compare_kind));
}

template <class T>
TPUExpr<bool> operator<(TPUExpr<T> const& a, TPUExpr<T> const& b) {
  return make_tpu_compare("LT", a, b);
}
template <class T>
TPUExpr<bool> operator<=(TPUExpr<T> const& a, TPUExpr<T> const& b) {
  return make_tpu_compare("LE", a, b);
}
template <class T>
TPUExpr<bool> operator>(TPUExpr<T> const& a, TPUExpr<T> const& b) {
  return make_tpu_compare("GT", a, b);
}
template <class T>
TPUExpr<bool> operator>=(TPUExpr<T> const& a, TPUExpr<T> const& b) {
  return make_tpu_compare("GE", a, b);
}
template <class T>
TPUExpr<bool> operator==(TPUExpr<T> const& a, TPUExpr<T> const& b) {
  return make_tpu_compare("EQ", a, b);
}
template <class T>
TPUExpr<bool> operator!=(TPUExpr<T> const& a, TPUExpr<T> const& b) {
  return make_tpu_compare("NE", a, b);
}

template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<bool> operator<(TPUExpr<T> const& a, S s) {
  return a < TPUExpr<T>(a.builder(), a.builder()->add_scalar_broadcast(static_cast<T>(s)));
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<bool> operator<(S s, TPUExpr<T> const& b) {
  return TPUExpr<T>(b.builder(), b.builder()->add_scalar_broadcast(static_cast<T>(s))) < b;
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<bool> operator<=(TPUExpr<T> const& a, S s) {
  return a <= TPUExpr<T>(a.builder(), a.builder()->add_scalar_broadcast(static_cast<T>(s)));
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<bool> operator<=(S s, TPUExpr<T> const& b) {
  return TPUExpr<T>(b.builder(), b.builder()->add_scalar_broadcast(static_cast<T>(s))) <= b;
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<bool> operator>(TPUExpr<T> const& a, S s) {
  return a > TPUExpr<T>(a.builder(), a.builder()->add_scalar_broadcast(static_cast<T>(s)));
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<bool> operator>(S s, TPUExpr<T> const& b) {
  return TPUExpr<T>(b.builder(), b.builder()->add_scalar_broadcast(static_cast<T>(s))) > b;
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<bool> operator>=(TPUExpr<T> const& a, S s) {
  return a >= TPUExpr<T>(a.builder(), a.builder()->add_scalar_broadcast(static_cast<T>(s)));
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<bool> operator>=(S s, TPUExpr<T> const& b) {
  return TPUExpr<T>(b.builder(), b.builder()->add_scalar_broadcast(static_cast<T>(s))) >= b;
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<bool> operator==(TPUExpr<T> const& a, S s) {
  return a == TPUExpr<T>(a.builder(), a.builder()->add_scalar_broadcast(static_cast<T>(s)));
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<bool> operator==(S s, TPUExpr<T> const& b) {
  return TPUExpr<T>(b.builder(), b.builder()->add_scalar_broadcast(static_cast<T>(s))) == b;
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<bool> operator!=(TPUExpr<T> const& a, S s) {
  return a != TPUExpr<T>(a.builder(), a.builder()->add_scalar_broadcast(static_cast<T>(s)));
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<bool> operator!=(S s, TPUExpr<T> const& b) {
  return TPUExpr<T>(b.builder(), b.builder()->add_scalar_broadcast(static_cast<T>(s))) != b;
}

inline TPUExpr<bool> operator&&(TPUExpr<bool> const& a,
                                TPUExpr<bool> const& b) {
  return make_tpu_binary("and", a, b);
}
inline TPUExpr<bool> operator||(TPUExpr<bool> const& a,
                                TPUExpr<bool> const& b) {
  return make_tpu_binary("or", a, b);
}
inline TPUExpr<bool> operator!(TPUExpr<bool> const& a) {
  return TPUExpr<bool>(a.builder(), a.builder()->emit_unary("not", a.ssa(), "i1"));
}

class TPUTraceScanAccumAny;

template <class T>
class TPUViewElementProxy {
 public:
  TPUViewElementProxy(TPUTraceBuilder* builder, void* ptr, int64_t extent,
                      int64_t offset, int work_axis = 0)
      : m_builder(builder),
        m_ptr(ptr),
        m_mem_dims{extent},
        m_mem_to_logical{0},
        m_logical_work_axes{work_axis},
        m_logical_offsets{offset} {}

  TPUViewElementProxy(TPUTraceBuilder* builder, void* ptr,
                      std::vector<int64_t> mem_dims,
                      std::vector<int> mem_to_logical,
                      std::vector<int> logical_work_axes,
                      std::vector<int64_t> logical_offsets)
      : m_builder(builder),
        m_ptr(ptr),
        m_mem_dims(std::move(mem_dims)),
        m_mem_to_logical(std::move(mem_to_logical)),
        m_logical_work_axes(std::move(logical_work_axes)),
        m_logical_offsets(std::move(logical_offsets)) {}

  operator TPUExpr<T>() const { return read_expr(); }

  TPUViewElementProxy const& operator=(TPUExpr<T> const& rhs) const {
    const int view_rank = static_cast<int>(m_mem_dims.size());
    if (view_rank != m_builder->rank()) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU trace: output View rank must match "
          "policy rank");
    }
    std::vector<bool> seen(view_rank, false);
    for (int l = 0; l < view_rank; ++l) {
      if (m_logical_offsets[l] != 0) {
        Kokkos::Impl::throw_runtime_exception(
            "Kokkos::Experimental::TPU trace: shifted write v(i + offset) = "
            "... is not supported; shift the policy bounds instead");
      }
      const int wa = m_logical_work_axes[l];
      if (wa < 0 || wa >= view_rank || seen[wa]) {
        Kokkos::Impl::throw_runtime_exception(
            "Kokkos::Experimental::TPU trace: output View must be indexed by "
            "distinct policy axes");
      }
      seen[wa] = true;
    }

    std::vector<int64_t> mem_starts(view_rank, 0);
    std::vector<int64_t> mem_limits(view_rank, 0);
    std::vector<int> work_to_mem_perm(view_rank, 0);
    for (int m = 0; m < view_rank; ++m) {
      const int l         = m_mem_to_logical[m];
      const int wa        = m_logical_work_axes[l];
      mem_starts[m]       = m_builder->lower(wa);
      mem_limits[m]       = m_builder->upper(wa);
      work_to_mem_perm[m] = wa;
    }

    m_builder->record_nd_view_output(
        m_ptr, TPUDtypeTraits<T>::dtype, TPUDtypeTraits<T>::mlir_type,
        m_mem_dims, mem_starts, mem_limits, work_to_mem_perm, rhs.ssa());
    return *this;
  }

  template <class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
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

  template <class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
  TPUViewElementProxy const& operator+=(S s) const {
    return (*this = read_expr() + s);
  }
  template <class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
  TPUViewElementProxy const& operator*=(S s) const {
    return (*this = read_expr() * s);
  }

  TPUExpr<T> read_expr() const {
    const int view_rank = static_cast<int>(m_mem_dims.size());
    std::vector<int64_t> mem_starts(view_rank, 0);
    std::vector<int64_t> mem_limits(view_rank, 0);
    std::vector<int64_t> sliced_mem_dims(view_rank, 0);
    std::vector<int> broadcast_dims(view_rank, 0);
    for (int m = 0; m < view_rank; ++m) {
      const int l        = m_mem_to_logical[m];
      const int wa       = m_logical_work_axes[l];
      const int64_t off  = m_logical_offsets[l];
      mem_starts[m]      = m_builder->lower(wa) + off;
      mem_limits[m]      = m_builder->upper(wa) + off;
      sliced_mem_dims[m] = m_builder->dim(wa);
      broadcast_dims[m]  = wa;
    }

    const std::string arg_ssa = m_builder->get_or_add_nd_view_input(
        m_ptr, TPUDtypeTraits<T>::dtype, TPUDtypeTraits<T>::mlir_type,
        m_mem_dims);
    const std::string sliced_ssa = m_builder->emit_nd_slice(
        arg_ssa, m_mem_dims, mem_starts, mem_limits,
        TPUDtypeTraits<T>::mlir_type);
    const std::string work_ssa = m_builder->emit_broadcast_in_dim(
        sliced_ssa, sliced_mem_dims, broadcast_dims, m_builder->shape(),
        TPUDtypeTraits<T>::mlir_type);
    return TPUExpr<T>(m_builder, work_ssa);
  }

  TPUExpr<T> operator-() const { return -read_expr(); }

 private:
  TPUTraceBuilder* m_builder = nullptr;
  void* m_ptr                = nullptr;
  std::vector<int64_t> m_mem_dims;
  std::vector<int> m_mem_to_logical;
  std::vector<int> m_logical_work_axes;
  std::vector<int64_t> m_logical_offsets;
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
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<T> operator+(S s, TPUViewElementProxy<T> const& b) {
  return s + b.read_expr();
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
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
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<T> operator-(S s, TPUViewElementProxy<T> const& b) {
  return s - b.read_expr();
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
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
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<T> operator*(S s, TPUViewElementProxy<T> const& b) {
  return s * b.read_expr();
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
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
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<T> operator/(S s, TPUViewElementProxy<T> const& b) {
  return s / b.read_expr();
}
template <class T, class S, std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>
TPUExpr<T> operator/(TPUViewElementProxy<T> const& a, S s) {
  return a.read_expr() / s;
}

// Proxy comparison operators -> TPUExpr<bool>.
#define KOKKOS_IMPL_TPU_PROXY_CMP_OP(OP)                                      \
  template <class T>                                                          \
  TPUExpr<bool> operator OP(TPUViewElementProxy<T> const& a,                  \
                            TPUViewElementProxy<T> const& b) {                \
    return a.read_expr() OP b.read_expr();                                    \
  }                                                                           \
  template <class T>                                                          \
  TPUExpr<bool> operator OP(TPUViewElementProxy<T> const& a,                  \
                            TPUExpr<T> const& b) {                            \
    return a.read_expr() OP b;                                                \
  }                                                                           \
  template <class T>                                                          \
  TPUExpr<bool> operator OP(TPUExpr<T> const& a,                              \
                            TPUViewElementProxy<T> const& b) {                \
    return a OP b.read_expr();                                                \
  }                                                                           \
  template <class T, class S,                                                 \
            std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>                \
  TPUExpr<bool> operator OP(TPUViewElementProxy<T> const& a, S s) {           \
    return a.read_expr() OP s;                                                \
  }                                                                           \
  template <class T, class S,                                                 \
            std::enable_if_t<is_tpu_scalar_arg_v<S>, int> = 0>                \
  TPUExpr<bool> operator OP(S s, TPUViewElementProxy<T> const& b) {           \
    return s OP b.read_expr();                                                \
  }

KOKKOS_IMPL_TPU_PROXY_CMP_OP(<)
KOKKOS_IMPL_TPU_PROXY_CMP_OP(<=)
KOKKOS_IMPL_TPU_PROXY_CMP_OP(>)
KOKKOS_IMPL_TPU_PROXY_CMP_OP(>=)
KOKKOS_IMPL_TPU_PROXY_CMP_OP(==)
KOKKOS_IMPL_TPU_PROXY_CMP_OP(!=)
#undef KOKKOS_IMPL_TPU_PROXY_CMP_OP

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

template <class Scalar>
struct TPUTraceMinMaxAccum {
  using scalar_type = Scalar;
  TPUTraceAccum<Scalar> min_val;
  TPUTraceAccum<Scalar> max_val;

  explicit TPUTraceMinMaxAccum(TPUTraceBuilder* builder)
      : min_val(builder, TPUReduceOp::Minimum),
        max_val(builder, TPUReduceOp::Maximum) {}
};

template <class Index>
class TPUTraceLocField {
 public:
  explicit TPUTraceLocField(TPUTraceBuilder* builder) : m_builder(builder) {}

  bool has_value() const noexcept { return m_has_value; }
  std::string const& ssa() const noexcept { return m_ssa; }

  TPUTraceLocField& operator=(TPUExpr<Index> const& expr) {
    m_ssa       = expr.ssa();
    m_has_value = true;
    return *this;
  }
  TPUTraceLocField& operator=(TPUViewElementProxy<Index> const& proxy) {
    return (*this = proxy.read_expr());
  }
  TPUTraceLocField& operator=(TPUTraceIndex idx) {
    std::string iota_i64 = m_builder->emit_iota_i64(idx.axis);
    if (idx.offset != 0) {
      const std::string i64_ty = m_builder->work_tensor_type("i64");
      const std::string c_off  = m_builder->next_ssa();
      m_builder->emit_line(c_off + " = stablehlo.constant dense<" +
                           std::to_string(idx.offset) + "> : " + i64_ty);
      const std::string shifted = m_builder->next_ssa();
      m_builder->emit_line(shifted + " = stablehlo.add " + iota_i64 + ", " +
                           c_off + " : " + i64_ty);
      iota_i64 = shifted;
    }
    m_ssa = m_builder->emit_convert(iota_i64, "i64",
                                    TPUDtypeTraits<Index>::mlir_type);
    m_has_value = true;
    return *this;
  }

 private:
  TPUTraceBuilder* m_builder = nullptr;
  bool m_has_value           = false;
  std::string m_ssa;
};

template <class Scalar, class Index>
struct TPUTraceValLocAccum {
  using scalar_type = Scalar;
  using index_type  = Index;
  TPUTraceAccum<Scalar> val;
  TPUTraceLocField<Index> loc;

  TPUTraceValLocAccum(TPUTraceBuilder* builder, TPUReduceOp default_op)
      : val(builder, default_op), loc(builder) {}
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
 * \brief Lightweight symbolic wrapper around a contiguous 1D..4D TPUSpace View
 * for StableHLO tracing inside Kokkos::parallel_for, parallel_reduce, and
 * parallel_scan (both RangePolicy and MDRangePolicy).
 */
template <class T, int Rank = 1>
class TPUViewRef {
 public:
  using value_type         = std::remove_const_t<T>;
  static constexpr int rank = Rank;

  template <class DataType, class... Props>
  explicit TPUViewRef(Kokkos::View<DataType, Props...> const& view)
      : m_ptr(const_cast<void*>(static_cast<const void*>(view.data()))) {
    using ViewType = Kokkos::View<DataType, Props...>;
    static_assert(ViewType::rank == Rank, "TPUViewRef rank mismatch");
    static_assert(Rank >= 1 && Rank <= 4,
                  "TPUViewRef currently supports rank 1..4 Kokkos::Views");
    static_assert(
        std::is_same_v<typename ViewType::memory_space, TPUSpace>,
        "TPUViewRef requires a Kokkos::View in Kokkos::Experimental::TPUSpace");
    if (!view.span_is_contiguous()) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPUViewRef requires a contiguous View");
    }

    for (int i = 0; i < Rank; ++i) {
      m_extents[i] = static_cast<int64_t>(view.extent(i));
    }

    using Layout = typename ViewType::array_layout;
    if constexpr (std::is_same_v<Layout, Kokkos::LayoutLeft>) {
      for (int m = 0; m < Rank; ++m) {
        m_mem_to_logical[m] = Rank - 1 - m;
        m_mem_dims[m]       = m_extents[Rank - 1 - m];
      }
    } else if constexpr (std::is_same_v<Layout, Kokkos::LayoutRight>) {
      for (int m = 0; m < Rank; ++m) {
        m_mem_to_logical[m] = m;
        m_mem_dims[m]       = m_extents[m];
      }
    } else {
      std::array<size_t, Rank> strides{};
      for (int i = 0; i < Rank; ++i) {
        strides[i]          = view.stride(i);
        m_mem_to_logical[i] = i;
      }
      std::stable_sort(m_mem_to_logical.begin(), m_mem_to_logical.end(),
                       [&](int a, int b) {
                         if (strides[a] != strides[b]) {
                           return strides[a] > strides[b];
                         }
                         return a < b;
                       });
      for (int m = 0; m < Rank; ++m) {
        m_mem_dims[m] = m_extents[m_mem_to_logical[m]];
      }
    }
  }

  template <class... Indices,
            std::enable_if_t<sizeof...(Indices) == Rank &&
                                 (std::is_same_v<Indices,
                                                 Impl::TPUTraceIndex> &&
                                  ...),
                             int> = 0>
  Impl::TPUViewElementProxy<value_type> operator()(Indices... indices) const {
    std::array<Impl::TPUTraceIndex, Rank> idx_arr{indices...};
    std::vector<int64_t> mem_dims(m_mem_dims.begin(), m_mem_dims.end());
    std::vector<int> mem_to_logical(m_mem_to_logical.begin(),
                                    m_mem_to_logical.end());
    std::vector<int> work_axes(Rank);
    std::vector<int64_t> offsets(Rank);
    for (int l = 0; l < Rank; ++l) {
      work_axes[l] = idx_arr[l].axis;
      offsets[l]   = idx_arr[l].offset;
    }
    return Impl::TPUViewElementProxy<value_type>(
        idx_arr[0].builder, m_ptr, std::move(mem_dims),
        std::move(mem_to_logical), std::move(work_axes), std::move(offsets));
  }

  int64_t extent(int d = 0) const noexcept { return m_extents[d]; }
  void* data() const noexcept { return m_ptr; }

 private:
  void* m_ptr = nullptr;
  std::array<int64_t, Rank> m_extents{};
  std::array<int64_t, Rank> m_mem_dims{};
  std::array<int, Rank> m_mem_to_logical{};
};

template <class DataType, class... Props>
auto tpu_view(Kokkos::View<DataType, Props...> const& view) {
  using ViewT  = Kokkos::View<DataType, Props...>;
  using ValueT = typename ViewT::non_const_value_type;
  return TPUViewRef<ValueT, static_cast<int>(ViewT::rank)>(view);
}

template <class T>
Impl::TPUExpr<T> tpu_cast(Impl::TPUTraceIndex idx) {
  auto* b              = idx.builder;
  std::string iota_i64 = b->emit_iota_i64(idx.axis);
  if (idx.offset != 0) {
    const std::string i64_ty = b->work_tensor_type("i64");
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
                 b->work_tensor_type("i64") + ") -> " +
                 b->work_tensor_type(Impl::TPUDtypeTraits<T>::mlir_type));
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

// Explicit dtype cast for traced expressions / view proxies.
template <class DstT, class SrcT>
Impl::TPUExpr<DstT> tpu_cast(Impl::TPUExpr<SrcT> const& x) {
  return Impl::TPUExpr<DstT>(
      x.builder(),
      x.builder()->emit_convert(x.ssa(), Impl::TPUDtypeTraits<SrcT>::mlir_type,
                                Impl::TPUDtypeTraits<DstT>::mlir_type));
}
template <class DstT, class SrcT>
Impl::TPUExpr<DstT> tpu_cast(Impl::TPUViewElementProxy<SrcT> const& x) {
  return tpu_cast<DstT>(x.read_expr());
}

// Branchless elementwise select (stablehlo.select).
template <class T>
Impl::TPUExpr<T> tpu_select(Impl::TPUExpr<bool> const& cond,
                            Impl::TPUExpr<T> const& t_val,
                            Impl::TPUExpr<T> const& f_val) {
  return Impl::TPUExpr<T>(
      cond.builder(),
      cond.builder()->emit_select(cond.ssa(), t_val.ssa(), f_val.ssa(),
                                  Impl::TPUDtypeTraits<T>::mlir_type));
}
template <class T>
Impl::TPUExpr<T> tpu_select(Impl::TPUExpr<bool> const& cond,
                            Impl::TPUViewElementProxy<T> const& t_val,
                            Impl::TPUViewElementProxy<T> const& f_val) {
  return tpu_select(cond, t_val.read_expr(), f_val.read_expr());
}
template <class T>
Impl::TPUExpr<T> tpu_select(Impl::TPUExpr<bool> const& cond,
                            Impl::TPUViewElementProxy<T> const& t_val,
                            Impl::TPUExpr<T> const& f_val) {
  return tpu_select(cond, t_val.read_expr(), f_val);
}
template <class T>
Impl::TPUExpr<T> tpu_select(Impl::TPUExpr<bool> const& cond,
                            Impl::TPUExpr<T> const& t_val,
                            Impl::TPUViewElementProxy<T> const& f_val) {
  return tpu_select(cond, t_val, f_val.read_expr());
}
template <class T, class S,
          std::enable_if_t<Impl::is_tpu_scalar_arg_v<S>, int> = 0>
Impl::TPUExpr<T> tpu_select(Impl::TPUExpr<bool> const& cond,
                            Impl::TPUExpr<T> const& t_val, S f_scalar) {
  return tpu_select(
      cond, t_val,
      Impl::TPUExpr<T>(cond.builder(), cond.builder()->add_scalar_broadcast(
                                           static_cast<T>(f_scalar))));
}
template <class T, class S,
          std::enable_if_t<Impl::is_tpu_scalar_arg_v<S>, int> = 0>
Impl::TPUExpr<T> tpu_select(Impl::TPUExpr<bool> const& cond, S t_scalar,
                            Impl::TPUExpr<T> const& f_val) {
  return tpu_select(
      cond,
      Impl::TPUExpr<T>(cond.builder(), cond.builder()->add_scalar_broadcast(
                                           static_cast<T>(t_scalar))),
      f_val);
}
template <class T, class S,
          std::enable_if_t<Impl::is_tpu_scalar_arg_v<S>, int> = 0>
Impl::TPUExpr<T> tpu_select(Impl::TPUExpr<bool> const& cond,
                            Impl::TPUViewElementProxy<T> const& t_val,
                            S f_scalar) {
  return tpu_select(cond, t_val.read_expr(), f_scalar);
}
template <class T, class S,
          std::enable_if_t<Impl::is_tpu_scalar_arg_v<S>, int> = 0>
Impl::TPUExpr<T> tpu_select(Impl::TPUExpr<bool> const& cond, S t_scalar,
                            Impl::TPUViewElementProxy<T> const& f_val) {
  return tpu_select(cond, t_scalar, f_val.read_expr());
}
template <class T, std::enable_if_t<Impl::is_tpu_scalar_arg_v<T>, int> = 0>
Impl::TPUExpr<T> tpu_select(Impl::TPUExpr<bool> const& cond, T t_scalar,
                            T f_scalar) {
  auto* b = cond.builder();
  return tpu_select(cond, Impl::TPUExpr<T>(b, b->add_scalar_broadcast(t_scalar)),
                    Impl::TPUExpr<T>(b, b->add_scalar_broadcast(f_scalar)));
}

// Additional StableHLO math ops.
#define KOKKOS_IMPL_TPU_UNARY_MATH(FN_NAME, STABLEHLO_OP)                      \
  template <class T>                                                           \
  Impl::TPUExpr<T> FN_NAME(Impl::TPUExpr<T> const& x) {                        \
    return Impl::TPUExpr<T>(                                                   \
        x.builder(),                                                           \
        x.builder()->emit_unary(STABLEHLO_OP, x.ssa(),                         \
                                Impl::TPUDtypeTraits<T>::mlir_type));          \
  }                                                                            \
  template <class T>                                                           \
  Impl::TPUExpr<T> FN_NAME(Impl::TPUViewElementProxy<T> const& x) {            \
    return FN_NAME(x.read_expr());                                             \
  }

KOKKOS_IMPL_TPU_UNARY_MATH(tpu_sin, "sine")
KOKKOS_IMPL_TPU_UNARY_MATH(tpu_cos, "cosine")
KOKKOS_IMPL_TPU_UNARY_MATH(tpu_tanh, "tanh")
KOKKOS_IMPL_TPU_UNARY_MATH(tpu_rsqrt, "rsqrt")
KOKKOS_IMPL_TPU_UNARY_MATH(tpu_floor, "floor")
KOKKOS_IMPL_TPU_UNARY_MATH(tpu_ceil, "ceil")
#undef KOKKOS_IMPL_TPU_UNARY_MATH

template <class T>
Impl::TPUExpr<T> tpu_pow(Impl::TPUExpr<T> const& base,
                         Impl::TPUExpr<T> const& exp) {
  return Impl::make_tpu_binary("power", base, exp);
}
template <class T>
Impl::TPUExpr<T> tpu_pow(Impl::TPUViewElementProxy<T> const& base,
                         Impl::TPUViewElementProxy<T> const& exp) {
  return tpu_pow(base.read_expr(), exp.read_expr());
}
template <class T, class S,
          std::enable_if_t<Impl::is_tpu_scalar_arg_v<S>, int> = 0>
Impl::TPUExpr<T> tpu_pow(Impl::TPUExpr<T> const& base, S exp_scalar) {
  return tpu_pow(
      base, Impl::TPUExpr<T>(base.builder(),
                             base.builder()->add_scalar_broadcast(
                                 static_cast<T>(exp_scalar))));
}
template <class T, class S,
          std::enable_if_t<Impl::is_tpu_scalar_arg_v<S>, int> = 0>
Impl::TPUExpr<T> tpu_pow(Impl::TPUViewElementProxy<T> const& base,
                         S exp_scalar) {
  return tpu_pow(base.read_expr(), exp_scalar);
}

template <class T>
Impl::TPUExpr<T> tpu_clamp(Impl::TPUExpr<T> const& x,
                           Impl::TPUExpr<T> const& lo,
                           Impl::TPUExpr<T> const& hi) {
  return Impl::TPUExpr<T>(
      x.builder(),
      x.builder()->emit_clamp(lo.ssa(), x.ssa(), hi.ssa(),
                              Impl::TPUDtypeTraits<T>::mlir_type));
}
template <class T, class S1, class S2,
          std::enable_if_t<Impl::is_tpu_scalar_arg_v<S1> &&
                               Impl::is_tpu_scalar_arg_v<S2>,
                           int> = 0>
Impl::TPUExpr<T> tpu_clamp(Impl::TPUExpr<T> const& x, S1 lo, S2 hi) {
  auto* b = x.builder();
  return tpu_clamp(
      x, Impl::TPUExpr<T>(b, b->add_scalar_broadcast(static_cast<T>(lo))),
      Impl::TPUExpr<T>(b, b->add_scalar_broadcast(static_cast<T>(hi))));
}
template <class T, class S1, class S2,
          std::enable_if_t<Impl::is_tpu_scalar_arg_v<S1> &&
                               Impl::is_tpu_scalar_arg_v<S2>,
                           int> = 0>
Impl::TPUExpr<T> tpu_clamp(Impl::TPUViewElementProxy<T> const& x, S1 lo,
                           S2 hi) {
  return tpu_clamp(x.read_expr(), lo, hi);
}

}  // namespace Kokkos::Experimental

#endif  // KOKKOS_TPU_TRACE_HPP
