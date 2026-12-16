// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#define KOKKOS_IMPL_PUBLIC_INCLUDE

#include <TPU/Kokkos_TPU_Error.hpp>
#include <TPU/Kokkos_TPU_Instance.hpp>
#include <TPU/Kokkos_TPU_StableHLO.hpp>
#include <impl/Kokkos_Error.hpp>

#include "xla/pjrt/c/pjrt_c_api.h"

#include <cstdint>
#include <vector>

namespace Kokkos::Experimental {

namespace {

PJRT_Buffer_Type to_pjrt_dtype(TPUDtype dtype) {
  switch (dtype) {
    case TPUDtype::U8: return PJRT_Buffer_Type_U8;
    case TPUDtype::S32: return PJRT_Buffer_Type_S32;
    case TPUDtype::S64: return PJRT_Buffer_Type_S64;
    case TPUDtype::F32: return PJRT_Buffer_Type_F32;
    case TPUDtype::F64: return PJRT_Buffer_Type_F64;
  }
  Kokkos::Impl::throw_runtime_exception(
      "Kokkos::Experimental::TPU: unsupported TPUDtype");
  return PJRT_Buffer_Type_INVALID;
}

size_t dtype_byte_size(TPUDtype dtype) {
  switch (dtype) {
    case TPUDtype::U8: return 1;
    case TPUDtype::S32: return 4;
    case TPUDtype::S64: return 8;
    case TPUDtype::F32: return 4;
    case TPUDtype::F64: return 8;
  }
  return 0;
}

size_t tensor_byte_size(TPUTensorArg const& arg) {
  size_t elems = 1;
  for (int64_t d : arg.dims) {
    if (d < 0) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::TPU: negative tensor dimension in "
          "TPUTensorArg");
    }
    elems *= static_cast<size_t>(d);
  }
  return elems * dtype_byte_size(arg.dtype);
}

struct PjrtBufferListGuard {
  const PJRT_Api* api = nullptr;
  std::vector<PJRT_Buffer*> buffers;

  ~PjrtBufferListGuard() {
    for (PJRT_Buffer* buf : buffers) {
      Impl::pjrt_delete_and_destroy_buffer(api, buf);
    }
  }
};

}  // namespace

void tpu_execute_stablehlo(TPU const& exec, std::string const& mlir_module,
                           std::vector<TPUTensorArg> const& inputs,
                           std::vector<TPUTensorArg> const& outputs) {
  auto* internal = exec.impl_internal_space_instance();
  if (internal == nullptr) {
    Kokkos::Impl::throw_runtime_exception(
        "Kokkos::Experimental::tpu_execute_stablehlo called on uninitialized "
        "TPU instance");
  }

  const PJRT_Api* api = internal->pjrt_api();
  PJRT_Client* client = internal->pjrt_client();
  PJRT_Device* device = internal->pjrt_device();

  PJRT_LoadedExecutable* executable =
      internal->get_or_compile_executable(mlir_module);

  PjrtBufferListGuard input_guard{api, {}};
  input_guard.buffers.reserve(inputs.size());

  for (auto const& in : inputs) {
    const size_t nbytes = tensor_byte_size(in);
    if (nbytes > 0 && in.ptr == nullptr) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::tpu_execute_stablehlo: null input pointer");
    }

    std::vector<uint8_t> staging;
    const void* host_src = in.ptr;
    if (!in.is_host && nbytes > 0) {
      staging.resize(nbytes);
      internal->copy_device_to_host(staging.data(), in.ptr, nbytes);
      host_src = staging.data();
    }

    PJRT_Client_BufferFromHostBuffer_Args buf_args{};
    buf_args.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
    buf_args.client      = client;
    buf_args.data        = host_src;
    buf_args.type        = to_pjrt_dtype(in.dtype);
    buf_args.dims        = in.dims.empty() ? nullptr : in.dims.data();
    buf_args.num_dims    = in.dims.size();
    buf_args.host_buffer_semantics =
        PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
    buf_args.device = device;

    KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(
        api, api->PJRT_Client_BufferFromHostBuffer(&buf_args));
    input_guard.buffers.push_back(buf_args.buffer);

    KOKKOS_IMPL_TPU_PJRT_AWAIT_EVENT(api, buf_args.done_with_host_buffer,
                                     "PJRT_Client_BufferFromHostBuffer(input)");
  }

  PjrtBufferListGuard output_guard{
      api, std::vector<PJRT_Buffer*>(outputs.size(), nullptr)};

  PJRT_ExecuteOptions exec_options{};
  exec_options.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;

  PJRT_Buffer* const* arg_list_ptr =
      input_guard.buffers.empty() ? nullptr : input_guard.buffers.data();
  PJRT_Buffer** out_list_ptr =
      output_guard.buffers.empty() ? nullptr : output_guard.buffers.data();
  PJRT_Event* complete_event = nullptr;

  PJRT_LoadedExecutable_Execute_Args exec_args{};
  exec_args.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
  exec_args.executable  = executable;
  exec_args.options     = &exec_options;
  exec_args.argument_lists         = &arg_list_ptr;
  exec_args.num_devices            = 1;
  exec_args.num_args               = input_guard.buffers.size();
  exec_args.output_lists           = &out_list_ptr;
  exec_args.device_complete_events = &complete_event;
  exec_args.execute_device         = nullptr;

  KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(
      api, api->PJRT_LoadedExecutable_Execute(&exec_args));

  KOKKOS_IMPL_TPU_PJRT_AWAIT_EVENT(api, complete_event,
                                   "PJRT_LoadedExecutable_Execute");

  for (size_t i = 0; i < outputs.size(); ++i) {
    auto const& out     = outputs[i];
    const size_t nbytes = tensor_byte_size(out);
    if (nbytes == 0) {
      continue;
    }
    if (out.ptr == nullptr) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::tpu_execute_stablehlo: null output pointer");
    }

    std::vector<uint8_t> staging;
    void* host_dst = out.ptr;
    if (!out.is_host) {
      staging.resize(nbytes);
      host_dst = staging.data();
    }

    PJRT_Buffer_ToHostBuffer_Args to_host_args{};
    to_host_args.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
    to_host_args.src         = output_guard.buffers[i];
    to_host_args.dst         = host_dst;
    to_host_args.dst_size    = nbytes;

    KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(
        api, api->PJRT_Buffer_ToHostBuffer(&to_host_args));
    KOKKOS_IMPL_TPU_PJRT_AWAIT_EVENT(api, to_host_args.event,
                                     "PJRT_Buffer_ToHostBuffer(output)");

    if (!out.is_host) {
      internal->copy_host_to_device(out.ptr, staging.data(), nbytes);
    }
  }
}

}  // namespace Kokkos::Experimental
