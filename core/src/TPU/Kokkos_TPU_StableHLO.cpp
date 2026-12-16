// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#define KOKKOS_IMPL_PUBLIC_INCLUDE

#include <TPU/Kokkos_TPU_Error.hpp>
#include <TPU/Kokkos_TPU_Instance.hpp>
#include <TPU/Kokkos_TPU_StableHLO.hpp>
#include <impl/Kokkos_Error.hpp>

#include "xla/pjrt/c/pjrt_c_api.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace Kokkos::Experimental {

namespace {

PJRT_Buffer_Type to_pjrt_dtype(TPUDtype dtype) {
  switch (dtype) {
    case TPUDtype::PRED: return PJRT_Buffer_Type_PRED;
    case TPUDtype::U8: return PJRT_Buffer_Type_U8;
    case TPUDtype::BF16: return PJRT_Buffer_Type_BF16;
    case TPUDtype::S32: return PJRT_Buffer_Type_S32;
    case TPUDtype::U32: return PJRT_Buffer_Type_U32;
    case TPUDtype::S64: return PJRT_Buffer_Type_S64;
    case TPUDtype::U64: return PJRT_Buffer_Type_U64;
    case TPUDtype::F32: return PJRT_Buffer_Type_F32;
    case TPUDtype::F64: return PJRT_Buffer_Type_F64;
  }
  Kokkos::Impl::throw_runtime_exception(
      "Kokkos::Experimental::TPU: unsupported TPUDtype");
  return PJRT_Buffer_Type_INVALID;
}

size_t dtype_byte_size(TPUDtype dtype) {
  switch (dtype) {
    case TPUDtype::PRED: return 1;
    case TPUDtype::U8: return 1;
    case TPUDtype::BF16: return 2;
    case TPUDtype::S32: return 4;
    case TPUDtype::U32: return 4;
    case TPUDtype::S64: return 8;
    case TPUDtype::U64: return 8;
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

struct PjrtEventGuard {
  const PJRT_Api* api = nullptr;
  PJRT_Event* event   = nullptr;

  PJRT_Event* release() noexcept {
    PJRT_Event* e = event;
    event         = nullptr;
    return e;
  }

  ~PjrtEventGuard() {
    if (event != nullptr && api != nullptr) {
      if (api->PJRT_Event_Await != nullptr) {
        PJRT_Event_Await_Args await_args{};
        await_args.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE;
        await_args.event       = event;
        PJRT_Error* err        = api->PJRT_Event_Await(&await_args);
        if (err != nullptr) {
          (void)Impl::pjrt_error_message_and_destroy(api, err);
        }
      }
      if (api->PJRT_Event_Destroy != nullptr) {
        PJRT_Event_Destroy_Args destroy_args{};
        destroy_args.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE;
        destroy_args.event       = event;
        PJRT_Error* err          = api->PJRT_Event_Destroy(&destroy_args);
        if (err != nullptr) {
          (void)Impl::pjrt_error_message_and_destroy(api, err);
        }
      }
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

  std::vector<PJRT_Buffer*> arg_buffers;
  arg_buffers.reserve(inputs.size());
  PjrtBufferListGuard temp_input_guard{api, {}};
  temp_input_guard.buffers.reserve(inputs.size());

  for (auto const& in : inputs) {
    const PJRT_Buffer_Type pjrt_type = to_pjrt_dtype(in.dtype);
    const size_t nbytes              = tensor_byte_size(in);

    if (!in.is_host) {
      bool caller_owns = false;
      PJRT_Buffer* buf = internal->acquire_typed_input_buffer(
          in.ptr, static_cast<int>(pjrt_type), in.dims, caller_owns,
          arg_buffers);
      arg_buffers.push_back(buf);
      if (caller_owns) {
        temp_input_guard.buffers.push_back(buf);
      }
      continue;
    }

    if (nbytes > 0 && in.ptr == nullptr) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::tpu_execute_stablehlo: null host input "
          "pointer");
    }

    PJRT_Client_BufferFromHostBuffer_Args buf_args{};
    buf_args.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE;
    buf_args.client      = client;
    buf_args.data        = in.ptr;
    buf_args.type        = pjrt_type;
    buf_args.dims        = in.dims.empty() ? nullptr : in.dims.data();
    buf_args.num_dims    = in.dims.size();
    buf_args.host_buffer_semantics =
        PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
    buf_args.device = device;

    KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(
        api, api->PJRT_Client_BufferFromHostBuffer(&buf_args));
    internal->record_external_h2d_transfer();
    temp_input_guard.buffers.push_back(buf_args.buffer);
    arg_buffers.push_back(buf_args.buffer);

    KOKKOS_IMPL_TPU_PJRT_AWAIT_EVENT(api, buf_args.done_with_host_buffer,
                                     "PJRT_Client_BufferFromHostBuffer(input)");
  }

  PjrtBufferListGuard output_guard{
      api, std::vector<PJRT_Buffer*>(outputs.size(), nullptr)};

  PJRT_ExecuteOptions exec_options{};
  exec_options.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;

  PJRT_Buffer* const* arg_list_ptr =
      arg_buffers.empty() ? nullptr : arg_buffers.data();
  PJRT_Buffer** out_list_ptr =
      output_guard.buffers.empty() ? nullptr : output_guard.buffers.data();
  PJRT_Event* complete_event = nullptr;

  PJRT_LoadedExecutable_Execute_Args exec_args{};
  exec_args.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE;
  exec_args.executable  = executable;
  exec_args.options     = &exec_options;
  exec_args.argument_lists         = &arg_list_ptr;
  exec_args.num_devices            = 1;
  exec_args.num_args               = arg_buffers.size();
  exec_args.output_lists           = &out_list_ptr;
  exec_args.device_complete_events = &complete_event;
  exec_args.execute_device         = nullptr;

  KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(
      api, api->PJRT_LoadedExecutable_Execute(&exec_args));
  PjrtEventGuard event_guard{api, complete_event};

  bool has_host_output = false;
  PjrtBufferListGuard deferred_guard{api, {}};
  deferred_guard.buffers.reserve(temp_input_guard.buffers.size() +
                                 outputs.size());

  // Attach all device outputs directly into their TPUSpace allocations.
  // Any previously resident buffers that are replaced are deferred until
  // `complete_event` completes (safe for in-place updates like y = a*x + y).
  for (size_t i = 0; i < outputs.size(); ++i) {
    auto const& out = outputs[i];
    if (out.is_host) {
      has_host_output = true;
      continue;
    }

    const PJRT_Buffer_Type pjrt_type = to_pjrt_dtype(out.dtype);
    PJRT_Buffer* out_buf             = output_guard.buffers[i];
    output_guard.buffers[i]          = nullptr;
    internal->attach_typed_output_buffer(
        out.ptr, static_cast<int>(pjrt_type), out.dims, out_buf,
        &deferred_guard.buffers);
  }

  // Move temporary input buffers (e.g., host scalars) into deferred_guard so
  // they remain alive until `complete_event` finishes.
  for (PJRT_Buffer* buf : temp_input_guard.buffers) {
    deferred_guard.buffers.push_back(buf);
  }
  temp_input_guard.buffers.clear();

  // Enqueue the async execution event and transfer ownership of deferred
  // buffers to TPUInternal's pending event queue.
  internal->enqueue_pending_event(event_guard.release(),
                                  "PJRT_LoadedExecutable_Execute",
                                  std::move(deferred_guard.buffers));
  deferred_guard.buffers.clear();

  if (!has_host_output) {
    // Fully asynchronous device launch: caller may chain additional ops or
    // synchronize via TPU::fence() / Kokkos::fence() / Kokkos::deep_copy().
    return;
  }

  // For host outputs, initiate D2H copies and drain all pending events before
  // returning so the caller can read host output buffers immediately.
  for (size_t i = 0; i < outputs.size(); ++i) {
    auto const& out = outputs[i];
    if (!out.is_host) {
      continue;
    }
    const size_t nbytes = tensor_byte_size(out);
    if (nbytes == 0) {
      continue;
    }
    if (out.ptr == nullptr) {
      Kokkos::Impl::throw_runtime_exception(
          "Kokkos::Experimental::tpu_execute_stablehlo: null host output "
          "pointer");
    }

    std::vector<int64_t> minor_to_major;
    PJRT_Buffer_MemoryLayout host_layout{};
    PJRT_Buffer_ToHostBuffer_Args to_host_args{};
    to_host_args.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE;
    to_host_args.src         = output_guard.buffers[i];
    to_host_args.dst         = out.ptr;
    to_host_args.dst_size    = nbytes;
    if (out.dims.size() >= 2) {
      minor_to_major.resize(out.dims.size());
      for (size_t d = 0; d < out.dims.size(); ++d) {
        minor_to_major[d] = static_cast<int64_t>(out.dims.size() - 1 - d);
      }
      host_layout.struct_size = PJRT_Buffer_MemoryLayout_STRUCT_SIZE;
      host_layout.type        = PJRT_Buffer_MemoryLayout_Type_Tiled;
      host_layout.tiled.struct_size =
          PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
      host_layout.tiled.minor_to_major      = minor_to_major.data();
      host_layout.tiled.minor_to_major_size = minor_to_major.size();
      host_layout.tiled.num_tiles           = 0;
      to_host_args.host_layout              = &host_layout;
    }

    KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(
        api, api->PJRT_Buffer_ToHostBuffer(&to_host_args));
    internal->record_external_d2h_transfer();
    KOKKOS_IMPL_TPU_PJRT_AWAIT_EVENT(api, to_host_args.event,
                                     "PJRT_Buffer_ToHostBuffer(output)");
  }

  internal->drain_pending_events();
}

}  // namespace Kokkos::Experimental
