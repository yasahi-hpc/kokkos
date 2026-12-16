// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOS_TPU_ERROR_HPP
#define KOKKOS_TPU_ERROR_HPP

#include <impl/Kokkos_Error.hpp>

#include "xla/pjrt/c/pjrt_c_api.h"

#include <string>

namespace Kokkos::Experimental::Impl {

inline std::string pjrt_error_message_and_destroy(const PJRT_Api* api,
                                                  PJRT_Error* err) {
  if (err == nullptr) {
    return {};
  }

  std::string message = "Unknown PJRT error";
  int code            = -1;

  if (api != nullptr) {
    if (api->PJRT_Error_Message != nullptr) {
      PJRT_Error_Message_Args msg_args{};
      msg_args.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
      msg_args.error       = err;
      api->PJRT_Error_Message(&msg_args);
      if (msg_args.message != nullptr && msg_args.message_size > 0) {
        message.assign(msg_args.message, msg_args.message_size);
      }
    }

    if (api->PJRT_Error_GetCode != nullptr) {
      PJRT_Error_GetCode_Args code_args{};
      code_args.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE;
      code_args.error       = err;
      PJRT_Error* code_err  = api->PJRT_Error_GetCode(&code_args);
      if (code_err == nullptr) {
        code = static_cast<int>(code_args.code);
      } else if (api->PJRT_Error_Destroy != nullptr) {
        PJRT_Error_Destroy_Args del_code_err{};
        del_code_err.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
        del_code_err.error       = code_err;
        api->PJRT_Error_Destroy(&del_code_err);
      }
    }

    if (api->PJRT_Error_Destroy != nullptr) {
      PJRT_Error_Destroy_Args del_args{};
      del_args.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
      del_args.error       = err;
      api->PJRT_Error_Destroy(&del_args);
    }
  }

  if (code >= 0) {
    return "[PJRT code=" + std::to_string(code) + "] " + message;
  }
  return message;
}

inline void pjrt_internal_safe_call(const PJRT_Api* api, PJRT_Error* err,
                                    const char* name, const char* file,
                                    int line) {
  if (err != nullptr) {
    std::string detail = pjrt_error_message_and_destroy(api, err);
    std::string full_msg =
        std::string("Kokkos::Experimental::TPU PJRT error in ") + name + " (" +
        file + ":" + std::to_string(line) + "): " + detail;
    Kokkos::Impl::throw_runtime_exception(full_msg);
  }
}

}  // namespace Kokkos::Experimental::Impl

#define KOKKOS_IMPL_TPU_PJRT_SAFE_CALL(api, call)                             \
  ::Kokkos::Experimental::Impl::pjrt_internal_safe_call((api), (call), #call, \
                                                        __FILE__, __LINE__)

#endif  // KOKKOS_TPU_ERROR_HPP
