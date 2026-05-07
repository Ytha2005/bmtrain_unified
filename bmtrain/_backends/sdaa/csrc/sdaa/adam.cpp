#include <cstdint>
#include <vector>

#include "sdcops.h"

void adam_fp16_launcher(int n, std::uintptr_t param_fp32,
                        std::uintptr_t param_fp16, std::uintptr_t g_fp16,
                        std::uintptr_t m_fp16, std::uintptr_t v_fp32,
                        float beta1, float beta2, float eps, float lr,
                        float scale, float weight_decay, float bias_correction1,
                        float bias_correction2, uintptr_t stream) {
  void* device_input[5] = {
      reinterpret_cast<void*>(param_fp32), reinterpret_cast<void*>(g_fp16),
      reinterpret_cast<void*>(m_fp16), reinterpret_cast<void*>(v_fp32),
      reinterpret_cast<void*>(param_fp16)};
  sdcops::bmt_adamw_out(n, device_input, beta1, beta2, eps, lr, scale,
                       weight_decay, bias_correction1, bias_correction2,
                       DATA_HALF, reinterpret_cast<sdaaStream_t>(stream));
}

void adam_bf16_launcher(int n, std::uintptr_t param_fp32,
                        std::uintptr_t param_bf16, std::uintptr_t g_bf16,
                        std::uintptr_t m_fp32, std::uintptr_t v_fp32,
                        float beta1, float beta2, float eps, float lr,
                        float scale, float weight_decay, float bias_correction1,
                        float bias_correction2, uintptr_t stream) {
    void* device_input[5] = {
      reinterpret_cast<void*>(param_fp32), reinterpret_cast<void*>(g_bf16),
      reinterpret_cast<void*>(m_fp32), reinterpret_cast<void*>(v_fp32),
      reinterpret_cast<void*>(param_bf16)};
  sdcops::bmt_adamw_out(n, device_input, beta1, beta2, eps, lr, scale,
                       weight_decay, bias_correction1, bias_correction2,
                       DATA_BFLOAT16, reinterpret_cast<sdaaStream_t>(stream));                        
                        }