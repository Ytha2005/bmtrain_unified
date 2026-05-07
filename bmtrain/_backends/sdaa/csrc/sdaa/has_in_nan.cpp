#include <cstdint>
#include <vector>

#include "sdcops.h"

void has_nan_inf_fp16_launcher(int32_t n, std::uintptr_t g_fp16,
                               std::uintptr_t mid, std::uintptr_t out,
                               std::uintptr_t stream) {
  if (n <= 0) return;
}

void has_nan_inf_multi(int32_t num, std::vector<std::uintptr_t> pointers,
                       std::vector<int64_t> sizes, std::uintptr_t buffer,
                       std::uintptr_t ret, DataTypes_t dtype,
                       uintptr_t stream) {
  if (num <= 0) return;
  auto size_ptr_ = reinterpret_cast<int64_t*>(buffer);
  auto ptrs_ = size_ptr_ + num;
  auto ret_ = reinterpret_cast<bool*>(ret);
  sdaaMemcpy(ptrs_, pointers.data(), pointers.size() * sizeof(void*),
             sdaaMemcpyHostToDevice);
  sdaaMemcpy(size_ptr_, sizes.data(), sizes.size() * sizeof(int64_t),
             sdaaMemcpyHostToDevice);
  sdcops::bmt_multi_t_fusedCheckFinite(
      static_cast<int>(num), size_ptr_, reinterpret_cast<void**>(ptrs_), ret_,
      dtype, reinterpret_cast<sdaaStream_t>(stream));
}

void has_nan_inf_float(int32_t num, std::vector<std::uintptr_t> pointers,
                       std::vector<int64_t> sizes, std::uintptr_t buffer,
                       std::uintptr_t ret, uintptr_t stream) {
  has_nan_inf_multi(num, pointers, sizes, buffer, ret, DATA_FLOAT, stream);
}

void has_nan_inf_fp16(int32_t num, std::vector<std::uintptr_t> pointers,
                      std::vector<int64_t> sizes, std::uintptr_t buffer,
                      std::uintptr_t ret, uintptr_t stream) {
  has_nan_inf_multi(num, pointers, sizes, buffer, ret, DATA_HALF, stream);
}

void has_nan_inf_bf16(int32_t num, std::vector<std::uintptr_t> pointers,
                      std::vector<int64_t> sizes, std::uintptr_t buffer,
                      std::uintptr_t ret, uintptr_t stream) {
  has_nan_inf_multi(num, pointers, sizes, buffer, ret, DATA_BFLOAT16, stream);
}

void has_nan_inf_bf16_launcher(int32_t n, std::uintptr_t g_bf16,
                               std::uintptr_t mid, std::uintptr_t out,
                               std::uintptr_t stream) {
  if (n <= 0) return;
}

int is_bf16_supported() {
  // NO BF16 for sdaa now
  return 1;
}