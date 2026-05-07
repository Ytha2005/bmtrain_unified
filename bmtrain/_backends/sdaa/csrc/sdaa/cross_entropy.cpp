#include <cstdint>

void cross_entropy_forward_fp16_launcher(
    int32_t m, int32_t n, std::uintptr_t input, std::uintptr_t target,
    std::uintptr_t softmax, std::uintptr_t output, int32_t ignore_index,
    std::uintptr_t stream) {}

void cross_entropy_forward_bf16_launcher(
    int32_t m, int32_t n, std::uintptr_t input, std::uintptr_t target,
    std::uintptr_t softmax, std::uintptr_t output, int32_t ignore_index,
    std::uintptr_t stream) {}

void cross_entropy_backward_inplace_fp16_launcher(
    int32_t m, int32_t n, std::uintptr_t grad_output, std::uintptr_t target,
    std::uintptr_t x, int32_t ignore_index, std::uintptr_t stream) {}

void cross_entropy_backward_inplace_bf16_launcher(
    int32_t m, int32_t n, std::uintptr_t grad_output, std::uintptr_t target,
    std::uintptr_t x, int32_t ignore_index, std::uintptr_t stream) {}

void fused_softmax_inplace_fp16_launcher(int32_t m, int32_t n,
                                         std::uintptr_t logits,
                                         std::uintptr_t max_logits,
                                         std::uintptr_t sum_exp_logits,
                                         std::uintptr_t stream) {}

void fused_softmax_inplace_bf16_launcher(int32_t m, int32_t n,
                                         std::uintptr_t logits,
                                         std::uintptr_t max_logits,
                                         std::uintptr_t sum_exp_logits,
                                         std::uintptr_t stream) {}

void fused_sumexp_fp16_launcher(int32_t m, int32_t n, std::uintptr_t logits,
                                std::uintptr_t max_logits,
                                std::uintptr_t sum_exp_logits,
                                std::uintptr_t stream) {}

void fused_sumexp_bf16_launcher(int32_t m, int32_t n, std::uintptr_t logits,
                                std::uintptr_t max_logits,
                                std::uintptr_t sum_exp_logits,
                                std::uintptr_t stream) {}
