#include <cstdint>
#include <vector>

#include "sdcops.h"

void rope_fwd_bsnh(
    int bs,
    int seq,
    int num_head,
    int dim_head,
    std::uintptr_t q_ptr,
    std::uintptr_t k_ptr,
    std::uintptr_t cos_ptr,
    std::uintptr_t sin_ptr,
    std::uintptr_t q_out_ptr,
    std::uintptr_t k_out_ptr,
    std::uintptr_t stream
) {
    sdcops::rotary_embedding_BSNH((float*)q_ptr,
                                  3 * num_head * dim_head,
                                  dim_head,
                                  (float*)k_ptr,
                                  3 * num_head * dim_head,
                                  dim_head,
                                  (float*)sin_ptr,
                                  (float*)cos_ptr,
                                  (float*)q_out_ptr,
                                  num_head * dim_head,
                                  dim_head,
                                  (float*)k_out_ptr,
                                  num_head * dim_head,
                                  dim_head,
                                  bs,
                                  seq,
                                  num_head,
                                  num_head,
                                  dim_head,
                                  dim_head,
                                  true,
                                  true,
                                  DATA_BFLOAT16,
                                  DATA_BFLOAT16,
                                  reinterpret_cast<sdaaStream_t>(stream));
}

void rope_bwd_bsnh(
    int bs,
    int seq,
    int num_head,
    int dim_head,
    std::uintptr_t grad_q_out_ptr,
    std::uintptr_t grad_k_out_ptr,
    std::uintptr_t cos_ptr,
    std::uintptr_t sin_ptr,
    std::uintptr_t grad_q_ptr,
    std::uintptr_t grad_k_ptr,
    std::uintptr_t stream
) {
    sdcops::rotary_embedding_backward_BSNH((float*)grad_q_out_ptr,
                                           num_head * dim_head,
                                           dim_head,
                                           (float*)grad_k_out_ptr,
                                           num_head * dim_head,
                                           dim_head,
                                           (float*)sin_ptr,
                                           (float*)cos_ptr,
                                           (float*)grad_q_ptr,
                                           num_head * dim_head,
                                           dim_head,
                                           (float*)grad_k_ptr,
                                           num_head * dim_head,
                                           dim_head,
                                           bs,
                                           seq,
                                           num_head,
                                           num_head,
                                           dim_head,
                                           dim_head,
                                           true,
                                           true,
                                           DATA_BFLOAT16,
                                           DATA_BFLOAT16,
                                           reinterpret_cast<sdaaStream_t>(stream));
}
