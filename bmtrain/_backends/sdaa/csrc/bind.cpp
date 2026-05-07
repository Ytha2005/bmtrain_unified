#include "include/bind.hpp"

PYBIND11_MODULE(C, m) {
    m.def("to_fp16_from_fp32", &fp16_from_fp32_value_launcher, "convert");
    m.def("to_bf16_from_fp32", &bf16_from_fp32_value_launcher, "convert");
    m.def("is_bf16_supported", &is_bf16_supported, "whether bf16 supported");
    m.def("has_nan_inf_fp16_launcher", &has_nan_inf_fp16_launcher, "has nan inf");
    m.def("has_nan_inf_float", &has_nan_inf_float, "has nan inf with multi-tensor");
    m.def("has_nan_inf_fp16", &has_nan_inf_fp16, "has nan inf with multi-tensor");
    m.def("has_nan_inf_bf16", &has_nan_inf_fp16, "has nan inf with multi-tensor");
    m.def("has_nan_inf_bf16_launcher", &has_nan_inf_bf16_launcher, "has nan inf bf16");
    m.def("adam_fp16_launcher", &adam_fp16_launcher, "adam function cpu");
    m.def("adam_bf16_launcher", &adam_bf16_launcher, "adam function cpu");
    m.def("adam_cpu_fp16_launcher", &adam_cpu_fp16_launcher, "adam function cpu");
    m.def("adam_cpu_bf16_launcher", &adam_cpu_bf16_launcher, "adam function cpu");
    m.def("cross_entropy_forward_fp16_launcher", &cross_entropy_forward_fp16_launcher, "cross entropy forward");
    m.def("cross_entropy_forward_bf16_launcher", &cross_entropy_forward_bf16_launcher, "cross entropy forward");
    m.def("cross_entropy_backward_inplace_fp16_launcher", &cross_entropy_backward_inplace_fp16_launcher, "cross entropy backward inplace");
    m.def("cross_entropy_backward_inplace_bf16_launcher", &cross_entropy_backward_inplace_bf16_launcher, "cross entropy backward inplace");
    m.def("fused_sumexp_fp16_launcher", &fused_sumexp_fp16_launcher, "sum exp");
    m.def("fused_sumexp_bf16_launcher", &fused_sumexp_bf16_launcher, "sum exp");
    m.def("fused_softmax_inplace_fp16_launcher", &fused_softmax_inplace_fp16_launcher, "softmax inplace");
    m.def("fused_softmax_inplace_bf16_launcher", &fused_softmax_inplace_bf16_launcher, "softmax inplace");
    m.def("fused_rope_forward_bf16", &rope_fwd_bsnh, "rope forward");
    m.def("fused_rope_backward_bf16", &rope_bwd_bsnh, "rope backward");
    m.def("tcclGetUniqueId", &pyTCCLGetUniqueID, "tccl get unique ID");
    m.def("tcclCommInitRank", &pyTCCLCommInitRank, "tccl init rank");
    m.def("tcclCommDestroy", &pyTCCLCommDestroy, "tccl delete rank");
    m.def("tcclAllGather", &pyTCCLAllGather, "tccl all gather");
    m.def("tcclAllReduce", &pyTCCLAllReduce, "tccl all reduce");
    m.def("tcclBroadcast", &pyTCCLBroadcast, "tccl broadcast");
    m.def("tcclReduce", &pyTCCLReduce, "tccl reduce");
    m.def("tcclReduceScatter", &pyTCCLReduceScatter, "tccl reduce scatter");
    m.def("tcclGroupStart", &pyTCCLGroupStart, "tccl group start");
    m.def("tcclGroupEnd", &pyTCCLGroupEnd, "tccl group end");
    m.def("tcclSend", &pyTCCLSend, "tccl send");
    m.def("tcclRecv", &pyTCCLRecv, "tccl recv");
    m.def("tcclCommCount", &pyTCCLCommCount, "tccl comm count");
    m.def("tcclCommUserRank", &pyTCCLCommUserRank, "tccl comm user rank");
}
