from .. import C
import torch
import torch_sdaa
import torch.nn.functional as F
import bmtrain as bmt

def rope_fwd(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    bs,num_head,seq,dim_head = q.size()
    q_out = torch.empty((bs, seq, num_head, dim_head), dtype = q.dtype, device="sdaa")
    k_out = torch.empty((bs, seq, num_head, dim_head), dtype = k.dtype, device="sdaa")
    sdaa_stream = torch.sdaa.current_stream().sdaa_stream
    C.fused_rope_forward_bf16(
        bs,
        seq,
        num_head,
        dim_head,
        q.data_ptr(),
        k.data_ptr(),
        cos.data_ptr(),
        sin.data_ptr(),
        q_out.data_ptr(),
        k_out.data_ptr(),
        sdaa_stream
    )
    return q_out.transpose(1,2), k_out.transpose(1,2)

def rope_bwd(grad_q_out: torch.Tensor, grad_k_out: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    bs,num_head,seq,dim_head = grad_q_out.size()
    grad_q = torch.empty((bs, seq, num_head, dim_head), dtype = grad_q_out.dtype, device="sdaa")
    grad_k = torch.empty((bs, seq, num_head, dim_head), dtype = grad_k_out.dtype, device="sdaa")
    sdaa_stream = torch.sdaa.current_stream().sdaa_stream
    C.fused_rope_backward_bf16(
        bs,
        seq,
        num_head,
        dim_head,
        grad_q_out.data_ptr(),
        grad_k_out.data_ptr(),
        cos.data_ptr(),
        sin.data_ptr(),
        grad_q.data_ptr(),
        grad_k.data_ptr(),
        sdaa_stream
    )
    return grad_q.transpose(1,2), grad_k.transpose(1,2)

class OpRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        ctx.save_for_backward(cos, sin)
        return rope_fwd(q, k, cos, sin)

    @staticmethod
    def backward(ctx, grad_q_out, grad_k_out):
        cos, sin = ctx.saved_tensors
        grad_cos = grad_sin = None
        print(cos.requires_grad, sin.requires_grad)
        grad_q, grad_k = rope_bwd(grad_q_out, grad_k_out, cos, sin)
        return grad_q, grad_k, grad_cos, grad_sin
