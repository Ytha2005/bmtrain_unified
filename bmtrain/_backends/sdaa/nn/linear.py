import torch
import torch_sdaa
import torch.nn.functional as F
import bmtrain as bmt
from ..layer import DistributedModule

class LmHeadLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias=None):
        x_half = x.to(weight.dtype)
        weight_half = weight
        ctx.save_for_backward(x_half, weight_half, bias)
        return F.linear(x_half, weight_half, bias)

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias = ctx.saved_tensors
        grad_x = grad_weight = grad_bias = None
        actual_scale = 4096.
        scale = bmt.config["lmhead_scale"] if bmt.config["lmhead_scale"] > 0 else 1
        scale = 65504. / scale
        while actual_scale > 1:
            if scale >= actual_scale:
                break
            actual_scale = actual_scale / 2
        # if actual_scale != 4096.:
        #     print(f"{bmt.rank()} scale is {actual_scale}")
        scale = actual_scale
        grad_output_ = (grad_output * scale).to(weight.dtype) 
        grad_x = torch.empty_like(x, dtype=weight.dtype if weight.dtype == torch.bfloat16 else torch.float32)
        torch.matmul(grad_output_, weight, out=grad_x)
        # grad_x = F.linear(grad_output_half, weight.t()) * (1 / scale)
        grad_x = (grad_x* (1 / scale)).half()
        grad_weight = torch.empty_like(weight, dtype=weight.dtype if weight.dtype == torch.bfloat16 else torch.float32)
        torch.mm(grad_output_.reshape(-1,
            grad_output.shape[-1]).t(), x.reshape(-1, x.shape[-1]), out=grad_weight) 
        grad_weight *= (1 / scale)
        grad_weight = grad_weight.to(weight.dtype) 
        if bias is not None and bias.requires_grad:
            grad_bias = grad_output.reshape(-1, grad_output.shape[-1]).sum(0)
        return grad_x, grad_weight, grad_bias
class OpLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias=None):
        ctx.save_for_backward(x, weight, bias)
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias = ctx.saved_tensors
        grad_x = grad_weight = grad_bias = None
        if x.requires_grad:
            grad_x = grad_output.matmul(weight)
        if weight.requires_grad:
            dim = grad_output.dim()
            grad_weight = grad_output.reshape(-1,
                grad_output.shape[-1]).t().matmul(x.reshape(-1, x.shape[-1]))
        if bias is not None and bias.requires_grad:
            grad_bias = grad_output.reshape(-1, grad_output.shape[-1]).sum(0)
        return grad_x, grad_weight, grad_bias

class Linear(DistributedModule):
    def __init__(self, in_features : int, out_features: int, bias: bool = True, dtype = None) -> None:
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.weight = bmt.DistributedParameter(torch.empty(out_features, in_features, dtype=dtype, device="sdaa"), init_method=torch.nn.init.xavier_normal_)
        if bias:
            self.bias = bmt.DistributedParameter(torch.empty(out_features, dtype=dtype, device="sdaa"), init_method=torch.nn.init.zeros_)
        else:
            self.register_parameter('bias', None)
    
    def forward(self, input):
        return OpLinear.apply(input, self.weight, self.bias)

    def extra_repr(self) -> str:
        return 'in_features={}, out_features={}, bias={}'.format(
            self.in_features, self.out_features, self.bias is not None
        )
