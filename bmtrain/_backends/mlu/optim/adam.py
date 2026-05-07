import torch
import torch_mlu
from copy import deepcopy
from itertools import chain
from collections import defaultdict


from ..global_var import config
#from . import _function as F
import torch.optim._functional
#from .. import  C
#from .. import cncl
import inspect
from ..utils import check_torch_version


class AdamOptimizer(torch.optim.Optimizer):
    """
    Adam optimizer
    """
    _bmtrain_optimizer = True

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, hold_steps=0):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))
        if not 0.0 <= weight_decay:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

        self._hold_steps = hold_steps
        self._dummy_overflow_buf = torch.tensor([0], dtype=torch.int).to('mlu')
        self.adam_w_mode = 0

    def _on_justify_scale(self, old_scale, new_scale):
        delta = new_scale / old_scale
        for group in self.param_groups:
            for p in group['params']:
                if p in self.state:
                    state = self.state[p]
                    if len(state) > 0:
                        if p.dtype == torch.float16:
                            state['exp_avg'] *= delta
                            state['exp_avg_sq'] *= delta

    @torch.no_grad()
    def step(self, closure=None, scale=1):
        """Performs a single optimization step.
        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        The remaining arguments are deprecated, and are only retained (for the moment) for error-checking purposes.
        """

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # update parameters
        for group in self.param_groups:
            bias_correction = 0
            g_16, p_16, m_16, v_16 = [], [], [], []
            g_bf, p_bf, m_bf, v_bf = [], [], [], []
            p_main = [] 
            for p in group['params']:
                if p.grad is not None and p.requires_grad:
                    if p.grad.is_sparse:
                        raise RuntimeError('Adam does not support sparse gradients, please consider SparseAdam instead')
                    if p.dtype not in [torch.float32, torch.half, torch.bfloat16]:
                        raise RuntimeError('Adam only supports fp32, fp16 and bf16 gradients')

                    state = self.state[p]
                    # Lazy state initialization
                    if len(state) == 0:
                        state['step'] = 0
                        # Exponential moving average of gradient values
                        if p.dtype == torch.float16:
                            state['exp_avg'] = torch.zeros(p.size(), dtype=torch.float16, device=p.device) # on device
                        else:
                            state['exp_avg'] = torch.zeros(p.size(), dtype=torch.float32, device=p.device) # on device
                        # Exponential moving average of squared gradient values
                        state['exp_avg_sq'] = torch.zeros(p.size(), dtype=torch.float32, device=p.device)# on device
                  
                        if p.dtype != torch.float32:
                            state['_param_fp32'] = torch.empty(p.size(), dtype=torch.float32, device=p.device)   # on device
                            state['_param_fp32'].copy_(p)

                    # update the steps for each param group update
                    if ('maximize' in group) and (group['maximize'] is True):
                        grad = -p.grad
                    else:
                        grad = p.grad
                        
                    if p.dtype == torch.float32:
                        other_kwargs = {}
                        if 'maximize' in inspect.signature(torch.optim._functional.adam).parameters:
                            other_kwargs['maximize'] = False
                        torch.optim._functional.adam(
                            [p],
                            [grad / scale],
                            [state['exp_avg']],
                            [state["exp_avg_sq"]],
                            [],
                            [state["step"]] if check_torch_version("1.12.0") < 0 
                                else [torch.tensor(state["step"])],
                            amsgrad=False,
                            beta1=group['betas'][0],
                            beta2=group['betas'][1],
                            lr=0.0 if state["step"] < self._hold_steps else group['lr'],
                            weight_decay=group['weight_decay'],
                            eps=group['eps'],
                            **other_kwargs
                        )
                        state['step'] += 1
                    else:
                        state['step'] += 1
                        p_float_param_grad_data = p.grad.data.float()
                        p_float_param_data = p.data.float()
                        exp_avg_float = state['exp_avg'].float()
                        exp_avg_sq_float = state['exp_avg_sq'].float()
                        if p.dtype == torch.float16:
                            p_main.append(p)
                            g_16.append(p_float_param_grad_data)
                            p_16.append(p_float_param_data)
                            m_16.append(exp_avg_float)
                            v_16.append(exp_avg_sq_float)                 
                        elif p.dtype == torch.bfloat16:
                            p_main.append(p)
                            g_bf.append(p_float_param_grad_data)
                            p_bf.append(p_float_param_data)
                            m_bf.append(exp_avg_float)
                            v_bf.append(exp_avg_sq_float)
                        
            if len(g_16) > 0:   
                torch.ops.torch_mlu.fused_adam(
                    self._dummy_overflow_buf,
                    g_16,
                    p_16,
                    m_16,
                    v_16,
                    0.0 if state["step"] < self._hold_steps else group['lr'],
                    group['betas'][0],
                    group['betas'][1],
                    group['eps'],
                    state["step"] if check_torch_version("1.12.0") < 0 
                        else torch.tensor(state["step"]),
                    self.adam_w_mode,
                    bias_correction,
                    group['weight_decay'])
                for p1, p2 in zip(p_main, p_16):
                    p1.data.copy_(p2)

            if len(g_bf) > 0:   
                torch.ops.torch_mlu.fused_adam(
                    self._dummy_overflow_buf,
                    g_bf,
                    p_bf,
                    m_bf,
                    v_bf,
                    0.0 if state["step"] < self._hold_steps else group['lr'],
                    group['betas'][0],
                    group['betas'][1],
                    group['eps'],
                    state["step"] if check_torch_version("1.12.0") < 0 
                        else torch.tensor(state["step"]),
                    self.adam_w_mode,
                    bias_correction,
                    group['weight_decay'])
                for p1, p2 in zip(p_main, p_bf):
                    p1.data.copy_(p2)

        return loss

    def load_state_dict(self, state_dict: dict) -> None:
        r"""Loads the optimizer state.

        Args:
            state_dict (dict): optimizer state. Should be an object returned
                from a call to :meth:`state_dict`.
        """
        # deepcopy, to be consistent with module API
        state_dict = deepcopy(state_dict)
        # Validate the state_dict
        groups = self.param_groups
        saved_groups = state_dict['param_groups']

        if len(groups) != len(saved_groups):
            raise ValueError("loaded state dict has a different number of "
                             "parameter groups")
        param_lens = (len(g['params']) for g in groups)
        saved_lens = (len(g['params']) for g in saved_groups)
        if any(p_len != s_len for p_len, s_len in zip(param_lens, saved_lens)):
            raise ValueError("loaded state dict contains a parameter group "
                             "that doesn't match the size of optimizer's group")

        # Update the state
        id_map = {old_id: p for old_id, p in
                  zip(chain.from_iterable((g['params'] for g in saved_groups)),
                      chain.from_iterable((g['params'] for g in groups)))}

        # Copy state assigned to params (and cast tensors to appropriate types).
        # State that is not assigned to params is copied as is (needed for
        # backward compatibility).
        state = defaultdict(dict)
        for k, v in state_dict['state'].items():
            if k in id_map:
                param = id_map[k]

                if param.dtype != torch.float32 and "_param_fp32" not in v:
                    v["_param_fp32"] = torch.empty(param.size(), dtype=torch.float32, device=param.device)
                    v["_param_fp32"].copy_(param)

                for name, dtype in [("exp_avg", torch.float16 if param.dtype == torch.float16 else torch.float32), ("exp_avg_sq", torch.float32), ("_param_fp32", torch.float32)]:
                    if name in v:
                        v[name] = v[name].to(param.device).to(dtype)

                state[param] = v
            else:
                state[k] = v

        # Update parameter groups, setting their 'params' value
        def update_group(group, new_group):
            new_group['params'] = group['params']
            return new_group
        param_groups = [
            update_group(g, ng) for g, ng in zip(groups, saved_groups)]
        self.__setstate__({'state': state, 'param_groups': param_groups})

    #TODO zero_grad(set_to_none=True) makes optimizer crashed, maybe the reason of grad accu
    def zero_grad(self, set_to_none: bool = False):
        super().zero_grad(set_to_none=set_to_none)
