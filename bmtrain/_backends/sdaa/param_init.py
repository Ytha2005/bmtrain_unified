from typing import Generator, Iterable, List, Tuple
import torch
import torch_sdaa
from .block_layer import Block
from .parameter import DistributedParameter
from .global_var import config
from .random import get_rng_tracker

def init_distributed_parameter(params : Iterable[torch.nn.Parameter]):
    for param in params:
        if not isinstance(param, DistributedParameter):
            continue
        if param._init_method is None:
            continue
        with torch.no_grad():
            if param._original_shape == param.shape:
                tmp = param.data.view(param._original_shape)
            else:
                tmp = param.data
                
            if param._tp_mode and param._tp_split_dim >= 0:
                with get_rng_tracker().fork():
                    param._init_method(tmp)
            else:
                param._init_method(tmp)

def iterate_parameters(model : torch.nn.Module):
    for kw, val in model._parameters.items():
        if hasattr(val,"_in_block") and val._in_block:
            return []
        yield val

def init_parameters(model : torch.nn.Module):
    """
    Initialize the parameters of the model by calling the init_method of the distributed parameters.
    """

    modules = model.named_modules()
    for module_prefix, module in modules:
        if isinstance(module, Block):
            module.init_parameters()
        else:
            init_distributed_parameter( iterate_parameters(module) )
    
    current_stream = torch.sdaa.current_stream()
    config['load_stream'].wait_stream(current_stream)

def grouped_parameters(model : torch.nn.Module) -> Generator[Tuple[str, List[torch.nn.Parameter]], None, None]:
    """
    Iterate over the parameters of the model grouped by the group name.
    This is similar to `torch.nn.Module.named_parameters()` .
    """

    ret : List[torch.nn.Parameter] = {}
    for module in model.modules():
        if isinstance(module, Block):
            for kw, params in module.grouped_parameters():
                if kw not in ret:
                    ret[kw] = []
                ret[kw].extend(params)
        else:
            for param in module._parameters.values():
                group = None
                if isinstance(param, DistributedParameter):
                    group = param.group
                if group not in ret:
                    ret[group] = []
                ret[group].append(param)
    for kw, val in ret.items():
        yield kw, val

