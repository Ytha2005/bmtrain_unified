import torch
import torch_sdaa
from . import distributed, tccl
from .global_var import config
import warnings

def synchronize():
    """
    Synchronize all the workers across all nodes. (both CPU and GPU are synchronized)
    """
    if not config["initialized"]:
        raise RuntimeError("BMTrain is not initialized")

    with torch.sdaa.stream(config['barrier_stream']):
        barrier = torch.sdaa.FloatTensor([1])
        tccl.allReduce(barrier.storage(), barrier.storage(), 'sum', config['comm'])
    config['barrier_stream'].synchronize()

def wait_loader():
    if not config["initialized"]:
        raise RuntimeError("BMTrain is not initialized")

    # wait lastest loader event, and set a new one
    config['load_event'].synchronize()
    config['calc_stream'].record_event(config['load_event'])


def sum_loss(loss : torch.Tensor):
    """
    Sum the loss across all workers.

    This is a helper function to reduce the loss across all workers.
    """
    warnings.warn("bmtrain.sum_loss is deprecated and will be removed in later version. Use bmtrain.distributed.all_reduce instead.", DeprecationWarning)
    return distributed.all_reduce(loss, "sum") / config['world_size']

def gather_result(result: torch.Tensor):
    warnings.warn("bmtrain.gather_result is deprecated and will be removed in later version. Use bmtrain.distributed.all_gather instead.", DeprecationWarning)
    if result.storage_offset() != 0 or result.storage().size() != result.numel():
        # Create a clone of the original tensor if it's a slice
        result = result.clone()
        
    output_sdaa = True
    if not result.device.type == "sdaa":
        result = result.to("sdaa")
        output_sdaa = False
    ret = torch.empty((result.shape[0]*config['world_size'], *list(result.shape[1:])), device=result.device, dtype=result.dtype)
    tccl.allGather(
        result.storage(),
        ret.storage(),
        config['comm']
    )
    if output_sdaa:
        return ret
    else:
        return ret.cpu()
