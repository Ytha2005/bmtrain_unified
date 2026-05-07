from typing import Callable, Iterable, Optional
import torch
import torch_mlu
from .utils import round_up
from .global_var import config
from . import cncl
from .distributed import all_gather

class DistributedParameter(torch.nn.Parameter):
    r"""
    DistributedParameter is a subclass of torch.nn.Parameter.

    It scatters the tensor to all the nodes and gathers them when needed.

    Args:
        data (Tensor): parameter tensor.
        requires_grad (bool, optional): if the parameter requires gradient.
        init_method (Callable[['DistributedParameter'], None], optional): the method to initialize the parameter.
        group (str, optional): the group name of the parameter.

    **Note**: DistributedParameter must be on the CUDA device. It will transfer the data to device automatically when `__init__` called.

    """
    
    _original_shape : torch.Size
    _start_partition : int
    _end_partition : int
    _init_method : Optional[Callable[['DistributedParameter'], None]]
    _in_block: bool
    _group : Optional[str]

    def __new__(cls,
            data : torch.Tensor, 
            requires_grad : bool = True, 
            init_method : Optional[Callable[['DistributedParameter'], None]] = None,
            group : Optional[str] = None,
            tp_mode : bool = False,
            tp_split_dim : int = -1,
        ):
        if not config["initialized"]:
            raise RuntimeError("BMTrain is not initialized")

        num_of_elements = data.numel()

        mlu_tensor = torch.tensor([], dtype=data.dtype, device="mlu") 
        if tp_mode:
            comm = config['tp_zero_comm']
        else:
            comm = config['zero_comm']
        world_size = cncl.commCount(comm)
        rank = cncl.commRank(comm)
        mlu_storage_size = round_up(num_of_elements, world_size) // world_size

        original_shape = data.size()
        tp_original_shape = original_shape 
        if tp_mode and tp_split_dim >= 0:
            tp_original_shape = list(original_shape)
            tp_original_shape[tp_split_dim] *= config['tp_size']

        mlu_storage = mlu_tensor.storage_type()(mlu_storage_size)

        start_of_partition = mlu_storage_size * rank
        end_of_partition = min(num_of_elements, mlu_storage_size * (rank + 1))

        # FX: mlu_tensor_size < 0 if num_of_elements is too small
        mlu_tensor_size = max(end_of_partition - start_of_partition, 0)

        mlu_tensor.set_(mlu_storage, 0, (mlu_tensor_size,))
        mlu_tensor.copy_(data.view(-1)[start_of_partition: end_of_partition])
        ret = torch.Tensor._make_subclass(cls, mlu_tensor, requires_grad)
        
        setattr(ret, "_original_shape", original_shape)
        setattr(ret, "_start_partition", start_of_partition)
        setattr(ret, "_end_partition", end_of_partition)
        setattr(ret, "_init_method", init_method)
        setattr(ret, "_in_block", False)
        setattr(ret, "_group", group if not tp_mode else "tp")
        
        setattr(ret, "_tp_mode", tp_mode)
        setattr(ret, "_zero_comm", comm)
        setattr(ret, "_tp_split_dim", tp_split_dim)
        setattr(ret, "_tp_original_shape", tp_original_shape)
        return ret
    
    @property
    def group(self):
        """The group name of the distributed parameter."""

        return self._group

    def gather(self) -> torch.Tensor:
        """Gather the data from all the distributed nodes.

        Return:
            torch.Tensor: The gathered data.
        
        """
        with torch.mlu.stream(config['load_stream']):
            output_tensor = OpAllGather.apply(self)
        current_stream = torch.mlu.current_stream()
        output_tensor.record_stream( current_stream )
        current_stream.wait_stream(config['load_stream'])
        return output_tensor

    def gather_all(self) -> torch.tensor:
        zero_param = self.gather()
        if config['tp_size'] > 1 and self._tp_split_dim >= 0:
            output_tensor = all_gather(zero_param, config['tp_comm'])
            if self._tp_split_dim == 1:
                output_list = output_tensor.chunk(config['tp_size'], dim=0)
                output = torch.cat(output_list, dim=output_list[0].dim()-1).flatten(0,1)
                return output
            else:
                return output_tensor.flatten(0,1)
        else:
            return zero_param

    def tp_gather(self) -> torch.tensor:
        if config['tp_size'] > 1 and self._tp_split_dim >= 0:
            output_tensor = all_gather(self, config['tp_comm'])
            if self._tp_split_dim == 1:
                output_list = output_tensor.chunk(config['tp_size'], dim=0)
                output = torch.cat(output_list, dim=output_list[0].dim()-1).flatten(0,1)
                return output
            else: 
                return output_tensor.flatten(0,1)
        else:
            return self

    def _copy_data(self, data : torch.Tensor):
        self.data.copy_(data.view(-1)[self._start_partition : self._end_partition])
    
class OpAllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value : DistributedParameter):
        assert isinstance(value, DistributedParameter)
        comm = value._zero_comm #config['zero_comm']
        world_size = cncl.commCount(comm)
        ctx.comm = comm
        ctx.world_size = world_size

        partition_size = value.storage().size()
        global_size = partition_size * world_size

        storage = value.storage_type()(global_size)
        
        cncl.allGather(
            value.storage(),
            storage,
            comm
        )

        output_tensor = torch.tensor([], dtype=value.dtype, device="mlu")
        output_tensor.set_(storage, 0, value._original_shape)
    
        ctx.partition_size = partition_size
        ctx.tensor_size = value.size(0)
        return output_tensor
    
    @staticmethod
    def backward(ctx, grad_output : torch.Tensor):
        if not grad_output.is_contiguous():
            grad_output = grad_output.contiguous()

        grad_storage = grad_output.storage_type()(ctx.partition_size)
        grad_output_storage = grad_output.storage()
        if grad_output_storage.size() == ctx.partition_size * ctx.world_size:
            pass
        else:
            grad_output_storage.resize_(ctx.partition_size * ctx.world_size)
        cncl.reduceScatter(
            grad_output_storage,
            grad_storage,
            'sum',
            ctx.comm
        )
        grad_tensor = torch.tensor([], dtype=grad_output.dtype, device="mlu")
        grad_tensor.set_(grad_storage, 0, (ctx.tensor_size,))
        return grad_tensor

class ParameterInitializer:
    """
    ParameterInitializer is a helper class that is used to initialize the distributed parameters.

    Similar to functools.partial .

    """
    def __init__(self, func : Callable, *args, **kwargs) -> None:
        self.func = func
        self._args = args
        self._kwargs = kwargs
    
    def __call__(self, param : DistributedParameter):
        self.func(param, *self._args, **self._kwargs)
