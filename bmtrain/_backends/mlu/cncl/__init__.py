from typing_extensions import Literal
import torch
import torch_mlu
from .. import C
from .enums import *

class NCCLCommunicator:
    """
    NCCL communicator stores the communicator handle.
    """

    def __init__(self, ptr) -> None:
        self.__ptr = ptr
    
    @property
    def ptr(self):
        """
        Returns the communicator handle.
        """
        if self.__ptr == -1:
            raise RuntimeError("NCCL Communicator is already destroyed")
        return self.__ptr
    
    def _destroy_ptr(self):
        self.__ptr = -1
    def __del__(self):
        C.cnclCommDestroy(self.__ptr)

# utils

def dtype2cncl(dtype : torch.dtype) -> int:
    MAP = {
        torch.int8: cnclInt8,
        torch.uint8 : cnclUint8,
        torch.int32 : cnclInt32,
        torch.int : cnclInt32,
        #torch.int64 : cnclInt64,
        torch.float16 : cnclFloat16,
        torch.half : cnclHalf,
        torch.bfloat16 : cnclBfloat16,
        torch.float32 : cnclFloat32,
        torch.float : cnclFloat,
        #torch.float64 : cnclFloat64,
        #torch.double : cnclDouble,
        #torch.bool : cnclBool
    }
    if dtype not in MAP:
        raise TypeError("Unsupport dtype %s" % dtype)
    return MAP[dtype]

def op2cncl(
    op : Literal["sum", "prod", "max", "min"]
):
    if op == "sum":
        return cnclSum
    if op == "prod":
        return cnclProd
    if op == "max":
        return cnclMax
    if op == "min":
        return cnclMin
    raise ValueError("Unknown gather op %s")

# wrappers

def getUniqueId() -> bytes:
    """
    NCCL API: `ncclGetUniqueId <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/comms.html#ncclgetuniqueid>`_

    """
    return C.cnclGetUniqueId()
    #return C.ncclGetUniqueId()

def commInitRank(unique_id : bytes, world_size : int, rank : int, local_rank : int) -> NCCLCommunicator:
    """
    NCCL API: `ncclCommInitRank <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/comms.html#ncclcomminitrank>`_

    """
    assert rank >= 0 and rank < world_size, "rank must be between 0 and world_size-1"
    return NCCLCommunicator(C.ncclCommInitRank(unique_id, world_size, rank, local_rank))

def commDestroy(comm : NCCLCommunicator):
    """
    NCCL API: `ncclCommDestroy <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/comms.html#ncclcommdestroy>`_

    """
    #C.ncclCommDestroy(comm.ptr)
    C.cnclCommDestroy(comm.ptr)
    comm._destroy_ptr()
def commCount(comm : NCCLCommunicator):
    """NCCL API: `ncclCommCount <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/comms.html#ncclcommcount>`_

    Args:
        comm (NCCLCommunicator): NCCL communicator.
    """
    return C.cnclCommCount(comm.ptr)
### collective
def commRank(comm : NCCLCommunicator):
    """NCCL API: `ncclCommUserRank <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/comms.html#ncclCommUserRank>`_

    Args:
        comm (NCCLCommunicator): NCCL communicator.
    """
    return C.cnclCommUserRank(comm.ptr)
def allReduce(
        src : torch.storage._StorageBase,
        dst : torch.storage._StorageBase,
        op : Literal["sum", "prod", "max", "min"],
        comm : NCCLCommunicator
    ):
    """NCCL API: `ncclAllReduce <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html#ncclallreduce>`_

    Args:
        src (torch.storage._StorageBase): Source buffer.
        dst (torch.storage._StorageBase): Destination buffer.
        op (Literal["sum", "prod", "max", "min"]): Reduction operation.
        comm (NCCLCommunicator): NCCL communicator.
    
    The src and dst buffers must be the same size, type and on the same device.

    If src == dst, the operation is performed in-place.

    """
    assert src.dtype == dst.dtype, "send and recv buffers must be the same time"
    assert src.is_mlu and dst.is_mlu

    sendbuff = src.data_ptr()
    recvbuff = dst.data_ptr()
    count = src.size()
    datatype = dtype2cncl(src.dtype)
    operator = op2cncl(op)

    assert src.size() == dst.size(), "Buffer size not aligned"
    C.cnclAllReduce(
        sendbuff,
        recvbuff,
        count,
        datatype,
        operator,
        comm.ptr,
        torch.mlu.current_stream().mlu_stream
    )
    ##torch.mlu.Stream().mlu_stream
def send(src : torch.storage._StorageBase,
         peer : int,
         comm : NCCLCommunicator
    ):
    """NCCL API: `ncclsend <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/p2p.html#ncclsend>`_

        Args:
            src (torch.storage._StorageBase): Source buffer.
            peer (int): rank peer needs to call ncclRecv
            comm (NCCLCommunicator): NCCL communicator.
    """

    sendbuff = src.data_ptr()
    count = src.size()
    datatype = dtype2cncl(src.dtype)
    C.cnclSend(
        sendbuff,
        count,
        datatype,
        peer,
        comm.ptr,
        torch.mlu.current_stream().mlu_stream
    )
def recv(dst : torch.storage._StorageBase,
         peer : int,
         comm : NCCLCommunicator
        ):
    recvbuff = dst.data_ptr()
    count = dst.size()
    datatype = dtype2cncl(dst.dtype)
    C.cnclRecv(
        recvbuff,
        count,
        datatype,
        peer,
        comm.ptr,
        torch.mlu.current_stream().mlu_stream
    )
    
def broadcast(
        src : torch.storage._StorageBase,
        dst : torch.storage._StorageBase,
        root : int,
        comm : NCCLCommunicator
    ):
    """NCCL API: `ncclBroadcast <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html#ncclbroadcast>`_

    Args:
        src (torch.storage._StorageBase): Source buffer.
        dst (torch.storage._StorageBase): Destination buffer.
        root (int): Rank of the root.
        comm (NCCLCommunicator): NCCL communicator.
    
    The src and dst buffers must be the same size, type and on the same device.

    If src == dst, the operation is performed in-place.

    """

    assert src.dtype == dst.dtype, "send and recv buffers must be the same time"
    assert src.is_mlu and dst.is_mlu

    sendbuff = src.data_ptr()
    recvbuff = dst.data_ptr()
    count = src.size()
    datatype = dtype2cncl(src.dtype)

    assert dst.size() == src.size(), "Buffer size not aligned"
    C.cnclBroadcast(
        sendbuff, 
        recvbuff, 
        count, 
        datatype, 
        root, 
        comm.ptr, 
        torch.mlu.current_stream().mlu_stream
    )

def reduce(
        src : torch.storage._StorageBase,
        dst : torch.storage._StorageBase,
        #op : Literal["sum", "prod", "max", "min", "avg"],
        op : Literal["sum", "prod", "max", "min"],
        root : int,
        comm : NCCLCommunicator
    ):
    """NCCL API: `ncclReduce <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html#ncclreduce>`_

    Args:
        src (torch.storage._StorageBase): Source buffer.
        dst (torch.storage._StorageBase): Destination buffer.
        op (Literal["sum", "prod", "max", "min"]): Reduction operation.
        root (int): Rank of the root.
        comm (NCCLCommunicator): NCCL communicator.
    
    The src and dst buffers must be the same size, type and on the same device.

    If src == dst, the operation is performed in-place.

    """
    assert src.dtype == dst.dtype, "send and recv buffers must be the same time"
    assert src.is_mlu and dst.is_mlu

    sendbuff = src.data_ptr()
    recvbuff = dst.data_ptr()
    count = src.size()
    datatype = dtype2cncl(src.dtype)
    operator = op2cncl(op)

    assert dst.size() == src.size(), "Buffer size not aligned"
    C.cnclReduce(sendbuff, recvbuff, count, datatype, operator, root, comm.ptr, torch.mlu.current_stream().mlu_stream)

def allGather(
        src : torch.storage._StorageBase,
        dst : torch.storage._StorageBase,
        comm : NCCLCommunicator
    ):
    """NCCL API: `ncclAllGather <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html#ncclallgather>`_

    Args:
        src (torch.storage._StorageBase): Source buffer.
        dst (torch.storage._StorageBase): Destination buffer.
        comm (NCCLCommunicator): NCCL communicator.
    
    The size of the dst buffer must be equal to the size of src buffer * world_size.

    The dst buffer is only used on rank root.

    """
    assert src.dtype == dst.dtype, "send and recv buffers must be the same time"
    assert src.is_mlu and dst.is_mlu

    sendbuff = src.data_ptr()
    recvbuff = dst.data_ptr()
    sendcount = src.size()
    datatype = dtype2cncl(src.dtype)
    assert dst.size() % sendcount == 0, "Buffer size not aligned"
    C.cnclAllGather(
        sendbuff, 
        recvbuff, 
        sendcount, 
        datatype, 
        comm.ptr, 
        torch.mlu.current_stream().mlu_stream
    )


def reduceScatter(
        src : torch.storage._StorageBase,
        dst : torch.storage._StorageBase,
        op : Literal["sum", "prod", "max", "min"],
        comm : NCCLCommunicator
    ):
    """NCCL API: `ncclReduceScatter <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html#ncclreducescatter>`_

    Args:
        src (torch.storage._StorageBase): Source buffer.
        dst (torch.storage._StorageBase): Destination buffer.
        op (Literal["sum", "prod", "max", "min"]): Reduction operation.
        comm (NCCLCommunicator): NCCL communicator.
    
    The size of the dst buffer must be equal to the size of src buffer / world_size.

    The dst buffer on rank `i` will contail the i-th block of the reduced result.

    """
    assert src.dtype == dst.dtype, "send and recv buffers must be the same time"
    assert src.is_mlu and dst.is_mlu

    sendbuff = src.data_ptr()
    recvbuff = dst.data_ptr()
    recvcount = dst.size()
    datatype = dtype2cncl(src.dtype)
    operator = op2cncl(op)

    assert src.size() % recvcount == 0, "Buffer size not aligned"
    C.cnclReduceScatter(
        sendbuff,
        recvbuff,
        recvcount,
        datatype,
        operator,
        comm.ptr,
        torch.mlu.current_stream().mlu_stream
    )

def groupStart():
    """
    NCCL API: `ncclGroupStart <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/group.html#ncclgroupstart>`_
    """
    C.ncclGroupStart()

def groupEnd():
    """
    NCCL API: `ncclGroupEnd <https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/group.html#ncclgroupend>`_
    """
    C.ncclGroupEnd()
