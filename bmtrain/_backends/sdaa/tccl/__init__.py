
from typing_extensions import Literal
import torch
import torch_sdaa
from .. import C
from ..utils import log_debug
from .enums import *
import bmtrain as bmt

class TCCLCommunicator:
    """
    TCCL communicator stores the communicator handle.
    """

    def __init__(self, ptr) -> None:
        self.__ptr = ptr

    @property
    def ptr(self):
        """
        Returns the communicator handle.
        """
        if self.__ptr == -1:
            raise RuntimeError("TCCL Communicator is already destroyed")
        return self.__ptr

    def _destroy_ptr(self):
        self.__ptr = -1

# utils


def dtype2tccl(dtype : torch.dtype) -> int:
    MAP = {
        torch.int8: tcclInt8,
        torch.uint8 : tcclUint8,
        torch.int32 : tcclInt32,
        torch.int : tcclInt32,
        torch.int64 : tcclInt64,
        torch.float16 : tcclFloat16,
        torch.half : tcclHalf,
        torch.bfloat16 : tcclBFloat16,
        torch.float32 : tcclFloat32,
        torch.float : tcclFloat,
        torch.float64 : tcclFloat64,
        torch.double : tcclDouble,
        # torch.bool : tcclBool
    }
    if dtype not in MAP:
        raise TypeError("Unsupport dtype %s" % dtype)
    return MAP[dtype]

def op2tccl(
    op : Literal["sum", "prod", "max", "min", "avg"]
):
    if op == "sum":
        return tcclSum
    if op == "prod":
        return tcclProd
    if op == "max":
        return tcclMax
    if op == "min":
        return tcclMin
    if op == "avg":
        return tcclAvg
    raise ValueError("Unknown gather op %s")

# wrappers

def getUniqueId() -> bytes:
    return C.tcclGetUniqueId()

def commInitRank(unique_id : bytes, world_size : int, rank : int) -> TCCLCommunicator:
    assert rank >= 0 and rank < world_size, "rank must be between 0 and world_size-1"
    return TCCLCommunicator(C.tcclCommInitRank(unique_id, world_size, rank))

def commDestroy(comm : TCCLCommunicator):

    C.tcclCommDestroy(comm.ptr)
    comm._destroy_ptr()
def commCount(comm : TCCLCommunicator):

    return C.tcclCommCount(comm.ptr)
### collective
def commRank(comm : TCCLCommunicator):

    return C.tcclCommUserRank(comm.ptr)

tccl_func = []
allreduce_count = 0
def allReduce(
        src : torch.storage._StorageBase,
        dst : torch.storage._StorageBase,
        op : Literal["sum", "prod", "max", "min", "avg"],
        comm : TCCLCommunicator
    ):
    """

    Args:
        src (torch.storage._StorageBase): Source buffer.
        dst (torch.storage._StorageBase): Destination buffer.
        op (Literal["sum", "prod", "max", "min", "avg"]): Reduction operation.
        comm (TCCLCommunicator): TCCL communicator.

    The src and dst buffers must be the same size, type and on the same device.

    If src == dst, the operation is performed in-place.

    """
    assert src.dtype == dst.dtype, "send and recv buffers must be the same time"
    assert src.device.type == dst.device.type == "sdaa"
    global allreduce_count
    allreduce_count += 1

    sendbuff = src.data_ptr()
    recvbuff = dst.data_ptr()
    count = src.size()
    datatype = dtype2tccl(src.dtype)
    operator = op2tccl(op)

    assert src.size() == dst.size(), "Buffer size not aligned"
    if "allreduce" not in tccl_func:
        tccl_func.append("allreduce")
    total_rank = bmt.rank()
    common_rank = commRank(comm)

    log_debug(f"\n{allreduce_count}'s allreduce rank: {total_rank}, comm_rank: {common_rank}, size: {count}, allreduce arrived. {tccl_func}\n", flush=True)
    C.tcclAllReduce(
        sendbuff,
        recvbuff,
        count,
        datatype,
        operator,
        comm.ptr,
        torch.sdaa.current_stream().sdaa_stream
    )

send_count = 0
def send(src : torch.storage._StorageBase,
         peer : int,
         comm : TCCLCommunicator
    ):
    """

        Args:
            src (torch.storage._StorageBase): Source buffer.
            peer (int): rank peer needs to call tcclRecv
            comm (TCCLCommunicator): TCCL communicator.
    """
    global send_count
    send_count += 1
    sendbuff = src.data_ptr()
    count = src.size()
    datatype = dtype2tccl(src.dtype)
    if "send" not in tccl_func:
        tccl_func.append("send")
    total_rank = bmt.rank()
    common_rank = commRank(comm)



    log_debug(f"\n{send_count}'s send rank: {total_rank}, comm_rank: {common_rank}, size: {count}, send arrived. {tccl_func}\n", flush=True)
    C.tcclSend(
        sendbuff,
        count,
        datatype,
        peer,
        comm.ptr,
        torch.sdaa.current_stream().sdaa_stream
    )

recv_count = 0
def recv(dst : torch.storage._StorageBase,
         peer : int,
         comm : TCCLCommunicator
        ):
    global recv_count
    recv_count += 1
    recvbuff = dst.data_ptr()
    count = dst.size()
    datatype = dtype2tccl(dst.dtype)
    if "recv" not in tccl_func:
        tccl_func.append("recv")
    total_rank = bmt.rank()
    common_rank = commRank(comm)
    # common_count = commCount(comm)
    log_debug(f"\n{recv_count}'s recv rank: {total_rank}, comm_rank: {common_rank}, size: {count}, recv arrived. {tccl_func}\n", flush=True)
    # comm_domain_info_ = f"tcclGroup[total_rank: {total_rank}, common_rank: {common_rank}, common_size: {common_count}]"
    C.tcclRecv(
        recvbuff,
        count,
        datatype,
        peer,
        comm.ptr,
        torch.sdaa.current_stream().sdaa_stream
    )

broadcast_count = 0
def broadcast(
        src : torch.storage._StorageBase,
        dst : torch.storage._StorageBase,
        root : int,
        comm : TCCLCommunicator
    ):
    """

    Args:
        src (torch.storage._StorageBase): Source buffer.
        dst (torch.storage._StorageBase): Destination buffer.
        root (int): Rank of the root.
        comm (TCCLCommunicator): TCCL communicator.

    The src and dst buffers must be the same size, type and on the same device.

    If src == dst, the operation is performed in-place.

    """

    assert src.dtype == dst.dtype, "send and recv buffers must be the same time"
    assert src.device.type == dst.device.type == "sdaa"
    global broadcast_count
    broadcast_count += 1

    sendbuff = src.data_ptr()
    recvbuff = dst.data_ptr()
    count = src.size()
    datatype = dtype2tccl(src.dtype)

    assert dst.size() == src.size(), "Buffer size not aligned"
    if "broadcast" not in tccl_func:
        tccl_func.append("broadcast")
    total_rank = bmt.rank()
    common_rank = commRank(comm)
    log_debug(f"\n{broadcast_count}'s broadcast rank: {total_rank}, comm_rank: {common_rank}, size: {count}, broadcast arrived. {tccl_func}\n", flush=True)
    C.tcclBroadcast(
        sendbuff,
        recvbuff,
        count,
        datatype,
        root,
        comm.ptr,
        torch.sdaa.current_stream().sdaa_stream
    )

reduce_count = 0
def reduce(
        src : torch.storage._StorageBase,
        dst : torch.storage._StorageBase,
        op : Literal["sum", "prod", "max", "min", "avg"],
        root : int,
        comm : TCCLCommunicator
    ):
    """

    Args:
        src (torch.storage._StorageBase): Source buffer.
        dst (torch.storage._StorageBase): Destination buffer.
        op (Literal["sum", "prod", "max", "min", "avg"]): Reduction operation.
        root (int): Rank of the root.
        comm (TCCLCommunicator): TCCL communicator.

    The src and dst buffers must be the same size, type and on the same device.

    If src == dst, the operation is performed in-place.

    """
    assert src.dtype == dst.dtype, "send and recv buffers must be the same time"
    assert src.device.type == dst.device.type == "sdaa"
    global reduce_count
    reduce_count += 1

    sendbuff = src.data_ptr()
    recvbuff = dst.data_ptr()
    count = src.size()
    datatype = dtype2tccl(src.dtype)
    operator = op2tccl(op)

    assert dst.size() == src.size(), "Buffer size not aligned"
    if "reduce" not in tccl_func:
        tccl_func.append("reduce")
    total_rank = bmt.rank()
    common_rank = commRank(comm)
    log_debug(f"\n{reduce_count}'s reduce rank: {total_rank}, comm_rank: {common_rank}, size: {count}, reduce arrived. {tccl_func}\n", flush=True)
    C.tcclReduce(sendbuff, recvbuff, count, datatype, operator, root, comm.ptr, torch.sdaa.current_stream().sdaa_stream)

allgather_count = 0
def allGather(
        src : torch.storage._StorageBase,
        dst : torch.storage._StorageBase,
        comm : TCCLCommunicator
    ):
    """

    Args:
        src (torch.storage._StorageBase): Source buffer.
        dst (torch.storage._StorageBase): Destination buffer.
        comm (TCCLCommunicator): TCCL communicator.

    The size of the dst buffer must be equal to the size of src buffer * world_size.

    The dst buffer is only used on rank root.

    """
    assert src.dtype == dst.dtype, "send and recv buffers must be the same time"
    assert src.device.type == dst.device.type == "sdaa"
    global allgather_count
    allgather_count +=1

    sendbuff = src.data_ptr()
    recvbuff = dst.data_ptr()
    sendcount = src.size()
    datatype = dtype2tccl(src.dtype)
    assert dst.size() % sendcount == 0, "Buffer size not aligned"
    if "allgather" not in tccl_func:
        tccl_func.append("allgather")
    total_rank = bmt.rank()
    common_rank = commRank(comm)
    log_debug(f"\n{allgather_count}'s allgather rank: {total_rank}, comm_rank: {common_rank}, size: {sendcount}, allgather_arrived. {tccl_func}\n", flush=True)
    C.tcclAllGather(
        sendbuff,
        recvbuff,
        sendcount,
        datatype,
        comm.ptr,
        torch.sdaa.current_stream().sdaa_stream
    )

reducescatter_count = 0
def reduceScatter(
        src : torch.storage._StorageBase,
        dst : torch.storage._StorageBase,
        op : Literal["sum", "prod", "max", "min", "avg"],
        comm : TCCLCommunicator
    ):
    """

    Args:
        src (torch.storage._StorageBase): Source buffer.
        dst (torch.storage._StorageBase): Destination buffer.
        op (Literal["sum", "prod", "max", "min", "avg"]): Reduction operation.
        comm (TCCLCommunicator): TCCL communicator.

    The size of the dst buffer must be equal to the size of src buffer / world_size.

    The dst buffer on rank `i` will contail the i-th block of the reduced result.

    """
    assert src.dtype == dst.dtype, "send and recv buffers must be the same time"
    assert src.device.type == dst.device.type == "sdaa"
    global reducescatter_count
    reducescatter_count += 1

    sendbuff = src.data_ptr()
    recvbuff = dst.data_ptr()
    recvcount = dst.size()
    datatype = dtype2tccl(src.dtype)
    operator = op2tccl(op)

    assert src.size() % recvcount == 0, "Buffer size not aligned"
    if "reducescatter" not in tccl_func:
        tccl_func.append("reducescatter")
    total_rank = bmt.rank()
    common_rank = commRank(comm)
    log_debug(f"\n{reducescatter_count}'s reducescatter rank: {total_rank}, comm_rank: {common_rank}, size: {recvcount}, reducescatter arrived. {tccl_func}\n", flush=True)

    C.tcclReduceScatter(
        sendbuff,
        recvbuff,
        recvcount,
        datatype,
        operator,
        comm.ptr,
        torch.sdaa.current_stream().sdaa_stream
    )

def groupStart():
    C.tcclGroupStart()

def groupEnd():
    C.tcclGroupEnd()
