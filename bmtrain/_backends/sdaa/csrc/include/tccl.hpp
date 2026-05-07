#include <cstdint>
#include <string>
#include <pybind11/pybind11.h>
#define TCCL_UNIQUE_ID_BYTES 128
namespace py = pybind11;
#include <tccl.h>

void checkTCCLStatus(tcclResult_t result) {
    if (result == tcclSuccess) return;
    throw std::logic_error(
        std::string("TCCL Error: ") +
        tcclGetErrorString(result)
    );
}

py::bytes pyTCCLGetUniqueID() {
    tcclUniqueId uniqueID;
    checkTCCLStatus(tcclGetUniqueId(&uniqueID));
    return py::bytes(uniqueID.internal, TCCL_UNIQUE_ID_BYTES);
}

std::uintptr_t pyTCCLCommInitRank(py::bytes byteUniqueID, int world_size, int rank) {
    tcclUniqueId uniqueID;
    std::memcpy(uniqueID.internal, std::string(byteUniqueID).c_str(), TCCL_UNIQUE_ID_BYTES);
    tcclComm_t comm;
    checkTCCLStatus(tcclCommInitRank(&comm, world_size, uniqueID, rank));
    return reinterpret_cast<std::uintptr_t>(comm);
}

void pyTCCLCommDestroy(std::uintptr_t ptrcomm) {
    tcclComm_t comm = reinterpret_cast<tcclComm_t>(ptrcomm);
    checkTCCLStatus(tcclCommDestroy(comm));
}

void pyTCCLAllGather(
    std::uintptr_t sendbuff,
    std::uintptr_t recvbuff,
    size_t sendcount,
    int datatype,
    std::uintptr_t comm,
    std::uintptr_t stream
) {
    checkTCCLStatus(tcclAllGather(
        reinterpret_cast<void*>(sendbuff),
        reinterpret_cast<void*>(recvbuff),
        sendcount, 
        static_cast<tcclDataType_t>(datatype),
        reinterpret_cast<tcclComm_t>(comm),
        reinterpret_cast<sdaaStream_t>(stream)
    ));
}

void pyTCCLAllReduce(
    std::uintptr_t sendbuff, 
    std::uintptr_t recvbuff, 
    size_t count, 
    int data_type,
    int op,
    std::uintptr_t comm,
    std::uintptr_t stream
) {
    checkTCCLStatus(tcclAllReduce(
        reinterpret_cast<void*>(sendbuff),
        reinterpret_cast<void*>(recvbuff),
        count, 
        static_cast<tcclDataType_t>(data_type),
        static_cast<tcclRedOp_t>(op),
        reinterpret_cast<tcclComm_t>(comm),
        reinterpret_cast<sdaaStream_t>(stream)
    ));
}

void pyTCCLBroadcast(
    std::uintptr_t sendbuff,
    std::uintptr_t recvbuff,
    size_t count,
    int datatype,
    int root,
    std::uintptr_t comm,
    std::uintptr_t stream
) {
    checkTCCLStatus(tcclBroadcast(
        reinterpret_cast<void*>(sendbuff),
        reinterpret_cast<void*>(recvbuff),
        count, 
        static_cast<tcclDataType_t>(datatype),
        root,
        reinterpret_cast<tcclComm_t>(comm),
        reinterpret_cast<sdaaStream_t>(stream)
    ));
}

void pyTCCLReduce(
    std::uintptr_t sendbuff,
    std::uintptr_t recvbuff,
    size_t count,
    int datatype,
    int op,
    int root,
    std::uintptr_t comm,
    std::uintptr_t stream
) {
    checkTCCLStatus(tcclReduce(
        reinterpret_cast<void*>(sendbuff),
        reinterpret_cast<void*>(recvbuff),
        count, 
        static_cast<tcclDataType_t>(datatype),
        static_cast<tcclRedOp_t>(op),
        root,
        reinterpret_cast<tcclComm_t>(comm),
        reinterpret_cast<sdaaStream_t>(stream)
    ));
}

void pyTCCLReduceScatter(
    std::uintptr_t sendbuff,
    std::uintptr_t recvbuff,
    size_t recvcount,
    int datatype,
    int op,
    std::uintptr_t comm,
    std::uintptr_t stream
) {
    checkTCCLStatus(tcclReduceScatter(
        reinterpret_cast<void*>(sendbuff),
        reinterpret_cast<void*>(recvbuff),
        recvcount,
        static_cast<tcclDataType_t>(datatype),
        static_cast<tcclRedOp_t>(op),
        reinterpret_cast<tcclComm_t>(comm),
        reinterpret_cast<sdaaStream_t>(stream)
    ));
}
void pyTCCLSend(
    std::uintptr_t sendbuff,
    size_t sendcount,
    int data_type,
    int peer,
    std::uintptr_t comm,
    std::uintptr_t stream
) {
    checkTCCLStatus(tcclSend(
        reinterpret_cast<void*>(sendbuff),
        sendcount,
        static_cast<tcclDataType_t>(data_type),
        peer,
        reinterpret_cast<tcclComm_t>(comm),
        reinterpret_cast<sdaaStream_t>(stream)
    ));
}
void pyTCCLRecv(
    std::uintptr_t recvbuff,
    size_t recvcount,
    int data_type,
    int peer,
    std::uintptr_t comm,
    std::uintptr_t stream
) {
    checkTCCLStatus(tcclRecv(
        reinterpret_cast<void*>(recvbuff),
        recvcount,
        static_cast<tcclDataType_t>(data_type),
        peer,
        reinterpret_cast<tcclComm_t>(comm),
        reinterpret_cast<sdaaStream_t>(stream)
    ));
}
void pyTCCLGroupStart() {
    //checkTCCLStatus(tcclGroupStart()); crj: no def
}

void pyTCCLGroupEnd() {
    //checkTCCLStatus(tcclGroupEnd()); crj:no def
}
int pyTCCLCommCount(
    std::uintptr_t comm
){
    int res;
    checkTCCLStatus(tcclCommCount(reinterpret_cast<tcclComm_t>(comm),&res));
    return res;
}
int pyTCCLCommUserRank(
    std::uintptr_t comm
){
    int rank;
    checkTCCLStatus(tcclCommUserRank(reinterpret_cast<tcclComm_t>(comm),&rank));
    return rank;
}
