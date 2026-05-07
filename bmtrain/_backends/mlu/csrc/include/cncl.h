/***********************************************************************************
 * Copyright (c) [2019-2023] by Cambricon, Inc.
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 ***********************************************************************************/

/***********************************************************************************
 *
 *  @file cncl.h
 *
 *  @brief CNCL (Cambricon Communication Library) APIs provide programmable
 *  interfaces for users to develop their-owned programs, which includes communicator
 *  management, collective communication primitives, etc.
 *
 ***********************************************************************************/

#ifndef CNCL_H_  // NOLINT
#define CNCL_H_  // NOLINT

#define CNCL_MAJOR_VERSION 1
#define CNCL_MINOR_VERSION 6
#define CNCL_PATCH_VERSION 2

#ifndef CNCL_VERSION
#define CNCL_VERSION \
  (CNCL_MAJOR_VERSION * 10000 + CNCL_MINOR_VERSION * 100 + CNCL_PATCH_VERSION)
#endif

#include <cnrt.h>

#if defined(__cplusplus)
extern "C" {
#endif /*! __cplusplus*/

/***********************************************************************************
 *  Data Type Definitions
 ***********************************************************************************/

#define CNCL_CHECK(call)                                 \
  do {                                                   \
    cnclResult_t ret_code = (call);                      \
    if (ret_code != CNCL_RET_SUCCESS) {                  \
      printf("[%s:%d] CNCL error, msg: %s, code: %#x\n", \
             __FILE__,                                   \
             __LINE__,                                   \
             cnclGetErrorStr(ret_code),                  \
             ret_code);                                  \
      exit(1);                                           \
    }                                                    \
  } while (0);

/*! @brief Describes the return values of CNCL APIs.
 *
 */
typedef enum {
  CNCL_RET_SUCCESS = 0x0,
  /*!< The operation is successful. */

  CNCL_RET_ERR_INTERNAL = 0x01,
  /*!< The operation is failed because of CNCL internal error. */
  CNCL_RET_ERR_UNSUPPORTED = 0x11,
  /*!< Internal error: fails to complete unsupported operation, such as
   *   communication with unsupported data type. */
  CNCL_RET_ERR_NULL_POINTER = 0x21,
  /*!< Internal error: fails to complete operation with null argument. */
  CNCL_RET_ERR_BUILD_RING = 0x31,
  /*!< Internal error: fails to build ring topology for communication. */
  CNCL_RET_ERR_BUILD_TREE = 0x41,
  /*!< Internal error: fails to build tree topology for communication. */
  CNCL_RET_ERR_INIT = 0x51,
  /*!< Internal error: fails to initialize communicators. */
  CNCL_RET_ERR_NOT_INIT = 0x61,
  /*!< Internal error: fails to complete operation with uninitialized
   *   communicators. */
  CNCL_RET_ERR_REINIT = 0x71,
  /*!< Internal error: fails to initialize communicators which had been
   *   initialized already. */
  CNCL_RET_ERR_NO_ALGO = 0x81,
  /*!< Internal error: fails to build connections between communicators for
   *   communication. */
  CNCL_RET_ERR_INVALID_VERSION = 0x91,
  /*!< Internal error: fails to extract the version of CNCL. */

  CNCL_RET_ERR_SYSTEM = 0x02,
  /*!< The operation is failed because of system error. */
  CNCL_RET_ERR_SYS_MALLOC = 0x12,
  /*!< System error: fails to malloc system memory. */
  CNCL_RET_ERR_SYS_SOCKET = 0x22,
  /*!< System error: fails because of socket error. */
  CNCL_RET_ERR_SYS_IBV = 0x32,
  /*!< System error: fails because of infiniband verbs error. */

  CNCL_RET_ERR_MLU_RUNTIME = 0x03,
  /*!< The operation is failed because of MLU runtime API error. */
  CNCL_RET_ERR_CNRT_DEVICE = 0x13,
  /*!< Runtime API error: fails to get device handle. */
  CNCL_RET_ERR_CNRT_MEMCOPY = 0x23,
  /*!< Runtime API error: fails to copy memory between devices. */
  CNCL_RET_ERR_CNRT_MALLOC = 0x33,
  /*!< Runtime API error: fails to malloc memory on device. */

  CNCL_RET_ERR_MLU_DEVICE = 0x04,
  /*!< The operation is failed because of MLU device API error. */
  CNCL_RET_ERR_CNDEV_NODE = 0x14,
  /*!< Device API error: fails to get PCIe topology node of device. */
  CNCL_RET_ERR_CNDEV_RELATIONSHIP = 0x24,
  /*!< Device API error: fails to get PCIe relationship of two nodes. */

  CNCL_RET_ERR_MLU_INNETWORK_COMPUTE = 0x05,
  /*!< The operation is failed because of MLU in-network compute API error. */
  CNCL_RET_ERR_CNLINC_TASK = 0x15,
  /*!< In-network compute API error: fails to create task. */
  CNCL_RET_ERR_CNLINC_WR = 0x25,
  /*!< In-network compute API error: fails to create work request. */
  CNCL_RET_ERR_CNLINC_KERNEL = 0x35,
  /*!< In-network compute API error: fails to invoke kernel. */

  CNCL_RET_ASYNC_IN_PROGRESS = 0x06,
  /*!< The asynchronous operations has not completed yet. This result is not an error
   *   actually. */
  CNCL_RET_ASYNC_ERROR = 0x16,
  /*!< The operations fail because of asynchronous error happens. */
  CNCL_RET_ASYNC_UNKNOWN_ERROR = 0x26,
  /*!< The asynchronous operations fail because of unknown error happens. This
   *   result may be changed in the future. */

  CNCL_RET_ERR_ARGUMENTS = 0x07,
  /*!< The operation is failed because of the illegal arguments. */

  CNCL_RET_ERR_MLU_ALLOCATE = 0x08,
  /*!< The operation is failed because of MLU memory pool allocate error. */
  CNCL_RET_ERR_MLU_DEALLOCATE = 0x18
  /*!< The operation is failed because of MLU memory pool deallocate error. */
} cnclResult_t;

/*! @brief Describes the data types of CNCL.
 *
 */
typedef enum {
  cnclInvalid = 0x0,
  /*!< Invalid data. */

  cnclHalf = 0x10,
  /*!< 16-bit floating-point data. */
  cnclFloat16 = 0x10,
  /*!< 16-bit floating-point data. */
  cnclFloat = 0x12,
  /*!< 32-bit floating-point data. */
  cnclFloat32 = 0x12,
  /*!< 32-bit floating-point data. */

  cnclInt8 = 0x20,
  /*!< 8-bit integer. */
  cnclChar = 0x20,
  /*!< 8-bit char, equal to 8-bit integer. */
  cnclInt16 = 0x21,
  /*!< 16-bit integer. */
  cnclInt = 0x22,
  /*!< 32-bit integer. */
  cnclInt32 = 0x22,
  /*!< 32-bit integer. */

  cnclUint8 = 0x30,
  /*!< 8-bit unsigned integer. */
  cnclUint16 = 0x31,
  /*!< 16-bit unsigned integer. */
  cnclUint32 = 0x32,
  /*!< 32-bit unsigned integer. */
} cnclDataType_t;

/*! @brief Describes the reduce operation types of CNCL.
 *
 */
typedef enum {
  cnclSum = 0,
  /*!< sum operation. */
  cnclProd = 1,
  /*!< product operation. */
  cnclMax = 2,
  /*!< maximum operation. */
  cnclMin = 3,
  /*!< minimum operation. */
} cnclReduceOp_t;

/*! @brief Describes the communicator of CNCL.
 *
 * It is a semi-internal struct.
 *
 * The ::cnclInitComms API is used to create an array of ::cnclComm instance.
 * The ::cnclDestroyComms API is used to destroy an array of ::cnclComm
 * instance.
 * The ::cnclFreeComm API is used to destroy a ::cnclComm instance.
 */
struct cnclComm;
/*! A pointer which points to the struct cnclComm. */
typedef struct cnclComm* cnclComm_t;

#define CNCL_CLIQUE_ID_BYTES_SIZE 128
/*! @brief Describes the unique id for clique.
 *
 * Only communicators which are created with the same ::cnclCliqueId can communicate
 * with each other.
 *
 * The cnclGetCliqueId API is used to acquire a unique ::cnclCliqueId.
 */
struct cnclCliqueId {
  char data[CNCL_CLIQUE_ID_BYTES_SIZE];
  uint64_t hash;
};
/*! A pointer which points to the struct cnclCliqueId. */
typedef struct cnclCliqueId* cnclCliqueId_t;

/***********************************************************************************
 * Function prototype declaration
 ***********************************************************************************/

/***********************************************************************************
 * Communications' initialization and destroy
 ***********************************************************************************/

//Group:Communications' Initialization and Destroy
/**
 * @brief Initializes communicators to communicate among multi-processes.
 *
 * @details Create communicators in current clique. Each communicators is associated
 * to a MLU.
 *
 * @param [out] comms Array of communicators.
 * @param [in] num_comm Number of communicators in current process.
 * @param [in] dev_list Device list associated with communicators.
 * @param [in] rank_list Rank list of communicators in current process.
 * @param [in] nrank Total number of communicators in current clique.
 * @param [in] clique_id Clique identifier.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_INTERNAL
 * - ::CNCL_RET_ERR_NULL_POINTER
 * - ::CNCL_RET_ERR_INIT
 * - ::CNCL_RET_ERR_REINIT
 * - ::CNCL_RET_ERR_NO_ALGO
 * - ::CNCL_RET_ERR_SYS_SOCKET
 * - ::CNCL_RET_ERR_CNRT_MALLOC
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - Only the communicators created with the same ``clique_id`` can communicate with
 *   each other.
 * - At least ``num_comm`` count of ::cnclComm_t should be allocated in ``comms``
 *   before this function.
 * - Rank in ``rank_list`` must range from [0, ``nrank``-1] and must keep unique
 *   within a clique.
 * - If ``clique_id`` is NULL, the default clique identifier will be used, which only
 *   support communication in single process. For multi-processes communication,
 *   ``clique_id`` must be acquired by ::cnclGetCliqueId.
 * - One ``clique_id`` can used for initializing only once in each process.
 * - To initialize communicators in different cliques, please make sure the sequence
 *   of ::cnclInitComms among different cliques is keep same in different processes.
 *
 * @par Requirements
 * - cn_api.h, cndev.h, cnrt.h
 * - libcndrv.so, libcndev.so, libcnrt.so
 *
 * @par Example
 * @code
 *   cnrtInit(0);
 *
 *   uint32_t num_dev = 0;
 *   int num_comms = 4;
 *   int nrank = num_comms;
 *
 *   // request source
 *   int* dev_list = new int[num_comms];
 *   int* rank_list = new int[num_comms];
 *   cnclComm_t* comms = new cnclComm_t[num_comms];
 *
 *   // set rank list and device list
 *   CNRT_CHECK(cnrtGetDeviceCount(&num_dev));
 *   for (int i = 0; i < num_comms; i++) {
 *     rank_list[i] = i;  // comm's rank
 *     dev_list[i] = rank_list[i] % num_dev;
 *   }
 *
 *   // initialize communicators
 *   CNCL_CHECK(cnclInitComms(
 *       comms, num_comms, dev_list, rank_list, nrank, nullptr));
 *
 *   // user programming code or communication operation code
 *   ...
 *
 *   // destroy communicators
 *   CNCL_CHECK(cnclDestroyComms(comms, num_comms));
 *
 *   // free source
 *   delete[] comms;
 *   delete[] dev_list;
 *   delete[] rank_list;
 *
 *   cnrtDestroy();
 * @endcode
 */
cnclResult_t cnclInitComms(cnclComm_t* comms,
                           int num_comm,
                           const int* dev_list,
                           const int* rank_list,
                           int nrank,
                           const cnclCliqueId_t clique_id);

//Group:Communications' Initialization and Destroy
/**
 * @brief Acquires a clique identifier to initialize communicators.
 *
 * @details Each clique identifier created by this API is unique. Only communicators
 * which are created with the same cnclCliqueId can communicate with each other.
 *
 * @param [out] clique_id Pointer of identifier of clique.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_INTERNAL
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - One ``clique_id`` can used for initializing only once in each process.
 * - The ``clique_id`` should be distributed to all of the processes with
 *   communicators before calling ::cnclInitComms.
 *
 * @par Requirements
 * - None.
 *
 * @par Example
 * @code
 *   ...
 *
 *   cnclCliqueId clique_id0;
 *   // get clique id 0
 *   CNCL_CHECK(cnclGetCliqueId(&clique_id0));
 *
 *   // initialize communicators of clique 0
 *   CNCL_CHECK(cnclInitComms(
 *       comms0, num_comms0, dev_list0, rank_list0, nrank0, clique_id0));
 *
 *   cnclCliqueId clique_id1;
 *   // get clique id 1
 *   CNCL_CHECK(cnclGetCliqueId(&clique_id1));
 *
 *   // initialize communicators of clique 1
 *   CNCL_CHECK(cnclInitComms(
 *       comms1, num_comms1, dev_list1, rank_list1, nrank1, clique_id1));
 *
 *   // user programming code or communication operation code
 *   ...
 *
 *   // destroy communicators
 *   CNCL_CHECK(cnclDestroyComms(comms1, num_comms1));
 *   CNCL_CHECK(cnclDestroyComms(comms0, num_comms0));
 *
 *   ...
 * @endcode
 */
cnclResult_t cnclGetCliqueId(cnclCliqueId_t clique_id);

//Group:Communications' Initialization and Destroy
/**
 * @brief Releases the resources of a set of communicators.
 *
 * @details The resources of given communicators will be released after all of the
 * running communication tasks are completed.
 *
 * @param [in] comms Array of communicators.
 * @param [in] num_comm Number of communicators in current process.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_MLU_RUNTIME
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - Calling ::cnclDestroyComms to release resources of communicators is equivalent
 *   to calling ::cnclFreeComm with communicators one by one.
 *
 * @par Requirements
 * - cn_api.h, cnrt.h
 * - libcndrv.so, libcnrt.so
 *
 * @par Example
 * - See example in ::cnclInitComms.
 */
cnclResult_t cnclDestroyComms(cnclComm_t* comms, int num_comm);

//Group:Communications' Initialization and Destroy
/**
 * @brief Releases the resources of a communicator.
 *
 * @details Waits until all running communication tasks of the communicator are
 * completed and then releases the resources of the communicator.
 *
 * @param [in] comm The given communicator handler.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_MLU_RUNTIME
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - Calling ::cnclDestroyComms to release resources of communicators is equivalent
 *   to calling ::cnclFreeComm with communicators one by one.
 * - This API needs to be called for all communicators in a clique, otherwise
 *   deadlock might occur.
 *
 * @par Requirements
 * - cn_api.h, cnrt.h
 * - libcndrv.so, libcnrt.so
 *
 * @par Example
 * @code
 *   cnrtInit(0);
 *
 *   uint32_t num_dev = 0;
 *   int num_comms = 4;
 *   int nrank = num_comms;
 *
 *   // request source
 *   int* dev_list = new int[num_comms];
 *   int* rank_list = new int[num_comms];
 *   cnclComm_t* comms = new cnclComm_t[num_comms];
 *
 *   // set rank list and device list
 *   CNRT_CHECK(cnrtGetDeviceCount(&num_dev));
 *   for (int i = 0; i < num_comms; i++) {
 *     rank_list[i] = i;  // comm's rank
 *     dev_list[i] = rank_list[i] % num_dev;
 *   }
 *
 *   // initialize communicators
 *   CNCL_CHECK(cnclInitComms(
 *       comms, num_comms, dev_list, rank_list, nrank, nullptr));
 *
 *   // user programming code or communication operation code
 *   ...
 *
 *   // free communicators
 *   for (int i = 0; i < num_comms; i++) {
 *     CNCL_CHECK(cnclFreeComm(comms[i]));
 *   }
 *
 *   // free source
 *   delete[] comms;
 *   delete[] dev_list;
 *   delete[] rank_list;
 *
 *   cnrtDestroy();
 * @endcode
 */
cnclResult_t cnclFreeComm(cnclComm_t comm);

//Group:Communications' Initialization and Destroy
/**
 * @brief Releases the resources of a communicator without communication complete.
 *
 * @details Suspends all of the running communication tasks of the communicator and
 * then releases the resources of the communicator.
 *
 * @param [in] comm The given communicator handler.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_MLU_RUNTIME
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - This API needs to be called for all communicators in a clique, otherwise
 *   deadlock might occur.
 *
 * @par Requirements
 * - cn_api.h, cnrt.h
 * - libcndrv.so, libcnrt.so
 *
 * @par Example
 * @code
 *   ...
 *
 *   // initialize communicators
 *   CNCL_CHECK(cnclInitComms(
 *       comms, num_comms, dev_list, rank_list, nrank, nullptr));
 *
 *   // user programming code or communication operation code
 *   std::vector<std::thread> threads;
 *   for (int i = 0; i < num_comms; i++) {
 *     threads.push_back(std::thread([=]() {
 *       CNCL_CHECK(cnclAllReduce(send_data[i],
 *                                recv_data[i],
 *                                dnum,
 *                                cnclFloat,
 *                                cnclSum,
 *                                comms_[i],
 *                                mlu_queues[i]));
 *     }));
 *   }
 *   for (int i = 0; i < num_comms; i++) {
 *     threads[i].join();
 *   }
 *
 *   ...
 *
 *   // if communication error, abort communicators
 *   for (int i = 0; i < num_comms; i++) {
 *     if (cnclGetCommAsyncError(comms_[i]) == CNCL_RET_ASYNC_ERROR) {
 *       for (int j = 0; j < num_comms; j++) {
 *         CNCL_CHECK(cnclAbortComm(comms[i]));
 *       }
 *       break;
 *     }
 *   }
 *
 *   ...
 * @endcode
 */
cnclResult_t cnclAbortComm(cnclComm_t comm);

/***********************************************************************************
 * Communicators' context information
 ***********************************************************************************/

//Group:Communicators' Context Information
/**
 * @brief Gets size of device memory reserved for CNCL.
 *
 * @param [out] mem_size Size of device memory reserved for communication.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - None.
 *
 * @par Requirements
 * - None.
 *
 * @par Example
 * @code
 *   ...
 *   uint64_t mem_size = 0;
 *   // get memory size reserved for CNCL
 *   CNCL_CHECK(cnclGetReservedMemSize(&mem_size));
 *
 *   ...
 *
 *   // initialize communicators
 *   CNCL_CHECK(cnclInitComms(
 *       comms, num_comms, dev_list, rank_list, nrank, nullptr));
 *
 *   ...
 *
 *   int count = -1;
 *   int rank = -1;
 *   int dev_rank = -1;
 *   // get number of communicators, should be equal to `nrank`
 *   CNCL_CHECK(cnclGetCommCount(&count, comms[0]));
 *   // get rank of communicator 0, should be equal to `rank_list[0]`
 *   CNCL_CHECK(cnclGetCommRank(&rank, comms[0]));
 *   // get device ordinal of communicator 0, should be equal to `dev_list[0]`
 *   CNCL_CHECK(cnclGetCommDevice(&dev_rank, comms[0]));
 *
 *   ...
 *
 *   // destroy communicators
 *   CNCL_CHECK(cnclDestroyComms(comms, num_comms));
 *   ...
 * @endcode
 */
cnclResult_t cnclGetReservedMemSize(uint64_t* mem_size);

/**
 * @brief Allocate die-interleaved buffer for MLU370 in advance and get the size of device memory reserved for CNCL.
 *
 * @param [in] dev_ordinal The given dev number for which the die buff will be allocated.
 * @param [out] mem_size Size of device memory reserved for communication.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - None.
 *
 * @par Requirements
 * - None.
 *
 * @par Example
 * @code
 *   ...
 *   uint64_t mem_size = 0;
 *   // get memory size reserved for CNCL and allocate die buff for MLU0
 *   CNCL_CHECK(cnclGetReservedMemSize(&mem_size, 0));
 *
 *   ...
 *
 *   // initialize communicators
 *   CNCL_CHECK(cnclInitComms(
 *       comms, num_comms, dev_list, rank_list, nrank, nullptr));
 *
 *   ...
 *
 *   int count = -1;
 *   int rank = -1;
 *   int dev_rank = -1;
 *   // get number of communicators, should be equal to `nrank`
 *   CNCL_CHECK(cnclGetCommCount(&count, comms[0]));
 *   // get rank of communicator 0, should be equal to `rank_list[0]`
 *   CNCL_CHECK(cnclGetCommRank(&rank, comms[0]));
 *   // get device ordinal of communicator 0, should be equal to `dev_list[0]`
 *   CNCL_CHECK(cnclGetCommDevice(&dev_rank, comms[0]));
 *
 *   ...
 *
 *   // destroy communicators
 *   CNCL_CHECK(cnclDestroyComms(comms, num_comms));
 *   ...
 * @endcode
 */
cnclResult_t cnclGetReservedMemSize_v2(uint64_t* mem_size, int dev_ordinal);

//Group:Communicators' Context Information
/**
 * @brief Gets number of communicators in the clique.
 *
 * @param [out] count Number of communicators in clique which ``comm`` belongs to.
 * @param [in] comm The given communicator.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - None.
 *
 * @par Requirements
 * - None.
 *
 * @par Example
 * - See example in ::cnclGetReservedMemSize.
 */
cnclResult_t cnclGetCommCount(int* count, const cnclComm_t comm);

//Group:Communicators' Context Information
/**
 * @brief Gets communicator rank in the clique.
 *
 * @param [out] rank Rank of the communicator.
 * @param [in] comm The given communicator.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - None.
 *
 * @par Requirements
 * - None.
 *
 * @par Example
 * - See example in ::cnclGetReservedMemSize.
 */
cnclResult_t cnclGetCommRank(int* rank, const cnclComm_t comm);

//Group:Communicators' Context Information
/**
 * @brief Gets device ordinal which is bound to a communicator.
 *
 * @param [out] rank Device ordinal of the communicator.
 * @param [in] comm The given communicator.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - None.
 *
 * @par Requirements
 * - None.
 *
 * @par Example
 * - See example in ::cnclGetReservedMemSize.
 */
cnclResult_t cnclGetCommDevice(int* rank, const cnclComm_t comm);

/***********************************************************************************
 * Collective Communication
 ***********************************************************************************/

//Group:Collective Communication
/**
 * @brief Broadcast primitive operation (in-place).
 *
 * @details Copies ``count`` values from root to all other devices.
 *
 * @param [in,out] buffer Starting address of buffer.
 * @param [in] count Number of entries in buffer.
 * @param [in] data_type Data type of buffer.
 * @param [in] root Data source of the communicator rank for broadcast.
 * @param [in] comm The given communicator handler.
 * @param [in] queue Runtime queue handler for asynchronous mode.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_INTERNAL
 * - ::CNCL_RET_ERR_NOT_INIT
 * - ::CNCL_RET_ERR_MLU_RUNTIME
 * - ::CNCL_RET_ERR_CNRT_MEMCOPY
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - The argument ``root`` is the rank (not the MLU device) where data resides before
 *   the operation is started.
 * - This operation is implicitly in-place.
 *
 * @par Requirements
 * - cn_api.h, cnrt.h
 * - libcndrv.so, libcnrt.so
 *
 * @par Example
 * @code
 *   ...
 *
 *   // initialize communicators
 *   CNCL_CHECK(cnclInitComms(
 *       comms, num_comms, dev_list, rank_list, nrank, nullptr));
 *
 *   // user programming code or communication operation code
 *   ...
 *
 *   // broadcast operation
 *   int root = 0;
 *   std::vector<std::thread> threads;
 *   for (int i = 0; i < num_comms; i++) {
 *     threads.push_back(std::thread([=]() {
 *       CNCL_CHECK(cnclBcast(data[i],
 *                            dnum,
 *                            cnclFloat,
 *                            root,
 *                            comms_[i],
 *                            mlu_queues[i]));
 *     }));
 *   }
 *   for (int i = 0; i < num_comms; i++) {
 *     threads[i].join();
 *   }
 *
 *   ...
 *
 *   // destroy communicators
 *   CNCL_CHECK(cnclDestroyComms(comms, num_comms));
 *
 *   ...
 * @endcode
 */
cnclResult_t cnclBcast(void* buffer,
                       uint32_t count,
                       cnclDataType_t data_type,
                       int root,
                       cnclComm_t comm,
                       cnrtQueue_t queue);

//Group:Collective Communication
/**
 * @brief Broadcast primitive operation.
 *
 * @details Copies ``count`` values from ``root`` to all other devices.
 *
 * @param [in] send_buffer Starting address of send buffer.
 * @param [out] recv_buffer Starting address of receive buffer.
 * @param [in] count Number of entries in buffer.
 * @param [in] data_type Data type of buffer.
 * @param [in] root Data source of the communicator rank for broadcast.
 * @param [in] comm The given communicator handler.
 * @param [in] queue Runtime queue handler for asynchronous mode.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_INTERNAL
 * - ::CNCL_RET_ERR_NOT_INIT
 * - ::CNCL_RET_ERR_MLU_RUNTIME
 * - ::CNCL_RET_ERR_CNRT_MEMCOPY
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - The argument ``root`` is the rank (not the MLU device) where data resides before
 *   the operation is started.
 * - In-place operation will happen if ``send_buffer`` == ``recv_buffer``.
 *
 * @par Requirements
 * - cn_api.h, cnrt.h
 * - libcndrv.so, libcnrt.so
 *
 * @par Example
 * @code
 *   ...
 *
 *   // initialize communicators
 *   CNCL_CHECK(cnclInitComms(
 *       comms, num_comms, dev_list, rank_list, nrank, nullptr));
 *
 *   // user programming code or communication operation code
 *   ...
 *
 *   // broadcast operation
 *   int root = 0;
 *   std::vector<std::thread> threads;
 *   for (int i = 0; i < num_comms; i++) {
 *     threads.push_back(std::thread([=]() {
 *       CNCL_CHECK(cnclBroadcast(send_data[i],
 *                                recv_data[i],
 *                                dnum,
 *                                cnclFloat,
 *                                root,
 *                                comms_[i],
 *                                mlu_queues[i]));
 *     }));
 *   }
 *   for (int i = 0; i < num_comms; i++) {
 *     threads[i].join();
 *   }
 *
 *   ...
 *
 *   // destroy communicators
 *   CNCL_CHECK(cnclDestroyComms(comms, num_comms));
 *
 *   ...
 * @endcode
 */
cnclResult_t cnclBroadcast(const void* send_buffer,
                           void* recv_buffer,
                           uint32_t count,
                           cnclDataType_t data_type,
                           int root,
                           cnclComm_t comm,
                           cnrtQueue_t queue);

//Group:Collective Communication
/**
 * @brief All gather primitive operation.
 *
 * @details Each device gathers ``count`` values from other MLUs into
 * ``recv_buffer``, receiving data from rank i at offset i * ``count``.
 *
 * @param [in] send_buffer Starting address of send buffer.
 * @param [out] recv_buffer Starting address of receive buffer.
 * @param [in] count Number of entries in buffer.
 * @param [in] data_type Data type of buffer.
 * @param [in] comm The given communicator handler.
 * @param [in] queue Runtime queue handler for asynchronous mode.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_INTERNAL
 * - ::CNCL_RET_ERR_NOT_INIT
 * - ::CNCL_RET_ERR_MLU_RUNTIME
 * - ::CNCL_RET_ERR_CNRT_MEMCOPY
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - Assumes receiver's count is equal to nrank * ``count``, which means that
 *   ``recv_buffer`` should have a size of at least nrank * ``count`` elements.
 * - In-place operation will happen if ``send_buffer`` == ``recv_buffer`` +
 *   rank * ``count``.
 *
 * @par Requirements
 * - cn_api.h, cnrt.h
 * - libcndrv.so, libcnrt.so
 *
 * @par Example
 * @code
 *   ...
 *
 *   // initialize communicators
 *   CNCL_CHECK(cnclInitComms(
 *       comms, num_comms, dev_list, rank_list, nrank, nullptr));
 *
 *   // user programming code or communication operation code
 *   ...
 *
 *   // allgather operation
 *   std::vector<std::thread> threads;
 *   for (int i = 0; i < num_comms; i++) {
 *     threads.push_back(std::thread([=]() {
 *       CNCL_CHECK(cnclAllGather(send_data[i],
 *                                recv_data[i],
 *                                dnum,
 *                                cnclFloat,
 *                                comms_[i],
 *                                mlu_queues[i]));
 *     }));
 *   }
 *   for (int i = 0; i < num_comms; i++) {
 *     threads[i].join();
 *   }
 *
 *   ...
 *
 *   // destroy communicators
 *   CNCL_CHECK(cnclDestroyComms(comms, num_comms));
 *
 *   ...
 * @endcode
 */
cnclResult_t cnclAllGather(const void* send_buffer,
                           void* recv_buffer,
                           uint32_t count,
                           cnclDataType_t data_type,
                           cnclComm_t comm,
                           cnrtQueue_t queue);

//Group:Collective Communication
/**
 * @brief Reduce primitive operation.
 *
 * @details Reduces data arrays of length ``count`` in ``send_buffer`` into
 * ``recv_buffer`` using ``reduce_op`` operation.
 *
 * @param [in] send_buffer Starting address of send buffer.
 * @param [out] recv_buffer Starting address of receive buffer.
 * @param [in] count Number of entries in buffer.
 * @param [in] data_type Data type of buffer.
 * @param [in] reduce_op Type of reduce operation.
 * @param [in] root Communicator rank of reduce root.
 * @param [in] comm The given communicator handler.
 * @param [in] queue Runtime queue handler for asynchronous mode.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_INTERNAL
 * - ::CNCL_RET_ERR_UNSUPPORTED
 * - ::CNCL_RET_ERR_NOT_INIT
 * - ::CNCL_RET_ERR_MLU_RUNTIME
 * - ::CNCL_RET_ERR_CNRT_MEMCOPY
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - ``recv_buffer`` may be nullptr on all calls except for root device.
 * - The argument ``root`` is the rank (not the MLU device) where data will reside
 *   after the operation is complete.
 * - In-place operation will happen if ``send_buffer`` == ``recv_buffer``.
 *
 * @par Requirements
 * - cn_api.h, cnrt.h
 * - libcndrv.so, libcnrt.so
 *
 * @par Example
 * @code
 *   ...
 *
 *   // initialize communicators
 *   CNCL_CHECK(cnclInitComms(
 *       comms, num_comms, dev_list, rank_list, nrank, nullptr));
 *
 *   // user programming code or communication operation code
 *   ...
 *
 *   // reduce operation
 *   int root = 0;
 *   std::vector<std::thread> threads;
 *   for (int i = 0; i < num_comms; i++) {
 *     threads.push_back(std::thread([=]() {
 *       CNCL_CHECK(cnclReduce(send_data[i],
 *                             recv_data[i],
 *                             dnum,
 *                             cnclFloat,
 *                             cnclSum,
 *                             root,
 *                             comms_[i],
 *                             mlu_queues[i]));
 *     }));
 *   }
 *   for (int i = 0; i < num_comms; i++) {
 *     threads[i].join();
 *   }
 *
 *   ...
 *
 *   // destroy communicators
 *   CNCL_CHECK(cnclDestroyComms(comms, num_comms));
 *
 *   ...
 * @endcode
 */
cnclResult_t cnclReduce(const void* send_buffer,
                        void* recv_buffer,
                        uint32_t count,
                        cnclDataType_t data_type,
                        cnclReduceOp_t reduce_op,
                        int root,
                        cnclComm_t comm,
                        cnrtQueue_t queue);

//Group:Collective Communication
/**
 * @brief All reduce primitive operation.
 *
 * @details Reduces data arrays of length ``count`` in ``send_buffer`` using
 * ``reduce_op`` operation, and leaves identical copies of result on each
 * ``recv_buffer``.
 *
 * @param [in] send_buffer Starting address of send buffer.
 * @param [out] recv_buffer Starting address of receive buffer.
 * @param [in] count Number of entries in buffer.
 * @param [in] data_type Data type of buffer.
 * @param [in] reduce_op Type of reduce operation.
 * @param [in] comm The given communicator handler.
 * @param [in] queue Runtime queue handler for asynchronous mode.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_INTERNAL
 * - ::CNCL_RET_ERR_UNSUPPORTED
 * - ::CNCL_RET_ERR_NOT_INIT
 * - ::CNCL_RET_ERR_MLU_RUNTIME
 * - ::CNCL_RET_ERR_CNRT_MEMCOPY
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - In-place operation will happen if ``send_buffer`` == ``recv_buffer``.
 *
 * @par Requirements
 * - cn_api.h, cnrt.h
 * - libcndrv.so, libcnrt.so
 *
 * @par Example
 * @code
 *   ...
 *
 *   // initialize communicators
 *   CNCL_CHECK(cnclInitComms(
 *       comms, num_comms, dev_list, rank_list, nrank, nullptr));
 *
 *   // user programming code or communication operation code
 *   ...
 *
 *   // allreduce operation
 *   std::vector<std::thread> threads;
 *   for (int i = 0; i < num_comms; i++) {
 *     threads.push_back(std::thread([=]() {
 *       CNCL_CHECK(cnclAllReduce(send_data[i],
 *                                recv_data[i],
 *                                dnum,
 *                                cnclFloat,
 *                                cnclSum,
 *                                comms_[i],
 *                                mlu_queues[i]));
 *     }));
 *   }
 *   for (int i = 0; i < num_comms; i++) {
 *     threads[i].join();
 *   }
 *
 *   ...
 *
 *   // destroy communicators
 *   CNCL_CHECK(cnclDestroyComms(comms, num_comms));
 *
 *   ...
 * @endcode
 */
cnclResult_t cnclAllReduce(const void* send_buffer,
                           void* recv_buffer,
                           uint32_t count,
                           cnclDataType_t data_type,
                           cnclReduceOp_t reduce_op,
                           cnclComm_t comm,
                           cnrtQueue_t queue);

//Group:Collective Communication
/**
 * @brief Reduce-scatter primitive operation.
 *
 * @details Reduces data in ``send_buffer`` using ``reduce_op`` operation and leaves
 * reduced result scattered over the devices so that ``recv_buffer`` on rank i will
 * contain the i-th block of the result.
 *
 * @param [in] send_buffer Starting address of send buffer.
 * @param [out] recv_buffer Starting address of receive buffer.
 * @param [in] count Number of entries in buffer.
 * @param [in] data_type Data type of buffer.
 * @param [in] reduce_op Type of reduce operation.
 * @param [in] comm The given communicator handler.
 * @param [in] queue Runtime queue handler for asynchronous mode.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_INTERNAL
 * - ::CNCL_RET_ERR_UNSUPPORTED
 * - ::CNCL_RET_ERR_NOT_INIT
 * - ::CNCL_RET_ERR_MLU_RUNTIME
 * - ::CNCL_RET_ERR_CNRT_MEMCOPY
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - Assumes sender's count is equal to nrank * ``count``, which means that
 *   ``send_buffer`` should have a size of at least nrank * ``count`` elements.
 * - In-place operation will happen if ``recv_buffer`` == ``send_buffer`` +
 *   rank * ``count``.
 *
 * @par Requirements
 * - cn_api.h, cnrt.h
 * - libcndrv.so, libcnrt.so
 *
 * @par Example
 * @code
 *   ...
 *
 *   // initialize communicators
 *   CNCL_CHECK(cnclInitComms(
 *       comms, num_comms, dev_list, rank_list, nrank, nullptr));
 *
 *   // user programming code or communication operation code
 *   ...
 *
 *   // reducescatter operation
 *   std::vector<std::thread> threads;
 *   for (int i = 0; i < num_comms; i++) {
 *     threads.push_back(std::thread([=]() {
 *       CNCL_CHECK(cnclReduceScatter(send_data[i],
 *                                    recv_data[i],
 *                                    dnum,
 *                                    cnclFloat,
 *                                    cnclSum,
 *                                    comms_[i],
 *                                    mlu_queues[i]));
 *     }));
 *   }
 *   for (int i = 0; i < num_comms; i++) {
 *     threads[i].join();
 *   }
 *
 *   ...
 *
 *   // destroy communicators
 *   CNCL_CHECK(cnclDestroyComms(comms, num_comms));
 *
 *   ...
 * @endcode
 */
cnclResult_t cnclReduceScatter(const void* send_buffer,
                               void* recv_buffer,
                               uint32_t count,
                               cnclDataType_t data_type,
                               cnclReduceOp_t reduce_op,
                               cnclComm_t comm,
                               cnrtQueue_t queue);

//Group:Collective Communication
/**
 * @brief All to all primitive operation with variable data count.
 *
 * @details Each device send different buffers to other MLUs and receive different
 * buffers from other MLUs.
 *
 * @param [in] send_buffers Starting addresses of send data.
 * @param [in] send_counts Numbers of entries in send_buffers to send.
 * @param [in] send_types Data types of send buffers.
 * @param [out] recv_buffers Starting addresses of receive data.
 * @param [in] recv_counts Numbers of entries to receive to recv_buffers.
 * @param [in] recv_types Data type of recv buffers.
 * @param [in] comm The given communicator handler.
 * @param [in] queue Runtime queue handler for asynchronous mode.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_INTERNAL
 * - ::CNCL_RET_ERR_NOT_INIT
 * - ::CNCL_RET_ERR_MLU_RUNTIME
 * - ::CNCL_RET_ERR_CNRT_MEMCOPY
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - Send ``send_buffers[i]`` with ``send_counts[i]`` data of ``send_types[i]`` to
 *   rank i, receive ``recv_counts[j]`` data of ``recv_types[j]`` from rank j into
 *   ``recv_buffers[j]``.
 * - Do not support inplace operation. Assume that ``send_buffers[i]`` !=
 *   ``recv_buffers[j]``. CNCL can keep running when in-place, but the correct
 *   results are not guaranteed.
 *
 * @par Requirements
 * - cn_api.h, cnrt.h
 * - libcndrv.so, libcnrt.so
 *
 * @par Example
 * @code
 *   ...
 *
 *   // initialize communicators
 *   CNCL_CHECK(cnclInitComms(
 *       comms, num_comms, dev_list, rank_list, nrank, nullptr));
 *
 *   // user programming code or communication operation code
 *   ...
 *
 *   // alltoallv operation
 *   std::vector<std::thread> threads;
 *   for (int i = 0; i < num_comms; i++) {
 *     threads.push_back(std::thread([=]() {
 *       CNCL_CHECK(cnclAlltoAllv(send_buffers[i],
 *                                send_counts[i],
 *                                send_types[i],
 *                                recv_buffers[i],
 *                                recv_counts[i],
 *                                recv_types[i],
 *                                comms_[i],
 *                                mlu_queues[i]));
 *     }));
 *   }
 *   for (int i = 0; i < num_comms; i++) {
 *     threads[i].join();
 *   }
 *
 *   ...
 *
 *   // destroy communicators
 *   CNCL_CHECK(cnclDestroyComms(comms, num_comms));
 *
 *   ...
 * @endcode
 */
cnclResult_t cnclAlltoAllv(const void** send_buffers,
                           uint32_t* send_counts,
                           cnclDataType_t* send_types,
                           void** recv_buffers,
                           uint32_t* recv_counts,
                           cnclDataType_t* recv_types,
                           cnclComm_t comm,
                           cnrtQueue_t queue);

/************************************************************************
 * Point-to-Point Communication
 ************************************************************************/

//Group:Point-to-Point Communication
/**
 * @brief Receives primitive operation.
 *
 * @details Recvs data from ``source`` to current devices.
 *
 * @param [out] buffer Starting address of buffer.
 * @param [in] count Number of entries in buffer.
 * @param [in] data_type Data type of buffer.
 * @param [in] source Data source of the communicator rank for receive.
 * @param [in] comm The given communicator handler.
 * @param [in] queue Runtime queue handler for asynchronous mode.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_INTERNAL
 * - ::CNCL_RET_ERR_UNSUPPORTED
 * - ::CNCL_RET_ERR_NOT_INIT
 * - ::CNCL_RET_ERR_MLU_RUNTIME
 * - ::CNCL_RET_ERR_CNRT_MEMCOPY
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - The argument ``source`` is the Communicator rank (not the MLU device) where data
 *   receive from before the operation is started.
 *
 * @par Example
 * @code
 *   ...
 *
 *   // initialize communicators
 *   CNCL_CHECK(cnclInitComms(
 *       comms, num_comms, dev_list, rank_list, nrank, nullptr));
 *
 *   // user programming code or communication operation code
 *   ...
 *
 *   // send & recv operation
 *   std::vector<std::thread> threads;
 *   threads.push_back(std::thread([=]() {
 *     CNCL_CHECK(cnclSend(data[0],
 *                         dnum,
 *                         cnclFloat,
 *                         1,
 *                         comms_[0],
 *                         mlu_queues[0]));
 *   }));
 *   threads.push_back(std::thread([=]() {
 *       CNCL_CHECK(cnclRecv(data[1],
 *                           dnum,
 *                           cnclFloat,
 *                           0,
 *                           comms_[1],
 *                           mlu_queues[1]));
 *   }));
 *   for (int i = 0; i < num_comms; i++) {
 *     threads[i].join();
 *   }
 *
 *   ...
 *
 *   // destroy communicators
 *   CNCL_CHECK(cnclDestroyComms(comms, num_comms));
 *
 *   ...
 * @endcode
 */
cnclResult_t cnclRecv(void* buffer,
                      const uint32_t count,
                      cnclDataType_t data_type,
                      const int source,
                      const cnclComm_t comm,
                      cnrtQueue_t queue);

//Group:Point-to-Point Communication
/**
 * @brief Send primitive operation.
 *
 * @details Sends data from current devices to ``dest``.
 *
 * @param [in] buffer Starting address of buffer.
 * @param [in] count Number of entries in buffer.
 * @param [in] data_type Data type of buffer.
 * @param [in] dest Data destination of the communicator rank for send.
 * @param [in] comm The given communicator handler.
 * @param [in] queue Runtime queue handler for asynchronous mode.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_INTERNAL
 * - ::CNCL_RET_ERR_UNSUPPORTED
 * - ::CNCL_RET_ERR_NOT_INIT
 * - ::CNCL_RET_ERR_MLU_RUNTIME
 * - ::CNCL_RET_ERR_CNRT_MEMCOPY
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - The argument ``dest`` is the comm rank (not the MLU device) where data send to
 *   before the operation is started.
 *
 * @par Example
 * - See example in ::cnclRecv.
 */
cnclResult_t cnclSend(void* buffer,
                      const uint32_t count,
                      cnclDataType_t data_type,
                      const int dest,
                      const cnclComm_t comm,
                      cnrtQueue_t queue);

/***********************************************************************************
 * Error handling
 ***********************************************************************************/

//Group:Error Handling
/**
 * @brief Returns string pointer that describes the error code passed in the argument
 * errCode.
 *
 * @details The function returns a read only string that is corresponding to the
 * argument return errcode.
 *
 * @param [in] ret The error code was returned by previous function call.
 *
 * @return
 * String pointer that points to a constant string.
 *
 * @note
 * - None.
 *
 * @par Requirements
 * - None.
 *
 * @par Example
 * - See macro definition of `CNCL_CHECK`.
 */
const char* cnclGetErrorStr(cnclResult_t ret);

//Group:Error Handling
/**
 * @brief Gets the asynchronous errors encountered by the communciator.
 *
 * @param [in] comm The given communicator handler.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_MLU_RUNTIME
 * - ::CNCL_RET_ASYNC_IN_PROGRESS
 * - ::CNCL_RET_ASYNC_ERROR
 * - ::CNCL_RET_ERR_ARGUMENTS
 *
 * @note
 * - None.
 *
 * @par Requirements
 * - None.
 *
 * @par Example
 * - See example in ::cnclAbortComm.
 */
cnclResult_t cnclGetCommAsyncError(const cnclComm_t comm);

/*************************************************************************
 * Version control
 *************************************************************************/

//Group:Version Control
/**
 * @brief Gets the current library version.
 *
 * @param[out] major Major version id.
 * @param[out] minor Minor version id, for API modifing and new features.
 * @param[out] patch Patch version id, for bug fixes.
 *
 * @return
 * - ::CNCL_RET_SUCCESS
 * - ::CNCL_RET_ERR_INTERNAL
 * - ::CNCL_RET_ERR_INVALID_VERSION
 *
 * @note
 * - None.
 *
 * @par Requirements
 * - None.
 *
 * @par Example
 * @code
 *   ...
 *
 *   int major, minor, patch;
 *   // get version of CNCL
 *   CNCL_CHECK(cnclGetLibVersion(&major, &minor, &patch));
 *
 *   ...
 * @endcode
 */
cnclResult_t cnclGetLibVersion(int* major, int* minor, int* patch);

#if defined(__cplusplus)
}
#endif  /*__cplusplus*/
#endif  // CNCL_H_ // NOLINT