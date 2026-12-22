# Copyright (c) 2024-2025, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0
#
# This code was automatically generated with version 0.4.0. Do not modify it directly.


# <<<< PREAMBLE CONTENT >>>>

from libc.stdint cimport (
    int64_t,
    uint32_t,
    uint64_t,
)


# <<<< END OF PREAMBLE CONTENT >>>>

from nccl.bindings.cynccl cimport ncclResult_t, ncclDataType_t, _NCCLRESULT_T_INTERNAL_LOADING_ERROR
from nccl._extensions.bindings._internal.nccl_ep_device cimport ncclEpDevHandle



###############################################################################
# Types (structs, enums, ...)
###############################################################################

# enums
ctypedef enum ncclEpAlgorithm_t "ncclEpAlgorithm_t":
    NCCL_EP_ALGO_LOW_LATENCY "NCCL_EP_ALGO_LOW_LATENCY" = 0
    NCCL_EP_ALGO_HIGH_THROUGHPUT "NCCL_EP_ALGO_HIGH_THROUGHPUT" = 1

ctypedef enum ncclEpOverflowPolicy_t "ncclEpOverflowPolicy_t":
    NCCL_EP_OVERFLOW_AUTO "NCCL_EP_OVERFLOW_AUTO" = 0
    NCCL_EP_OVERFLOW_TRAP "NCCL_EP_OVERFLOW_TRAP"
    NCCL_EP_OVERFLOW_DROP "NCCL_EP_OVERFLOW_DROP"

ctypedef enum ncclEpLayout_t "ncclEpLayout_t":
    NCCL_EP_LAYOUT_UNSET "NCCL_EP_LAYOUT_UNSET" = 0
    NCCL_EP_LAYOUT_EXPERT_MAJOR "NCCL_EP_LAYOUT_EXPERT_MAJOR"
    NCCL_EP_LAYOUT_RANK_MAJOR "NCCL_EP_LAYOUT_RANK_MAJOR"
    NCCL_EP_LAYOUT_FLAT "NCCL_EP_LAYOUT_FLAT"

ctypedef enum ncclEpPassDir_t "ncclEpPassDir_t":
    NCCL_EP_FWD_PASS "NCCL_EP_FWD_PASS" = 0
    NCCL_EP_BWD_PASS "NCCL_EP_BWD_PASS" = 1

ctypedef enum ncclEpZeroCopyMode_t "ncclEpZeroCopyMode_t":
    NCCL_EP_ZERO_COPY_AUTO "NCCL_EP_ZERO_COPY_AUTO" = 0
    NCCL_EP_ZERO_COPY_OFF "NCCL_EP_ZERO_COPY_OFF"
    NCCL_EP_ZERO_COPY_ON "NCCL_EP_ZERO_COPY_ON"

ctypedef enum ncclEpHtFlow_t "ncclEpHtFlow_t":
    NCCL_EP_HT_FLOW_AUTO "NCCL_EP_HT_FLOW_AUTO" = 0
    NCCL_EP_HT_FLOW_PUSH_PULL "NCCL_EP_HT_FLOW_PUSH_PULL"
    NCCL_EP_HT_FLOW_PULL_PUSH "NCCL_EP_HT_FLOW_PULL_PUSH"

ctypedef enum ncclEpMetaExchangePolicy_t "ncclEpMetaExchangePolicy_t":
    NCCL_EP_META_EXCHANGE_AUTO "NCCL_EP_META_EXCHANGE_AUTO" = 0
    NCCL_EP_META_EXCHANGE_REQUIRE_FUSED "NCCL_EP_META_EXCHANGE_REQUIRE_FUSED"
    NCCL_EP_META_EXCHANGE_FORCE_SCAN "NCCL_EP_META_EXCHANGE_FORCE_SCAN"

ctypedef enum ncclEpElasticityMode_t "ncclEpElasticityMode_t":
    NCCL_EP_ELASTICITY_OFF "NCCL_EP_ELASTICITY_OFF" = 0
    NCCL_EP_ELASTICITY_ON "NCCL_EP_ELASTICITY_ON" = 1

ctypedef enum ncclEpExpertIdKind_t "ncclEpExpertIdKind_t":
    NCCL_EP_EXPERT_ID_AUTO "NCCL_EP_EXPERT_ID_AUTO" = 0
    NCCL_EP_EXPERT_ID_LOCAL "NCCL_EP_EXPERT_ID_LOCAL" = 1
    NCCL_EP_EXPERT_ID_GLOBAL "NCCL_EP_EXPERT_ID_GLOBAL" = 2

ctypedef enum ncclEpDispQuant_t "ncclEpDispQuant_t":
    NCCL_EP_DISP_QUANT_NONE "NCCL_EP_DISP_QUANT_NONE" = 0
    NCCL_EP_DISP_QUANT_FWD "NCCL_EP_DISP_QUANT_FWD" = 1
    NCCL_EP_DISP_QUANT_DS_FP8E3M4 "NCCL_EP_DISP_QUANT_DS_FP8E3M4" = 2

ctypedef enum ncclEpCombQuant_t "ncclEpCombQuant_t":
    NCCL_EP_COMB_QUANT_NONE "NCCL_EP_COMB_QUANT_NONE" = 0
    NCCL_EP_COMB_QUANT_NVFP4 "NCCL_EP_COMB_QUANT_NVFP4" = 1
    NCCL_EP_COMB_QUANT_MXFP8 "NCCL_EP_COMB_QUANT_MXFP8" = 2

ctypedef enum ncclEpDevRecvOutPolicy_t "ncclEpDevRecvOutPolicy_t":
    NCCL_EP_DEV_RECV_OUT_CONTIGUOUS "NCCL_EP_DEV_RECV_OUT_CONTIGUOUS" = 0
    NCCL_EP_DEV_RECV_OUT_INDEXED "NCCL_EP_DEV_RECV_OUT_INDEXED" = 1

ctypedef enum ncclEpDevReturnMode_t "ncclEpDevReturnMode_t":
    NCCL_EP_DEV_RETURN_WHOLE_WAVE_ONLY "NCCL_EP_DEV_RETURN_WHOLE_WAVE_ONLY" = 0
    NCCL_EP_DEV_RETURN_ALLOW_PARTIAL "NCCL_EP_DEV_RETURN_ALLOW_PARTIAL" = 1

ctypedef enum ncclEpDevDispatchAlgo_t "ncclEpDevDispatchAlgo_t":
    NCCL_EP_DEV_DISPATCH_ALGO_NONE "NCCL_EP_DEV_DISPATCH_ALGO_NONE" = 0
    NCCL_EP_DEV_DISPATCH_ALGO_GENERAL "NCCL_EP_DEV_DISPATCH_ALGO_GENERAL" = 1
    NCCL_EP_DEV_DISPATCH_ALGO_GENERAL_CFT "NCCL_EP_DEV_DISPATCH_ALGO_GENERAL_CFT" = 2
    NCCL_EP_DEV_DISPATCH_ALGO_LSA_SIMT "NCCL_EP_DEV_DISPATCH_ALGO_LSA_SIMT" = 3
    NCCL_EP_DEV_DISPATCH_ALGO_LSA_TMA "NCCL_EP_DEV_DISPATCH_ALGO_LSA_TMA" = 4
    NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA "NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA" = 5
    NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT "NCCL_EP_DEV_DISPATCH_ALGO_CFT_LSA_COMPACT" = 6
    NCCL_EP_DEV_DISPATCH_ALGO_HIERARCHICAL "NCCL_EP_DEV_DISPATCH_ALGO_HIERARCHICAL" = 7

ctypedef enum ncclEpDevCombineAlgo_t "ncclEpDevCombineAlgo_t":
    NCCL_EP_DEV_COMBINE_ALGO_NONE "NCCL_EP_DEV_COMBINE_ALGO_NONE" = 0
    NCCL_EP_DEV_COMBINE_ALGO_GENERAL "NCCL_EP_DEV_COMBINE_ALGO_GENERAL" = 1
    NCCL_EP_DEV_COMBINE_ALGO_LSA_2SIDED "NCCL_EP_DEV_COMBINE_ALGO_LSA_2SIDED" = 2
    NCCL_EP_DEV_COMBINE_ALGO_LSA_1SIDED "NCCL_EP_DEV_COMBINE_ALGO_LSA_1SIDED" = 3
    NCCL_EP_DEV_COMBINE_ALGO_LSA_AUTO "NCCL_EP_DEV_COMBINE_ALGO_LSA_AUTO" = 4
    NCCL_EP_DEV_COMBINE_ALGO_LSA_LAMPORT "NCCL_EP_DEV_COMBINE_ALGO_LSA_LAMPORT" = 5
    NCCL_EP_DEV_COMBINE_ALGO_CFT_RM "NCCL_EP_DEV_COMBINE_ALGO_CFT_RM" = 6

ctypedef enum ncclEpDevRowType_t "ncclEpDevRowType_t":
    NCCL_EP_DEV_ROW_BF16 "NCCL_EP_DEV_ROW_BF16" = 0
    NCCL_EP_DEV_ROW_FP16 "NCCL_EP_DEV_ROW_FP16" = 1
    NCCL_EP_DEV_ROW_FP32 "NCCL_EP_DEV_ROW_FP32" = 2
    NCCL_EP_DEV_ROW_FP8 "NCCL_EP_DEV_ROW_FP8" = 3
    NCCL_EP_DEV_ROW_FP4 "NCCL_EP_DEV_ROW_FP4" = 4

ctypedef enum ncclEpDevRankRole_t "ncclEpDevRankRole_t":
    NCCL_EP_DEV_RANK_ROLE_EP "NCCL_EP_DEV_RANK_ROLE_EP" = 0
    NCCL_EP_DEV_RANK_ROLE_ATTN "NCCL_EP_DEV_RANK_ROLE_ATTN" = 1
    NCCL_EP_DEV_RANK_ROLE_FFN "NCCL_EP_DEV_RANK_ROLE_FFN" = 2

ctypedef enum ncclEpDevStreaming_t "ncclEpDevStreaming_t":
    NCCL_EP_DEV_STREAMING_OFF "NCCL_EP_DEV_STREAMING_OFF" = 0
    NCCL_EP_DEV_STREAMING_NVLINK "NCCL_EP_DEV_STREAMING_NVLINK" = 1
    NCCL_EP_DEV_STREAMING_NET "NCCL_EP_DEV_STREAMING_NET" = 2

ctypedef enum ncclEpDevOperation_t "ncclEpDevOperation_t":
    NCCL_EP_DEV_DISPATCH "NCCL_EP_DEV_DISPATCH" = 0
    NCCL_EP_DEV_RECV "NCCL_EP_DEV_RECV" = 1
    NCCL_EP_DEV_RETURN "NCCL_EP_DEV_RETURN" = 2
    NCCL_EP_DEV_COMBINE "NCCL_EP_DEV_COMBINE" = 3
    NCCL_EP_DEV_RELEASE "NCCL_EP_DEV_RELEASE" = 4


# types
cdef extern from *:
    """
    #include <driver_types.h>
    #include <library_types.h>
    #include <cuComplex.h>
    """
    ctypedef void* cudaStream_t 'cudaStream_t'
    ctypedef int cudaError_t 'cudaError_t'


ctypedef void* ncclComm_t 'ncclComm_t'

ctypedef void* ncclWindow_t 'ncclWindow_t'

ctypedef void* ncclEpGroup_t 'ncclEpGroup_t'

ctypedef void* ncclEpHandle_t 'ncclEpHandle_t'

ctypedef struct ncclEpTensorAllocConfig_t 'ncclEpTensorAllocConfig_t':
    unsigned int size
    unsigned int magic

ctypedef cudaError_t (*ncclEpAllocFn_t 'ncclEpAllocFn_t')(
    void** ptr,
    size_t size,
    void* context
)

ctypedef cudaError_t (*ncclEpFreeFn_t 'ncclEpFreeFn_t')(
    void* ptr,
    void* context
)

ctypedef struct ncclEpGroupPrepareResizeConfig_t 'ncclEpGroupPrepareResizeConfig_t':
    unsigned int size
    unsigned int magic

ctypedef struct ncclEpGroupFinishResizeConfig_t 'ncclEpGroupFinishResizeConfig_t':
    unsigned int size
    unsigned int magic

ctypedef struct ncclEpGroupLeaveConfig_t 'ncclEpGroupLeaveConfig_t':
    unsigned int size
    unsigned int magic

ctypedef struct ncclEpHandleConfig_t 'ncclEpHandleConfig_t':
    unsigned int size
    unsigned int magic
    size_t dispatch_output_per_expert_alignment
    unsigned int dispatch_output_compact
    unsigned char padding_v2[4]

ctypedef struct ncclEpHandleUpdateConfig_t 'ncclEpHandleUpdateConfig_t':
    unsigned int size
    unsigned int magic
    int max_num_tokens

ctypedef struct ncclEpHandleState_t 'ncclEpHandleState_t':
    unsigned int size
    unsigned int magic
    int num_tokens
    int num_topk
    ncclDataType_t topk_idx_datatype

ctypedef struct ncclEpDispatchConfig_t 'ncclEpDispatchConfig_t':
    unsigned int size
    unsigned int magic
    unsigned int send_only
    unsigned int round_scales
    ncclEpPassDir_t pass_direction
    ncclEpDispQuant_t quant_recipe

ctypedef struct ncclEpCombineConfig_t 'ncclEpCombineConfig_t':
    unsigned int size
    unsigned int magic
    unsigned int send_only
    ncclEpPassDir_t pass_direction
    ncclEpCombQuant_t quant_recipe

ctypedef struct ncclEpCompleteConfig_t 'ncclEpCompleteConfig_t':
    unsigned int size
    unsigned int magic

ctypedef ncclEpDevHandle ncclEpDevHandle_t

ctypedef struct ncclEpDevRecvRef_t 'ncclEpDevRecvRef_t':
    uint32_t source
    uint32_t slot

ctypedef struct ncclEpDevRecvSource_t 'ncclEpDevRecvSource_t':
    void* base
    uint64_t stride
    uint64_t offset

ctypedef struct ncclEpDevHandleInfo_t 'ncclEpDevHandleInfo_t':
    unsigned int size
    unsigned int magic
    unsigned int hidden
    unsigned int topk
    unsigned int num_ranks
    unsigned int num_local_experts
    unsigned int num_tokens
    unsigned int max_tokens_per_rank
    ncclEpLayout_t layout
    ncclDataType_t dispatch_in_datatype
    ncclDataType_t return_in_datatype
    ncclDataType_t combine_out_datatype
    unsigned int routing_index_bytes
    unsigned int output_element_bytes
    ncclEpDispQuant_t dispatch_quant
    ncclEpCombQuant_t combine_quant
    ncclDataType_t scale_datatype
    unsigned int scales_per_token
    unsigned int dispatch_round_scale
    unsigned int threads_per_cta
    unsigned int dispatch_ctas
    unsigned int recv_ctas
    unsigned int return_ctas
    unsigned int combine_ctas
    size_t shared_memory_bytes
    unsigned int recv_tile_tokens
    unsigned int streaming_return
    unsigned int waves_in_flight
    unsigned int has_fabric_peers
    ncclEpDevRecvOutPolicy_t recv_out_policy
    ncclEpDevDispatchAlgo_t dispatch_algo
    ncclEpDevCombineAlgo_t combine_algo
    ncclEpDevRowType_t dispatch_row_type
    ncclEpDevRowType_t combine_row_type
    ncclEpDevRankRole_t rank_role
    ncclEpDevStreaming_t streaming
    unsigned int dispatch_zero_copy
    unsigned int dispatch_one_word
    unsigned int dispatch_lamport_header
    unsigned int dispatch_records_dst
    unsigned int dispatch_dest_split

ctypedef struct ncclEpDevWarpGroupConfig_t 'ncclEpDevWarpGroupConfig_t':
    unsigned int first_warp
    unsigned int num_warps
    unsigned int barrier_base
    unsigned int threads_per_cta
    size_t shared_memory_bytes
    unsigned int barrier_count

ctypedef struct ncclEpTensor_t 'ncclEpTensor_t':
    unsigned int size
    unsigned int magic
    unsigned int ndim
    ncclDataType_t datatype
    void* data
    ncclWindow_t win_hdl
    uint64_t win_offset
    size_t* sizes

ctypedef struct ncclEpAllocConfig_t 'ncclEpAllocConfig_t':
    ncclEpAllocFn_t alloc_fn
    ncclEpFreeFn_t free_fn
    void* context

ctypedef struct ncclEpDevRecvView_t 'ncclEpDevRecvView_t':
    void* rows
    int64_t row_base
    int valid_rows
    uint32_t wave_slot
    ncclEpDevRecvSource_t* sources

ctypedef struct ncclEpLayoutInfo_t 'ncclEpLayoutInfo_t':
    unsigned int size
    unsigned int magic
    ncclEpTensor_t* expert_counters
    ncclEpTensor_t* src_rank_counters
    ncclEpTensor_t* expert_offsets
    ncclEpTensor_t* recv_total_counter
    ncclEpExpertIdKind_t recv_topk_idx_kind
    unsigned char padding_v2[4]
    ncclEpTensor_t* src_rank_offsets

ctypedef struct ncclEpDispatchInputs_t 'ncclEpDispatchInputs_t':
    unsigned int size
    unsigned int magic
    ncclEpTensor_t* tokens
    ncclEpTensor_t* topk_weights
    ncclEpTensor_t* scales

ctypedef struct ncclEpSignal_t 'ncclEpSignal_t':
    unsigned int size
    unsigned int magic
    int tile_rows
    int tile_cols
    ncclEpTensor_t* signal

ctypedef struct ncclEpCombineOutputs_t 'ncclEpCombineOutputs_t':
    unsigned int size
    unsigned int magic
    ncclEpTensor_t* tokens
    ncclEpTensor_t* topk_weights

ctypedef struct ncclEpDevHandleConfig_t 'ncclEpDevHandleConfig_t':
    unsigned int size
    unsigned int magic
    ncclWindow_t dispatch_in_window
    size_t dispatch_in_window_bytes
    ncclWindow_t recv_out_window
    size_t recv_out_window_bytes
    ncclWindow_t return_in_window
    size_t return_in_window_bytes
    ncclWindow_t combine_out_window
    size_t combine_out_window_bytes
    ncclEpTensor_t* topk_weights
    ncclEpTensor_t* recv_expert_token_counts
    ncclEpTensor_t* dispatch_in_scales
    ncclEpTensor_t* recv_out_scales
    ncclEpTensor_t* return_in_scales
    ncclEpTensor_t* recv_topk_idx
    ncclEpTensor_t* recv_topk_weights
    ncclEpTensor_t* recv_rank_token_counts
    unsigned int hidden
    unsigned int threads_per_cta
    unsigned int dispatch_ctas
    unsigned int recv_ctas
    unsigned int return_ctas
    unsigned int combine_ctas
    unsigned int recv_tile_tokens
    unsigned int streaming_return
    ncclEpDispQuant_t dispatch_quant
    ncclEpCombQuant_t combine_quant
    unsigned int dispatch_round_scale
    ncclEpExpertIdKind_t recv_topk_idx_type
    ncclDataType_t dispatch_in_datatype
    ncclDataType_t return_in_datatype
    ncclDataType_t combine_out_datatype
    ncclEpDevRecvOutPolicy_t recv_out_policy
    uint32_t requested_waves_in_flight
    unsigned char padding_v1[4]

ctypedef struct ncclEpGroupConfig_t 'ncclEpGroupConfig_t':
    unsigned int size
    unsigned int magic
    unsigned int version
    ncclEpAlgorithm_t algorithm
    unsigned int num_experts
    unsigned int max_dispatch_tokens_per_rank
    unsigned int max_recv_tokens_per_rank
    unsigned int max_token_bytes
    unsigned long int rdma_buffer_size
    unsigned int num_qp_per_rank
    unsigned int num_channels
    unsigned int max_num_sms
    ncclEpAllocConfig_t alloc
    unsigned int enable_mask
    uint64_t timeout_ns
    ncclEpZeroCopyMode_t zero_copy
    ncclEpOverflowPolicy_t overflow_policy
    unsigned int num_topk
    unsigned char padding_v2[4]
    unsigned int dispatch_num_sms
    unsigned int combine_num_sms
    ncclEpHtFlow_t ht_flow
    ncclEpMetaExchangePolicy_t meta_exchange_policy
    unsigned int num_attn_ranks
    unsigned char padding_v4[4]
    unsigned int dispatch_bwd_num_sms
    unsigned int combine_bwd_num_sms
    unsigned int max_num_ranks
    ncclEpElasticityMode_t elasticity_mode

ctypedef struct ncclEpDispatchOutputs_t 'ncclEpDispatchOutputs_t':
    unsigned int size
    unsigned int magic
    ncclEpTensor_t* tokens
    ncclEpTensor_t* topk_weights
    ncclEpTensor_t* scales
    ncclEpTensor_t* topk_idx
    ncclEpSignal_t* dispatch_signal

ctypedef struct ncclEpCombineInputs_t 'ncclEpCombineInputs_t':
    unsigned int size
    unsigned int magic
    ncclEpTensor_t* tokens
    ncclEpTensor_t* topk_weights
    ncclEpTensor_t* scales
    ncclEpSignal_t* combine_signal


###############################################################################
# Functions
###############################################################################

cdef ncclResult_t ncclEpGetVersion(int* version) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpTensorAlloc(ncclEpTensor_t** tensor, unsigned int ndim, ncclDataType_t datatype, const size_t* sizes, const ncclEpTensorAllocConfig_t* config) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpTensorDestroy(ncclEpTensor_t* tensor) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpCreateGroup(ncclEpGroup_t* ep_group, ncclComm_t comm, const ncclEpGroupConfig_t* config) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpGroupDestroy(ncclEpGroup_t ep_group) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpGroupPrepareResize(ncclEpGroup_t ep_group, ncclComm_t new_comm, const ncclEpGroupPrepareResizeConfig_t* config) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpGroupFinishResize(ncclEpGroup_t ep_group, const ncclEpGroupFinishResizeConfig_t* config, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpGroupLeave(ncclEpGroup_t ep_group, const ncclEpGroupLeaveConfig_t* config, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpGroupJoin(ncclEpGroup_t* ep_group, ncclComm_t comm, const ncclEpGroupConfig_t* config) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpHandleMemSize(ncclEpGroup_t ep_group, ncclEpLayout_t layout, const ncclEpHandleConfig_t* config, size_t* size_out, int num_topk) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpInitHandle(ncclEpHandle_t* handle, ncclEpGroup_t ep_group, ncclEpLayout_t layout, const ncclEpHandleConfig_t* config, int num_topk, const ncclEpTensor_t* handle_mem) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpImportHandle(ncclEpHandle_t* handle, ncclEpGroup_t ep_group, ncclEpLayout_t layout, const ncclEpHandleConfig_t* config, const ncclEpHandleState_t* state, const ncclEpTensor_t* handle_mem) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpUpdateHandle(ncclEpHandle_t handle, const ncclEpTensor_t* topk_idx, const ncclEpLayoutInfo_t* layout_info, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpCreateHandle(ncclEpHandle_t* handle, ncclEpGroup_t ep_group, ncclEpLayout_t layout, const ncclEpTensor_t* topk_idx, const ncclEpLayoutInfo_t* layout_info, const ncclEpHandleConfig_t* config, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpHandleDestroy(ncclEpHandle_t handle) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpUpdateHandleEx(ncclEpHandle_t handle, const ncclEpTensor_t* topk_idx, const ncclEpLayoutInfo_t* layout_info, const ncclEpHandleUpdateConfig_t* config, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpDispatch(ncclEpHandle_t handle, const ncclEpDispatchInputs_t* inputs, const ncclEpDispatchOutputs_t* outputs, const ncclEpLayoutInfo_t* layout_info, const ncclEpDispatchConfig_t* config, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpCombine(ncclEpHandle_t handle, const ncclEpCombineInputs_t* inputs, const ncclEpCombineOutputs_t* outputs, const ncclEpCombineConfig_t* config, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpComplete(ncclEpHandle_t handle, const ncclEpCompleteConfig_t* config, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpMaskQuery(ncclEpGroup_t ep_group, int* mask_status, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpMaskUpdate(ncclEpGroup_t ep_group, const int* mask, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpMaskClean(ncclEpGroup_t ep_group, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpGetAsyncError(ncclEpGroup_t ep_group, int* error_out) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpErrorClear(ncclEpGroup_t ep_group) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpGroupSetTimeout(ncclEpGroup_t ep_group, uint64_t timeout_ns) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpGroupGetTimeout(ncclEpGroup_t ep_group, uint64_t* timeout_ns) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpAfDispatch(ncclEpHandle_t handle, const ncclEpDispatchInputs_t* inputs, const ncclEpDispatchOutputs_t* outputs, const ncclEpLayoutInfo_t* layout_info, const ncclEpDispatchConfig_t* config, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpAfRecv(ncclEpHandle_t handle, const ncclEpDispatchInputs_t* inputs, const ncclEpDispatchOutputs_t* outputs, const ncclEpLayoutInfo_t* layout_info, const ncclEpDispatchConfig_t* config, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpAfCombine(ncclEpHandle_t handle, const ncclEpCombineInputs_t* inputs, const ncclEpCombineOutputs_t* outputs, const ncclEpCombineConfig_t* config, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpAfReturn(ncclEpHandle_t handle, const ncclEpCombineInputs_t* inputs, const ncclEpCombineOutputs_t* outputs, const ncclEpCombineConfig_t* config, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpPrepareDevHandle(const ncclEpDevHandle_t** device_handle, ncclEpHandle_t parent, const ncclEpDevHandleConfig_t* config, cudaStream_t stream) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpGetDevHandleInfo(ncclEpHandle_t parent, const ncclEpDevHandle_t* device_handle, ncclEpDevHandleInfo_t* info) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
cdef ncclResult_t ncclEpQueryDevGeometry(ncclEpHandle_t parent, const ncclEpDevHandle_t* device_handle, ncclEpDevOperation_t operation, ncclEpDevWarpGroupConfig_t* config) except?_NCCLRESULT_T_INTERNAL_LOADING_ERROR nogil
