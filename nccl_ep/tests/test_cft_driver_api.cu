/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>
#include <cuda.h>
#include <cstdint>
#include <cstring>
#include <ostream>
#include <string>
#include <unistd.h>

#include "nccl_ep_cft.h"

// The mocks need the logical endpoint types of CUDA 13.3 and the CFT properties
// of NCCL headers that declare counted CFT windows (NCCL 2.32 or newer).
#if NCCL_EP_CFT_BUILD
namespace {

const char* const kFunctions[] = {
    "cuLogicalEndpointIdReserve", "cuLogicalEndpointIdRelease",
    "cuLogicalEndpointCreate", "cuLogicalEndpointDestroy",
    "cuLogicalEndpointQuery", "cuLogicalEndpointGetLimits",
    "cuLogicalEndpointExport", "cuLogicalEndpointImport",
    "cuLogicalEndpointBindAddr", "cuLogicalEndpointUnbind",
};

enum class Failure { None, Missing, Version, NullPointer, RuntimeError };
Failure failure = Failure::None;
const char* failed_symbol = nullptr;
int lookup_count = 0;
int limits_count = 0;
int clear_error_count = 0;

// What the mocked ncclCommQueryProperties answers. The handle is never dereferenced.
const ncclComm_t kComm = reinterpret_cast<ncclComm_t>(uintptr_t{0x1000});
ncclResult_t nccl_query_result = ncclSuccess;
bool nccl_cft = true;
bool nccl_cft_counted = true;
int nccl_query_count = 0;

void unused_endpoint() {
    ADD_FAILURE() << "Platform probing must not create or release endpoints";
}

CUresult CUDAAPI get_limits(cuuint64_t* alignment, cuuint64_t* size,
                           const CUlogicalEndpointProp* prop) {
    ++limits_count;
    EXPECT_EQ(prop->type, CU_LOGICAL_ENDPOINT_TYPE_UNICAST);
    EXPECT_EQ(prop->flags, CU_LOGICAL_ENDPOINT_FLAG_COUNTED_OPS);
    *alignment = 65536;
    *size = 0;
    return CUDA_SUCCESS;
}

ncclEpCftPlatformFloors test_floors() {
    ncclEpCftPlatformFloors floors;
    floors.min_jit_nvcc = 0;  // This test is about driver entry points and NCCL's verdict, not nvcc discovery.
    return floors;
}

void check_query(bool supported) {
    ncclEpCftPlatformFacts facts;
    nccl_ep_cft_platform_query(kComm, 0, &facts);
    EXPECT_EQ(facts.driver_api_available, supported);
    EXPECT_EQ(limits_count, supported ? 1 : 0);
    EXPECT_EQ(facts.nccl_cft_supported, 1);
    EXPECT_EQ(facts.nccl_cft_counted_supported, 1);
    const ncclEpCftPlatformFloors floors = test_floors();
    const auto verdict = nccl_ep_cft_platform_judge(facts, floors);
    EXPECT_EQ(verdict.failed, supported ? 0u : uint32_t(NCCL_EP_CFT_FAIL_DRIVER_API));
    if (supported) {
        EXPECT_EQ(verdict.support_level, CUDA_VERSION < 13040 ? CUDA_VERSION : 13040);  // min(toolkit, driver)
        EXPECT_EQ(nccl_ep_cft_platform_reasons(facts, verdict, floors), "");
    } else {
        EXPECT_EQ(verdict.support_level, 0);
        EXPECT_EQ(nccl_ep_cft_platform_reasons(facts, verdict, floors),
                  "CUDA driver does not provide the logical endpoint APIs required for CFT");
    }
}

// Each child starts with an uninitialized process-wide API cache. No GPU is used.
TEST(CftDriverApi, CompleteApiIsCached) {
    EXPECT_EXIT({
        check_query(true);
        EXPECT_EQ(lookup_count, 10);
        const int resolved = lookup_count;
        ncclEpCftPlatformFacts facts;
        nccl_ep_cft_platform_query(kComm, 0, &facts);
        EXPECT_TRUE(facts.driver_api_available);
        EXPECT_EQ(lookup_count, resolved);
        _exit(::testing::Test::HasFailure() ? 1 : 0);
    }, ::testing::ExitedWithCode(0), "");
}

// NCCL owns the endpoints: where it declines CFT for the communicator, the verdict fails on a
// device that passes every check of its own.
struct NcclVerdictCase {
    const char* name;
    bool query;  // false = no communicator
    ncclResult_t result;
    bool cft;
    bool counted;
    int32_t facts_cft;
    int32_t facts_counted;
    uint32_t failed;
    const char* reason_start;
};

void PrintTo(const NcclVerdictCase& c, std::ostream* os) { *os << c.name; }

class NcclCftVerdict : public ::testing::TestWithParam<NcclVerdictCase> {};

TEST_P(NcclCftVerdict, IsRequiredAndReported) {
    EXPECT_EXIT({
        const NcclVerdictCase& c = GetParam();
        nccl_query_result = c.result;
        nccl_cft = c.cft;
        nccl_cft_counted = c.counted;
        ncclEpCftPlatformFacts facts;
        nccl_ep_cft_platform_query(c.query ? kComm : nullptr, 0, &facts);
        EXPECT_EQ(nccl_query_count, c.query ? 1 : 0);
        EXPECT_EQ(facts.nccl_cft_supported, c.facts_cft);
        EXPECT_EQ(facts.nccl_cft_counted_supported, c.facts_counted);
        EXPECT_EQ(facts.nccl_query_result, static_cast<int32_t>(c.query ? c.result : ncclSuccess));
        // The device itself passes.
        EXPECT_TRUE(facts.driver_api_available);
        EXPECT_EQ(limits_count, 1);
        const ncclEpCftPlatformFloors floors = test_floors();
        const auto verdict = nccl_ep_cft_platform_judge(facts, floors);
        EXPECT_EQ(verdict.failed, c.failed);
        EXPECT_EQ(verdict.support_level, 0);
        const std::string reasons = nccl_ep_cft_platform_reasons(facts, verdict, floors);
        EXPECT_EQ(reasons.rfind(c.reason_start, 0), 0u) << reasons;
        EXPECT_EQ(reasons.find("; "), std::string::npos) << reasons;
        _exit(::testing::Test::HasFailure() ? 1 : 0);
    }, ::testing::ExitedWithCode(0), "");
}

constexpr uint32_t kNcclBoth = NCCL_EP_CFT_FAIL_NCCL | NCCL_EP_CFT_FAIL_NCCL_COUNTED;
INSTANTIATE_TEST_SUITE_P(
    Declined, NcclCftVerdict,
    ::testing::Values(
        NcclVerdictCase{"NoCft", true, ncclSuccess, false, false, 0, 0, kNcclBoth,
                        "NCCL reports no CFT support for the communicator (ncclCommProperties cftSupport = 0, "
                        "cftCountedSupport = 0)"},
        NcclVerdictCase{"NoCftButCounted", true, ncclSuccess, false, true, 0, 1, uint32_t(NCCL_EP_CFT_FAIL_NCCL),
                        "NCCL reports no CFT support for the communicator (ncclCommProperties cftSupport = 0, "
                        "cftCountedSupport = 1)"},
        NcclVerdictCase{"NoCounted", true, ncclSuccess, true, false, 1, 0, uint32_t(NCCL_EP_CFT_FAIL_NCCL_COUNTED),
                        "NCCL reports no counted CFT support for the communicator (ncclCommProperties "
                        "cftCountedSupport = 0)"},
        // A failed query leaves NCCL's verdict unknown, whatever the properties hold.
        NcclVerdictCase{"QueryFails", true, ncclInvalidArgument, true, true, -1, -1, kNcclBoth,
                        "NCCL's CFT support for the communicator could not be queried (ncclCommQueryProperties "
                        "returned ncclResult 4)"},
        NcclVerdictCase{"NoCommunicator", false, ncclSuccess, true, true, -1, -1, kNcclBoth,
                        "NCCL's CFT support was not queried (no communicator, or libnccl_ep was compiled against "
                        "NCCL 2.31.x headers, which have no CFT properties)"}),
    [](const ::testing::TestParamInfo<NcclVerdictCase>& info) { return std::string(info.param.name); });

// A rank whose own device fails names that requirement before NCCL's verdict for the communicator.
TEST(NcclCftVerdictOrder, LocalReasonComesFirst) {
    EXPECT_EXIT({
        failure = Failure::Missing;
        failed_symbol = "cuLogicalEndpointBindAddr";
        nccl_cft = false;
        nccl_cft_counted = false;
        ncclEpCftPlatformFacts facts;
        nccl_ep_cft_platform_query(kComm, 0, &facts);
        const ncclEpCftPlatformFloors floors = test_floors();
        const auto verdict = nccl_ep_cft_platform_judge(facts, floors);
        EXPECT_EQ(verdict.failed, uint32_t(NCCL_EP_CFT_FAIL_DRIVER_API) | kNcclBoth);
        const std::string reasons = nccl_ep_cft_platform_reasons(facts, verdict, floors);
        EXPECT_EQ(reasons.rfind("CUDA driver does not provide the logical endpoint APIs required for CFT; "
                                "NCCL reports no CFT support for the communicator", 0), 0u) << reasons;
        _exit(::testing::Test::HasFailure() ? 1 : 0);
    }, ::testing::ExitedWithCode(0), "");
}

class MissingCftDriverApi : public ::testing::TestWithParam<const char*> {};

TEST_P(MissingCftDriverApi, RejectsIncompleteApiIncludingCleanup) {
    EXPECT_EXIT({
        failure = Failure::Missing;
        failed_symbol = GetParam();
        check_query(false);
        _exit(::testing::Test::HasFailure() ? 1 : 0);
    }, ::testing::ExitedWithCode(0), "");
}
INSTANTIATE_TEST_SUITE_P(EveryEntryPoint, MissingCftDriverApi, ::testing::ValuesIn(kFunctions));

class FailedCftDriverLookup : public ::testing::TestWithParam<Failure> {};

TEST_P(FailedCftDriverLookup, RejectsInvalidLookupResult) {
    EXPECT_EXIT({
        failure = GetParam();
        failed_symbol = "cuLogicalEndpointGetLimits";
        check_query(false);
        EXPECT_EQ(clear_error_count, failure == Failure::RuntimeError ? 1 : 0);
        _exit(::testing::Test::HasFailure() ? 1 : 0);
    }, ::testing::ExitedWithCode(0), "");
}
INSTANTIATE_TEST_SUITE_P(ResultChecks, FailedCftDriverLookup,
    ::testing::Values(Failure::Version, Failure::NullPointer, Failure::RuntimeError));

}  // namespace

extern "C" cudaError_t CUDARTAPI __wrap_cudaGetDriverEntryPointByVersion(
    const char* symbol, void** function, unsigned int version,
    unsigned long long flags, cudaDriverEntryPointQueryResult* status) {
    ++lookup_count;
    EXPECT_EQ(version, 13030u);
    EXPECT_EQ(flags, cudaEnableDefault);
    bool known = false;
    for (const char* name : kFunctions) known |= std::strcmp(symbol, name) == 0;
    EXPECT_TRUE(known) << symbol;
    *function = std::strcmp(symbol, "cuLogicalEndpointGetLimits") == 0
        ? reinterpret_cast<void*>(&get_limits) : reinterpret_cast<void*>(&unused_endpoint);
    *status = cudaDriverEntryPointSuccess;
    if (failed_symbol && std::strcmp(symbol, failed_symbol) == 0) {
        switch (failure) {
        case Failure::Missing:
            *status = cudaDriverEntryPointSymbolNotFound;
            return cudaSuccess;
        case Failure::Version:
            *status = cudaDriverEntryPointVersionNotSufficent;
            return cudaSuccess;
        case Failure::NullPointer:
            *function = nullptr;
            return cudaSuccess;
        case Failure::RuntimeError:
            return cudaErrorNotSupported;
        case Failure::None:
            break;
        }
    }
    return cudaSuccess;
}

extern "C" cudaError_t CUDARTAPI __wrap_cudaGetLastError() {
    ++clear_error_count;
    return cudaErrorNotSupported;
}

extern "C" cudaError_t CUDARTAPI __wrap_cudaRuntimeGetVersion(int* version) {
    *version = 13040;
    return cudaSuccess;
}

extern "C" CUresult CUDAAPI __wrap_cuDriverGetVersion(int* version) {
    *version = 13040;
    return CUDA_SUCCESS;
}

extern "C" cudaError_t CUDARTAPI __wrap_cudaDeviceGetAttribute(
    int* value, cudaDeviceAttr attribute, int) {
    *value = attribute == cudaDevAttrComputeCapabilityMajor ? 10 : 0;
    return cudaSuccess;
}

extern "C" CUresult CUDAAPI __wrap_cuDeviceGet(CUdevice* device, int ordinal) {
    *device = ordinal;
    return CUDA_SUCCESS;
}

extern "C" CUresult CUDAAPI __wrap_cuDeviceGetAttribute(int* value, CUdevice_attribute, CUdevice) {
    *value = 1;
    return CUDA_SUCCESS;
}

extern "C" ncclResult_t __wrap_ncclCommQueryProperties(ncclComm_t comm, ncclCommProperties_t* props) {
    ++nccl_query_count;
    EXPECT_EQ(comm, kComm);
    EXPECT_EQ(props->size, sizeof(ncclCommProperties_t));
    props->cftSupport = nccl_cft;
    props->cftCountedSupport = nccl_cft_counted;
    props->cftMulticastSupport = false;
    return nccl_query_result;
}
#else
TEST(CftDriverApi, RequiresCftBuild) {
    GTEST_SKIP() << "Logical endpoint API lookup requires CUDA 13.3 headers and NCCL 2.32 headers";
}
#endif
