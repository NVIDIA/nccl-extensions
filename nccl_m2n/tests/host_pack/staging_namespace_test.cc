// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// CPU allocation/event spies around the production staging resource manager.
#include "reshard_internal.h"
#include "m2n_timeout_stubs.h"
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <set>
static std::set<void*> allocated;
void m2nSetLastError(const char*) {}
const char* ncclM2nGetLastError() {
  return "CPU staging spy";
}
const char* ncclGetErrorString(ncclResult_t) {
  return "CPU NCCL spy";
}
const char* cudaGetErrorString(int) {
  return "CPU CUDA spy";
}
int cudaGetDevice(int* device) {
  *device = 0;
  return 0;
}
int cudaGetLastError() {
  return 0;
}
int cudaSetDevice(int) {
  return 0;
}
int cudaEventCreateWithFlags(cudaEvent_t* event, unsigned) {
  *event = new int;
  return 0;
}
int cudaEventDestroy(cudaEvent_t event) {
  delete static_cast<int*>(event);
  return 0;
}
int cudaEventSynchronize(cudaEvent_t) {
  return 0;
}
int cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned) {
  return 0;
}
ncclResult_t ncclMemAlloc(void** ptr, size_t bytes) {
  *ptr = std::malloc(bytes);
  assert(*ptr);
  allocated.insert(*ptr);
  return ncclSuccess;
}
ncclResult_t ncclMemFree(void* ptr) {
  assert(allocated.erase(ptr) == 1);
  std::free(ptr);
  return ncclSuccess;
}
bool m2nApiHasConcurrentCalls() {
  return false;
}
bool reshardResourcesNeedQuarantine() {
  return false;
}
void reshardRequireResourceQuarantine() {
  assert(false);
}
ncclResult_t reshardRecordCompletionEvent(cudaEvent_t, cudaStream_t, const char*, bool*) {
  return ncclSuccess;
}

int main() {
  gReshardStagingBucketCount = 1;
  gReshardStagingBuckets[0] = {4096, 1};
  gReshardStagingBucketsImplicitDefault = false;
  auto comm = reinterpret_cast<ncclComm_t>(16);
  auto stream = reinterpret_cast<cudaStream_t>(8);
  assert(ensureHostPackStagingBuffer(comm, 2048, stream) == ncclSuccess);
  void* host = getPackStagingBuffer(comm);
  assert(host && allocated.size() == 1);
  assert(packStagingRecordEvent(comm, stream) == ncclSuccess);
  assert(ensurePackStagingBuffer(comm, 2048, stream) == ncclSuccess);
  void* device = getPackStagingBuffer(comm);
  assert(device && device != host && allocated.size() == 2);
  assert(packStagingRecordEvent(comm, stream) == ncclSuccess);
  // A window registered on DEVICE storage must not alias later HOST storage.
  std::set<void*> registered{device};
  for (int i = 0; i < 4; ++i) {
    assert(ensureHostPackStagingBuffer(comm, 2048, stream) == ncclSuccess);
    assert(getPackStagingBuffer(comm) == host && !registered.count(getPackStagingBuffer(comm)));
    assert(packStagingRecordEvent(comm, stream) == ncclSuccess);
    assert(ensurePackStagingBuffer(comm, 2048, stream) == ncclSuccess);
    assert(getPackStagingBuffer(comm) == device && allocated.size() == 2);
    assert(packStagingRecordEvent(comm, stream) == ncclSuccess);
  }
  packStagingSynchronize();
  packStagingFinalize();
  assert(allocated.empty());
  std::cout << "CPU_STAGING_NAMESPACE=PASS\n";
}
