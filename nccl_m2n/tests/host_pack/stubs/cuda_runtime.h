// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// CPU TEST STUB ONLY. Never used by the compute build.
#pragma once
#include <cstddef>
#include <cstring>
#include <stdexcept>
using cudaStream_t = void*;
#define cudaStreamLegacy ((cudaStream_t)1)
#define cudaStreamPerThread ((cudaStream_t)2)
using cudaEvent_t = void*;
using cudaError_t = int;
constexpr int cudaSuccess = 0;
constexpr int cudaErrorNotReady = 600;
constexpr int cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2;
const char* cudaGetErrorString(int);
int cudaGetDevice(int*);
int cudaSetDevice(int);
struct cudaDeviceProp { struct { char bytes[16]; } uuid; };
int cudaGetDeviceProperties(cudaDeviceProp*, int);
int cudaMalloc(void**, size_t);
int cudaFree(void*);
int cudaMallocHost(void**, size_t);
int cudaFreeHost(void*);
constexpr unsigned cudaEventDisableTiming = 2;
int cudaEventCreateWithFlags(cudaEvent_t*, unsigned);
int cudaEventDestroy(cudaEvent_t);
int cudaEventSynchronize(cudaEvent_t);
int cudaEventRecord(cudaEvent_t, cudaStream_t);
int cudaEventQuery(cudaEvent_t);
int cudaGetLastError();
int cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t);
int cudaMemsetAsync(void*, int, size_t, cudaStream_t);
int cudaStreamSynchronize(cudaStream_t);
int cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned);
struct cudaPitchedPtr {
  void* ptr;
  size_t pitch, xsize, ysize;
};
struct cudaPos {
  size_t x, y, z;
};
struct cudaExtent {
  size_t width, height, depth;
};
enum {
  cudaMemcpyDeviceToDevice = 3
};
struct cudaMemcpy3DParms {
  cudaPitchedPtr srcPtr{}, dstPtr{};
  cudaPos srcPos{}, dstPos{};
  cudaExtent extent{};
  int kind{};
};
inline cudaPitchedPtr make_cudaPitchedPtr(void* p, size_t pitch, size_t x, size_t y) {
  return {p, pitch, x, y};
}
inline cudaPos make_cudaPos(size_t x, size_t y, size_t z) {
  return {x, y, z};
}
inline cudaExtent make_cudaExtent(size_t x, size_t y, size_t z) {
  return {x, y, z};
}
inline int cudaMemcpy3DAsync(const cudaMemcpy3DParms* c, cudaStream_t stream) {
  if (stream != reinterpret_cast<cudaStream_t>(1) || c->kind != cudaMemcpyDeviceToDevice) {
    throw std::runtime_error("bad stream/copy kind");
  }
  for (size_t z = 0; z < c->extent.depth; ++z) {
    for (size_t y = 0; y < c->extent.height; ++y) {
      const auto* src = static_cast<const char*>(c->srcPtr.ptr) +
                        (z + c->srcPos.z) * c->srcPtr.pitch * c->srcPtr.ysize + (y + c->srcPos.y) * c->srcPtr.pitch +
                        c->srcPos.x;
      auto* dst = static_cast<char*>(c->dstPtr.ptr) + (z + c->dstPos.z) * c->dstPtr.pitch * c->dstPtr.ysize +
                  (y + c->dstPos.y) * c->dstPtr.pitch + c->dstPos.x;
      std::memmove(dst, src, c->extent.width);
    }
  }
  return 0;
}
