/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/
#include "nccl_m2n.h"
#include <mpi.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int worldRank;
static void fail(const char* what) {
  std::fprintf(stderr, "rank %d FAIL %s; m2n=%s\n", worldRank, what, ncclM2nGetLastError());
  MPI_Abort(MPI_COMM_WORLD, 1); std::abort();
}
#define CUDA_OK(call) do { if ((call) != cudaSuccess) fail(#call); } while (0)
#define NCCL_OK(call) do { ncclResult_t result = (call); if (result != ncclSuccess && result != ncclInProgress) { std::fprintf(stderr, "%s: %s\n", #call, ncclGetErrorString(result)); fail(#call); } } while (0)
#define MPI_OK(call) do { if ((call) != MPI_SUCCESS) fail(#call); } while (0)

static size_t elements(const ncclDistTensor_t& t) {
  size_t n = 1; for (int d = 0; d < t.ndims; d++) n *= t.localShape[d]; return n;
}
static ncclDistTensor_t tensor(ncclMesh_t* mesh, int ndims, std::array<int, 2> placement,
                                const size_t global[], void* data, ncclDataType_t type,
                                size_t localShape[], int placements[]) {
  ncclDistTensor_t t = NCCL_M2N_DIST_TENSOR_INITIALIZER;
  t.localShape = localShape; t.placements = placements; t.mesh = mesh; t.ndims = ndims; t.dtype = type;
  t.dataPtr = worldRank >= mesh->startRank && worldRank < mesh->startRank + mesh->dims[0]*mesh->dims[1] ? data : nullptr;
  for (int d = 0; d < ndims; d++) t.localShape[d] = global[d];
  for (int axis = 0; axis < 2; axis++) {
    t.placements[axis] = placement[axis];
    if (placement[axis] >= 0) t.localShape[placement[axis]] /= mesh->dims[axis];
  }
  return t;
}
// Oracle: recursively partition the global tensor in placement order; generate
// each byte from its global element index, byte lane, and iteration salt.
static std::vector<unsigned char> expected(const ncclDistTensor_t& t, const size_t global[], size_t elementBytes,
                                           unsigned salt) {
  size_t begin[3]{}, extent[3]{};
  std::copy(global, global + t.ndims, extent);
  int localRank = worldRank - t.mesh->startRank;
  int coordinate[2] = {localRank / t.mesh->dims[1], localRank % t.mesh->dims[1]};
  for (int a = 0; a < 2; a++) if (t.placements[a] >= 0) {
    int d = t.placements[a]; extent[d] /= t.mesh->dims[a]; begin[d] += coordinate[a]*extent[d];
  }
  size_t n = elements(t);
  std::vector<unsigned char> bytes(n * elementBytes);
  for (size_t i = 0; i < n; i++) {
    size_t remainder = i, index = 0, stride = 1;
    for (int d = t.ndims - 1; d >= 0; d--) {
      index += (begin[d] + remainder % t.localShape[d]) * stride;
      remainder /= t.localShape[d]; stride *= global[d];
    }
    for (size_t lane = 0; lane < elementBytes; lane++) {
      uint64_t hash = index + 0x9e3779b97f4a7c15ULL * (salt + 1) + lane * 0xd6e8feb86659fd93ULL;
      hash ^= hash >> 30; hash *= 0xbf58476d1ce4e5b9ULL; hash ^= hash >> 27;
      hash *= 0x94d049bb133111ebULL; hash ^= hash >> 31;
      bytes[i * elementBytes + lane] = static_cast<unsigned char>(hash);
    }
  }
  return bytes;
}

// Four disjoint trainers share the same four generators through different
// parents. This runs the real public API, including pack/SR/pool/AG and bytes.
static std::vector<ncclComm_t> runPooledParents(ncclM2nHandle_t handle, cudaStream_t stream, void* buffer) {
  std::vector<ncclComm_t> parents(4, nullptr);
  for (int p = 0; p < 4; ++p) {
    ncclUniqueId id{};
    if (worldRank == p) NCCL_OK(ncclGetUniqueId(&id));
    MPI_OK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, p, MPI_COMM_WORLD));
    if (worldRank == p || worldRank >= 4)
      NCCL_OK(ncclCommInitRank(&parents[p], 5, id, worldRank == p ? 0 : worldRank - 3));
    MPI_OK(MPI_Barrier(MPI_COMM_WORLD));
  }
  for (int refit = 0; refit < 2; ++refit) {
    for (int p = 0; p < 4; ++p) {
      MPI_OK(MPI_Barrier(MPI_COMM_WORLD));
      if (parents[p] == nullptr) continue;
      const size_t rows = 8 + 4 * (refit * 4 + p);
      int srcDims[2] = {1, 1}, dstDims[2] = {2, 2};
      int srcPlaces[2] = {-1, -1}, dstPlaces[2] = {-1, 1};
      size_t srcShape[2] = {rows, 8}, dstShape[2] = {rows, 4};
      ncclMesh_t sm = NCCL_M2N_MESH_INITIALIZER, dm = NCCL_M2N_MESH_INITIALIZER;
      sm.ndims = dm.ndims = 2; sm.dims = srcDims; dm.dims = dstDims; dm.startRank = 1;
      ncclDistTensor_t src = NCCL_M2N_DIST_TENSOR_INITIALIZER, dst = NCCL_M2N_DIST_TENSOR_INITIALIZER;
      src.mesh = &sm; dst.mesh = &dm; src.placements = srcPlaces; dst.placements = dstPlaces;
      src.localShape = srcShape; dst.localShape = dstShape; src.ndims = dst.ndims = 2;
      src.dtype = dst.dtype = ncclUint8;
      const bool trainer = worldRank == p;
      const size_t bytes = rows * (trainer ? 8 : 4);
      const int salt = 11 + refit * 4 + p;
      std::vector<unsigned char> actual(bytes + 64, 0xcd);
      if (trainer) {
        src.dataPtr = buffer;
        for (size_t i = 0; i < bytes; ++i) actual[i] = (i + salt) % 251;
      } else dst.dataPtr = buffer;
      CUDA_OK(cudaMemcpyAsync(buffer, actual.data(), actual.size(), cudaMemcpyHostToDevice, stream));
      NCCL_OK(ncclReshard(handle, parents[p], &src, &dst, stream));
      CUDA_OK(cudaStreamSynchronize(stream));
      CUDA_OK(cudaMemcpy(actual.data(), buffer, actual.size(), cudaMemcpyDeviceToHost));
      if (!trainer) {
        const int shard = (worldRank - 4) % 2;
        for (size_t row = 0; row < rows; ++row)
          for (size_t col = 0; col < 4; ++col)
            if (actual[row * 4 + col] != (row * 8 + shard * 4 + col + salt) % 251)
              fail("pooled multi-parent bytes");
      }
      if (!std::all_of(actual.begin() + bytes, actual.end(), [](unsigned char b) { return b == 0xcd; }))
        fail("pooled multi-parent guard bytes");
    }
  }
  MPI_OK(MPI_Barrier(MPI_COMM_WORLD));
  if (worldRank == 0) std::printf("HOST_PACK_POOLED_PARENTS=PASS parents=4 refits=2\n");
  return parents;
}

static void runMixedApi(ncclM2nHandle_t handle, ncclComm_t comm, cudaStream_t stream,
                         void* plainBuffer, void* registeredBuffer, ncclWindow_t window) {
  const size_t global[3] = {48,96,192};
  int dims[2] = {2,2};
  ncclMesh_t sm = NCCL_M2N_MESH_INITIALIZER, dm = NCCL_M2N_MESH_INITIALIZER;
  sm.ndims=dm.ndims=2; sm.dims=dm.dims=dims; dm.startRank=4;
  for (unsigned round=0; round<2; ++round) {
    ncclDistTensor_t src[5], dst[5];
    size_t ss[5][3]{}, ds[5][3]{};
    int sp[5][2]{}, dp[5][2]{};
    for (unsigned i=0; i<5; ++i) {
      auto* base=static_cast<unsigned char*>((i%2)?registeredBuffer:plainBuffer);
      void* data=base+(i/2)*2*1024*1024;
      src[i]=tensor(&sm,3,{0,1},global,data,ncclInt32,ss[i],sp[i]);
      dst[i]=tensor(&dm,3,{1,2},global,data,ncclInt32,ds[i],dp[i]);
      const auto& own=worldRank<4?src[i]:dst[i];
      size_t bytes=elements(own)*4;
      CUDA_OK(cudaMemsetAsync(data,0xcd,bytes+64,stream));
      if(worldRank<4) {
        auto input=expected(src[i],global,4,1059+round*5+i);
        CUDA_OK(cudaMemcpyAsync(data,input.data(),bytes,cudaMemcpyHostToDevice,stream));
        CUDA_OK(cudaStreamSynchronize(stream));
      }
    }
    CUDA_OK(cudaStreamSynchronize(stream)); MPI_OK(MPI_Barrier(MPI_COMM_WORLD));
    NCCL_OK(ncclM2nGroupStart());
    for (unsigned i=0; i<5; ++i) {
      if(i%2) NCCL_OK(ncclReshardWithWindow(handle,comm,window,&src[i],&dst[i],stream));
      else NCCL_OK(ncclReshard(handle,comm,&src[i],&dst[i],stream));
    }
    NCCL_OK(ncclM2nGroupEnd());
    CUDA_OK(cudaStreamSynchronize(stream));
    for(unsigned i=0; i<5; ++i) {
      const auto& own=worldRank<4?src[i]:dst[i];
      auto wanted=expected(own,global,4,1059+round*5+i);
      wanted.resize(wanted.size()+64,0xcd);
      std::vector<unsigned char> actual(wanted.size());
      CUDA_OK(cudaMemcpy(actual.data(),own.dataPtr,actual.size(),cudaMemcpyDeviceToHost));
      if(actual!=wanted) fail("mixed HOST/window group tensor or guard bytes");
    }
    MPI_OK(MPI_Barrier(MPI_COMM_WORLD));
  }
  if(worldRank==0) std::printf("MIXED_API_GROUP_PASS entries=5 rounds=2\n");
}

int main(int argc, char** argv) {
  MPI_OK(MPI_Init(&argc, &argv));
  int worldSize = 0; MPI_OK(MPI_Comm_rank(MPI_COMM_WORLD, &worldRank)); MPI_OK(MPI_Comm_size(MPI_COMM_WORLD, &worldSize));
  // LCM of supported mesh products permits asymmetric, non-square meshes.
  const size_t small[3] = {24, 24, 24};
  const size_t large[3] = {48, 96, 192};
  bool pooledParents = false, mixedApi = false, nullWindow = false;
  bool windowApi = false, grouped = false, nonblocking = false, hostPackMatrix = false, defaultStream = false;
  int srcRanks = worldSize / 2, rows = 2, dstRows = 2;
  for (int i = 1; i < argc; i++) {
    if (!std::strcmp(argv[i], "--window")) windowApi = true;
    else if (!std::strcmp(argv[i], "--null-window")) { windowApi = true; nullWindow = true; }
    else if (!std::strcmp(argv[i], "--mixed-api")) mixedApi = true;
    else if (!std::strcmp(argv[i], "--grouped")) grouped = true;
    else if (!std::strcmp(argv[i], "--nonblocking")) nonblocking = true;
    else if (!std::strcmp(argv[i], "--host-pack")) hostPackMatrix = true;
    else if (!std::strcmp(argv[i], "--pooled-parents")) pooledParents = true;
    else if (!std::strcmp(argv[i], "--default-stream")) defaultStream = true;
    else if (!std::strcmp(argv[i], "--src-ranks") && i + 1 < argc) srcRanks = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--src-rows") && i + 1 < argc) rows = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--dst-rows") && i + 1 < argc) dstRows = std::atoi(argv[++i]);
    else fail("unknown argument");
  }
  if (hostPackMatrix || pooledParents || mixedApi) {
    const char* copy = std::getenv("NCCL_RESHARD_COPY_ALGORITHM");
    if (copy == nullptr || std::strcmp(copy, "PACK_HOST") != 0) fail("HOST test requires PACK_HOST");
  }
  if (pooledParents && (worldSize != 8 || windowApi || grouped || nonblocking)) fail("pooled parent test shape");
  if (mixedApi && (worldSize!=8 || windowApi || grouped || nonblocking || pooledParents || hostPackMatrix))
    fail("mixed API test shape");
  if (worldSize < 4 || srcRanks < 1 || srcRanks >= worldSize || rows < 1 || dstRows < 1 ||
      srcRanks % rows || (worldSize - srcRanks) % dstRows) fail("invalid mesh sizes");
  const int dstRanks = worldSize - srcRanks;
  for (int d = 0; d < 3; d++) {
    if (small[d] % srcRanks || small[d] % dstRanks || large[d] % srcRanks || large[d] % dstRanks) {
      if (worldRank == 0) {
        std::fprintf(stderr, "srcRanks=%d dstRanks=%d tensorDim=%d small=%zu large=%zu\n",
                     srcRanks, dstRanks, d, small[d], large[d]);
      }
      fail("mesh rank counts must evenly divide built-in test shapes");
    }
  }
  MPI_Comm local; MPI_OK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local));
  int localRank = 0; MPI_OK(MPI_Comm_rank(local, &localRank));
  int devices = 0; CUDA_OK(cudaGetDeviceCount(&devices)); if (localRank >= devices) fail("too few GPUs");
  CUDA_OK(cudaSetDevice(localRank));
  ncclUniqueId id{}; if (worldRank == 0) NCCL_OK(ncclGetUniqueId(&id));
  MPI_OK(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));
  ncclComm_t comm{}; ncclConfig_t config = NCCL_CONFIG_INITIALIZER; config.blocking = nonblocking ? 0 : 1;
  ncclResult_t init = ncclCommInitRankConfig(&comm, worldSize, id, worldRank, &config);
  if (init != ncclSuccess && init != ncclInProgress) fail("comm initialization");
  auto ready = [&]() { ncclResult_t state; do { NCCL_OK(ncclCommGetAsyncError(comm, &state)); } while (state == ncclInProgress);
                       if (state != ncclSuccess) fail("communicator async error"); };
  ready();
  cudaStream_t stream{};
  if (!defaultStream) CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  const size_t region = 8 * 1024 * 1024, capacity = 2 * region;
  void* buffer{}; NCCL_OK(ncclMemAlloc(&buffer, capacity));
  void* registeredBuffer = buffer;
  if(mixedApi) NCCL_OK(ncclMemAlloc(&registeredBuffer,capacity));
  ncclWindow_t window{};
  if ((windowApi && !nullWindow) || mixedApi) {
    NCCL_OK(ncclCommWindowRegister(comm,registeredBuffer,capacity,&window,NCCL_WIN_COLL_SYMMETRIC)); ready();
  }
  ncclM2nHandle_t handle{}; NCCL_OK(ncclM2nInit(&handle, nullptr));
  int srcMeshDims[2]{rows, srcRanks / rows}, dstMeshDims[2]{dstRows, (worldSize - srcRanks) / dstRows};
  ncclMesh_t sm = NCCL_M2N_MESH_INITIALIZER, dm = NCCL_M2N_MESH_INITIALIZER;
  sm.ndims = dm.ndims = 2; sm.dims = srcMeshDims; dm.dims = dstMeshDims; dm.startRank = srcRanks;
  unsigned cases = 0;
  auto run = [&](int ndims, std::array<int, 2> sp, std::array<int, 2> dp, const size_t global[], size_t itemBytes) {
    ncclDataType_t type = itemBytes == 1 ? ncclUint8 : ncclInt32;
    size_t srcShape[3]{}, dstShape[3]{};
    int srcPlacements[2]{}, dstPlacements[2]{};
    ncclDistTensor_t src = tensor(&sm, ndims, sp, global, buffer, type, srcShape, srcPlacements);
    ncclDistTensor_t dst = tensor(&dm, ndims, dp, global, buffer, type, dstShape, dstPlacements);
    const ncclDistTensor_t& own = src.dataPtr ? src : dst;
    size_t bytes = elements(own) * itemBytes;
    if (bytes + 64 > region) fail("test buffer too small");
    unsigned iterations = grouped ? 2 : 1;
    for (unsigned j = 0; j < iterations; j++) {
      auto* ptr = static_cast<unsigned char*>(buffer) + j * region;
      CUDA_OK(cudaMemsetAsync(ptr, 0xcd, bytes + 64, stream));
      if (src.dataPtr) {
        auto input = expected(src, global, itemBytes, cases * 3 + j);
        CUDA_OK(cudaMemcpyAsync(ptr, input.data(), bytes, cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
      }
    }
    CUDA_OK(cudaStreamSynchronize(stream)); MPI_OK(MPI_Barrier(MPI_COMM_WORLD));
    if (grouped) NCCL_OK(ncclM2nGroupStart());
    for (unsigned j = 0; j < iterations; j++) {
      auto s = src, d = dst;
      if (s.dataPtr) s.dataPtr = static_cast<unsigned char*>(buffer) + j * region;
      if (d.dataPtr) d.dataPtr = static_cast<unsigned char*>(buffer) + j * region;
      if (windowApi) NCCL_OK(ncclReshardWithWindow(handle, comm, window, &s, &d, stream));
      else NCCL_OK(ncclReshard(handle, comm, &s, &d, stream));
    }
    if (grouped) NCCL_OK(ncclM2nGroupEnd());
    ready(); CUDA_OK(cudaStreamSynchronize(stream));
    for (unsigned j = 0; j < iterations; j++) {
      auto* ptr = static_cast<unsigned char*>(buffer) + j * region;
      std::vector<unsigned char> actual(bytes + 64);
      CUDA_OK(cudaMemcpy(actual.data(), ptr, actual.size(), cudaMemcpyDeviceToHost));
      auto wanted = expected(own, global, itemBytes, cases * 3 + j);
      if (!std::equal(wanted.begin(), wanted.end(), actual.begin()) ||
          !std::all_of(actual.begin() + bytes, actual.end(), [](unsigned char b) { return b == 0xcd; })) {
        std::fprintf(stderr, "case=%u ndims=%d src=[%d,%d] dst=[%d,%d] item=%zu grouped=%d\n",
                     cases, ndims, sp[0], sp[1], dp[0], dp[1], itemBytes, grouped);
        fail("tensor contents or guard bytes mismatch");
      }
    }
    MPI_OK(MPI_Barrier(MPI_COMM_WORLD)); cases++;
    if (worldRank == 0 && cases % 64 == 0) { std::printf("PROGRESS cases=%u\n", cases); std::fflush(stdout); }
  };
  std::vector<ncclComm_t> extraParents;
  if (mixedApi) {
    runMixedApi(handle,comm,stream,buffer,registeredBuffer,window);
    cases=10;
  } else if (pooledParents) {
    extraParents = runPooledParents(handle, stream, buffer);
  } else if (hostPackMatrix) {
    // Small public-API matrix for HOST PACK: both mesh-axis orders, full
    // replication, cross-dimension rectangles, and repeated/multi-axis sharding.
    // Run with 8 ranks, src=2x2 and dst=2x2. No device or window API assumptions.
    if (worldSize != 8 || srcRanks != 4 || rows != 2 || dstRows != 2 || windowApi) fail("HOST test mesh");
    run(1, {-1, 0}, {0, -1}, small, 1);
    run(1, {-1, -1}, {-1, 0}, small, 4);
    run(2, {-1, 0}, {-1, 1}, small, 4);
    run(2, {0, -1}, {1, -1}, small, 1);
    run(2, {0, 1}, {1, 0}, small, 4);
    run(2, {0, 0}, {-1, -1}, small, 1);
    run(3, {-1, 1}, {-1, 2}, small, 4); // Both send packing and receive unpacking.
    run(3, {1, 2}, {2, 1}, small, 1);
    const size_t uneven[3] = {3, 24, 24};
    run(3, {-1, 1}, {-1, 2}, uneven, 4); // HOST direct-S/R fallback, no device fallback.
  } else {
  for (int n = 1; n <= 3; n++)
    for (int s0 = -1; s0 < n; s0++) for (int s1 = -1; s1 < n; s1++)
    for (int d0 = -1; d0 < n; d0++) for (int d1 = -1; d1 < n; d1++)
      run(n, {s0, s1}, {d0, d1}, small, cases % 2 == 0 ? 1 : 4);
  run(3, {0, 1}, {1, 2}, large, 4);
  run(3, {2, 2}, {0, 1}, large, 4);
  run(3, {0, 2}, {2, 0}, large, 1);
  }
  NCCL_OK(ncclM2nFinalize(handle));
  for (auto parent : extraParents) if (parent != nullptr) NCCL_OK(ncclCommDestroy(parent));
  if (window != nullptr) { NCCL_OK(ncclCommWindowDeregister(comm, window)); ready(); }
  if(mixedApi) NCCL_OK(ncclMemFree(registeredBuffer));
  NCCL_OK(ncclCommDestroy(comm)); NCCL_OK(ncclMemFree(buffer));
  if (!defaultStream) CUDA_OK(cudaStreamDestroy(stream));
  MPI_OK(MPI_Comm_free(&local));
  if (worldRank == 0) std::printf("MULTI_DIM_GPU_PASS cases=%u api=%s grouped=%d nonblocking=%d src=%dx%d dst=%dx%d\n",
                                cases, windowApi ? "window" : "default", grouped, nonblocking,
                                sm.dims[0], sm.dims[1], dm.dims[0], dm.dims[1]);
  if (worldRank == 0 && hostPackMatrix) std::printf("HOST_PACK_GPU_API=PASS cases=%u defaultStream=%d\n", cases, defaultStream);
  MPI_OK(MPI_Finalize());
}
