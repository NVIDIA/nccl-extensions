/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 * See LICENSE.txt for more license information.
 ************************************************************************/
#include "nccl_m2n.h"
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define REQUIRE(condition) do { if (!(condition)) { \
  std::fprintf(stderr, "legacy ABI test: %s at line %d\n", #condition, __LINE__); \
  MPI_Abort(MPI_COMM_WORLD, 1); std::abort(); } } while (0)

int main(int argc, char** argv) {
  REQUIRE(MPI_Init(&argc, &argv) == MPI_SUCCESS);
  int rank, ranks, device;
  REQUIRE(MPI_Comm_rank(MPI_COMM_WORLD, &rank) == MPI_SUCCESS);
  REQUIRE(MPI_Comm_size(MPI_COMM_WORLD, &ranks) == MPI_SUCCESS && ranks == 4);
  MPI_Comm local;
  REQUIRE(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local) == MPI_SUCCESS);
  REQUIRE(MPI_Comm_rank(local, &device) == MPI_SUCCESS);
  REQUIRE(cudaSetDevice(device) == cudaSuccess);
  ncclUniqueId id;
  if (rank == 0) REQUIRE(ncclGetUniqueId(&id) == ncclSuccess);
  REQUIRE(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD) == MPI_SUCCESS);
  ncclComm_t comm;
  REQUIRE(ncclCommInitRank(&comm, ranks, id, rank) == ncclSuccess);
  ncclM2nConfig_t config = NCCL_M2N_CONFIG_INITIALIZER;
  config.version = 2;
  ncclM2nHandle_t handle;
  REQUIRE(ncclM2nInit(&handle, &config) == ncclSuccess);
  cudaStream_t stream;
  REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
  void* buffer;
  REQUIRE(cudaMalloc(&buffer, 32 * sizeof(int)) == cudaSuccess);
  int meshDims[] = {1, 2}, srcPlacement[] = {-1, 0}, dstPlacement[] = {-1, 1};
  size_t srcShape[] = {4, 8}, dstShape[] = {8, 4};
  ncclMesh_t srcMesh = NCCL_M2N_MESH_INITIALIZER, dstMesh = NCCL_M2N_MESH_INITIALIZER;
  srcMesh.ndims = dstMesh.ndims = 2;
  srcMesh.dims = dstMesh.dims = meshDims;
  dstMesh.startRank = 2;
  ncclDistTensor_t src = NCCL_M2N_DIST_TENSOR_INITIALIZER, dst = NCCL_M2N_DIST_TENSOR_INITIALIZER;
  src.localShape = srcShape; src.mesh = &srcMesh; src.placements = srcPlacement;
  dst.localShape = dstShape; dst.mesh = &dstMesh; dst.placements = dstPlacement;
  src.ndims = dst.ndims = 2; src.dtype = dst.dtype = ncclInt32;
  src.dataPtr = rank < 2 ? buffer : nullptr;
  dst.dataPtr = rank >= 2 ? buffer : nullptr;
  // Cross version 2/3 mesh and tensor headers, through direct and grouped calls.
  for (unsigned int tensorVersion : {2u, 3u}) {
    for (unsigned int meshVersion : {2u, 3u}) {
      src.version = dst.version = tensorVersion;
      srcMesh.version = dstMesh.version = meshVersion;
      for (bool grouped : {false, true}) {
        std::vector<int> host(32, -1);
        if (rank < 2) {
          for (int row = 0; row < 4; ++row)
            for (int col = 0; col < 8; ++col) host[row * 8 + col] = (rank * 4 + row) * 8 + col + 100;
        }
        REQUIRE(cudaMemcpyAsync(buffer, host.data(), 32 * sizeof(int), cudaMemcpyHostToDevice, stream) == cudaSuccess);
        if (grouped) REQUIRE(ncclM2nGroupStart() == ncclSuccess);
        REQUIRE(ncclReshard(handle, comm, &src, &dst, stream) == ncclSuccess);
        if (grouped) REQUIRE(ncclM2nGroupEnd() == ncclSuccess);
        REQUIRE(cudaMemcpyAsync(host.data(), buffer, 32 * sizeof(int), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
        if (rank >= 2) {
          for (int row = 0; row < 8; ++row)
            for (int col = 0; col < 4; ++col) REQUIRE(host[row * 4 + col] == row * 8 + (rank - 2) * 4 + col + 100);
        }
      }
    }
  }
  for (unsigned int bad : {1u, 4u}) {
    src.version = bad;
    REQUIRE(ncclReshard(handle, comm, &src, &dst, stream) == ncclInvalidArgument);
    REQUIRE(ncclM2nGroupStart() == ncclSuccess);
    REQUIRE(ncclReshard(handle, comm, &src, &dst, stream) == ncclInvalidArgument);
    REQUIRE(ncclM2nGroupEnd() == ncclInvalidArgument);
    src.version = 2;
    srcMesh.version = bad;
    REQUIRE(ncclReshard(handle, comm, &src, &dst, stream) == ncclInvalidArgument);
    REQUIRE(ncclM2nGroupStart() == ncclSuccess);
    REQUIRE(ncclReshard(handle, comm, &src, &dst, stream) == ncclInvalidArgument);
    REQUIRE(ncclM2nGroupEnd() == ncclInvalidArgument);
    srcMesh.version = 2;
  }
  REQUIRE(ncclM2nFinalize(handle) == ncclSuccess);
  REQUIRE(cudaFree(buffer) == cudaSuccess && cudaStreamDestroy(stream) == cudaSuccess);
  REQUIRE(ncclCommFinalize(comm) == ncclSuccess && ncclCommDestroy(comm) == ncclSuccess);
  REQUIRE(MPI_Comm_free(&local) == MPI_SUCCESS);
  if (rank == 0) std::puts("LEGACY_ABI_PASS v2,v3,mixed,grouped,rejection");
  REQUIRE(MPI_Finalize() == MPI_SUCCESS);
}
