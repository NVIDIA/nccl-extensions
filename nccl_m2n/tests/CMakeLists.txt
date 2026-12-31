# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE.txt for more license information.

# tests/CMakeLists.txt
#
# Picked up for NCCL_M2N_BUILD_TESTS or NCCL_M2N_BUILD_CONNECTOR_TESTS.
# Builds the basic_api correctness suite:
#   basic_api_test_mpi    — MPI bootstrap, links libnccl_m2n.a
#   basic_api_test_local  — pthread (no MPI), compiles test-enabled library sources
#
# An optional extra test target in a tests/ci/ subdirectory is included via
# add_subdirectory(ci) when that directory is present.
#
# GTest discovery, in order:
#   1) Existing GTest::gtest or gtest target from the parent build.
#   2) Installed GTest package.
#   3) GTEST_DIR CMake/environment override, the repository-root third_party/googletest
#      submodule, or a vendored tests/googletest source.
#   4) Skip the test build with a clear message.
#
# MPI is required for basic_api_test_mpi; basic_api_test_local builds even
# when MPI is absent.

find_package(Threads REQUIRED)
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(NAME modelbench_support_cpu
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_model_bench_support.py")
  find_path(_HOST_PACK_NCCL_INCLUDE nccl.h HINTS ${_NCCL_M2N_NCCL_INCLUDES} NO_DEFAULT_PATH)
  if(_HOST_PACK_NCCL_INCLUDE)
    add_test(NAME host_pack_cpu
        COMMAND ${CMAKE_COMMAND} -E env "M2N_TEST_NCCL_INCLUDE=${_HOST_PACK_NCCL_INCLUDE}"
        ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/test_host_pack.py")
  endif()
endif()

find_package(MPI QUIET)

if(NCCL_M2N_BUILD_TESTS)
  # Multi-dimensional coverage runs without GTest. The geometry executable
  # exercises host planning only; launch the GPU executable under MPI.
  add_executable(multi_dim_geometry_test multi_dim_geometry_test.cc)
  target_include_directories(multi_dim_geometry_test PRIVATE "${NCCL_M2N_SOURCE_DIR}/src")
  target_link_libraries(multi_dim_geometry_test PRIVATE NCCL::m2n_static Threads::Threads)
  set_target_properties(multi_dim_geometry_test PROPERTIES CXX_STANDARD 17
      RUNTIME_OUTPUT_DIRECTORY "${NCCL_M2N_RUNTIME_DIR}")
  add_test(NAME multi_dim_geometry_test COMMAND multi_dim_geometry_test)
  if(MPI_FOUND)
    add_executable(multi_dim_test_mpi multi_dim_test.cc)
    target_compile_definitions(multi_dim_test_mpi PRIVATE OMPI_SKIP_MPICXX=1)
    target_link_libraries(multi_dim_test_mpi PRIVATE NCCL::m2n_static MPI::MPI_CXX Threads::Threads)
    set_target_properties(multi_dim_test_mpi PROPERTIES CXX_STANDARD 17
        RUNTIME_OUTPUT_DIRECTORY "${NCCL_M2N_RUNTIME_DIR}")
  endif()
  # Always available, including when GTest is absent. This target tests the
  # host-side namespace/resource contract without CUDA/NCCL runtime calls.
  add_executable(pipe_commb_resources_test pipe_commb_resources_test.cc)
  target_include_directories(pipe_commb_resources_test PRIVATE "${NCCL_M2N_SOURCE_DIR}/src")
  set_target_properties(pipe_commb_resources_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  add_test(NAME pipe_commb_resources_test COMMAND pipe_commb_resources_test)

endif()

if(NCCL_M2N_BUILD_CONNECTOR_TESTS)
  add_executable(request_local request_test.cc)
  target_include_directories(request_local PRIVATE "${NCCL_M2N_SOURCE_DIR}/src")
  target_link_libraries(request_local PRIVATE NCCL::m2n_static CUDA::cuda_driver Threads::Threads)
  set_target_properties(request_local PROPERTIES CXX_STANDARD 17
      RUNTIME_OUTPUT_DIRECTORY "${NCCL_M2N_RUNTIME_DIR}")
  add_test(NAME request_local COMMAND request_local --ranks 4)
  add_executable(connector_smoke_local connector_smoke_test.cc)
  target_include_directories(connector_smoke_local PRIVATE "${NCCL_M2N_SOURCE_DIR}/src")
  target_link_libraries(connector_smoke_local PRIVATE NCCL::m2n_static Threads::Threads)
  set_target_properties(connector_smoke_local PROPERTIES CXX_STANDARD 17
      RUNTIME_OUTPUT_DIRECTORY "${NCCL_M2N_RUNTIME_DIR}")
  add_test(NAME connector_smoke_local COMMAND connector_smoke_local --inject-failures)
  add_test(NAME connector_destroy_silent COMMAND connector_smoke_local --destroy-timeout silent)
  add_test(NAME connector_destroy_retire COMMAND connector_smoke_local --destroy-timeout retire)
  set_tests_properties(request_local connector_smoke_local connector_destroy_silent connector_destroy_retire PROPERTIES
      LABELS "gpu;persistent" RUN_SERIAL TRUE TIMEOUT 180)
  if(MPI_FOUND)
    add_executable(m2n_legacy_abi_mpi legacy_abi_test.cc)
    target_compile_definitions(m2n_legacy_abi_mpi PRIVATE OMPI_SKIP_MPICXX=1)
    target_link_libraries(m2n_legacy_abi_mpi PRIVATE NCCL::m2n MPI::MPI_CXX)
    set_target_properties(m2n_legacy_abi_mpi PROPERTIES CXX_STANDARD 17
        RUNTIME_OUTPUT_DIRECTORY "${NCCL_M2N_RUNTIME_DIR}")
    if(MPIEXEC_EXECUTABLE)
      add_test(NAME m2n_legacy_abi_mpi COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} 4
          ${MPIEXEC_PREFLAGS} $<TARGET_FILE:m2n_legacy_abi_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(m2n_legacy_abi_mpi PROPERTIES LABELS "gpu;mpi;abi"
          RUN_SERIAL TRUE TIMEOUT 180
          ENVIRONMENT "NCCL_RESHARD_COPY_ALGORITHM=PACK;NCCL_RESHARD_PIPE_NET_MODE=device")
    endif()
    add_executable(request_qwen_mpi request_qwen_test.cc)
    target_include_directories(request_qwen_mpi PRIVATE "${NCCL_M2N_SOURCE_DIR}/src" "${NCCL_M2N_SOURCE_DIR}/third_party")
    target_compile_definitions(request_qwen_mpi PRIVATE OMPI_SKIP_MPICXX=1)
    target_link_libraries(request_qwen_mpi PRIVATE NCCL::m2n MPI::MPI_CXX CUDA::cuda_driver)
    set_target_properties(request_qwen_mpi PROPERTIES CXX_STANDARD 17
        RUNTIME_OUTPUT_DIRECTORY "${NCCL_M2N_RUNTIME_DIR}")
    add_executable(request_mpi request_test.cc)
    target_include_directories(request_mpi PRIVATE "${NCCL_M2N_SOURCE_DIR}/src")
    target_compile_definitions(request_mpi PRIVATE M2N_REQUEST_MPI OMPI_SKIP_MPICXX=1)
    target_link_libraries(request_mpi PRIVATE NCCL::m2n_static MPI::MPI_CXX CUDA::cuda_driver Threads::Threads)
    set_target_properties(request_mpi PROPERTIES CXX_STANDARD 17
        RUNTIME_OUTPUT_DIRECTORY "${NCCL_M2N_RUNTIME_DIR}")
    if(MPIEXEC_EXECUTABLE)
      # Each failure scenario has its own process lifetime. In particular,
      # post-submit quarantine deliberately survives until that process exits.
      foreach(_scenario IN ITEMS normal prerequisites safe_rejection query_failure execution_failure wait_timeout)
        set(_args "")
        set(_copy PACK)
        set(_net device)
        set(_execution_fail "")
        if(_scenario STREQUAL "prerequisites")
          set(_args --prerequisites)
        elseif(_scenario STREQUAL "safe_rejection")
          set(_args --safe-rejection)
          set(_copy PIPE)
          set(_net host_rma)
        elseif(_scenario STREQUAL "query_failure")
          set(_args --query-failure)
          set(_copy PIPE)
          set(_net host_rma)
        elseif(_scenario STREQUAL "execution_failure")
          set(_args --execution-failure)
          set(_execution_fail after-submit)
        elseif(_scenario STREQUAL "wait_timeout")
          set(_args --wait-timeout)
        endif()
        set(_test "request_${_scenario}_mpi")
        add_test(NAME "${_test}" COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} 4
            ${MPIEXEC_PREFLAGS} $<TARGET_FILE:request_mpi> ${MPIEXEC_POSTFLAGS} ${_args})
        # Run inside an allocation with four GPUs. Serialize against all other
        # CTest jobs so parallel test discovery cannot oversubscribe those GPUs.
        set_tests_properties("${_test}" PROPERTIES LABELS "gpu;persistent;mpi" PROCESSORS 4 RUN_SERIAL TRUE TIMEOUT 180
            ENVIRONMENT "NCCL_RESHARD_COPY_ALGORITHM=${_copy};NCCL_RESHARD_PIPE_NET_MODE=${_net};NCCL_M2N_TEST_EXECUTION_FAIL=${_execution_fail};NCCL_M2N_TEST_PIPE_HOST_RMA_OVERRIDE=")
      endforeach()
    endif()
    add_executable(connector_smoke_mpi connector_smoke_test.cc)
    target_include_directories(connector_smoke_mpi PRIVATE "${NCCL_M2N_SOURCE_DIR}/src")
    target_compile_definitions(connector_smoke_mpi PRIVATE M2N_CONNECTOR_SMOKE_MPI OMPI_SKIP_MPICXX=1)
    target_link_libraries(connector_smoke_mpi PRIVATE NCCL::m2n_static MPI::MPI_CXX Threads::Threads)
    set_target_properties(connector_smoke_mpi PROPERTIES CXX_STANDARD 17
        RUNTIME_OUTPUT_DIRECTORY "${NCCL_M2N_RUNTIME_DIR}")
  endif()
endif()
# Private inspection declarations are visible only to test-enabled clients.
foreach(_inspection_test IN ITEMS request_local connector_smoke_local
    request_qwen_mpi request_mpi connector_smoke_mpi)
  if(TARGET ${_inspection_test})
    target_compile_definitions(${_inspection_test} PRIVATE NCCL_M2N_TESTING)
  endif()
endforeach()

if(NOT NCCL_M2N_BUILD_TESTS)
  return()
endif()

# ─── GTest ────────────────────────────────────────────────────────────────────
# Reuse a parent/package target when possible. The test binaries define their
# own main(), so only gtest is required. The source fallback compiles
# gtest-all.cc exactly once and uses an M2N-local target name.

set(_NCCL_M2N_GTEST_TARGET "")
if(TARGET GTest::gtest)
  set(_NCCL_M2N_GTEST_TARGET GTest::gtest)
elseif(TARGET gtest)
  set(_NCCL_M2N_GTEST_TARGET gtest)
else()
  find_package(GTest QUIET)
  if(TARGET GTest::gtest)
    set(_NCCL_M2N_GTEST_TARGET GTest::gtest)
  endif()
endif()

set(SRCS ${NCCL_M2N_SRC_FULL_PATHS})

# Match Make's environment-variable support without overriding an explicit
# -DGTEST_DIR value, including an intentionally empty one.
if(NOT DEFINED GTEST_DIR AND DEFINED ENV{GTEST_DIR})
  set(GTEST_DIR "$ENV{GTEST_DIR}")
endif()

# The upstream googletest repo nests the framework one level down, so the
# usable source root of the repository-root submodule is
# third_party/googletest/googletest.
get_filename_component(_NCCL_M2N_GTEST_SUBMODULE
    "${NCCL_M2N_SOURCE_DIR}/../third_party/googletest/googletest" ABSOLUTE)

set(_NCCL_M2N_GTEST_DIR "")
if(NOT _NCCL_M2N_GTEST_TARGET AND GTEST_DIR AND
   EXISTS "${GTEST_DIR}/include/gtest/gtest.h")
  set(_NCCL_M2N_GTEST_DIR "${GTEST_DIR}")
elseif(NOT _NCCL_M2N_GTEST_TARGET AND
       EXISTS "${_NCCL_M2N_GTEST_SUBMODULE}/include/gtest/gtest.h")
  set(_NCCL_M2N_GTEST_DIR "${_NCCL_M2N_GTEST_SUBMODULE}")
elseif(NOT _NCCL_M2N_GTEST_TARGET AND
       EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/googletest/include/gtest/gtest.h")
  set(_NCCL_M2N_GTEST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/googletest")
endif()

if(NOT _NCCL_M2N_GTEST_TARGET AND NOT _NCCL_M2N_GTEST_DIR)
  message(STATUS
    "nccl_m2n tests/: googletest not found — skipping basic_api. "
    "Provide GTest::gtest, install GTest, export GTEST_DIR, run "
    "'git submodule update --init third_party/googletest', or pass "
    "-DGTEST_DIR=/path/to/googletest.")
  return()
endif()

if(NOT _NCCL_M2N_GTEST_TARGET)
  message(STATUS "nccl_m2n tests/: using googletest source ${_NCCL_M2N_GTEST_DIR}")
  add_library(nccl_m2n_gtest STATIC
      "${_NCCL_M2N_GTEST_DIR}/src/gtest-all.cc")
  target_include_directories(nccl_m2n_gtest
      PUBLIC "${_NCCL_M2N_GTEST_DIR}/include"
      PRIVATE "${_NCCL_M2N_GTEST_DIR}")
  target_compile_options(nccl_m2n_gtest PRIVATE -Wno-uninitialized)
  set_target_properties(nccl_m2n_gtest PROPERTIES
      CXX_STANDARD 17
      CXX_STANDARD_REQUIRED ON
      POSITION_INDEPENDENT_CODE ON)
  set(_NCCL_M2N_GTEST_TARGET nccl_m2n_gtest)
else()
  message(STATUS "nccl_m2n tests/: using googletest target ${_NCCL_M2N_GTEST_TARGET}")
endif()

# ─── MPI (optional) ───────────────────────────────────────────────────────────
find_package(MPI)

# ─── basic_api_test_local (no MPI) ────────────────────────────────────────────
add_executable(basic_api_test_local
    nonblocking_comm_test.cc
    basic_api_test_local.cc
    pack_compact_args_test.cc
    pack_staging_pool_test.cc
    devcomm_cache_test.cc
    test_helpers.cu
    ${SRCS}
)
target_include_directories(basic_api_test_local PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${NCCL_M2N_SOURCE_DIR}/src
    ${NCCL_M2N_INCLUDE_DIR}
)
target_include_directories(basic_api_test_local SYSTEM PRIVATE
    ${NCCL_M2N_SOURCE_DIR}/third_party
    ${_NCCL_M2N_NCCL_INCLUDES}
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_definitions(basic_api_test_local PRIVATE
    NCCL_OS_LINUX
    NCCL_M2N_TESTING
)
target_compile_options(basic_api_test_local PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
target_link_libraries(basic_api_test_local PRIVATE
    ${_NCCL_M2N_NCCL_TARGET}
    CUDA::cudart
    CUDA::cuda_driver
    ${_NCCL_M2N_GTEST_TARGET}
    Threads::Threads
)
if(_NCCL_M2N_NCCL_HEADER_TARGET)
  add_dependencies(basic_api_test_local ${_NCCL_M2N_NCCL_HEADER_TARGET})
endif()

# ─── basic_api_test_mpi (only when MPI present) ───────────────────────────────
if(MPI_FOUND)
  add_executable(basic_api_test_mpi
      basic_api_test_mpi.cc
      pipe_graph_path_test.cc
      test_helpers.cu
  )
  target_include_directories(basic_api_test_mpi PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${NCCL_M2N_SOURCE_DIR}/src
      ${NCCL_M2N_INCLUDE_DIR}
  )
  target_include_directories(basic_api_test_mpi SYSTEM PRIVATE
      ${NCCL_M2N_SOURCE_DIR}/third_party
      ${_NCCL_M2N_NCCL_INCLUDES}
      ${CUDAToolkit_INCLUDE_DIRS}
  )
  target_link_libraries(basic_api_test_mpi PRIVATE
      NCCL::m2n_static
      ${_NCCL_M2N_GTEST_TARGET}
      MPI::MPI_CXX
      Threads::Threads
  )
else()
  message(STATUS "nccl_m2n tests/: MPI not found — skipping basic_api_test_mpi.")
endif()

set_target_properties(basic_api_test_local PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${NCCL_M2N_RUNTIME_DIR}"
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    BUILD_RPATH "${NCCL_M2N_LIBRARY_DIR}"
    INSTALL_RPATH "$ORIGIN/../lib"
)

if(MPI_FOUND)
  set_target_properties(basic_api_test_mpi PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${NCCL_M2N_RUNTIME_DIR}"
      CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
      CXX_STANDARD 17
      CXX_STANDARD_REQUIRED ON
      CUDA_STANDARD 17
      CUDA_STANDARD_REQUIRED ON
      BUILD_RPATH "${NCCL_M2N_LIBRARY_DIR}"
      INSTALL_RPATH "$ORIGIN/../lib"
  )
endif()

# CTest registration (`cmake --build build && ctest --test-dir build`).
add_test(NAME basic_api_test_local
         COMMAND basic_api_test_local
         WORKING_DIRECTORY "${NCCL_M2N_RUNTIME_DIR}")
add_test(NAME basic_api_pack_local
         COMMAND basic_api_test_local --api default --copy-algorithm pack
         WORKING_DIRECTORY "${NCCL_M2N_RUNTIME_DIR}")
# basic_api_test_mpi is launched under mpirun, not registered as a plain
# ctest entry.

# ─── Optional extra tests ─────────────────────────────────────────────────────
# Built when a tests/ci/ subdirectory is present; harmless when it is absent.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ci/CMakeLists.txt")
  add_subdirectory(ci)
endif()
