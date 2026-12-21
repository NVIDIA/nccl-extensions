# NCCL EP Example/Library CMake Configuration

# NCCL_EP requires sm_90+. If the caller passed -DCMAKE_CUDA_ARCHITECTURES use
# it as-is and let nvcc fail if it's below sm_90. Otherwise mirror the
# per-CUDA-version block in the root CMakeLists.txt trimmed to Hopper+.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    if(CUDA_MAJOR EQUAL 11)
        if(CUDA_MINOR LESS 8)
            message(FATAL_ERROR "NCCL_EP requires CUDA 11.8+ for sm_90 support. Got CUDA ${CUDAToolkit_VERSION}")
        else()
            set(CMAKE_CUDA_ARCHITECTURES "90")
        endif()
    elseif(CUDA_MAJOR EQUAL 12)
        if(CUDA_MINOR LESS 8)
            set(CMAKE_CUDA_ARCHITECTURES "90")
        else()
            set(CMAKE_CUDA_ARCHITECTURES "90;100;120")
        endif()
    elseif(CUDA_MAJOR GREATER_EQUAL 13)
        set(CMAKE_CUDA_ARCHITECTURES "90;100;110;120")
    else()
        message(FATAL_ERROR "NCCL_EP requires CUDA 11.8+ for sm_90 support. Got CUDA ${CUDAToolkit_VERSION}")
    endif()
endif()
message(STATUS "NCCL_EP using CUDA_ARCHITECTURES: ${CMAKE_CUDA_ARCHITECTURES}")

# Parse library version from include/nccl_ep.h (single source of truth).
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/include/nccl_ep.h _NCCL_EP_HEADER_CONTENT)
string(REGEX REPLACE ".*#define NCCL_EP_MAJOR ([0-9]+).*" "\\1" NCCL_EP_MAJOR "${_NCCL_EP_HEADER_CONTENT}")
string(REGEX REPLACE ".*#define NCCL_EP_MINOR ([0-9]+).*" "\\1" NCCL_EP_MINOR "${_NCCL_EP_HEADER_CONTENT}")
string(REGEX REPLACE ".*#define NCCL_EP_PATCH ([0-9]+).*" "\\1" NCCL_EP_PATCH "${_NCCL_EP_HEADER_CONTENT}")
unset(_NCCL_EP_HEADER_CONTENT)
message(STATUS "NCCL EP version: ${NCCL_EP_MAJOR}.${NCCL_EP_MINOR}.${NCCL_EP_PATCH}")

# Build layout:
#   NCCL_HOME          — input: NCCL core headers + libnccl.so
#   NCCL_EP_BUILDDIR   — output: NCCL EP artifacts
# Defaults to the vendored NCCL submodule's build output; override NCCL_HOME
# via -DNCCL_HOME=... to point at your own from-source NCCL build.

set(NCCL_SUBMODULE_HOME "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/nccl" CACHE PATH "Vendored NCCL submodule checkout")
set(NCCL_HOME "${NCCL_SUBMODULE_HOME}/build" CACHE PATH "NCCL core build/install directory used by NCCL EP")
set(NCCL_EP_BUILDDIR "${CMAKE_BINARY_DIR}" CACHE PATH "NCCL EP build output directory")
set(NCCL_INCDIR "${NCCL_HOME}/include")
set(NCCL_LIBDIR "${NCCL_HOME}/lib")
set(NCCL_EP_INCDIR "${NCCL_EP_BUILDDIR}/include")
set(NCCL_EP_LIBDIR "${NCCL_EP_BUILDDIR}/lib")

# One-time: build the vendored NCCL submodule so the default NCCL_HOME
# (third_party/nccl/build) has artifacts. Mirrors the `nccl-submodule` Make
# target; not a dependency of any build target — building NCCL is a
# deliberate, separate step. Run with: cmake --build <builddir> --target nccl-submodule
add_custom_target(nccl-submodule
    COMMAND sh -c "if [ ! -f '${NCCL_SUBMODULE_HOME}/makefiles/version.mk' ]; then \
        echo 'error: ${NCCL_SUBMODULE_HOME} is empty. Run: git submodule update --init third_party/nccl' 1>&2; \
        exit 1; \
    fi"
    COMMAND make -C "${NCCL_SUBMODULE_HOME}" -j src.build
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Building vendored NCCL submodule"
    VERBATIM
)

# Source files
set(NCCL_EP_HOST_SRC
    nccl_ep.cc
    nccl_ep_cft.cc
    nccl_ep_env.cc
    device/jit/jit_utils.cc
    device/jit/jit_cache.cc
    device/jit/nvcc_compiler.cc
    device/jit/jit_runtime.cc
)

set(NCCL_EP_DEVICE_SRC
    device/ll_ep_adapter.cu
    device_api/ll/recovery.cu
    device/ht_ep_adapter.cu
)

set(NCCL_EP_SRC
    ${NCCL_EP_HOST_SRC}
    ${NCCL_EP_DEVICE_SRC}
)

add_library(nccl_ep_shared SHARED
    ${NCCL_EP_SRC}
)
add_library(nccl_ep_static STATIC
    ${NCCL_EP_SRC}
)
add_custom_target(nccl_ep_lib DEPENDS nccl_ep_shared nccl_ep_static)

set(NCCL_EP_TARGETS nccl_ep_shared nccl_ep_static)

set_target_properties(nccl_ep_shared nccl_ep_static PROPERTIES
    OUTPUT_NAME "nccl_ep"
    ARCHIVE_OUTPUT_DIRECTORY "${NCCL_EP_LIBDIR}"
    LIBRARY_OUTPUT_DIRECTORY "${NCCL_EP_LIBDIR}"
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
)

# Version the shared library:
#   libnccl_ep.so.MAJOR.MINOR.PATCH (actual file)
#   libnccl_ep.so.MAJOR             (SONAME; linker symlink)
#   libnccl_ep.so                   (unversioned symlink for build/runtime loading)
set_target_properties(nccl_ep_shared PROPERTIES
    VERSION   ${NCCL_EP_MAJOR}.${NCCL_EP_MINOR}.${NCCL_EP_PATCH}
    SOVERSION ${NCCL_EP_MAJOR}
)

# No RUNPATH baked into the artifact (matches libnccl.so's convention).
# BUILD_WITH_INSTALL_RPATH=TRUE ensures the build-tree binary also has no
# embedded paths, so wheel staging that copies from the build dir is safe.
set_target_properties(nccl_ep_shared PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH ""
)

set(NCCL_EP_JIT_SOURCE_DIR "${NCCL_EP_INCDIR}/nccl_ep")
set(NCCL_EP_JIT_BUILD_INCLUDE_DIR "${NCCL_INCDIR}")
set(NCCL_EP_JIT_CUDA_INCLUDE_DIR "")
if(CUDAToolkit_INCLUDE_DIRS)
    list(GET CUDAToolkit_INCLUDE_DIRS 0 NCCL_EP_JIT_CUDA_INCLUDE_DIR)
endif()
set(NCCL_EP_JIT_CONFIG_HEADER "${NCCL_EP_JIT_SOURCE_DIR}/config.h")
set(NCCL_EP_JIT_HEADERS
    device/ht_ep.cuh
    device/ht/ht_gin_signal_layout.cuh
    device/ht_compact_prob.cuh
    ht_compact_prob.h
    device/ht/ht_combine_packed.cuh
    device/ht/unordered/ht_ep_unordered.cuh
    device/ht/unordered/ht_gin_dispatch_batch.cuh
    device/ht/unordered/local_dispatch_pack.cuh
    device/ht/unordered/ep_dispatch_channel.cuh
    device/ht/ht_common.cuh
    device/ht/ht_ep_shared.cuh
    device/mxfp8_quant.cuh
    device/quant_recipe.cuh
    device/device_primitives.cuh
    device/ht_ep_configs.cuh
    device/cuda_compat_shims.cuh
    device/scan_kernel.cuh
    device/count_kernel.cuh
    device/macros.cuh
    device/ll_ep.cuh
    device/ll_ep_adapter.cuh
    device/ll/ll_common.cuh
    device/ll/ll_dispatch_recipe.cuh
    device/ll/ll_ep_smem.cuh
    device/ll/ll_gin.cuh
    device/ll/ll_dispatch_recv.cuh
    device/ll/ll_lsa_primitives.cuh
    device/ll/ll_mask.cuh
    device/ll/ll_logfmt.cuh
    device/ll/ll_dispatch_hier.cuh
    device/ll/ll_hier_delivery.cuh
    device/ll/ll_dispatch_lsa.cuh
    device/ll/ll_cft_common.cuh
    device/ll/ll_dispatch_cft_lsa.cuh
    device/ll/ll_combine_lsa.cuh
    device/ll/ll_combine_cft_lsa.cuh
    device/ll/ll_cft_combine_completion.cuh
    device/cft.cuh
    device/ll_ep_cft.cuh
    device/lamport.cuh
    device_api/types.hpp
    device_api/geometry.hpp
    device_api/ll/workspace.hpp
    device_api/handle.cuh
    device_api/execution.cuh
    device_api/api.cuh
    device_api/functions.cuh
    device_api/ll/ll_calls.cuh
    device_api/ll/ll_lamport.cuh
    device_api/ll/ll_overlap.cuh
    device_api/ll/ll_dispatch_wire.cuh
    device_api/ll/ll_dispatch.cuh
    device_api/ll/ll_fabric.cuh
    device_api/ll/ll_dispatch_hier.cuh
    device_api/ll/ll_fabric_lsa.cuh
    device_api/ll/ll_compact.cuh
    device_api/ll/ll_recv.cuh
    device_api/ll/ll_combine_wire.cuh
    device_api/ll/ll_return.cuh
    device_api/ll/ll_combine.cuh
    device_api/ll/ll_wave.cuh
)

file(MAKE_DIRECTORY "${NCCL_EP_JIT_SOURCE_DIR}")
file(WRITE "${NCCL_EP_JIT_CONFIG_HEADER}"
    "#pragma once\n"
    "#define NCCL_EP_JIT_SOURCE_DIR \"${NCCL_EP_JIT_SOURCE_DIR}\"\n"
    "#define NCCL_EP_JIT_BUILD_INCLUDE_DIR \"${NCCL_EP_JIT_BUILD_INCLUDE_DIR}\"\n"
    "#define NCCL_EP_JIT_CUDA_INCLUDE_DIR \"${NCCL_EP_JIT_CUDA_INCLUDE_DIR}\"\n"
)

foreach(header IN LISTS NCCL_EP_JIT_HEADERS)
    get_filename_component(header_dir "${header}" DIRECTORY)
    file(MAKE_DIRECTORY "${NCCL_EP_JIT_SOURCE_DIR}/${header_dir}")
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/${header}" "${NCCL_EP_JIT_SOURCE_DIR}/${header}" COPYONLY)
endforeach()
configure_file(include/common.hpp "${NCCL_EP_JIT_SOURCE_DIR}/common.hpp" COPYONLY)
configure_file(include/ep_enums.h "${NCCL_EP_JIT_SOURCE_DIR}/ep_enums.h" COPYONLY)
configure_file(include/cuda_fp_features.h "${NCCL_EP_JIT_SOURCE_DIR}/cuda_fp_features.h" COPYONLY)

set(NCCL_EP_INCLUDE_DIRS
    ${NCCL_EP_INCDIR}
    ${NCCL_EP_JIT_SOURCE_DIR}
    ${NCCL_INCDIR}
    ${NCCL_INCDIR}/nccl_device
    ${CUDAToolkit_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}/cccl
)
# In-tree sources (nccl_ep.cc, device/jit/*.hpp included from device/*.cu)
set(NCCL_EP_SOURCE_INCDIR ${CMAKE_CURRENT_SOURCE_DIR})

# Largest NUM_ACC the combine RED loops keep register-resident. Consumed by the
# pipeline-count heuristic in device/ht_ep_adapter.cu; ht_ep.cuh supplies the same
# default when it is not defined. Mirrors `make COMBINE_MAX_ACC=N`; configure with
# -DNCCL_EP_COMBINE_MAX_ACC=N. Applied to CXX and CUDA alike, since nvcc_compiler.cc
# (host) forwards the value into the JIT -D flags and ht_ep_adapter.cu (device TU)
# reads it directly.
set(NCCL_EP_COMBINE_MAX_ACC 64 CACHE STRING "Largest combine RED NUM_ACC kept register-resident")

# Allow device code to call host constexpr with --expt-relaxed-constexpr
# Hides all symbols by default in the host compiled object files with -fvisibility=hidden
foreach(t IN LISTS NCCL_EP_TARGETS)
    target_compile_options(${t} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
        $<$<COMPILE_LANGUAGE:CUDA>:--compiler-options=-fvisibility=hidden>
        $<$<COMPILE_LANGUAGE:CXX>:-include>
        $<$<COMPILE_LANGUAGE:CXX>:${NCCL_EP_JIT_CONFIG_HEADER}>
    )
    if(TARGET CUDA::cuda_driver)
        target_link_libraries(${t} PUBLIC CUDA::cuda_driver)
    else()
        target_link_libraries(${t} PUBLIC cuda)
    endif()
    target_compile_definitions(${t} PRIVATE NCCL_EP_COMBINE_MAX_ACC=${NCCL_EP_COMBINE_MAX_ACC})
    target_include_directories(${t} PUBLIC ${NCCL_EP_INCLUDE_DIRS})
    target_include_directories(${t} PRIVATE ${NCCL_EP_SOURCE_INCDIR})
    target_link_directories(${t} PUBLIC ${NCCL_LIBDIR})
    target_link_libraries(${t} PUBLIC -lnccl)
    target_link_libraries(${t} PUBLIC ${CUDAToolkit_LIBRARIES})
endforeach()

# Copy public API header to NCCL_EP_BUILDDIR/include (runs at configure)
file(MAKE_DIRECTORY "${NCCL_EP_INCDIR}")
configure_file(include/nccl_ep.h "${NCCL_EP_INCDIR}/nccl_ep.h" COPYONLY)
configure_file(include/nccl_ep_device.h "${NCCL_EP_INCDIR}/nccl_ep_device.h" COPYONLY)
configure_file(include/nccl_ep_device.cuh "${NCCL_EP_INCDIR}/nccl_ep_device.cuh" COPYONLY)

# Install to NCCL_EP_BUILDDIR.
install(FILES
    include/nccl_ep.h
    include/nccl_ep_device.h
    include/nccl_ep_device.cuh
    DESTINATION "${NCCL_EP_INCDIR}"
)
foreach(header IN LISTS NCCL_EP_JIT_HEADERS)
    get_filename_component(header_dir "${header}" DIRECTORY)
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/${header}"
        DESTINATION "${NCCL_EP_INCDIR}/nccl_ep/${header_dir}"
    )
endforeach()
install(FILES
    include/common.hpp
    include/ep_enums.h
    include/cuda_fp_features.h
    DESTINATION "${NCCL_EP_INCDIR}/nccl_ep"
)

install(TARGETS ${NCCL_EP_TARGETS}
    LIBRARY DESTINATION "${NCCL_EP_LIBDIR}"
    ARCHIVE DESTINATION "${NCCL_EP_LIBDIR}"
)
