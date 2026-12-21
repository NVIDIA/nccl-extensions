# NCCL_EP: Expert Parallelism extension for NCCL
#
# Build with: make -C nccl_ep
# Requires NCCL to be built first (see the vendored submodule at
# ../third_party/nccl, or point NCCL_HOME at your own build).

# Keep the host compiler defaults aligned with NCCL without loading build
# helpers from the submodule itself.
NCCL_EXTENSIONS_ROOT := $(abspath ..)
NCCL_SUBMODULE_HOME := $(NCCL_EXTENSIONS_ROOT)/third_party/nccl
CXXSTD := -std=c++17
include ../makefiles/common.mk

NCCL_HOME ?= $(NCCL_SUBMODULE_HOME)/build
NCCL_INCDIR := $(NCCL_HOME)/include
NCCL_LIBDIR := $(NCCL_HOME)/lib

# NVCC_CXX_COMPILER: nvcc -ccbin; from CXX if one token, else g++
ifeq ($(words $(CXX)),1)
NVCC_CXX_COMPILER ?= $(CXX)
else
NVCC_CXX_COMPILER ?= g++
endif

# NCCL_EP requires sm_90+. If the caller supplied NVCC_GENCODE (env or command
# line) use it as-is and let nvcc fail if it's below sm_90. Otherwise override
# with the following values.
NCCL_EP_CUDA12_GENCODE   = -gencode=arch=compute_90,code=sm_90
NCCL_EP_CUDA12_8_GENCODE = -gencode=arch=compute_100,code=sm_100 \
                           -gencode=arch=compute_100a,code=sm_100a \
                           -gencode=arch=compute_120,code=sm_120
NCCL_EP_CUDA13_GENCODE   = -gencode=arch=compute_103a,code=sm_103a \
                           -gencode=arch=compute_110,code=sm_110
NCCL_EP_CUDA12_PTX       = -gencode=arch=compute_90,code=compute_90
NCCL_EP_CUDA13_PTX       = -gencode=arch=compute_120,code=compute_120

ifeq ($(origin NVCC_GENCODE),file)
  ifeq ($(shell test "0$(CUDA_MAJOR)" -ge 13; echo $$?),0)
    NVCC_GENCODE := $(NCCL_EP_CUDA12_GENCODE) $(NCCL_EP_CUDA12_8_GENCODE) $(NCCL_EP_CUDA13_GENCODE) $(NCCL_EP_CUDA13_PTX)
  else ifeq ($(shell test "0$(CUDA_MAJOR)" -eq 12 -a "0$(CUDA_MINOR)" -ge 8; echo $$?),0)
    NVCC_GENCODE := $(NCCL_EP_CUDA12_GENCODE) $(NCCL_EP_CUDA12_8_GENCODE) $(NCCL_EP_CUDA13_PTX)
  else ifeq ($(shell test "0$(CUDA_MAJOR)" -eq 11 -a "0$(CUDA_MINOR)" -ge 8 -o "0$(CUDA_MAJOR)" -gt 11; echo $$?),0)
    NVCC_GENCODE := $(NCCL_EP_CUDA12_GENCODE) $(NCCL_EP_CUDA12_PTX)
  else
    $(error ERROR: NCCL_EP requires CUDA 11.8+ for sm_90 support. Got CUDA $(CUDA_MAJOR).$(CUDA_MINOR))
  endif
endif

.PHONY: all build clean lib ep_test ep_bench af_test ll_cft_recv_tail device_api_example ep_device_bench

# Build layout:
#   NCCL_HOME — input: NCCL core headers + libnccl.so
#   BUILDDIR  — output: NCCL EP artifacts
# NCCL_HOME defaults to the vendored NCCL build; BUILDDIR defaults to this
# repository's shared build directory. They can be overridden independently.

BUILDDIR ?= $(NCCL_EXTENSIONS_ROOT)/build

OBJDIR := $(BUILDDIR)/obj/nccl_ep
LIBDIR := $(BUILDDIR)/lib
INCDIR := $(BUILDDIR)/include
DST_DIR := $(BUILDDIR)/test/nccl_ep
JIT_DIR := $(INCDIR)/nccl_ep
JIT_CONFIG_HEADER := $(JIT_DIR)/config.h

# NVCC JIT support is required for HT and LL modes.
NCCL_EP_JIT_HEADERS := \
    device/ht_ep.cuh \
    device/ht/ht_gin_signal_layout.cuh \
    device/ht_compact_prob.cuh \
    ht_compact_prob.h \
    device/ht/ht_combine_packed.cuh \
    device/ht/unordered/ht_ep_unordered.cuh \
    device/ht/unordered/ht_gin_dispatch_batch.cuh \
    device/ht/unordered/local_dispatch_pack.cuh \
    device/ht/unordered/ep_dispatch_channel.cuh \
    device/ht/ht_common.cuh \
    device/ht/ht_ep_shared.cuh \
    device/mxfp8_quant.cuh \
    device/quant_recipe.cuh \
    device/device_primitives.cuh \
    device/ht_ep_configs.cuh \
    device/cuda_compat_shims.cuh \
    device/scan_kernel.cuh \
    device/count_kernel.cuh \
    device/macros.cuh \
    device/ll_ep.cuh \
    device/ll_ep_adapter.cuh \
    device/ll/ll_common.cuh \
    device/ll/ll_dispatch_recipe.cuh \
    device/ll/ll_ep_smem.cuh \
    device/ll/ll_gin.cuh \
    device/ll/ll_dispatch_recv.cuh \
    device/ll/ll_lsa_primitives.cuh \
    device/ll/ll_mask.cuh \
    device/ll/ll_logfmt.cuh \
    device/ll/ll_dispatch_hier.cuh \
    device/ll/ll_hier_delivery.cuh \
    device/ll/ll_dispatch_lsa.cuh \
    device/ll/ll_cft_common.cuh \
    device/ll/ll_dispatch_cft_lsa.cuh \
    device/ll/ll_combine_lsa.cuh \
    device/ll/ll_combine_cft_lsa.cuh \
    device/ll/ll_cft_combine_completion.cuh \
    device/cft.cuh \
    device/ll_ep_cft.cuh \
    device/lamport.cuh \
    device_api/types.hpp \
    device_api/geometry.hpp \
    device_api/ll/workspace.hpp \
    device_api/handle.cuh \
    device_api/execution.cuh \
    device_api/api.cuh \
    device_api/functions.cuh \
    device_api/ll/ll_calls.cuh \
    device_api/ll/ll_lamport.cuh \
    device_api/ll/ll_overlap.cuh \
    device_api/ll/ll_dispatch_wire.cuh \
    device_api/ll/ll_dispatch.cuh \
    device_api/ll/ll_fabric.cuh \
    device_api/ll/ll_dispatch_hier.cuh \
    device_api/ll/ll_fabric_lsa.cuh \
    device_api/ll/ll_compact.cuh \
    device_api/ll/ll_recv.cuh \
    device_api/ll/ll_combine_wire.cuh \
    device_api/ll/ll_return.cuh \
    device_api/ll/ll_combine.cuh \
    device_api/ll/ll_wave.cuh
NCCL_EP_JIT_STAGED_HEADERS := include/common.hpp include/ep_enums.h include/cuda_fp_features.h
NCCL_EP_JIT_STAGED_TARGETS := $(NCCL_EP_JIT_STAGED_HEADERS:include/%=$(JIT_DIR)/%)
NCCL_EP_JIT_HEADER_TARGETS := $(NCCL_EP_JIT_HEADERS:%=$(JIT_DIR)/%) $(NCCL_EP_JIT_STAGED_TARGETS)
NCCL_EP_JIT_DEFS := -include $(abspath $(JIT_CONFIG_HEADER))

# Include paths:
#   $(INCDIR)  — public API (nccl_ep.h)
#   $(JIT_DIR) — staged kernel headers for build + runtime JIT (device/*.cuh, common.hpp, ep_enums.h)
#   .          — in-tree sources with repo-root includes (device/jit/*.hpp, nccl_ep.cc)
# Do not add -I./device for NVCC: it duplicates staged device/*.cuh (same file, two paths).
NCCL_EP_BASE_INCFLAGS = -I$(INCDIR) -I$(JIT_DIR) -I$(NCCL_INCDIR) -I$(NCCL_INCDIR)/nccl_device
INCFLAGS = $(NCCL_EP_BASE_INCFLAGS) -I. -I./device
# Device .cu: staged kernels + in-tree JIT host headers; non-staged .cuh via the .cu file's directory
NCCL_EP_DEVICE_INCFLAGS = $(NCCL_EP_BASE_INCFLAGS) -I.

# GIN (Global Input Network) support - adds multinode RDMA capabilities


# Rebuild NVCUFLAGS with our NVCC_GENCODE (after INCFLAGS is complete)
# Add --expt-relaxed-constexpr for std::max, std::min, etc. in device code
# CUDA code MUST use -fvisibility=hidden for kernel registration to work correctly.
# The ncclEp* API is in nccl_ep.cc (compiled with CXXFLAGS), so it still gets exported.
NVCUFLAGS := $(NVCC_GENCODE) --extended-lambda $(NCCL_EP_DEVICE_INCFLAGS) --expt-relaxed-constexpr --compiler-options "-fPIC -fvisibility=hidden" -ccbin $(NVCC_CXX_COMPILER) $(CXXSTD)
CXXFLAGS += $(INCFLAGS) $(NCCL_EP_JIT_DEFS) -fvisibility=default

# Optional warp-level timing instrumentation (adds cudaMalloc + cudaMemcpy per kernel launch).
# Usage: make WARP_TIMING=1
# Define on both the device build (NVCUFLAGS) and the host JIT compiler driver
# (CXXFLAGS), since the latter forwards the macro to JIT-compiled device code.
ifeq ($(WARP_TIMING),1)
NVCUFLAGS += -DNCCL_EP_HT_ENABLE_WARP_TIMING
CXXFLAGS  += -DNCCL_EP_HT_ENABLE_WARP_TIMING
endif

# Default for COMBINE_MAX_ACC; the single authoritative -D block is near the end of
# this file (after EP_TEST_NVCUFLAGS and EP_BENCH_NVCUFLAGS are defined) so that all
# four flag variables are populated exactly once.
COMBINE_MAX_ACC ?= 64

# Dependency generation flags for automatic header tracking
DEPFLAGS = -MMD -MP

# Source files for library
HOST_SRC := nccl_ep.cc nccl_ep_cft.cc nccl_ep_env.cc
DEVICE_SRC := device/ll_ep_adapter.cu \
              device_api/ll/recovery.cu \
              device/ht_ep_adapter.cu
HOST_SRC += device/jit/jit_utils.cc \
            device/jit/jit_cache.cc \
            device/jit/nvcc_compiler.cc \
            device/jit/jit_runtime.cc
# Object files
HOST_OBJ := $(HOST_SRC:%.cc=$(OBJDIR)/%.o)
DEVICE_OBJ := $(DEVICE_SRC:%.cu=$(OBJDIR)/%.o)
ALL_OBJ := $(HOST_OBJ) $(DEVICE_OBJ)

# Device glue object
DEVGLUE_OBJ := $(OBJDIR)/device_glue.o

# Library version (single source of truth: include/nccl_ep.h).
# Use `.` instead of `#` to dodge both make's comment scanner and gawk's
# `\#` warning; the trailing space anchors the match tightly enough.
NCCL_EP_MAJOR := $(shell awk '/^.define NCCL_EP_MAJOR / {print $$3}' include/nccl_ep.h)
NCCL_EP_MINOR := $(shell awk '/^.define NCCL_EP_MINOR / {print $$3}' include/nccl_ep.h)
NCCL_EP_PATCH := $(shell awk '/^.define NCCL_EP_PATCH / {print $$3}' include/nccl_ep.h)

# Library output
LIBNAME := libnccl_ep.a
LIBTARGET := $(LIBDIR)/$(LIBNAME)

# Shared library output:
#   libnccl_ep.so.MAJOR.MINOR.PATCH (actual file)
#   libnccl_ep.so.MAJOR             (SONAME; linker symlink)
#   libnccl_ep.so                   (unversioned symlink for build/runtime loading)
SOLIBNAME    := libnccl_ep.so
SOLIBSONAME  := $(SOLIBNAME).$(NCCL_EP_MAJOR)
SOLIBVERSION := $(SOLIBNAME).$(NCCL_EP_MAJOR).$(NCCL_EP_MINOR).$(NCCL_EP_PATCH)
SOLIBTARGET  := $(LIBDIR)/$(SOLIBVERSION)
SOLIBLINKS   := $(LIBDIR)/$(SOLIBSONAME) $(LIBDIR)/$(SOLIBNAME)

# Header installation
HEADERS := include/nccl_ep.h include/nccl_ep_device.h include/nccl_ep_device.cuh
HEADER_TARGETS := $(HEADERS:include/%=$(INCDIR)/%)
# Build targets
all: lib ep_test ep_bench af_test
build: lib

lib: $(LIBTARGET) $(SOLIBTARGET) $(SOLIBLINKS) $(HEADER_TARGETS) $(NCCL_EP_JIT_HEADER_TARGETS)

# Compile host code
$(OBJDIR)/%.o: %.cc $(JIT_CONFIG_HEADER) $(HEADER_TARGETS) $(NCCL_EP_JIT_HEADER_TARGETS)
	@echo "Compiling $<"
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

# Compile device code (with automatic header dependency generation)
# LL launch planning runs on the CPU; preserve its host optimization flags.
$(OBJDIR)/device/ll_ep_adapter.o: NVCUFLAGS += $(addprefix -Xcompiler=,$(filter -O%,$(CXXFLAGS)))
$(OBJDIR)/device/ll_ep_adapter.o: Makefile

$(OBJDIR)/%.o: %.cu $(JIT_CONFIG_HEADER) $(HEADER_TARGETS) $(NCCL_EP_JIT_HEADER_TARGETS)
	@echo "Compiling $<"
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCUFLAGS) $(DEPFLAGS) -dc $< -o $@

# Device link
$(DEVGLUE_OBJ): $(DEVICE_OBJ)
	@echo "Device linking"
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCUFLAGS) -dlink $^ -o $@ $(LDFLAGS)

# Create static library
$(LIBTARGET): $(ALL_OBJ) $(DEVGLUE_OBJ) | $(NCCL_EP_JIT_HEADER_TARGETS)
	@echo "Creating library $@"
	@mkdir -p $(dir $@)
	ar rcs $@ $^

# Create shared library (for Python ctypes)
# Links against libnccl.so for NCCL symbols (ncclCommCuDevice, etc.)
# No RUNPATH baked in: matches libnccl.so's convention. Callers resolve
# libnccl.so.2 via LD_LIBRARY_PATH, ld.so.cache, or pre-dlopen with
# RTLD_GLOBAL (nccl4py does the latter via cuda_pathfinder).
# Embeds SONAME=libnccl_ep.so.MAJOR so consumers record the major-versioned name.
$(SOLIBTARGET): $(ALL_OBJ) $(DEVGLUE_OBJ) | $(NCCL_EP_JIT_HEADER_TARGETS)
	@echo "Creating shared library $@"
	@mkdir -p $(dir $@)
	$(NVCC) -shared -cudart=static $(NVCC_GENCODE) -Xlinker -soname=$(SOLIBSONAME) \
		-o $@ $^ -L$(NCCL_LIBDIR) -lnccl \
		$(CUDA_DRIVER_LDFLAGS) -lcuda $(LDFLAGS)

# Versioned-soname and unversioned symlinks (libnccl_ep.so.MAJOR, libnccl_ep.so).
$(LIBDIR)/$(SOLIBSONAME): $(SOLIBTARGET)
	@ln -sf $(SOLIBVERSION) $@
$(LIBDIR)/$(SOLIBNAME): $(LIBDIR)/$(SOLIBSONAME)
	@ln -sf $(SOLIBSONAME) $@

# Install public API header (ep_enums.h is staged under include/nccl_ep/ only)
$(HEADER_TARGETS): $(INCDIR)/%: include/%
	@echo "Installing $<"
	@mkdir -p $(dir $@)
	cp $< $@

$(JIT_CONFIG_HEADER):
	@echo "Generating $@"
	@mkdir -p $(dir $@)
	@printf '%s\n' '#pragma once' > $@
	@printf '#define NCCL_EP_JIT_SOURCE_DIR "%s"\n' "$(abspath $(JIT_DIR))" >> $@
	@printf '#define NCCL_EP_JIT_BUILD_INCLUDE_DIR "%s"\n' "$(abspath $(NCCL_INCDIR))" >> $@
	@printf '#define NCCL_EP_JIT_CUDA_INCLUDE_DIR "%s"\n' "$(abspath $(CUDA_INC))" >> $@

# Staged top-level headers (common.hpp, ep_enums.h, cuda_fp_features.h) from include/
$(JIT_DIR)/%: include/%
	@echo "Installing JIT header $<"
	@mkdir -p $(dir $@)
	cp $< $@

$(JIT_DIR)/%: %
	@echo "Installing JIT header $<"
	@mkdir -p $(dir $@)
	cp $< $@

# Include generated dependency files (the - prefix silences errors if files don't exist yet)
-include $(ALL_OBJ:.o=.d)
# ep_test/ep_bench are built outside ALL_OBJ, so pick up their dependency files too: both pull in
# private headers (ht_compact_prob.h) that no explicit prerequisite lists.
-include $(DST_DIR)/ep_test.d $(DST_DIR)/ep_bench.d $(DST_DIR)/ep_device_bench.d

# Detect CUPTI headers at compile time (optional; enables kernel-level GPU timing)
CUPTI_AVAILABLE := $(shell echo '\#include <cupti.h>' | $(NVCC_CXX_COMPILER) -x c++ -E - >/dev/null 2>&1 && echo 1)
ifeq ($(CUPTI_AVAILABLE),1)
  CUPTI_CFLAGS  := -DHAVE_CUPTI
  CUPTI_LDFLAGS := -lcupti
else
  $(info NOTE: CUPTI headers not found — ep_bench will build without kernel-level timing.)
  $(info       Ensure CUDA Toolkit with CUPTI headers is installed, or set CPATH accordingly.)
  CUPTI_CFLAGS  :=
  CUPTI_LDFLAGS :=
endif

# NCCL link flags for the ep_test/ep_bench executables. Unlike libnccl_ep.so
# (no RUNPATH, see above), these are run directly, so bake a RUNPATH to the libs
# they were built against rather than risk binding a stale system libnccl.
# --no-as-needed keeps libnccl in DT_NEEDED despite its weak-only exports.
EP_EXE_NCCL_LDFLAGS := -L$(LIBDIR) -lnccl_ep -L$(NCCL_LIBDIR) -Xlinker --no-as-needed -lnccl -Xlinker --as-needed \
                       -Xlinker -rpath -Xlinker $(abspath $(LIBDIR)) -Xlinker -rpath -Xlinker $(abspath $(NCCL_LIBDIR))

DEVICE_API_EXE_FLAGS := --expt-relaxed-constexpr -I$(INCDIR)/nccl_ep -I$(NCCL_INCDIR)
DEVICE_API_EXE_HEADERS := examples/device_api_round_trip.cuh $(HEADER_TARGETS) $(NCCL_EP_JIT_HEADER_TARGETS)

device_api_example: $(DST_DIR)/device_api_example

$(DST_DIR)/device_api_example: examples/device_api.cu $(DEVICE_API_EXE_HEADERS) $(SOLIBTARGET) | $(SOLIBLINKS)
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(NVCC) $(NVCC_GENCODE) $(CXXSTD) -I$(INCDIR) $(DEVICE_API_EXE_FLAGS) -ccbin $(NVCC_CXX_COMPILER) \
	    -Xcompiler=-pthread -o $@ $< $(EP_EXE_NCCL_LDFLAGS) -lpthread

# Build ep_test and ep_bench (require MPI)
ifeq ($(MPI), 1)
MPI_CFLAGS := -DMPI_SUPPORT -I$(MPI_HOME)/include
MPI_LDFLAGS := -L$(MPI_HOME)/lib -lmpi

EP_TEST_NVCUFLAGS := $(NVCC_GENCODE) -I$(INCDIR) -I$(NCCL_INCDIR) $(MPI_CFLAGS) --compiler-options "-fPIC" -ccbin $(NVCC_CXX_COMPILER) $(CXXSTD)
EP_TEST_NVLDFLAGS := $(EP_EXE_NCCL_LDFLAGS) $(MPI_LDFLAGS) -lpthread -lrt -ldl -lcuda

# ep_bench: performance benchmark (NVTX for profiling, optional CUPTI for kernel timing)
EP_BENCH_NVCUFLAGS := $(NVCC_GENCODE) -I$(INCDIR) -I$(NCCL_INCDIR) $(MPI_CFLAGS) $(CUPTI_CFLAGS) --compiler-options "-fPIC" -ccbin $(NVCC_CXX_COMPILER) $(CXXSTD)
EP_BENCH_NVLDFLAGS := $(EP_EXE_NCCL_LDFLAGS) $(MPI_LDFLAGS) -lpthread -lrt -ldl -lcuda $(CUPTI_LDFLAGS)
ep_test: lib $(DST_DIR)/ep_test
ep_bench: lib $(DST_DIR)/ep_bench
ll_cft_recv_tail: lib $(DST_DIR)/test_ll_cft_recv_tail

$(DST_DIR)/test_ll_cft_recv_tail: tests/test_ll_cft_recv_tail.cu $(SOLIBTARGET) $(SOLIBLINKS) $(HEADER_TARGETS)
	@mkdir -p $(DST_DIR)
	$(NVCC) -o $@ $(EP_TEST_NVCUFLAGS) $< $(EP_TEST_NVLDFLAGS) $(LDFLAGS)

# The MPI regression of the compact counted LL CFT dispatch is a CI case on
# CFT-capable pools (ci/tests/ep_test.yml), so `all` builds it next to ep_test
# with the toolkits that can build the CFT kernels (CUDA 13.3 and newer).
LL_CFT_NVCC_RELEASE := $(shell $(NVCC) --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1 \2/p')
# The test also needs NCCL headers that declare NCCL_WIN_CFT_COUNTED (NCCL 2.32 and newer).
ifeq ($(shell test "0$(word 1,$(LL_CFT_NVCC_RELEASE))" -gt 13 -o \( "0$(word 1,$(LL_CFT_NVCC_RELEASE))" -eq 13 -a "0$(word 2,$(LL_CFT_NVCC_RELEASE))" -ge 3 \); echo $$?),0)
ifneq ($(shell grep -s NCCL_WIN_CFT_COUNTED $(NCCL_INCDIR)/nccl.h),)
all: ll_cft_recv_tail
endif
endif

af_test: lib $(DST_DIR)/af_test

$(DST_DIR)/ep_test.o: ep_test.cu ep_elasticity_test_helper.hpp $(HEADER_TARGETS) $(NCCL_EP_JIT_HEADER_TARGETS)
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(NVCC) -o $@ $(EP_TEST_NVCUFLAGS) $(DEPFLAGS) -c $<

$(DST_DIR)/ep_test: $(DST_DIR)/ep_test.o $(SOLIBTARGET)
	@printf "Linking    %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(NVCC) -o $@ $(EP_TEST_NVCUFLAGS) $< $(EP_TEST_NVLDFLAGS)

$(DST_DIR)/af_test.o: af_test.cu $(HEADER_TARGETS)
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(NVCC) -o $@ $(EP_TEST_NVCUFLAGS) -c $<

$(DST_DIR)/af_test: $(DST_DIR)/af_test.o $(SOLIBTARGET)
	@printf "Linking    %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(NVCC) -o $@ $(EP_TEST_NVCUFLAGS) $< $(EP_TEST_NVLDFLAGS)

$(DST_DIR)/ep_bench.o: ep_bench.cu ep_bench_recv_budget.hpp ep_elasticity_test_helper.hpp $(HEADER_TARGETS) $(NCCL_EP_JIT_HEADER_TARGETS)
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(NVCC) -o $@ $(EP_BENCH_NVCUFLAGS) $(DEPFLAGS) -c $<

$(DST_DIR)/ep_bench: $(DST_DIR)/ep_bench.o $(SOLIBTARGET)
	@printf "Linking    %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(NVCC) -o $@ $(EP_BENCH_NVCUFLAGS) $< $(EP_BENCH_NVLDFLAGS)
else
ifeq ($(MPI_IBM),1)
MPI_CFLAGS := -DMPI_SUPPORT
MPI_LDFLAGS := -lmpi_ibm

EP_TEST_NVCUFLAGS := $(NVCC_GENCODE) -I$(INCDIR) $(MPI_CFLAGS) --compiler-options "-fPIC" -ccbin $(NVCC_CXX_COMPILER) $(CXXSTD)
EP_TEST_NVLDFLAGS := $(EP_EXE_NCCL_LDFLAGS) $(MPI_LDFLAGS) -lpthread -lrt -ldl -lcuda
EP_BENCH_NVCUFLAGS := $(NVCC_GENCODE) -I$(INCDIR) $(MPI_CFLAGS) $(CUPTI_CFLAGS) --compiler-options "-fPIC" -ccbin $(NVCC_CXX_COMPILER) $(CXXSTD)
EP_BENCH_NVLDFLAGS := $(EP_EXE_NCCL_LDFLAGS) $(MPI_LDFLAGS) -lpthread -lrt -ldl -lcuda $(CUPTI_LDFLAGS)
ep_test: lib $(DST_DIR)/ep_test
ep_bench: lib $(DST_DIR)/ep_bench
af_test: lib $(DST_DIR)/af_test

$(DST_DIR)/ep_test.o: ep_test.cu ep_elasticity_test_helper.hpp $(HEADER_TARGETS) $(NCCL_EP_JIT_HEADER_TARGETS)
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(NVCC) -o $@ $(EP_TEST_NVCUFLAGS) $(DEPFLAGS) -c $<

$(DST_DIR)/ep_test: $(DST_DIR)/ep_test.o $(SOLIBTARGET)
	@printf "Linking    %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(NVCC) -o $@ $(EP_TEST_NVCUFLAGS) $< $(EP_TEST_NVLDFLAGS)

$(DST_DIR)/af_test.o: af_test.cu $(HEADER_TARGETS)
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(NVCC) -o $@ $(EP_TEST_NVCUFLAGS) -c $<

$(DST_DIR)/af_test: $(DST_DIR)/af_test.o $(SOLIBTARGET)
	@printf "Linking    %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(NVCC) -o $@ $(EP_TEST_NVCUFLAGS) $< $(EP_TEST_NVLDFLAGS)

$(DST_DIR)/ep_bench.o: ep_bench.cu ep_bench_recv_budget.hpp ep_elasticity_test_helper.hpp $(HEADER_TARGETS) $(NCCL_EP_JIT_HEADER_TARGETS)
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(NVCC) -o $@ $(EP_BENCH_NVCUFLAGS) $(DEPFLAGS) -c $<

$(DST_DIR)/ep_bench: $(DST_DIR)/ep_bench.o $(SOLIBTARGET)
	@printf "Linking    %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(NVCC) -o $@ $(EP_BENCH_NVCUFLAGS) $< $(EP_BENCH_NVLDFLAGS)
else
ep_test ep_bench af_test:
	@echo "Skipping ep_test/ep_bench/af_test (MPI not enabled). Use MPI=1 to build."
endif
endif

ifneq ($(filter 1,$(MPI) $(MPI_IBM)),)
ep_device_bench: lib $(DST_DIR)/ep_device_bench

$(DST_DIR)/ep_device_bench.o: ep_device_bench.cu $(DEVICE_API_EXE_HEADERS)
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(NVCC) -o $@ $(EP_BENCH_NVCUFLAGS) $(DEVICE_API_EXE_FLAGS) $(DEPFLAGS) -c $<

$(DST_DIR)/ep_device_bench: $(DST_DIR)/ep_device_bench.o $(SOLIBTARGET) | $(SOLIBLINKS)
	@printf "Linking    %-35s > %s\n" $< $@
	@mkdir -p $(DST_DIR)
	$(NVCC) -o $@ $(EP_BENCH_NVCUFLAGS) $< $(EP_BENCH_NVLDFLAGS)
else
ep_device_bench:
	@echo "Skipping ep_device_bench (MPI not enabled). Use MPI=1 to build."
endif

# Largest NUM_ACC kept register-resident by the RED loops (default 64; override with
# COMBINE_MAX_ACC=N on the make command line).  Propagated to all four flag sets here
# — after EP_TEST_NVCUFLAGS and EP_BENCH_NVCUFLAGS are fully defined above — so each
# variable receives exactly one -D.
#   - CXXFLAGS            : nvcc_compiler.cc bakes value into JIT -D flags at runtime
#   - NVCUFLAGS           : static .cu instantiations in the library
#   - EP_TEST_NVCUFLAGS   : ep_test host JIT path
#   - EP_BENCH_NVCUFLAGS  : ep_bench host JIT path
# Sweep example: make -C nccl_ep COMBINE_MAX_ACC=32 lib ep_bench
# Build-time only. The pipeline-count heuristic that consumes MAX_ACC runs in the
# compiled host adapter, so passing -DNCCL_EP_COMBINE_MAX_ACC through NVCC_EXTRA_FLAGS
# changes only the JIT'd device code and not the launch configuration it picks.
CXXFLAGS           += -DNCCL_EP_COMBINE_MAX_ACC=$(COMBINE_MAX_ACC)
NVCUFLAGS          += -DNCCL_EP_COMBINE_MAX_ACC=$(COMBINE_MAX_ACC)
EP_TEST_NVCUFLAGS  += -DNCCL_EP_COMBINE_MAX_ACC=$(COMBINE_MAX_ACC)
EP_BENCH_NVCUFLAGS += -DNCCL_EP_COMBINE_MAX_ACC=$(COMBINE_MAX_ACC)

clean:
	rm -rf $(OBJDIR) $(LIBTARGET) $(SOLIBTARGET) $(SOLIBLINKS) $(HEADER_TARGETS) $(JIT_DIR) $(DST_DIR)
