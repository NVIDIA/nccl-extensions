# Unit tests for nccl_ep output layout (GPU-major vs expert-major).
#
# Build:  make -C contrib/nccl_ep/tests [BUILDDIR=<path>]
# Run:    bash run_tests.sh
#   or:   NCCL_HOME=<nccl-build> NCCL_EP_BUILDDIR=<ep-build> bash run_tests.sh

NCCL_EXTENSIONS_ROOT := $(abspath ../..)
NCCL_HOME ?= $(NCCL_EXTENSIONS_ROOT)/third_party/nccl/build
BUILDDIR ?= $(NCCL_EXTENSIONS_ROOT)/build
MPI_HOME ?= /usr

NCCL_INCDIR := $(NCCL_HOME)/include
NCCL_LIBDIR := $(NCCL_HOME)/lib
NCCL_EP_INCDIR := $(BUILDDIR)/include
NCCL_EP_LIBDIR := $(BUILDDIR)/lib
NCCL_EP_SRCDIR := $(abspath ..)
DST_DIR := $(BUILDDIR)/test/nccl_ep

GTEST_DIR  ?= $(abspath ../../third_party/googletest/googletest)
GTEST_OBJDIR := $(BUILDDIR)/test
GTEST_LIBS := $(GTEST_OBJDIR)/gtest.a $(GTEST_OBJDIR)/gtest_main.a

NVCC         ?= $(shell which nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
NVCC_GENCODE ?= -gencode=arch=compute_90,code=sm_90
CXXSTD       := -std=c++17

NVCUFLAGS := $(NVCC_GENCODE) \
             -I$(NCCL_EP_INCDIR) \
             -I$(NCCL_EP_INCDIR)/nccl_ep \
             -I$(NCCL_EP_SRCDIR) \
             -I$(NCCL_INCDIR) \
             -I$(GTEST_DIR)/include \
             --expt-relaxed-constexpr \
             --compiler-options "-fPIC -pthread" \
             -ccbin $(CXX) $(CXXSTD)

NVLDFLAGS := -L$(NCCL_EP_LIBDIR) -lnccl_ep -L$(NCCL_LIBDIR) -lnccl -lpthread -lrt -ldl -lcuda

TEST_BINARIES := \
        $(DST_DIR)/test_cft_combine_storage \
        $(DST_DIR)/test_ll_dispatch_policy \
        $(DST_DIR)/test_ep_bench_recv_budget \
        $(DST_DIR)/test_cft_driver_api \
        $(DST_DIR)/test_ht_signal \
        $(DST_DIR)/test_elastic_buffer \
        $(DST_DIR)/test_handle_maps \
        $(DST_DIR)/test_ht_bwd \
        $(DST_DIR)/test_ht_chunk_config \
        $(DST_DIR)/test_ht_combine_push_pv \
        $(DST_DIR)/test_ht_chunk_handle \
        $(DST_DIR)/test_ht_combine_pp_interleave \
        $(DST_DIR)/test_ht_compact_prob \
        $(DST_DIR)/test_ht_dispatch_async \
        $(DST_DIR)/test_ht_dispatch_pp_interleave \
        $(DST_DIR)/test_ht_gin_resource_budget \
        $(DST_DIR)/test_ht_gin_signal_layout \
        $(DST_DIR)/test_ht_jit_compile \
        $(DST_DIR)/test_ht_overflow_drop \
        $(DST_DIR)/test_ht_pull_chunk_ring \
        $(DST_DIR)/test_ht_stale_routing_map \
        $(DST_DIR)/test_lifecycle \
        $(DST_DIR)/test_ll_epoch_protocol \
        $(DST_DIR)/test_ll_gin_context_budget \
        $(DST_DIR)/test_ll_group_epoch \
        $(DST_DIR)/test_ll_group_props_query \
        $(DST_DIR)/test_ll_lamport_combine \
        $(DST_DIR)/test_lamport_state \
        $(DST_DIR)/test_ll_afd_selection \
        $(DST_DIR)/test_ll_kernel_selection \
        $(DST_DIR)/test_mxfp8_combine \
        $(DST_DIR)/test_mxfp8_combine_conversion \
        $(DST_DIR)/test_output_layout \
        $(DST_DIR)/test_public_struct_abi \
        $(DST_DIR)/test_quantization_recipe \
        $(DST_DIR)/test_recv_topk_idx_flags \
        $(DST_DIR)/test_tensor_create \
        $(DST_DIR)/test_zero_copy

# Compile-only LL CFT kernel checks. CUDA 13.3+ builds these as part of `all`
# when the NCCL headers declare counted CFT windows (NCCL 2.32 or newer). The
# CFT kernels compile out with NCCL 2.31.x headers, which leaves nothing to check.
CFT_DISPATCH_INSTANTIATION := $(DST_DIR)/test_cft_dispatch_instantiations.o
CFT_COMBINE_INSTANTIATION := $(DST_DIR)/test_cft_combine_instantiation.o
CFT_INSTANTIATIONS := $(CFT_DISPATCH_INSTANTIATION) $(CFT_COMBINE_INSTANTIATION)
# The combine matrix again, with a Fabric completion drain after every put.
CFT_COMBINE_SETTLE_INSTANTIATION := $(DST_DIR)/test_cft_combine_instantiation_settle.o
CFT_INSTANTIATION_ARCH ?= sm_100a
NVCC_RELEASE := $(shell $(NVCC) --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1 \2/p')
ifeq ($(shell test "0$(word 1,$(NVCC_RELEASE))" -gt 13 -o \( "0$(word 1,$(NVCC_RELEASE))" -eq 13 -a "0$(word 2,$(NVCC_RELEASE))" -ge 3 \); echo $$?),0)
# Ask the preprocessor, with the compiler and NCCL include path of the tests, so the
# answer matches what the library sees. A header that is missing or does not
# preprocess counts as "not declared": the marker counts only when the
# preprocessor itself exits with success.
CFT_NCCL_HEADERS := $(shell out=$$($(NVCC) -E -I$(NCCL_INCDIR) -ccbin $(CXX) $(CXXSTD) cft_nccl_headers_probe.cu 2>/dev/null) && printf '%s\n' "$$out" | grep -c '^nccl_ep_counted_cft_windows_declared$$')
ifeq ($(CFT_NCCL_HEADERS),1)
CFT_COMPILE_CHECKS := $(CFT_INSTANTIATIONS) $(CFT_COMBINE_SETTLE_INSTANTIATION)
endif
endif

.PHONY: all clean cft_dispatch_instantiations cft_combine_instantiation cft_combine_instantiations
all: $(TEST_BINARIES) $(CFT_COMPILE_CHECKS)
cft_dispatch_instantiations: $(CFT_DISPATCH_INSTANTIATION)
# Keep the plural target for existing validation scripts.
cft_combine_instantiation cft_combine_instantiations: $(CFT_COMBINE_INSTANTIATION) $(CFT_COMBINE_SETTLE_INSTANTIATION)

# Compile the private driver without adding it to the default test binaries.
.PHONY: ll-device-api-qualification ll-device-api-roundtrip ll-device-api-roundtrip-mpi ll-device-api-direct-reuse
ll-device-api-qualification: $(DST_DIR)/ll_device_api_qualification.o
ll-device-api-roundtrip: $(DST_DIR)/ll_device_api_roundtrip
.PHONY: ll-device-api-routing
ll-device-api-routing: $(DST_DIR)/ll_device_api_routing
ll-device-api-roundtrip-mpi: $(DST_DIR)/ll_device_api_roundtrip_mpi
ll-device-api-direct-reuse: $(DST_DIR)/ll_device_api_direct_reuse

# Dispatch policy and benchmark capacity arithmetic need no CUDA or GPUs.
$(DST_DIR)/test_ll_dispatch_policy: test_ll_dispatch_policy.cpp $(NCCL_EP_SRCDIR)/ll_dispatch_policy.h | $(DST_DIR)
	$(CXX) $(CXXSTD) -I$(NCCL_EP_SRCDIR) $< -o $@

$(DST_DIR)/test_ep_bench_recv_budget: test_ep_bench_recv_budget.cpp $(NCCL_EP_SRCDIR)/ep_bench_recv_budget.hpp | $(DST_DIR)
	$(CXX) $(CXXSTD) -I$(NCCL_EP_SRCDIR) $< -o $@

# The storage fixture exercises the private CFT allocator.
$(DST_DIR)/test_cft_combine_storage: NVLDFLAGS := $(NCCL_EP_LIBDIR)/libnccl_ep.a $(filter-out -lnccl_ep,$(NVLDFLAGS))
$(DST_DIR)/test_cft_combine_storage: $(NCCL_EP_LIBDIR)/libnccl_ep.a
$(DST_DIR)/test_cft_combine_storage.o: $(NCCL_EP_SRCDIR)/nccl_ep_cft.h

# The compact-order fixture directly probes the private decoder and saved positions.
$(DST_DIR)/test_ht_compact_prob: NVLDFLAGS := $(NCCL_EP_LIBDIR)/libnccl_ep.a $(filter-out -lnccl_ep,$(NVLDFLAGS))
$(DST_DIR)/test_ht_compact_prob: $(NCCL_EP_LIBDIR)/libnccl_ep.a
$(DST_DIR)/test_ht_compact_prob.o: $(NCCL_EP_SRCDIR)/device/ht_ep_adapter.cuh $(NCCL_EP_SRCDIR)/ht_compact_prob.h

# The GIN signal layout helpers are __host__ __device__; the test runs them on the host only.
$(DST_DIR)/test_ht_gin_signal_layout.o: $(NCCL_EP_SRCDIR)/device/ht/ht_gin_signal_layout.cuh \
        $(NCCL_EP_SRCDIR)/device/ht/unordered/ht_gin_batch.cuh \
        $(NCCL_EP_SRCDIR)/device/ht/unordered/ep_channel.cuh

# The unordered GIN resource budget helpers are __host__ __device__; the test runs them on the host only.
$(DST_DIR)/test_ht_gin_resource_budget.o: $(NCCL_EP_SRCDIR)/device/ht/unordered/ht_gin_batch.cuh \
        $(NCCL_EP_SRCDIR)/device/ht/unordered/ep_channel.cuh

$(DST_DIR)/test_ht_signal.o: $(NCCL_EP_SRCDIR)/device/device_primitives.cuh

# This test also probes the private TMA setup helper used by group creation.
$(DST_DIR)/test_ht_dispatch_async: NVLDFLAGS := $(NCCL_EP_LIBDIR)/libnccl_ep.a $(filter-out -lnccl_ep,$(NVLDFLAGS))
$(DST_DIR)/test_ht_dispatch_async: $(NCCL_EP_LIBDIR)/libnccl_ep.a
$(DST_DIR)/test_ht_dispatch_async.o: $(NCCL_EP_SRCDIR)/device/ht_ep_adapter.cuh

# The pre-launch rank-limit regression calls the private LL host adapter.
$(DST_DIR)/test_ll_kernel_selection: NVLDFLAGS := $(NCCL_EP_LIBDIR)/libnccl_ep.a $(filter-out -lnccl_ep,$(NVLDFLAGS))
$(DST_DIR)/test_ll_kernel_selection: $(NCCL_EP_LIBDIR)/libnccl_ep.a

$(DST_DIR)/test_ht_chunk_config: $(DST_DIR)/test_ht_chunk_config.o $(GTEST_LIBS)
	$(CXX) $(CXXSTD) $< $(GTEST_LIBS) -pthread -o $@

$(DST_DIR)/test_ht_chunk_config.o: test_ht_chunk_config.cu $(NCCL_EP_SRCDIR)/ht_chunk_config.hpp $(NCCL_EP_SRCDIR)/ht_sm_policy.hpp $(NCCL_EP_SRCDIR)/nccl_ep_env.h $(NCCL_EP_SRCDIR)/device/ht_ep_configs.cuh | $(DST_DIR)
	$(CXX) $(CXXSTD) -x c++ -pthread -I$(NCCL_EP_SRCDIR) -I$(GTEST_DIR)/include -c $< -o $@

# Push-combine variant selection is a header-only host policy.
$(DST_DIR)/test_ht_combine_push_pv: $(DST_DIR)/test_ht_combine_push_pv.o $(GTEST_LIBS)
	$(CXX) $(CXXSTD) $< $(GTEST_LIBS) -pthread -o $@

$(DST_DIR)/test_ht_combine_push_pv.o: test_ht_combine_push_pv.cu $(NCCL_EP_SRCDIR)/ht_combine_push_pv.hpp | $(DST_DIR)
	$(CXX) $(CXXSTD) -x c++ -pthread -I$(NCCL_EP_SRCDIR) -I$(GTEST_DIR)/include -c $< -o $@

# Host-pass compile of the generated HT JIT sources against the staged kernel headers.
$(DST_DIR)/test_ht_jit_compile.o: NVCUFLAGS += -DNCCL_EP_TEST_JIT_SOURCE_DIR='"$(NCCL_EP_INCDIR)/nccl_ep"' \
                                              -DNCCL_EP_TEST_NCCL_INCDIR='"$(NCCL_INCDIR)"'

# The public CFT RM combine suite is included by the collective epoch executable.
$(DST_DIR)/test_ll_group_epoch.o: test_ll_cft_rm_combine.cuh

# Group creation with a rank that cannot read the communicator properties. The wrap
# reaches the calls inside the static library only, so NCCL's own reads are untouched.
$(DST_DIR)/test_ll_group_props_query: NVLDFLAGS := $(NCCL_EP_LIBDIR)/libnccl_ep.a $(filter-out -lnccl_ep,$(NVLDFLAGS)) -Xlinker=--wrap=ncclCommQueryProperties
$(DST_DIR)/test_ll_group_props_query: $(NCCL_EP_LIBDIR)/libnccl_ep.a

# Exercise optional driver API lookup and NCCL's CFT verdict without a GPU or production test hooks.
CFT_DRIVER_WRAPS := cudaGetDriverEntryPointByVersion cudaGetLastError cudaRuntimeGetVersion \
                    cuDriverGetVersion cudaDeviceGetAttribute cuDeviceGet cuDeviceGetAttribute \
                    ncclCommQueryProperties
$(DST_DIR)/test_cft_driver_api: NVLDFLAGS := $(NCCL_EP_LIBDIR)/libnccl_ep.a $(filter-out -lnccl_ep,$(NVLDFLAGS)) $(foreach name,$(CFT_DRIVER_WRAPS),-Xlinker=--wrap=$(name))
$(DST_DIR)/test_cft_driver_api: $(NCCL_EP_LIBDIR)/libnccl_ep.a
$(DST_DIR)/test_cft_driver_api.o: $(NCCL_EP_SRCDIR)/nccl_ep_cft.h

$(GTEST_OBJDIR)/gtest-all.o: $(GTEST_DIR)/src/gtest-all.cc
	@mkdir -p $(GTEST_OBJDIR)
	$(CXX) $(CXXSTD) -pthread -isystem $(GTEST_DIR)/include -I$(GTEST_DIR) -c $< -o $@

$(GTEST_OBJDIR)/gtest_main.o: $(GTEST_DIR)/src/gtest_main.cc
	@mkdir -p $(GTEST_OBJDIR)
	$(CXX) $(CXXSTD) -pthread -isystem $(GTEST_DIR)/include -I$(GTEST_DIR) -c $< -o $@

$(GTEST_OBJDIR)/gtest.a: $(GTEST_OBJDIR)/gtest-all.o
	$(AR) rcs $@ $^

$(GTEST_OBJDIR)/gtest_main.a: $(GTEST_OBJDIR)/gtest-all.o $(GTEST_OBJDIR)/gtest_main.o
	$(AR) rcs $@ $^

$(DST_DIR):
	@mkdir -p $@

INTERNAL_HEADERS := $(abspath ../nccl_ep_test_internal.h) \
                    $(abspath ../quantization_recipe.hpp) \
                    $(abspath ../examples/nccl_ep_elastic_buffer.h) \
                    test_common.h \
                    $(wildcard $(NCCL_EP_INCDIR)/nccl_ep*.h $(NCCL_EP_INCDIR)/ep_*.h)

$(DST_DIR)/ll_device_api_qualification.o: ll_device_api_qualification.cu | $(DST_DIR)
	$(NVCC) $(NVCUFLAGS) -MMD -MP -c $< -o $@

-include $(DST_DIR)/ll_device_api_qualification.d $(DST_DIR)/ll_device_api_roundtrip.d \
         $(DST_DIR)/ll_device_api_roundtrip_mpi.d $(DST_DIR)/ll_device_api_direct_reuse.d

$(DST_DIR)/ll_device_api_direct_reuse.o: ll_device_api_direct_reuse.cu | $(DST_DIR)
	$(NVCC) $(NVCUFLAGS) --extended-lambda -MMD -MP -c $< -o $@

$(DST_DIR)/ll_device_api_direct_reuse: $(DST_DIR)/ll_device_api_direct_reuse.o $(NCCL_EP_LIBDIR)/libnccl_ep.so
	$(NVCC) $(NVCUFLAGS) $< $(NVLDFLAGS) -o $@

$(DST_DIR)/ll_device_api_roundtrip.o: ll_device_api_qualification.cu | $(DST_DIR)
	$(NVCC) $(NVCUFLAGS) -DNCCL_EP_QUALIFICATION_MAIN -MMD -MP -c $< -o $@

$(DST_DIR)/ll_device_api_routing.o: ll_device_api_routing.cu | $(DST_DIR)
	$(NVCC) $(NVCUFLAGS) --extended-lambda -MMD -MP -c $< -o $@

-include $(DST_DIR)/ll_device_api_routing.d

$(DST_DIR)/ll_device_api_routing: $(DST_DIR)/ll_device_api_routing.o $(NCCL_EP_LIBDIR)/libnccl_ep.so
	$(NVCC) $(NVCUFLAGS) $< $(NVLDFLAGS) -o $@

$(DST_DIR)/ll_device_api_roundtrip: $(DST_DIR)/ll_device_api_roundtrip.o $(NCCL_EP_LIBDIR)/libnccl_ep.so
	$(NVCC) $(NVCUFLAGS) $< $(NVLDFLAGS) -o $@

$(DST_DIR)/ll_device_api_roundtrip_mpi.o: ll_device_api_qualification.cu | $(DST_DIR)
	$(NVCC) $(NVCUFLAGS) -I$(MPI_HOME)/include -DNCCL_EP_QUALIFICATION_MAIN -DNCCL_EP_QUALIFICATION_MPI \
	    -MMD -MP -c $< -o $@

$(DST_DIR)/ll_device_api_roundtrip_mpi: $(DST_DIR)/ll_device_api_roundtrip_mpi.o $(NCCL_EP_LIBDIR)/libnccl_ep.so
	$(NVCC) $(NVCUFLAGS) $< $(NVLDFLAGS) -L$(MPI_HOME)/lib -lmpi -o $@

$(DST_DIR)/%.o: %.cu $(INTERNAL_HEADERS) | $(DST_DIR)
	@printf "Compiling  %-45s > %s\n" $< $@
	$(NVCC) $(NVCUFLAGS) -c $< -o $@

.PRECIOUS: $(DST_DIR)/%.o

# Built like a JIT kernel: one CFT-capable target, the staged kernel headers
# and the library's configuration header.
CFT_INSTANTIATION_HEADERS := $(wildcard $(NCCL_EP_INCDIR)/nccl_ep/device/*.cuh \
    $(NCCL_EP_INCDIR)/nccl_ep/device/ll/*.cuh)
CFT_INSTANTIATION_NVCC = $(NVCC) -arch=$(CFT_INSTANTIATION_ARCH) --extended-lambda --expt-relaxed-constexpr \
    -include $(NCCL_EP_INCDIR)/nccl_ep/config.h -I$(NCCL_EP_INCDIR)/nccl_ep -I$(NCCL_EP_INCDIR) \
    -I$(NCCL_INCDIR) -I$(NCCL_INCDIR)/nccl_device -ccbin $(CXX) $(CXXSTD)
$(CFT_INSTANTIATIONS): $(DST_DIR)/%.o: %.cu $(CFT_INSTANTIATION_HEADERS) | $(DST_DIR)
	@printf "Compiling  %-45s > %s\n" $< $@
	$(CFT_INSTANTIATION_NVCC) -c $< -o $@

$(CFT_COMBINE_SETTLE_INSTANTIATION): test_cft_combine_instantiation.cu $(CFT_INSTANTIATION_HEADERS) | $(DST_DIR)
	@printf "Compiling  %-45s > %s\n" $< $@
	$(CFT_INSTANTIATION_NVCC) -DNCCL_EP_CFT_COMBINE_SETTLE_UNITS=1 -c $< -o $@

$(DST_DIR)/%: $(DST_DIR)/%.o $(NCCL_EP_LIBDIR)/libnccl_ep.so $(GTEST_LIBS)
	@printf "Linking    %-45s > %s\n" $< $@
	$(NVCC) $(NVCUFLAGS) $< $(NVLDFLAGS) $(GTEST_LIBS) -o $@

clean:
	rm -f $(TEST_BINARIES) $(patsubst %,%.o,$(TEST_BINARIES)) $(CFT_INSTANTIATIONS) \
		$(CFT_COMBINE_SETTLE_INSTANTIATION) \
		$(DST_DIR)/ll_device_api_routing $(DST_DIR)/ll_device_api_routing.o $(DST_DIR)/ll_device_api_routing.d \
		$(DST_DIR)/ll_device_api_qualification.o $(DST_DIR)/ll_device_api_qualification.d \
		$(DST_DIR)/ll_device_api_roundtrip $(DST_DIR)/ll_device_api_roundtrip.o $(DST_DIR)/ll_device_api_roundtrip.d \
		$(DST_DIR)/ll_device_api_roundtrip_mpi $(DST_DIR)/ll_device_api_roundtrip_mpi.o \
		$(DST_DIR)/ll_device_api_roundtrip_mpi.d \
		$(DST_DIR)/ll_device_api_direct_reuse $(DST_DIR)/ll_device_api_direct_reuse.o \
		$(DST_DIR)/ll_device_api_direct_reuse.d

$(DST_DIR)/test_ll_kernel_selection.o: $(NCCL_EP_SRCDIR)/device/ll/ll_hier_delivery.cuh
$(DST_DIR)/test_ll_epoch_protocol.o: $(NCCL_EP_SRCDIR)/device/ll/ll_hier_delivery.cuh \
                                     $(NCCL_EP_SRCDIR)/ll_zero_copy_windows.h
