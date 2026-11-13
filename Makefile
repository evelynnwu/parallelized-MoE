# Step-3 sanity checks: a CUDA kernel, a cuBLAS FP16 GEMM, and MPI + CUDA together.
#
#   make                     build everything into bin/
#   make GPU_ARCHS=70        build only for V100 (PSC); see `make info` / bin/hello_cuda for your GPU
#   make run                 run all three checks on the current machine
#
# Same shape as asst2: .cu files go through nvcc, .cpp files through the host
# (here MPI) compiler, and the final link adds the CUDA runtime with -lcudart.

NVCC      ?= nvcc
MPICXX    ?= mpicxx
# nvcc only supports some g++ versions; asst2 pinned g++-11 on GHC for this reason.
HOST_CXX  ?= $(shell command -v g++-11 2>/dev/null || echo g++)
CUDA_HOME ?= $(patsubst %/bin/nvcc,%,$(shell which $(NVCC) 2>/dev/null))

# 61 = asst2's GHC setting, 70 = V100 (PSC Bridges-2), 75 = RTX 20xx, 80 = A100.
GPU_ARCHS ?= 61 70 75 80
GENCODE   := $(foreach a,$(GPU_ARCHS),-gencode arch=compute_$(a),code=sm_$(a))

NVCCFLAGS := -O3 -std=c++14 $(GENCODE) -ccbin $(HOST_CXX)
CXXFLAGS  := -O3 -Wall -std=c++14
LDFLAGS   := -L$(CUDA_HOME)/lib64
LDLIBS    := -lcudart

OBJDIR := objs
BINDIR := bin
BINS   := $(BINDIR)/hello_cuda $(BINDIR)/cublas_test $(BINDIR)/mpi_hello

all: $(BINS)

# Pure CUDA programs: nvcc compiles and links in one step.
$(BINDIR)/hello_cuda: sanity/hello_cuda.cu sanity/common.h | $(BINDIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@

$(BINDIR)/cublas_test: sanity/cublas_test.cu sanity/common.h | $(BINDIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@ -lcublas

# MPI + CUDA: compile each side with its own compiler, link with mpicxx.
# The MoE build will follow exactly this pattern.
$(OBJDIR)/mpi_hello.o: sanity/mpi_hello.cpp sanity/gpu_smoke.h | $(OBJDIR)
	$(MPICXX) $(CXXFLAGS) -c $< -o $@

$(OBJDIR)/gpu_smoke.o: sanity/gpu_smoke.cu sanity/gpu_smoke.h sanity/common.h | $(OBJDIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BINDIR)/mpi_hello: $(OBJDIR)/mpi_hello.o $(OBJDIR)/gpu_smoke.o | $(BINDIR)
	$(MPICXX) $^ -o $@ $(LDFLAGS) $(LDLIBS)

$(OBJDIR) $(BINDIR):
	mkdir -p $@

# HWLOC_COMPONENTS=-gl stops OpenMPI's hardware probe from poking the X server
# on GHC ("Authorization required, but no authorization protocol specified").
run: all
	./$(BINDIR)/hello_cuda
	./$(BINDIR)/cublas_test
	HWLOC_COMPONENTS=-gl mpirun -np 2 ./$(BINDIR)/mpi_hello

info:
	@echo "nvcc:      $$(which $(NVCC) 2>/dev/null || echo 'not found')"
	@echo "CUDA_HOME: $(CUDA_HOME)"
	@echo "host g++:  $(HOST_CXX)"
	@echo "mpicxx:    $$($(MPICXX) --showme 2>/dev/null || $(MPICXX) -show 2>/dev/null || echo 'not found')"
	@echo "GPU_ARCHS: $(GPU_ARCHS)"
	@nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv 2>/dev/null || echo "nvidia-smi: not available"

clean:
	rm -rf $(OBJDIR) $(BINDIR)

.PHONY: all run info clean
