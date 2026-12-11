#   make                     build bin/moe
#   make GPU_ARCHS=75        build only for specific type of GPU (75 = GHC RTX 2080, 70 = PSC V100)
#   make check               generate data/small with sequential_moe.py, run bin/moe on it
#   make check-all           same for every case in CASES (drops, no drops, odd sizes)
#   make check-big           proposal-sized layer, data written to BIG_DIR

NVCC      ?= nvcc
MPICXX    ?= mpicxx
HOST_CXX  ?= $(shell command -v g++-11 2>/dev/null || echo g++)
CUDA_HOME ?= $(patsubst %/bin/nvcc,%,$(shell which $(NVCC) 2>/dev/null))

GPU_ARCHS ?= 61 70 75 80
GENCODE   := $(foreach a,$(GPU_ARCHS),-gencode arch=compute_$(a),code=sm_$(a))

NVCCFLAGS := -O3 -std=c++14 $(GENCODE) -ccbin $(HOST_CXX)
CXXFLAGS  := -O3 -Wall -std=c++14
LDFLAGS   := -L$(CUDA_HOME)/lib64
# NVIDIA HPC SDK installs (e.g. NCSA Delta) keep cuBLAS outside the CUDA tree, in
# <sdk>/math_libs/<cuda version>/targets/x86_64-linux/lib. Empty on GHC, where
# cuBLAS sits in lib64.
MATH_LIBS := $(firstword $(wildcard $(CUDA_HOME)/../../math_libs/$(notdir $(CUDA_HOME))/targets/x86_64-linux/lib \
                                    $(CUDA_HOME)/../../math_libs/$(notdir $(CUDA_HOME))/lib64))
comma     := ,
LDFLAGS   += $(if $(MATH_LIBS),-L$(MATH_LIBS) -Wl$(comma)-rpath$(comma)$(MATH_LIBS))
LDLIBS    := -lcudart

OBJDIR := objs
BINDIR := bin
BINS   := $(BINDIR)/moe

all: $(BINS)

MOE_OBJS := $(OBJDIR)/main.o $(OBJDIR)/dataio.o $(OBJDIR)/moe.o

$(BINDIR)/moe: $(MOE_OBJS) | $(BINDIR)
	$(MPICXX) $^ -o $@ $(LDFLAGS) $(LDLIBS) -lcublas

$(OBJDIR)/%.o: src/%.cpp src/dataio.h src/moe.h | $(OBJDIR)
	$(MPICXX) $(CXXFLAGS) -c $< -o $@

$(OBJDIR)/moe.o: src/moe.cu src/moe.h src/dataio.h src/cuda_check.h | $(OBJDIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# Test cases for check-all: data/<case> is generated with FLAGS_<case>.
CASES        := small drop nodrop odd
FLAGS_small  :=
FLAGS_drop   := --s 4 --C 1.0
FLAGS_nodrop := --C 8
FLAGS_odd    := --N 500 --d_model 48 --E 6

data/%/config.txt: sequential_moe.py
	python3 sequential_moe.py --out data/$* $(FLAGS_$*)

check: $(BINDIR)/moe data/small/config.txt
	./$(BINDIR)/moe data/small

check-all: $(BINDIR)/moe $(foreach c,$(CASES),data/$(c)/config.txt)
	@set -e; for c in $(CASES); do echo "== $$c"; ./$(BINDIR)/moe data/$$c; done

BIG_DIR ?= /tmp/$(USER)/moe-big
check-big: $(BINDIR)/moe
	python3 sequential_moe.py --out $(BIG_DIR) --N 4096 --d_model 1024 --E 128
	./$(BINDIR)/moe $(BIG_DIR)

$(OBJDIR) $(BINDIR):
	mkdir -p $@

info:
	@echo "nvcc:      $$(which $(NVCC) 2>/dev/null || echo 'not found')"
	@echo "CUDA_HOME: $(CUDA_HOME)"
	@echo "host g++:  $(HOST_CXX)"
	@echo "mpicxx:    $$($(MPICXX) --showme 2>/dev/null || $(MPICXX) -show 2>/dev/null || echo 'not found')"
	@echo "GPU_ARCHS: $(GPU_ARCHS)"
	@nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv 2>/dev/null || echo "nvidia-smi: not available"

# Submission packaging (same idea as asst4's handin.tar).
# The code, plus the reference version that generates and checks the test data.
HANDIN_FILES = Makefile README.md sequential_moe.py \
	src/*.cpp src/*.h src/*.cu

handin: handin.tgz

handin.tgz: $(HANDIN_FILES)
	tar czvf handin.tgz $(HANDIN_FILES)

clean:
	rm -rf $(OBJDIR) $(BINDIR) handin.tgz

.PHONY: all check check-all check-big info clean handin
