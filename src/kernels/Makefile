# OS/arch-aware Makefile for Metriplectic Clifford v2 bare-metal kernels.
#
# Targets:
#   cpu_shared   Build libcl30_v2.dylib (macOS) or libcl30_v2.so (Linux),
#                auto-enabling -mavx512f -mavx512dq -mfma when supported.
#   cpu_obj      Build cl30_v2_avx512.o for clean ELF/Mach-O section audits.
#   cuda_shared  Build libcl30_v2_cuda.so targeting Hopper sm_90 (exact IEEE fp32).
#   elf_check    Audit compiled CPU binary with elf_audit.py.
#   clean        Remove compiled build artifacts.

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

PYTHON ?= $(if $(wildcard ../../.venv/bin/python),../../.venv/bin/python,$(if $(wildcard ../../.venv_paper/bin/python3),../../.venv_paper/bin/python3,python3))
SRC_CPU := cl30_v2_avx512.c
SRC_CUDA := cl30_v2_cuda_sm90.cu
OBJ_CPU := cl30_v2_avx512.o
CUDA_LIB := libcl30_v2_cuda.so

WARN_FLAGS := -Wall -Wextra -Werror

ifeq ($(UNAME_S),Darwin)
    CC ?= clang
    CPU_LIB := libcl30_v2.dylib
    SHARED_FLAGS := -dynamiclib -install_name @rpath/$(CPU_LIB)
    LDLIBS :=
    AVX512_FLAGS :=
    OMP_FLAGS :=
    ARCH_FLAGS :=
    ifeq ($(UNAME_M),x86_64)
        HAS_AVX512 := $(shell sysctl -n machdep.cpu.leaf7_features 2>/dev/null | grep -q AVX512F && echo 1 || echo 0)
        ifeq ($(HAS_AVX512),1)
            AVX512_FLAGS := -mavx512f -mavx512dq -mfma
        endif
    endif
else
    CC ?= gcc
    CPU_LIB := libcl30_v2.so
    SHARED_FLAGS := -shared -Wl,--unique=.rodata.cl_v2_weights
    LDLIBS := -lm
    OMP_FLAGS := -fopenmp
    ARCH_FLAGS := -march=native
    HAS_AVX512 := $(shell grep -qw avx512f /proc/cpuinfo 2>/dev/null && grep -qw avx512dq /proc/cpuinfo 2>/dev/null && echo 1 || echo 0)
    ifeq ($(FORCE_AVX512),1)
        AVX512_FLAGS := -mavx512f -mavx512dq -mfma
    else ifeq ($(HAS_AVX512),1)
        AVX512_FLAGS := -mavx512f -mavx512dq -mfma
    else
        AVX512_FLAGS :=
    endif
endif

# Optional override: make OPENMP=0 disables OpenMP explicitly.
ifeq ($(OPENMP),0)
    OMP_FLAGS :=
endif

# Optional scalar-only build check: make SCALAR_ONLY=1
ifeq ($(SCALAR_ONLY),1)
    AVX512_FLAGS :=
    ARCH_FLAGS :=
endif

CFLAGS_BASE := -O3 -std=c11 -fPIC $(WARN_FLAGS) $(ARCH_FLAGS) $(AVX512_FLAGS) $(OMP_FLAGS) $(EXTRA_CFLAGS)

# Exact IEEE fp32 CUDA flags (fast-math is OFF by default in nvcc;
# --use_fast_math=false is rejected by nvcc, so we enforce --prec-div=true --prec-sqrt=true).
NVCC ?= nvcc
NVCC_ARCH ?= sm_90
NVCCFLAGS := -O3 -std=c++17 -arch=$(NVCC_ARCH) --prec-div=true --prec-sqrt=true \
             -Xcompiler -fPIC,-Wall,-Wextra -shared

.PHONY: all cpu_shared cpu_obj cuda_shared elf_check mhd_cpu_shared mhd_cpu_obj mhd_cuda_shared mhd_elf_check clean info

MHD_SRC_CPU := mhd_cl30_avx512.c
MHD_SRC_CUDA := mhd_cl30_cuda_sm90.cu
MHD_OBJ_CPU := mhd_cl30_avx512.o
MHD_CUDA_LIB := libmhd_cl30_sm90.so
ifeq ($(UNAME_S),Darwin)
    MHD_CPU_LIB := libmhd_cl30_v2.dylib
    MHD_SHARED_FLAGS := -dynamiclib -install_name @rpath/$(MHD_CPU_LIB)
    MHD_RODATA_SEC := __TEXT,__rodata_v2
else
    MHD_CPU_LIB := libmhd_cl30_v2.so
    MHD_SHARED_FLAGS := -shared -Wl,--unique=.rodata.weights_v2
    MHD_RODATA_SEC := .rodata.weights_v2
endif
MHD_RODATA_BYTES := 4496

all: cpu_shared

info:
	@echo "OS=$(UNAME_S) ARCH=$(UNAME_M) CC=$(CC) CPU_LIB=$(CPU_LIB) MHD_CPU_LIB=$(MHD_CPU_LIB)"
	@echo "CFLAGS_BASE=$(CFLAGS_BASE)"
	@echo "LDLIBS=$(LDLIBS)"
	@echo "NVCC=$(NVCC) NVCCFLAGS=$(NVCCFLAGS)"

cpu_shared: $(CPU_LIB)

$(CPU_LIB): $(SRC_CPU)
	$(CC) $(CFLAGS_BASE) $(SHARED_FLAGS) $(SRC_CPU) $(LDLIBS) -o $@

cpu_obj: $(OBJ_CPU)

$(OBJ_CPU): $(SRC_CPU)
	$(CC) $(CFLAGS_BASE) -c $(SRC_CPU) -o $@

cuda_shared: $(CUDA_LIB)

$(CUDA_LIB): $(SRC_CUDA)
	$(NVCC) $(NVCCFLAGS) $(SRC_CUDA) -o $@

elf_check: $(CPU_LIB) $(OBJ_CPU)
	$(PYTHON) elf_audit.py --binary $(OBJ_CPU) --max-writable-bytes 0
	$(PYTHON) elf_audit.py --binary $(CPU_LIB) --max-writable-bytes 256

mhd_cpu_shared: $(MHD_CPU_LIB)

$(MHD_CPU_LIB): $(MHD_SRC_CPU) mhd_weights_v2.h
	$(CC) $(CFLAGS_BASE) $(MHD_SHARED_FLAGS) $(MHD_SRC_CPU) $(LDLIBS) -o $@

mhd_cpu_obj: $(MHD_OBJ_CPU)

$(MHD_OBJ_CPU): $(MHD_SRC_CPU) mhd_weights_v2.h
	$(CC) $(CFLAGS_BASE) -c $(MHD_SRC_CPU) -o $@

mhd_cuda_shared: $(MHD_CUDA_LIB)

$(MHD_CUDA_LIB): $(MHD_SRC_CUDA) mhd_weights_v2.h
	$(NVCC) $(NVCCFLAGS) $(MHD_SRC_CUDA) -o $@

mhd_elf_check: $(MHD_CPU_LIB) $(MHD_OBJ_CPU)
	$(PYTHON) elf_audit.py --binary $(MHD_OBJ_CPU) --section $(MHD_RODATA_SEC) --expected-weights-bytes $(MHD_RODATA_BYTES) --max-writable-bytes 0
	$(PYTHON) elf_audit.py --binary $(MHD_CPU_LIB) --section $(MHD_RODATA_SEC) --expected-weights-bytes $(MHD_RODATA_BYTES) --max-writable-bytes 256

clean:
	rm -f libcl30_v2.so libcl30_v2.dylib libcl30_v2_cuda.so cl30_v2_avx512.o \
	      libmhd_cl30_v2.so libmhd_cl30_v2.dylib libmhd_cl30_sm90.so mhd_cl30_avx512.o
