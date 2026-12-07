# Build file for batch_image_pipeline.
#
#   make                 build bin/batch_image_pipeline (NPP + custom kernels)
#   make USE_NPP=0       build without NPP (custom CUDA kernels only)
#   make run             build, then run ./run.sh (all images, logs, proof)
#   make clean           remove the binary and generated outputs
#
# Variables you may override: NVCC, CXXSTD (use c++14 for CUDA 10.x),
# ARCH (e.g. ARCH="-arch=sm_75"), USE_NPP.

NVCC    ?= nvcc
CXXSTD  ?= c++17
ARCH    ?=
USE_NPP ?= 1

# Fall back to the default toolkit location when nvcc is not on PATH.
ifeq ($(shell command -v $(NVCC) 2>/dev/null),)
  ifneq ($(wildcard /usr/local/cuda/bin/nvcc),)
    NVCC := /usr/local/cuda/bin/nvcc
  endif
endif

SRC_DIR := src
BIN_DIR := bin
TARGET  := $(BIN_DIR)/batch_image_pipeline

SOURCES := $(SRC_DIR)/main.cu $(SRC_DIR)/pipeline.cu $(SRC_DIR)/kernels.cu \
           $(SRC_DIR)/npp_ops.cu $(SRC_DIR)/image_io.cpp \
           $(SRC_DIR)/cpu_reference.cpp
HEADERS := $(wildcard $(SRC_DIR)/*.h)

NVCCFLAGS := -O3 -std=$(CXXSTD) $(ARCH) -I. -Xcompiler -Wall
LDLIBS    :=

ifeq ($(USE_NPP),1)
  NVCCFLAGS += -DIMGPROC_USE_NPP
  LDLIBS    += -lnppif -lnppicc -lnppc
endif

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SOURCES) $(HEADERS)
	@mkdir -p $(BIN_DIR)
	$(NVCC) $(NVCCFLAGS) $(SOURCES) -o $@ $(LDLIBS)

run: $(TARGET)
	./run.sh

clean:
	rm -rf $(BIN_DIR)/batch_image_pipeline output/gray output/blur \
	       output/edges output/binary output/equalized proof_of_execution.tar.gz
