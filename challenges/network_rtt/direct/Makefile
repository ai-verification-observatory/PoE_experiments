CXX ?= g++
NVCC ?= nvcc
ARCH ?= sm_90
CUDA ?= $(shell dirname $$(dirname $$(readlink -f $$(command -v $(NVCC)))))
VERBS ?= /usr
CXXFLAGS ?= -O3 -march=native -Wall -Wextra
CXXFLAGS += -std=c++17 -fPIC -pthread
SODIUM ?= $(if $(filter libsodium.so,$(shell $(CXX) -print-file-name=libsodium.so)),-l:libsodium.so.23,-lsodium)
IBV ?= -l:libibverbs.so.1
GPU_LIBS = -L$(CUDA)/lib64 -Wl,-rpath,$(CUDA)/lib64 -lcudart $(SODIUM)
HEADERS = gpu.hpp ../src/common.hpp
PYTHON ?= python3

.PHONY: all udp rc check
all: udp rc
udp: build/test_frames build/udp.so
rc: build/test_frames build/rc_witness build/rc_gpu build/local.so

build:
	mkdir -p $@

build/gpu.o: gpu.cu gpu.hpp frame.cuh | build
	$(NVCC) -arch=$(ARCH) -std=c++17 -O3 -lineinfo -Xcompiler -fPIC -c $< -o $@

build/test_frames: test.cpp $(HEADERS) build/gpu.o
	$(CXX) $(CXXFLAGS) -I$(CUDA)/include $< build/gpu.o $(GPU_LIBS) -o $@

build/udp.so: udp.cpp $(HEADERS) build/gpu.o
	$(CXX) $(CXXFLAGS) -shared -I$(CUDA)/include $< build/gpu.o $(GPU_LIBS) -o $@

build/rc_witness: pair.cpp verbs.hpp $(HEADERS) | build
	$(CXX) $(CXXFLAGS) -DCPU_ONLY -I$(VERBS)/include $< $(SODIUM) $(IBV) -o $@

build/rc_gpu: pair.cpp verbs.hpp $(HEADERS) build/gpu.o
	$(CXX) $(CXXFLAGS) -I$(CUDA)/include -I$(VERBS)/include $< build/gpu.o $(GPU_LIBS) $(IBV) -o $@

build/local.so: local.cpp verbs.hpp $(HEADERS) build/gpu.o
	$(CXX) $(CXXFLAGS) -shared -I$(CUDA)/include -I$(VERBS)/include $< build/gpu.o $(GPU_LIBS) $(IBV) -o $@

check:
	$(PYTHON) tables.py --check
