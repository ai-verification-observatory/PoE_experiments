CXX ?= g++
NVCC ?= nvcc
ARCH ?= sm_90
CHAIN_ARCH ?= sm_90a
CUDA ?= $(shell dirname $$(dirname $$(readlink -f $$(command -v $(NVCC)))))
VERBS ?= /usr
CXXFLAGS ?= -O3 -march=native -Wall -Wextra
CXXFLAGS += -std=c++17 -fPIC -pthread -I../src -I../direct -I$(VERBS)/include
SODIUM ?= $(if $(filter libsodium.so,$(shell $(CXX) -print-file-name=libsodium.so)),-l:libsodium.so.23,-lsodium)
IBV ?= -l:libibverbs.so.1
MLX ?= -l:libmlx5.so.1
GPU = -L$(CUDA)/lib64 -Wl,-rpath,$(CUDA)/lib64 -lcudart -lcuda
PYTHON ?= python3
COMMON = ../src/common.hpp
DUAL = ../src/dual.cpp $(COMMON) ../src/device.hpp
SINGLE = src/single.cpp src/settings.hpp $(COMMON)
.PHONY: check test cpu udp chain rdma all
check: test
	$(PYTHON) tables.py --check
test:
	$(PYTHON) -m unittest -q test_rows
cpu: build/nic_witness build/single_witness build/single.so build/spin build/load.so
udp: cpu build/copies.so build/watch.so build/observer.so
	$(MAKE) -C .. gpu ARCH=$(ARCH)
	$(MAKE) -C ../direct udp ARCH=$(ARCH)
chain: cpu build/one_round.so
rdma: build/ud_witness build/ud.so build/detail.so build/probe
all: udp chain rdma
build:
	mkdir -p $@
build/nic_witness: $(DUAL) | build
	$(CXX) $(CXXFLAGS) -DWITNESS -DPOE_NIC_STAMPS $< $(SODIUM) -o $@
build/load.so: $(DUAL) | build
	$(CXX) $(CXXFLAGS) -DPOE_COPY_LOAD -shared $< $(SODIUM) -ldl -o $@
build/spin: src/spin.cpp | build
	$(CXX) $(CXXFLAGS) $< -o $@
build/single_witness: $(SINGLE) | build
	$(CXX) $(CXXFLAGS) -DWITNESS $< $(SODIUM) -o $@
build/single.so: $(SINGLE) | build
	$(CXX) $(CXXFLAGS) -shared $< $(SODIUM) -ldl -o $@
build/copies.so: src/copies.cpp ../src/dispatch.h | build
	$(CXX) $(CXXFLAGS) -I$(CUDA)/include -shared $< $(GPU) -ldl -o $@
build/one_round.so: src/one_round.cu ../../lane_chain/lane_chain_kernels.cuh | build
	$(NVCC) -std=c++20 -arch=$(CHAIN_ARCH) -O3 --shared -Xcompiler -fPIC --cudart shared $< -o $@
build/ud_witness: src/roce/witness.cpp src/roce/ud.hpp $(COMMON) | build
	$(CXX) $(CXXFLAGS) -DCPU_ONLY $< $(IBV) $(SODIUM) -o $@
build/kernel.o: src/roce/kernel.cu src/roce/queue.hpp ../direct/gpu.hpp ../direct/frame.cuh | build
	$(NVCC) -std=c++17 -arch=$(ARCH) -O3 -I../direct -Xcompiler -fPIC -c $< -o $@
build/base.o: ../direct/gpu.cu ../direct/gpu.hpp ../direct/frame.cuh | build
	$(NVCC) -std=c++17 -arch=$(ARCH) -O3 -Xcompiler -fPIC -c $< -o $@
build/ud.so: src/roce/responder.cpp src/roce/queue.hpp src/roce/ud.hpp $(COMMON) build/kernel.o build/base.o
	$(CXX) $(CXXFLAGS) -I$(CUDA)/include -shared $< build/kernel.o build/base.o $(GPU) $(MLX) $(IBV) $(SODIUM) -o $@
build/detail.so: src/roce/detail.cpp src/roce/detail.hpp src/roce/base.hpp $(COMMON) build/base.o
	$(CXX) $(CXXFLAGS) -I$(CUDA)/include -shared $< build/base.o $(GPU) $(IBV) $(SODIUM) -o $@
build/probe: src/roce/probe.cpp src/roce/base.hpp $(COMMON) ../direct/gpu.hpp | build
	$(CXX) $(CXXFLAGS) -I$(CUDA)/include $< $(GPU) $(IBV) $(SODIUM) -o $@

build/watch.so: src/watch.cu ../src/fast.cu ../src/dispatch.h | build
	$(NVCC) -std=c++17 -arch=$(ARCH) -O3 --shared -Xcompiler -fPIC --cudart shared $< -o $@
build/observer.so: $(DUAL) | build
	$(CXX) $(CXXFLAGS) -DPOE_WATCH -shared $< $(SODIUM) -ldl -o $@
