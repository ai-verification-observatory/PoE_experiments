CXX ?= g++
NVCC ?= nvcc
CXXFLAGS ?= -O3 -march=native -Wall -Wextra
# Override SODIUM for a runtime-only installation with a different soname.
SODIUM ?= $(if $(filter libsodium.so,$(shell $(CXX) -print-file-name=libsodium.so)),-l:libsodium.so.23,-lsodium)
PYTHON ?= python3
ARCH ?= native

.PHONY: cpu gpu check
cpu: build/witness build/responder.so
gpu: cpu build/probe.so

build:
	mkdir -p $@

build/witness: src/dual.cpp src/common.hpp | build
	$(CXX) $(CXXFLAGS) -std=c++17 -pthread -DWITNESS $< $(SODIUM) -o $@

build/responder.so: src/dual.cpp src/common.hpp src/device.hpp | build
	$(CXX) $(CXXFLAGS) -std=c++17 -pthread -fPIC -shared $< $(SODIUM) -ldl -o $@

build/probe.so: src/fast.cu src/dispatch.h | build
	$(NVCC) -std=c++17 -O3 -lineinfo -arch=$(ARCH) --shared -Xcompiler -fPIC --cudart shared $< -o $@

check: cpu
	$(PYTHON) tables.py --check
	$(MAKE) -C measurements test
	$(PYTHON) run.py smoke
