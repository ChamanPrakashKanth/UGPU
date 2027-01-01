CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -DNDEBUG -Wall -Wextra -mavx2 -mfma -fopenmp -Iinclude
LDFLAGS ?= -ldl -fopenmp

SRCS := src/ir_opencl.cpp src/ir_ptx.cpp src/cpu_backend.cpp src/opencl_backend.cpp src/cuda_drv_backend.cpp src/hw_detect.cpp src/memory_scheduler.cpp
BENCH := benchmarks/ugpu_bench.cpp
SCHED_BENCH := benchmarks/ugpu_sched_bench.cpp
OUT := build/ugpu_bench
SCHED_OUT := build/ugpu_sched_bench

.PHONY: all clean test

all: $(OUT) $(SCHED_OUT)

$(OUT): $(SRCS) $(BENCH) include/ugpu/runtime.hpp include/ugpu/ir.hpp include/ugpu/verify.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRCS) $(BENCH) $(LDFLAGS) -o $(OUT)

$(SCHED_OUT): $(SRCS) $(SCHED_BENCH) include/ugpu/runtime.hpp include/ugpu/hw_detect.hpp include/ugpu/scheduler.hpp include/ugpu/verify.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRCS) $(SCHED_BENCH) $(LDFLAGS) -o $(SCHED_OUT)

test: $(OUT) $(SCHED_OUT)
	./$(OUT) cpu test
	./$(OUT) opencl test
	./$(OUT) cuda-ptx test
	./$(SCHED_OUT) test cuda-ptx

clean:
	rm -rf build
