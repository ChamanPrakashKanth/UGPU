CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -DNDEBUG -Wall -Wextra -mavx2 -mfma -fopenmp -Iinclude
LDFLAGS ?= -ldl -fopenmp

SRCS := src/ir_opencl.cpp src/ir_ptx.cpp src/cpu_backend.cpp src/opencl_backend.cpp src/cuda_drv_backend.cpp src/hw_detect.cpp src/memory_scheduler.cpp src/vulkan_backend.cpp src/prob_controller.cpp src/live_telemetry.cpp
BENCH := benchmarks/ugpu_bench.cpp
SCHED_BENCH := benchmarks/ugpu_sched_bench.cpp
HETERO_BENCH := benchmarks/ugpu_hetero_bench.cpp
V05_BENCH := benchmarks/ugpu_v05_bench.cpp
V06_BENCH := benchmarks/ugpu_v06_bench.cpp
OUT := build/ugpu_bench
SCHED_OUT := build/ugpu_sched_bench
HETERO_OUT := build/ugpu_hetero_bench
V05_OUT := build/ugpu_v05_bench
V06_OUT := build/ugpu_v06_bench

.PHONY: all clean test

all: $(OUT) $(SCHED_OUT) $(HETERO_OUT) $(V05_OUT) $(V06_OUT)

$(OUT): $(SRCS) $(BENCH) include/ugpu/runtime.hpp include/ugpu/ir.hpp include/ugpu/verify.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRCS) $(BENCH) $(LDFLAGS) -o $(OUT)

$(SCHED_OUT): $(SRCS) $(SCHED_BENCH) include/ugpu/runtime.hpp include/ugpu/hw_detect.hpp include/ugpu/scheduler.hpp include/ugpu/verify.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRCS) $(SCHED_BENCH) $(LDFLAGS) -o $(SCHED_OUT)

$(HETERO_OUT): $(SRCS) $(HETERO_BENCH) src/spirv_emit.hpp include/ugpu/runtime.hpp include/ugpu/verify.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRCS) $(HETERO_BENCH) $(LDFLAGS) -o $(HETERO_OUT)

$(V05_OUT): $(SRCS) $(V05_BENCH) include/ugpu/prob_controller.hpp include/ugpu/runtime.hpp include/ugpu/verify.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRCS) $(V05_BENCH) $(LDFLAGS) -o $(V05_OUT)

$(V06_OUT): $(SRCS) $(V06_BENCH) include/ugpu/live_telemetry.hpp include/ugpu/runtime.hpp include/ugpu/verify.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRCS) $(V06_BENCH) $(LDFLAGS) -o $(V06_OUT)

test: $(OUT) $(SCHED_OUT) $(HETERO_OUT)
	./$(OUT) cpu test
	./$(OUT) opencl test
	./$(OUT) cuda-ptx test
	./$(SCHED_OUT) test cuda-ptx

clean:
	rm -rf build
