# UGPU v0.2 Architecture

## Design Philosophy

UGPU v0.2 is an experimental, hardware-agnostic C++17 GPU compute stack built to **measure honestly** how close a lightweight cross-vendor runtime + IR code generator can get to native vendor toolchains on consumer hardware (NVIDIA GeForce GTX 1650 `sm_75`, 4 GB VRAM; AMD Ryzen 5 5600H + Cezanne iGPU; ~6 GB RAM).

It explicitly distinguishes **original UGPU code** from **vendor drivers and JIT compilers**:

| Layer | Original UGPU? | Notes |
|-------|---------------|-------|
| `ugpu::Device` runtime API & RAII buffers | Yes | Bounds/ownership checks, pinned host buffer abstraction, event timing stats |
| `ugpu::GemmConfig` & kernel IR descriptors | Yes | Hardware-independent tile/micro-tile/epilogue/precision representation |
| `ir_opencl.cpp` (IR → OpenCL C 1.2) | Yes | Emits parameterized OpenCL C kernels |
| `ir_ptx.cpp` (IR → NVIDIA PTX 7.0) | Yes | Emits parameterized PTX kernels (`fma.rn.f32`, `shfl.sync.bfly.b32`, `cvt.f32.f16`) |
| `opencl_backend.cpp` (`dlopen`) | Wrapper | Uses vendor OpenCL ICD (`libnvidia-opencl.so.1`) for JIT to SASS & dispatch |
| `cuda_drv_backend.cpp` (`dlopen`) | Wrapper | Uses CUDA Driver API (`libcuda.so.1`) + `libnvidia-ptxjitcompiler.so.1` for JIT to SASS & dispatch |
| `cpu_backend.cpp` | Yes | Scalar 1T, row-streaming 1T, and cache-blocked AVX2+FMA+OpenMP |
| Automated autotuner (`ugpu_bench tune`) | Yes | Sweeps safe configs respecting device limits, verifies correctness on every candidate |

## Execution Pipeline

```mermaid
flowchart TD
    A["User Workload / Benchmark Harness"] --> B["ugpu::Device API (RAII Buffers, Checks, Timing)"]
    B --> C["ugpu::GemmConfig (IR Descriptor: BM, BN, BK, TM, TN, DB, Epilogue, DType)"]
    C --> D["ir_opencl.cpp (OpenCL C 1.2)"]
    C --> E["ir_ptx.cpp (NVIDIA PTX 7.0)"]
    C --> F["cpu_backend.cpp (Scalar / Row-Stream / AVX2+FMA+OpenMP)"]
    D --> G["libOpenCL.so.1 -> NVIDIA OpenCL 3.0 ICD"]
    E --> H["libcuda.so.1 -> PTXAS JIT Compiler (sm_75)"]
    G --> I["NVIDIA GeForce GTX 1650 (TU117, 14 SMs)"]
    H --> I
```

## Key Technical Components

1. **Zero-Header Dynamic Loading**: Both `OpenCLDevice` and `CudaDrvDevice` load vendor libraries via `dlopen` (`libOpenCL.so.1`, `libcuda.so.1`), requiring zero external SDK headers or `nvcc`.
2. **Device-Side Event Timing**: Uses `CL_QUEUE_PROFILING_ENABLE` (`clGetEventProfilingInfo`) on OpenCL and `cuEventElapsedTime` on CUDA Driver API, separating **compile time**, **H2D**, **kernel execution**, **D2H**, and **host wall-clock time** with `median` and `p95` tail latencies.
3. **2D Register-Tiled GEMM**: Each thread computes a `TM × TN` output micro-tile held purely in registers (`fma.rn.f32`), backed by cooperatively loaded shared-memory tiles with **transposed padded `As[BK][BM+1]`** to reduce bank conflicts.
4. **Warp-Shuffle Reduction**: PTX `reduce_sum_warp` reduces intra-warp lanes using `shfl.sync.bfly.b32`, eliminating shared-memory traffic inside each 32-thread warp.
5. **Fused Epilogue (`Bias + ReLU`)**: Computed directly on register accumulators before the global memory write, eliminating an extra global read/write pass and kernel launch.
6. **FP16 Inputs + FP32 Accumulate**: PTX `matmul_f16_f32acc` loads 16-bit floats (`ld.global.b16`), widens via `cvt.f32.f16`, and accumulates in FP32 (`fma.rn.f32`).
7. **Automated Verification-First Autotuner**: Evaluates candidate tile shapes respecting `max_workgroup` and `shared_mem_per_block`, runs exact double-precision verification on every candidate, and reports CSV timings + winning config.

## Current Gaps (Honest Assessment)

- **No cuBLAS / rocBLAS / oneMKL comparison**: Not installed in this environment.
- **No `nvcc`-compiled CUDA C++ comparison**: `nvcc` is absent; comparison is against our own `dlopen` CUDA Driver API + PTX backend on the exact same GPU.
- **No AMD Cezanne iGPU execution yet**: `libvulkan_radeon.so` is present and Vulkan enumerates `AMD Radeon Graphics (RADV RENOIR)` alongside `NVIDIA GeForce GTX 1650`, but a SPIR-V backend has not yet been implemented (no `glslangValidator`/`spirv-as` installed).
- **No Tensor Core acceleration**: TU117 (GTX 1650) does not have hardware Tensor Cores.
- **No vectorized `float4` / `ld.global.v4.f32` global loads in GEMM yet**: Cooperative loads are scalar `float` (next high-leverage optimization).
- **No double-buffering in PTX emitter yet** (implemented in OpenCL emitter).
- **No multi-GPU / async stream overlap yet**.
- **Still depends on vendor JIT compilers** (`libnvidia-opencl.so.1` and `libnvidia-ptxjitcompiler.so.1`) for final SASS generation.
