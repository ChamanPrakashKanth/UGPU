# UGPU v0.2 — Universal GPU Compute Stack (Experimental)

Hardware-agnostic C++17 GPU compute runtime with a vendor-independent kernel IR (`GemmConfig`) lowering to **OpenCL C 1.2**, **NVIDIA PTX 7.0** (via `dlopen("libcuda.so.1")`, zero `nvcc` required), and **CPU** (scalar, row-streaming, and cache-blocked AVX2+FMA+OpenMP).

## Verified Hardware

- **GPU**: NVIDIA GeForce GTX 1650 (4 GB VRAM, Turing `sm_75`, 14 SMs, 48 KB smem/block, 1 MB L2, Driver 595.112.13, CUDA Driver 13.2, OpenCL 3.0 CUDA)
- **CPU**: AMD Ryzen 5 5600H (6C/12T, AVX2+FMA+F16C, 16 MB L3)
- **RAM**: ~5.6 GiB usable
- **Detected via Vulkan (untested for compute)**: `AMD Radeon Graphics (RADV RENOIR)`, `NVIDIA GeForce GTX 1650`, `llvmpipe`

## Build & Run

Requires `g++` (C++17) and `make` (or `cmake >= 3.18`). Zero external GPU SDK headers required on Linux.

```sh
make -j4
./build/ugpu_bench cpu test
./build/ugpu_bench opencl test
./build/ugpu_bench cuda-ptx test
```

CMake alternative:
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

### CLI

```
./build/ugpu_bench <backend> <mode> [device_index] [matrix_side] [vector_n] [reps]
```

- **Backends**: `cpu-ref`, `cpu-row`, `cpu`, `opencl`, `opencl-opt`, `cuda-ptx`, `cuda-ptx-opt`, `cuda-ptx-128`
- **Modes**: `test`, `bench`, `tune`, `dump-ir`

### Example Runs

```sh
./build/ugpu_bench cuda-ptx-128 bench 0 1024 16777216 15
./build/ugpu_bench opencl-opt bench 0 1024 16777216 15
./build/ugpu_bench cuda-ptx tune 0 1024 16777216 11
./build/ugpu_bench opencl tune 0 1024 16777216 11
./build/ugpu_bench cpu dump-ir
```

## Key Verified Results (GTX 1650, `1024³` FP32 GEMM)

- **UGPU v0.1 OpenCL `tile=16` baseline**: `375.15 GFLOP/s` (`5.72 ms`)
- **UGPU v0.2 OpenCL `BM64_BN64_BK32_TM4_TN4` (autotuned)**: `912.33 GFLOP/s` (`2.35 ms`, **2.43×** vs v0.1, compile `425.7 ms`)
- **UGPU v0.2 CUDA-PTX `BM16_BN16_BK16_TM1_TN1` baseline**: `311.64 GFLOP/s` (`6.89 ms`, compile `30.7 ms`)
- **UGPU v0.2 CUDA-PTX `BM128_BN64_BK16_TM8_TN4` (autotuned)**: **`1,291.35 GFLOP/s`** (`1.66 ms`, **4.14×** vs v0.2 PTX baseline, **3.44×** vs v0.1 OpenCL, compile `55.5 ms`)
- **Warp-shuffle reduction (`shfl.sync.bfly.b32`) vs OpenCL shared-mem tree**: `155.31 GB/s` vs `90.53 GB/s` (**1.72× faster**)
- **Pinned vs pageable transfers (64 MiB)**: H2D `6.67` vs `5.91 GB/s` (**+12.8%**), D2H `6.75` vs `5.17 GB/s` (**+30.5%**)

See `LPI.md` for the full experiment log, failed hypotheses, bugs caught, and raw results in `data/`.

## Project Layout

- `include/ugpu/` — Public runtime API (`runtime.hpp`), IR interface (`ir.hpp`), verification & stats (`verify.hpp`)
- `src/` — IR emitters (`ir_opencl.cpp`, `ir_ptx.cpp`) and backends (`cpu_backend.cpp`, `opencl_backend.cpp`, `cuda_drv_backend.cpp`)
- `benchmarks/` — Unified test, benchmark, autotune, and IR-dump CLI (`ugpu_bench.cpp`)
- `docs/` — Architecture documentation (`ARCHITECTURE.md`)
- `data/` — Raw measured benchmark and autotune logs
- `ugpu_v0/` — Original unmodified v0.1 archive for reproducibility
