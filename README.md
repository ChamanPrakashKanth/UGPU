# UGPU — Universal GPU Compute Stack, Hierarchical Memory Fabric & Disaggregated AI Runtime

**UGPU** is an experimental, open-architecture **C++17 universal GPU computing framework** that orchestrates **NVIDIA GPUs (direct PTX 7.0 without `nvcc`)**, **AMD GPUs (Vulkan/SPIR-V + ROCm MFMA/WMMA compilation)**, **OpenCL**, **AVX2/FMA CPUs**, **NVMe SSDs**, and **optional TCP remote memory** behind a single hardware-agnostic runtime.

> **TL;DR (Quick Facts for Researchers & Developers)**
> - **What it is:** A lightweight, vendor-independent C++17 GPU runtime, IR code generator (PTX 7.0, OpenCL C, SPIR-V 1.0, HIP), out-of-core VRAM–RAM–NVMe memory scheduler, Universal MatMul Bridge, and disaggregated memory fabric.
> - **What it is NOT:** A production-ready CUDA killer or ROCm replacement. UGPU still relies on vendor drivers (e.g., `libcuda.so.1` PTXAS JIT, Mesa RADV, OpenCL) and transparently documents **every negative result and slowdown**.
> - **Headline verified numbers (NVIDIA GeForce GTX 1650 Max-Q, 4 GiB VRAM):**
>   - **1,479.64 GFLOP/s** FP32 `2048³` GEMM via hand-generated **PTX 7.0 (no `nvcc`)** — **`62.1%` of `cuBLAS 12.6`** (`2,382.45 GFLOP/s`).
>   - **19,888 tok/s** GPU-resident **803K-param GPT Transformer** training (**`54.8%` of PyTorch `2.14.1+cu126` Eager CUDA**, **`99.9946%` PCIe traffic reduction** vs v0.10).
>   - **25.26M-param Transformer-block training** in **`8.8 MiB` peak GPU tensor workspace** (**`56.6×` smaller** than PyTorch CUDA's `498.1 MiB` allocator peak; `+55 MiB` CUDA context overhead reported separately).
>   - **Bit-exact 5-tier tensor migration** (`max_err = 0.0`) across `CpuRam`, `NvmeFile`, `AMD Cezanne Vulkan iGPU`, and `RemoteTcp` (`127.0.0.1` POSIX socket server).
>   - **60–70 ns** Gaussian resource controller decision latency (`GaussianMeanVar`).
>   - **Zero register spills** on AMD Cezanne (`gfx90c`) and verified `v_mfma_*` / `v_wmma_*` generation on `gfx942` (MI300X), `gfx90a` (MI250X), and `gfx1100` (RX 7900 XTX) via remote `clang-rocm-7.2.1`.

![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![Platform](https://img.shields.io/badge/platform-Linux-lightgrey)
![Status](https://img.shields.io/badge/status-experimental%20research-orange)
![NVIDIA](https://img.shields.io/badge/NVIDIA-PTX%207.0%20(no%20nvcc)-76B900)
![AMD](https://img.shields.io/badge/AMD-Vulkan%20SPIR--V%20%7C%20ROCm%20ISA-ED1C24)
![PyTorch](https://img.shields.io/badge/PyTorch-torch.compile%20prototype-EE4C2C)

---

## Table of Contents

- [Why UGPU Exists](#why-ugpu-exists)
- [Architecture Overview](#architecture-overview)
- [Feature Verification Matrix](#feature-verification-matrix)
- [Verified Benchmark Results](#verified-benchmark-results)
  - [1. FP32 GEMM: UGPU PTX vs OpenCL vs NVIDIA cuBLAS 12.6](#1-fp32-gemm-ugpu-ptx-vs-opencl-vs-nvidia-cublas-126)
  - [2. 803K-Parameter GPT Transformer Training: UGPU vs PyTorch CUDA](#2-803k-parameter-gpt-transformer-training-ugpu-vs-pytorch-cuda)
  - [3. Extreme Memory-Efficient Training: Universal MatMul Bridge (v1.1)](#3-extreme-memory-efficient-training-universal-matmul-bridge-v11)
  - [4. Disaggregated 5-Tier Memory Fabric (v1.2)](#4-disaggregated-5-tier-memory-fabric-v12)
  - [5. Out-of-Core NVMe–RAM–VRAM Streaming (v0.3)](#5-out-of-core-nvmeramvram-streaming-v03)
  - [6. Probabilistic Resource Controller & Tail Calibration (v0.5–v0.6)](#6-probabilistic-resource-controller--tail-calibration-v05v06)
  - [7. Remote AMD ROCm 7.2.1 ISA & Matrix Acceleration Audit (v0.7)](#7-remote-amd-rocm-721-isa--matrix-acceleration-audit-v07)
- [Negative Results & Honest Limitations](#negative-results--honest-limitations)
- [Frequently Asked Questions (FAQ)](#frequently-asked-questions-faq)
- [Verified Hardware Platform](#verified-hardware-platform)
- [Quick Start: Build & Run on Linux](#quick-start-build--run-on-linux)
- [Branches & Version History](#branches--version-history)
- [Research Roadmap & Contributing](#research-roadmap--contributing)

---

## Why UGPU Exists

Modern AI workloads are tightly coupled to a single GPU vendor's software stack and limited by dedicated VRAM capacity. **UGPU** investigates two core systems questions through reproducible experiments on consumer hardware:

1. **Portability:** How close can a compact, zero-toolkit C++17 runtime (`dlopen` only — no `nvcc`, no `glslangValidator`) get to vendor-tuned libraries (`cuBLAS`, PyTorch CUDA, ROCm)?
2. **Disaggregation:** Can we treat **compute (GPU)**, **memory capacity (RAM / NVMe / secondary GPU / remote TCP RAM)**, and **data movement** as separately allocatable resources so models train in a fraction of normal VRAM?

Every iteration follows the **LPI (Loop-Propose-Implement)** methodology: hypothesize, implement, measure on real hardware, verify against independent FP64 / PyTorch references, keep what works, and publish what fails in [`LPI.md`](LPI.md).

---

## Architecture Overview

```mermaid
flowchart TD
    A["PyTorch torch.compile / AI Training / Benchmarks"] --> B["UGPU C++17 Runtime & C ABI (libugpu.so)"]
    B --> C["Universal MatMul Bridge (VRAM / RAM / Pinned / NVMe)"]
    B --> D["Disaggregated 5-Tier Memory Fabric"]
    B --> E["Gaussian Resource Controller (Welford / EWMA, 60–70 ns)"]
    C --> F["UGPU Kernel IR (GemmConfig + PTX / OpenCL / SPIR-V / HIP)"]
    D --> D1["CpuRam / PinnedRam"]
    D --> D2["NvmeFile (.ugpu_spill/)"]
    D --> D3["SecondaryGpu (AMD Cezanne Vulkan)"]
    D --> D4["RemoteTcp (POSIX Socket RAM Server)"]
    F --> G["NVIDIA PTX 7.0 (dlopen libcuda.so.1, no nvcc)"]
    F --> H["OpenCL C 1.2 (dlopen libOpenCL.so.1)"]
    F --> I["Pure C++ SPIR-V 1.0 (dlopen libvulkan.so.1)"]
    F --> J["AMD HIP + MFMA/WMMA (clang-rocm-7.2.1 static ISA)"]
    F --> K["CPU Backend (AVX2 + FMA + OpenMP)"]
```

---

## Feature Verification Matrix

| Subsystem | Verification Status | Branch / Location | Notes |
|---|---|---|---|
| C++17 `ugpu::Device` runtime & RAII buffers | **Physically tested** | `main` | Bounds/ownership checks, pinned host memory, GPU event timing |
| Direct NVIDIA PTX 7.0 emitter (zero `nvcc`) | **Physically tested** | `main` | Uses `dlopen("libcuda.so.1")` + driver PTXAS JIT |
| OpenCL C 1.2 backend | **Physically tested** | `main` | Verified on GTX 1650 (`OpenCL 3.0 CUDA`) |
| Pure C++ SPIR-V 1.0 + Vulkan backend | **Physically tested** | `main` | Executed on **AMD Cezanne (`RADV RENOIR`)** & **GTX 1650** |
| CPU AVX2+FMA+OpenMP backend | **Physically tested** | `main` | `106.07 GFLOP/s` at `384³` |
| Out-of-core GPU–RAM–NVMe scheduler | **Physically tested** | `main` | `4 GiB` working set under strict `128 MiB` VRAM / `256 MiB` RAM |
| Gaussian Mean–Var controller (`60–70 ns`) | **Physically tested** | `main` | Bug-fixed on `v0.8+` (`UINT32_MAX` infeasible sentinel) |
| 100% GPU-resident PTX 7.0 GPT training (803K params) | **Physically tested** | `v0.11-gpu-resident` | 15 hand-written PTX kernels, `19,888 tok/s` |
| 3-silicon checkpoint migration (`CPU→AMD→NVIDIA`) | **Physically tested** | `v1.0-portability` | Max tensor diff **`8.94e-08`** vs CPU-only reference |
| Python C ABI + `torch.compile` backend | **Physically tested** | `v1.0-pytorch-integration` | `max_abs_diff = 1.19e-07`, `66.67%` native FX ops |
| Universal MatMul Bridge (`VRAM/RAM/NVMe`) | **Physically tested** | `v1.1-matmul-bridge` | 9/9 FP64 correctness, `25.26M` params in `8.8 MiB` workspace |
| 5-tier Disaggregated Memory Fabric (`+RemoteTcp`) | **Physically tested** | `v1.2-disaggregated-compute` | Bit-exact (`0.0`) round-trip migration & 4-tier training |
| AMD HIP kernels + MFMA / WMMA matrix ops | **Compilation verified** | `main` | Verified via remote `clang-rocm-7.2.1`; **runtime untested** |
| Multi-device simultaneous GEMM/VADD splitting | **Rejected (tested)** | `main` | Slower than standalone GTX 1650 due to DDR4 contention |
| 154-param C++ `TinyMLP` scheduler | **Rejected (tested)** | `main` | 7× slower decisions, 354× higher MAE than `GaussianMeanVar` |
| Periodic blind probing (`GaussianCPD`) | **Rejected (tested)** | `main` | `-10.6%` regression from unnecessary switches |

---

## Verified Benchmark Results

> **Measurement integrity note:** Local benchmark branches (`v0.8`–`v1.2`) contain raw logs in `data/`. All allocator and `nvidia-smi` figures below are reported in binary **MiB (`1,048,576 B`)**.

### 1. FP32 GEMM: UGPU PTX vs OpenCL vs NVIDIA `cuBLAS 12.6`

**Hardware:** NVIDIA GeForce GTX 1650 (`sm_75`, TF32 off, CUDA Events, median of 15, branch `v1.0-pytorch-integration`).

| Matrix Size | `cuBLAS 12.6` (PyTorch `2.14.1+cu126`) | `UGPU-PTX` (`BM128_BN64_BK16_TM8_TN4`) | `UGPU-OpenCL` (`BM64_BN64_BK32_TM4_TN4`) |
|---|---:|---:|---:|
| **`1024³` FP32** | `1.0007 ms` (**`2,145.90 GF/s`**) | **`1,289.46 GF/s` (`60.1%` of cuBLAS)** | `912.33 GF/s` (`42.5%` of cuBLAS) |
| **`2048³` FP32** | `7.2110 ms` (**`2,382.45 GF/s`**) | **`1,479.64 GF/s` (`62.1%` of cuBLAS)** | `941.64 GF/s` (`39.5%` of cuBLAS) |

Other GTX 1650 microbenchmarks (`main`):
- **JIT compile time:** `65.21 ms` (PTX) vs `425.70 ms` (OpenCL).
- **`REDUCE_SUM_F32` (`n=16M`):** `0.430 ms` / **`156.04 GB/s`** (`shfl.sync` PTX) vs `0.741 ms` / `90.53 GB/s` (OpenCL).
- **`ADD_F32` (`n=16M`, 192 MB):** `1.135–1.148 ms` (**`175–177 GB/s`**).
- **Host↔Device (`64 MiB`):** **`6.64 / 6.71 GB/s`** (pinned CUDA) vs `5.05 / 5.05 GB/s` (pageable OpenCL).

### 2. `803,072`-Parameter GPT Transformer Training: UGPU vs PyTorch CUDA

Matched 40-step AdamW training (`BS=8`, `T=32`, GTX 1650, branch `v1.0-pytorch-integration`):

| Runtime | Total Time | Throughput | Final Loss | PCIe Traffic | Parity vs PyTorch |
|---|---:|---:|---:|---:|---:|
| **PyTorch `2.14.1+cu126` Eager CUDA** | **`282.11 ms`** | **`36,298.00 tok/s`** | `3.5390 → 2.0999` | — | `100.0%` |
| **UGPU v0.11 (100% GPU-resident PTX)** | `514.87 ms` | **`19,888.41 tok/s`** | `4.0944 → 2.6461` | **`0.0783 MB`** | **`54.8%` (`0.55×`)** |
| UGPU v0.10 (VRAM weights + CPU ops) | `1,922.9 ms` | `5,325.3 tok/s` | `4.041 → 2.6432` | `1,460.3 MB` | `14.7%` |
| UGPU v0.9 (CPU/GPU hybrid) | `2,514.48 ms` | `4,072 tok/s` | `4.041 → 2.592` | — | `11.2%` |
| UGPU CPU reference (Ryzen 5 5600H) | `4,316.58 ms` | `2,372 tok/s` | — | `0` | `6.5%` |

*Note: PyTorch used default Kaiming-uniform init while UGPU v0.11 used Gaussian `1/√D` init, accounting for the loss offset.*

### 3. Extreme Memory-Efficient Training: Universal MatMul Bridge (`v1.1-matmul-bridge`)

All model weights, gradients, and AdamW `m/v` states stay in **CPU RAM** while every forward/backward GEMM (`Y = XW`, `dX = dY Wᵀ`, `dW = Xᵀ dY`) streams through the GTX 1650 under a hard VRAM budget.

| Params | PyTorch CUDA Allocator Peak | UGPU Bridge Peak Workspace | **Workspace Reduction** | UGPU Peak RSS | UGPU step ms | PyTorch step ms | UGPU Loss Start→End |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `543,296` | `27.9 MiB` | **`1.4 MiB`** | **`19.9×`** | `213.2 MiB` | `613.5 ms` | `1.77 ms` | `4.155 → 0.535` |
| `2,135,104` | `57.0 MiB` | **`3.5 MiB`** | **`16.3×`** | `243.8 MiB` | `631.7 ms` | `4.28 ms` | `4.158 → 0.776` |
| `5,288,512` | `117.1 MiB` | **`2.8 MiB`** | **`41.8×`** | `292.5 MiB` | `1,434.0 ms` | `6.71 ms` | `4.158 → 3.738` |
| `10,683,328` | `220.0 MiB` | **`5.6 MiB`** | **`39.3×`** | `379.6 MiB` | `1,355.4 ms` | `12.32 ms` | `4.157 → 3.847` |
| **`25,262,144`** | **`498.1 MiB`** | **`8.8 MiB`** | **`56.6×`** | `599.6 MiB` | `1,902.9 ms` | `18.55 ms` | `4.165 → 3.758` |

*Honest trade-off:* Full host-state offloading trades speed (`~103×` slower at `25.26M` params) for **`56.6×` lower GPU tensor workspace**. CUDA context creation adds a separate **`+55 MiB`** (`3 → 58 MiB` in `nvidia-smi`).

### 4. Disaggregated 5-Tier Memory Fabric (`v1.2-disaggregated-compute`)

- **Bit-exact round-trip migration (`1 MiB = 1,048,576 B`, `max_err = 0.0e+00`):** `CpuRam → NvmeFile (1.25 ms) → SecondaryGpu / AMD Cezanne Vulkan (0.62 ms) → RemoteTcp / 127.0.0.1 loopback (4.17 ms) → CpuRam (95.07 ms)`.
- **16 MiB bandwidth probe:** `CpuRam` `1.46 / 7.35 GiB/s` (W/R), `NvmeFile` (warm page cache) `1.48 / 2.43 GiB/s`, `SecondaryGpu` (AMD Cezanne Vulkan) `3.16 / 0.18 GiB/s`, `RemoteTcp` (loopback) `0.96 / 0.25 GiB/s`.
- **Live 4-tier training (`2,135,104` params, 8 steps, GTX 1650 coprocessor):** Layer 0 in `CpuRam`, Layer 1 in `SecondaryGpu` (AMD Cezanne), Layer 2 in `NvmeFile`, Layer 3 in `RemoteTcp` — converged **`4.157 → 0.846`**, GPU workspace peak **`2.75 MiB`**, RSS HWM **`514.3 MiB`**, GPU temp `42°C`.

### 5. Out-of-Core NVMe–RAM–VRAM Streaming (`v0.3`)

Strict hard caps: **`128 MiB` VRAM / `256 MiB` RAM** backed by real NVMe (`.ugpu_spill/`, not `/tmp` `tmpfs`):

| Working Set | Wall (ms) | Effective BW | Prefetch Useful/Issued |
|---:|---:|---:|---:|
| `256 MB` | `272.65` | `0.98 GB/s` | `15 / 15` |
| `512 MB` | `592.15` | `0.91 GB/s` | `30 / 30` |
| `1024 MB` | `1,222.86` | `0.88 GB/s` | `60 / 60` |
| `2048 MB` | `3,288.55` | `0.65 GB/s` | `127 / 127` |
| **`4096 MB`** | `6,642.75` | **`0.65 GB/s`** | **`255 / 255`** |

Double-buffering (`depth=2`) on `16× 1024³` out-of-core GEMM cut GPU wait time **`4.22×`** (`137.75 → 32.66 ms`).

### 6. Probabilistic Resource Controller & Tail Calibration (`v0.5–v0.6`)

- Cost model: `J(a) = μ(a) + λσ(a) + αE(a) + βM(a) + γC(a) + δS(a)` with Welford/EWMA online updates and empirical quantile fallback.
- **Decision overhead:** **`60–70 ns`** (`0.0029%–0.0142%` end-to-end).
- **Prediction accuracy (48-op held-out stream):** `GaussianMeanVar` **`0.002 ms` MAE** vs 154-param C++ `TinyMLP` `0.708 ms` MAE.
- **500-sample tail calibration (`GEMM 512³`):** GTX 1650 is tightly Gaussian (`emp p99 = 0.362 ms` vs `gauss p99 = 0.363 ms`), whereas Ryzen 5 CPU shows a heavy right tail (`emp p99 = 4.826 ms` vs `gauss p99 = 4.183 ms`).

### 7. Remote AMD ROCm 7.2.1 ISA & Matrix Acceleration Audit (`v0.7`)

Compiled via Compiler Explorer (`clang-rocm-70201`; **static compile-time verification only — physical runtime execution untested**):
- **`gfx90c` (AMD Cezanne):** Eliminated register spills (`64 VGPR, 3 spills, 16 B scratch` → **`49 VGPR, 0 spills, 0 B scratch`**).
- **`gfx942` (AMD Instinct MI300X):** Confirmed **`v_pk_fma_f32`** packed FP32 lowering and **`v_mfma_f32_16x16x16_f16` / `v_mfma_f32_16x16x4_f32`** (`6 VGPR, 0 spills`).
- **`gfx90a` (MI250X):** Confirmed `v_mfma_f32_16x16x16_f16` (`6 VGPR, 0 spills`).
- **`gfx1100` (RDNA3 / RX 7900 XTX):** Confirmed `v_wmma_f32_16x16x16_f16_w32` (`25 VGPR, 0 spills`).

---

## Negative Results & Honest Limitations

We keep unsuccessful experiments visible because they guide real systems engineering:

1. **Multi-device simultaneous splitting lost to standalone GTX 1650:** On `1024³` GEMM (`e2e`), `NVIDIA dGPU only` (`4.61 ms`) beat `AMD iGPU + NVIDIA` (`8.31 ms`), `CPU + NVIDIA` (`10.07 ms`), and `CPU + iGPU + NVIDIA` (`12.69 ms`).
2. **Severe DDR4 contention on CPU + iGPU:** Concurrent `CPU + AMD iGPU` dropped efficiency to **`64.97%`** on `1024³` GEMM and **`52.64%`** on `8M` Vector Add (`1.83×` slower than CPU alone).
3. **Gaussian scheduling did not beat the strongest fixed baseline** (`Fixed_dGPU` `306.9 ms` vs `GaussianMeanVar` `308.2 ms` on v0.6 hardware).
4. **Periodic blind probing (`GaussianCPD`) regressed `-10.6%`** due to 19 unnecessary switches.
5. **154-param `TinyMLP` lost decisively to `GaussianMeanVar`** (`0.708` vs `0.002 ms` MAE, 7× slower).
6. **Out-of-core MatMul Bridge is `~103×` slower than GPU-resident PyTorch CUDA** at `25.26M` params (`1,902.9 ms` vs `18.55 ms`) — trading speed for `56.6×` lower GPU workspace.
7. **Persistent VRAM scratch pool gave only `1.05×`** on `1024³` pageable transfers (`27.11 → 25.72 ms`) because H2D/D2H bandwidth dominates over `cuMemAlloc`.
8. **Single-host memory caveat:** On this laptop, AMD Cezanne iGPU memory and `127.0.0.1` loopback TCP memory share host DRAM — they do **not** add independent physical RAM.
9. **Missing physical hardware validation:** No local AMD Instinct MI300X, Radeon ROCm userspace, or multi-node remote server benchmark yet.

---

## Frequently Asked Questions (FAQ)

### What is UGPU?
UGPU is an experimental C++17 universal GPU compute runtime, kernel IR emitter (PTX 7.0, OpenCL C, SPIR-V 1.0, HIP), hierarchical memory scheduler, and disaggregated memory fabric built to measure how close vendor-independent compute can get to CUDA and ROCm on consumer hardware.

### Is UGPU a CUDA or ROCm replacement?
**No.** UGPU still invokes vendor drivers (`libcuda.so.1` PTXAS JIT, Mesa RADV Vulkan, OpenCL). It is a research platform for portability, out-of-core VRAM orchestration, and honest benchmarking.

### How does UGPU run NVIDIA GPU kernels without `nvcc`?
UGPU dynamically loads `libcuda.so.1` via `dlopen` and emits valid **PTX 7.0** assembly directly from C++ (`src/ir_ptx.cpp`), compiling it at runtime using the driver's built-in `cuModuleLoadDataEx` JIT. Zero CUDA Toolkit installation is required.

### How close is UGPU to NVIDIA `cuBLAS` and PyTorch CUDA?
On an NVIDIA GeForce GTX 1650 (`sm_75`, FP32, TF32 off):
- `2048³` GEMM reaches **`62.1%` of `cuBLAS 12.6`** (`1,479.64` vs `2,382.45 GFLOP/s`).
- GPU-resident `803K`-param GPT training reaches **`54.8%` of PyTorch `2.14.1+cu126` Eager CUDA** (`19,888` vs `36,298 tok/s`).

### How does UGPU train a 25.26M-parameter model in under 10 MiB of GPU workspace?
UGPU's **Universal MatMul Bridge** (`v1.1-matmul-bridge`) keeps weights, gradients, and AdamW states in CPU RAM (or NVMe SSD) and streams only active tiles to the GPU for matrix multiplication. Peak tensor workspace is **`8.8 MiB`** (vs `498.1 MiB` PyTorch allocator peak), plus a separate **`+55 MiB`** CUDA driver context overhead.

### Which GPUs and backends does UGPU support?
- **Physically tested:** NVIDIA GeForce GTX 1650 (CUDA-PTX, OpenCL, Vulkan/SPIR-V), AMD Radeon Cezanne iGPU (Vulkan/SPIR-V via Mesa `RADV RENOIR`), AMD Ryzen 5 5600H CPU (AVX2+FMA+OpenMP).
- **Compilation verified only:** AMD Instinct MI300X (`gfx942`), MI250X (`gfx90a`), Radeon RDNA3 (`gfx1100`), Cezanne (`gfx90c`) via remote `clang-rocm-7.2.1`.

---

## Verified Hardware Platform

- **CPU:** AMD Ryzen 5 5600H (6C/12T, AVX2 + FMA + F16C, 16 MiB L3)
- **iGPU:** AMD Radeon Graphics (Cezanne / `RADV RENOIR`, Vulkan, 3,292 MiB shared RAM)
- **dGPU:** NVIDIA GeForce GTX 1650 (`sm_75`, TU117, 14 SMs, 4,096 MiB VRAM, Driver `595.112.13`, CUDA Driver `13.2`, OpenCL `3.0 CUDA`)
- **System RAM:** 5.6 GiB total (~1.4–2.1 GiB available during benchmarks)
- **NVMe SSD:** `MIPHI MP300G3` (`/dev/nvme0n1p2`, `ROTA=0`, measured `0.94 GB/s` read / `0.78 GB/s` write on 64 MiB probe)

---

## Quick Start: Build & Run on Linux

```sh
git clone https://github.com/ChamanPrakashKanth/UGPU.git
cd UGPU
make -j$(nproc)

# Core runtime & backend checks
./build/ugpu_bench cpu test
./build/ugpu_bench opencl test
./build/ugpu_bench cuda-ptx test
./build/ugpu_bench cuda-ptx-128 bench 0 2048 16777216 9

# Memory scheduler, heterogeneous & Gaussian controller benchmarks
./build/ugpu_sched_bench all cuda-ptx
./build/ugpu_hetero_bench 1024 8388608 5
./build/ugpu_v05_bench
./build/ugpu_v06_bench

# Remote AMD ROCm static ISA sweep
python3 tools/amd_isa_autotuner.py
```

CMake (`>= 3.18`) is also provided via `CMakeLists.txt`.

---

## Branches & Version History

| Branch | Focus |
|---|---|
| `main` | Public v0.7 baseline, architecture docs, ROCm static ISA sweep, archives |
| `v0.8-ai-engine` | `ProbController` bug fixes (`BUG-1`/`BUG-2`) + verified GTX 1650 MLP training |
| `v0.9-transformer` | 803K-parameter GPT-style decoder-only Transformer training |
| `v0.10-resident-engine` | Persistent VRAM weights + scratch pool (`9,000 → 0` allocs) |
| `v0.11-gpu-resident` | 100% GPU-resident PTX 7.0 GPT training (`19,888 tok/s`, `99.995%` PCIe drop) |
| `v1.0-portability` | Backend contract + 3-silicon checkpoint migration (`CPU → AMD → NVIDIA`) |
| `v1.0-pytorch-integration` | `libugpu.so` C ABI, `torch.compile` backend, PyTorch `2.14.1+cu126` / `cuBLAS 12.6` parity |
| `v1.1-matmul-bridge` | Universal MatMul Bridge (`VRAM/RAM/NVMe`), `25.26M` params in `8.8 MiB` workspace |
| `v1.2-disaggregated-compute` | 5-tier Disaggregated Memory Fabric (`+RemoteTcp` POSIX socket server) & pooled bridge |

---

## Research Roadmap & Contributing

- **Pinned host staging + async layer prefetch** for `UniversalMatMulBridge` and `TCP_NODELAY` on `RemoteTcp`.
- **Vectorized `ld.global.v4.f32` / `st.global.v4.f32`** loads/stores in PTX GEMM to push past `62.1%` of `cuBLAS`.
- **Shared-memory tiled SPIR-V `matmul`** for AMD Cezanne (`RADV RENOIR`).
- **Physical AMD Instinct MI300X / Radeon ROCm** runtime validation (`src/hip_backend.cpp` vs `rocBLAS`).
- **True multi-node remote RAM** evaluation beyond localhost loopback.

Contributions and independent hardware benchmark logs (AMD ROCm, Intel Arc, Apple Silicon, or multi-node TCP) are welcome — please attach raw logs and exact hardware/driver details.

- **Experiment Log:** [`LPI.md`](LPI.md)
- **Architecture Notes:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Raw Data:** [`data/`](data/)
- **License:** No formal license file has been added yet (all rights reserved by default until a `LICENSE` is selected by the repository owner).
