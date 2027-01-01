# UGPU v0.7 — Experimental Universal GPU Compute & Adaptive Resource Orchestration

> **Status: Experimental Research Prototype** — Not a CUDA killer, ROCm replacement, or production runtime. UGPU exists to measure honestly how far a lightweight, hardware-agnostic C++17 runtime, IR code generator, hierarchical memory scheduler, and Gaussian resource controller can get on real consumer hardware — including documenting where it **fails**.

---

## Architecture

```mermaid
flowchart TD
    A["Workloads & Benchmarks (GEMM, Bias+ReLU, Reduction, VADD, OOC Streams)"] --> B["ugpu::Device API (RAII Buffers, Checks, Event Timing)"]
    B --> C["Hierarchical Memory Scheduler (Hot VRAM / Warm RAM / Cold NVMe)"]
    B --> D["Gaussian Resource Controller (Welford / EWMA / Empirical Quantiles)"]
    C --> E["ugpu::GemmConfig IR"]
    D --> E
    E --> F["NVIDIA PTX 7.0 Emitter (dlopen libcuda.so.1, no nvcc)"]
    E --> G["OpenCL C 1.2 Emitter (dlopen libOpenCL.so.1)"]
    E --> H["SPIR-V 1.0 Binary Emitter (dlopen libvulkan.so.1, no glslang)"]
    E --> I["AMD HIP Kernels & ISA Autotuner (clang-rocm-7.2.1 remote compile)"]
    E --> J["CPU Backend (Scalar / Row-Stream / AVX2+FMA+OpenMP)"]
    F --> K["NVIDIA GeForce GTX 1650 (sm_75, 4 GB)"]
    G --> K
    H --> L["AMD Cezanne iGPU (RADV RENOIR) + GTX 1650"]
    I --> M["ROCm Static ISA: gfx942 / gfx90a / gfx1100 / gfx90c"]
```

---

## Feature Verification Status (Independent Audit)

| Component | Status | Notes |
|---|---|---|
| C++17 `ugpu::Device` runtime & RAII buffers | **Physically tested** | Bounds/ownership checks, pinned host memory, event timing |
| NVIDIA PTX 7.0 backend (`dlopen libcuda.so.1`) | **Physically tested** | Zero `nvcc` dependency; still uses vendor PTXAS JIT for SASS |
| OpenCL C 1.2 backend (`dlopen libOpenCL.so.1`) | **Physically tested** | Verified on GTX 1650 (`OpenCL 3.0 CUDA`) |
| Pure C++ SPIR-V 1.0 + Vulkan backend | **Physically tested** | Verified on **both** AMD Cezanne (`RADV RENOIR`) & NVIDIA GTX 1650 |
| CPU AVX2+FMA+OpenMP backend | **Physically tested** | `106.07 GFLOP/s` at `384³`; OpenMP regresses on small memory-bound `ADD` |
| GPU–RAM–NVMe hierarchical memory scheduler | **Physically tested** | Dirty/clean eviction, pin protection, strict VRAM/RAM/disk caps |
| Gaussian Mean–Var controller (`60–70 ns`) | **Physically tested** | Matches best fixed dGPU within `0.4%`, `0.002 ms` MAE |
| 154-param C++ `TinyMLP` (`16→8→2`) | **Rejected (tested)** | 7× slower decisions, 354× higher MAE than `GaussianMeanVar` |
| Multi-device simultaneous GEMM/VADD splitting | **Rejected (tested)** | Loses to standalone GTX 1650 due to DDR4 contention & stragglers |
| Periodic blind probing (`GaussianCPD`) | **Rejected (tested)** | `-10.6%` regression from 19 unnecessary device switches |
| AMD HIP kernels (`vadd`, wave64/32 reduce, GEMM) | **Compilation verified** | Compiled live via `clang-rocm-7.2.1` (`gfx942/90a/1100/90c`) |
| AMD MFMA (`gfx942`/`gfx90a`) & WMMA (`gfx1100`) | **Compilation verified** | Confirmed `v_mfma_*` & `v_wmma_*` in raw `.s`; runtime **UNTESTED** |
| `dlopen("libamdhip64.so")` HIP runtime scaffold | **Experimental scaffold** | Present in `src/hip_backend.cpp`; no local ROCm userspace to run |
| cuBLAS / rocBLAS / hipBLASLt / oneMKL baselines | **Planned / unavailable** | Toolkits not installed on the test machine |
| True Vulkan rendering / LLM / training pipelines | **Planned** | Not implemented in v0.7 |

---

## Verified Hardware Platform

- **CPU**: AMD Ryzen 5 5600H (6C/12T, AVX2 + FMA + F16C, 16 MiB L3)
- **iGPU**: AMD Radeon Graphics (Cezanne / `RADV RENOIR`, Vulkan, 3292 MiB shared RAM)
- **dGPU**: NVIDIA GeForce GTX 1650 (`sm_75`, TU117, 14 SMs, 4096 MiB VRAM, Driver `595.112.13`, CUDA Driver `13.2`, OpenCL `3.0 CUDA`)
- **Host RAM**: 5.6 GiB total (~1.6–2.0 GiB available during benchmarks)
- **NVMe SSD**: `MIPHI MP300G3` (`/dev/nvme0n1p2`, `ROTA=0`, measured `0.94 GB/s` read / `0.78 GB/s` write on 64 MiB probe)

---

## Key Verified Results

### 1. NVIDIA GeForce GTX 1650 — PTX 7.0 vs OpenCL C 1.2 (raw logs in `data/`)

| Workload | UGPU v0.1 OpenCL (`16×16`) | v0.2 OpenCL (`BM64_BN64_BK32_TM4_TN4`) | v0.2 CUDA-PTX (`BM128_BN64_BK16_TM8_TN4`) |
|---|---:|---:|---:|
| **GEMM FP32 `1024³`** (kern) | `5.72 ms` (`375.15 GFLOP/s`) | `2.35 ms` (**`912.33 GFLOP/s`**) | `1.67 ms` (**`1,289.46 GFLOP/s`**) |
| **GEMM FP32 `2048³`** (kern) | — | `18.24 ms` (**`941.64 GFLOP/s`**) | `11.61 ms` (**`1,479.64 GFLOP/s`**) |
| **JIT compile time** | — | `425.70 ms` | **`65.21 ms`** |
| **`REDUCE_SUM_F32` (`n=16M`)** | — | `0.741 ms` (`90.53 GB/s`, smem tree) | **`0.430 ms` (`156.04 GB/s`, `shfl.sync`)** |
| **`ADD_F32` (`n=16M`, 192 MB)** | `1.143 ms` (`176.15 GB/s`) | `1.135 ms` (`177.44 GB/s`) | `1.148 ms` (`175.30 GB/s`) |
| **H2D / D2H (`64 MiB`)** | — | `5.05 / 5.05 GB/s` (pageable) | **`6.64 / 6.71 GB/s`** (pinned) |

### 2. Out-of-Core NVMe–RAM–VRAM Scaling Sweep (`data/sched_scale_cudaptx.txt`)

Strict hard budgets: **`128 MB` VRAM / `256 MB` RAM**, backed by real NVMe SSD (`.ugpu_spill/`, not `/tmp` `tmpfs`):

| Working Set | Wall (ms) | Effective Stream BW | Peak VRAM | Peak RAM | Prefetch Useful/Issued |
|---:|---:|---:|---:|---:|---:|
| `256 MB` | `272.65` | `0.98 GB/s` | `128 MB` | `256 MB` | `15 / 15` |
| `512 MB` | `592.15` | `0.91 GB/s` | `128 MB` | `256 MB` | `30 / 30` |
| `1024 MB` | `1,222.86` | `0.88 GB/s` | `128 MB` | `256 MB` | `60 / 60` |
| `2048 MB` | `3,288.55` | `0.65 GB/s` | `128 MB` | `256 MB` | `127 / 127` |
| **`4096 MB`** | `6,642.75` | **`0.65 GB/s`** | **`128 MB`** | **`256 MB`** | **`255 / 255`** |

Double-buffering (`depth=2`) on `16× 1024³` out-of-core GEMM (`24 MB` VRAM / `64 MB` RAM) improved throughput from `200.30 → 210.83 GFLOP/s` (`+5.3%`) and cut GPU wait time from **`137.75 ms → 32.66 ms` (`4.22×`)**.

### 3. Probabilistic Resource Controller & Tail Calibration (`data/v05_controller_bench.txt`, `data/v06_dynamic_bench.txt`)

Cost model: `J(a) = μ(a) + λσ(a) + αE(a) + βM(a) + γC(a) + δS(a)` with Welford/EWMA statistics and empirical quantile fallback.

- **Decision latency**: **`0.06–0.07 µs`** (`60–70 ns`) for `GaussianMeanVar`, **`0.0029%–0.0142%`** end-to-end overhead (vs `<10 µs` / `<0.5%` target).
- **Prediction accuracy (v0.5 held-out 48-op stream)**: `GaussianMeanVar` **`0.002 ms` MAE** vs `TinyNeural` (154 params) `0.708 ms` MAE and `0.42 µs` decision overhead.
- **500-sample tail calibration (`GEMM 512³`, kernel-only)**:
  - `GTX 1650` (`n=500`): `emp p95 = 0.361 ms`, `gauss p95 = 0.361 ms`; `emp p99 = 0.362 ms`, `gauss p99 = 0.363 ms` (tightly Gaussian).
  - `Ryzen 5 CPU` (`n=200`): `emp p99 = 4.826 ms` vs `gauss p99 = 4.183 ms` (`-0.643 ms`) and `logn p99 = 3.957 ms` (`-0.869 ms`) — heavy right tail proves empirical quantiles are required for CPU deadlines.

### 4. Remote AMD ROCm 7.2.1 Compilation & ISA Analysis (`data/rocm_v07_sweep.csv`)

Compiled live via Compiler Explorer (`clang-rocm-70201`, no local ROCm userspace installed; **compile-time ISA verification only — runtime execution UNTESTED**):

- **`gfx90c` (Cezanne iGPU) register spills eliminated**: `BM128_BN64_BK16_TM8_TN4_U1` (`64 VGPR`, **`3 spills`, `16 B` scratch**) → **`BM64_BN64_BK16_TM4_TN4_U1`** (**`49 VGPR`, `0 spills`, `0 B` scratch**, `256` FMAs).
- **CDNA3 packed FP32 discovery**: `clang-rocm-7.2.1` automatically lowered scalar FP32 FMAs on `gfx942` (MI300X) to **`v_pk_fma_f32`** (2× FP32 FMA/instruction; `512` FMAs in `256` packed instructions).
- **Verified native matrix instructions in raw `.s`**:
  - `gfx942` (MI300X): `v_mfma_f32_16x16x16_f16` (`6 VGPR`, `0 spills`, `MFMA=1`) and `v_mfma_f32_16x16x4_f32` (`6 VGPR`, `0 spills`, `MFMA=1`).
  - `gfx90a` (MI250X): `v_mfma_f32_16x16x16_f16` (`6 VGPR`, `0 spills`, `MFMA=1`).
  - `gfx1100` (RX 7900 XTX): `v_wmma_f32_16x16x16_f16_w32` (`25 VGPR`, `0 spills`, `WMMA=1`).

---

## Negative Results & Honest Limitations

We deliberately keep failed experiments documented in [`LPI.md`](LPI.md):

1. **Heterogeneous multi-device splitting lost to standalone GTX 1650**: On `1024³` GEMM (`e2e`), `NVIDIA dGPU only` (`4.61 ms`) beat `AMD iGPU + NVIDIA` (`8.31 ms`), `CPU + NVIDIA` (`10.07 ms`), and `CPU + iGPU + NVIDIA` (`12.69 ms`).
2. **Severe DDR4 bandwidth contention**: Running `CPU + AMD iGPU` concurrently dropped heterogeneous efficiency to **`64.97%`** on `1024³` GEMM (`32.57 ms`, slower than CPU alone at `30.91 ms`) and **`52.64%`** on `8M` Vector Add (`50.81 ms`, **1.83× slower** than CPU alone at `27.81 ms`).
3. **Gaussian scheduling did not beat the best fixed calibrated baseline** (`Fixed_dGPU` `306.9 ms` vs `GaussianMeanVar` `308.2 ms` in v0.6): on this hardware, dedicated DMA copy engines and short background kernels kept `dGPU` optimal across phases.
4. **Periodic blind probing (`GaussianCPD`) regressed `-10.6%`** (`339.5 ms`, 19 unnecessary switches).
5. **154-param `TinyMLP` underperformed `GaussianMeanVar`** (`0.708 ms` vs `0.002 ms` MAE, 7× higher decision latency).
6. **NVMe bandwidth caps sequential out-of-core throughput**: sustained streaming plateaus at `0.65 GB/s` past page-cache headroom regardless of prefetching.
7. **Missing runtime baselines**: no `cuBLAS`, `rocBLAS`, `hipBLASLt`, `oneMKL`, or physical MI300X runtime validation yet.

---

## Build & Run (Linux)

```sh
git clone https://github.com/ChamanPrakashKanth/UGPU.git
cd UGPU
make -j$(nproc)

./build/ugpu_bench cpu test
./build/ugpu_bench opencl test
./build/ugpu_bench cuda-ptx test
./build/ugpu_bench cuda-ptx-128 bench 0 2048 16777216 9
./build/ugpu_sched_bench all cuda-ptx
./build/ugpu_hetero_bench 1024 8388608 5
./build/ugpu_v05_bench
./build/ugpu_v06_bench
python3 tools/amd_isa_autotuner.py
```

CMake (`>= 3.18`) is also provided via `CMakeLists.txt`.

---

## Research Roadmap

- Physical AMD Instinct MI300X / Radeon ROCm runtime validation (`src/hip_backend.cpp` + `rocBLAS` comparison).
- `cuBLAS` / `nvcc` baseline comparisons on an environment with the full CUDA Toolkit.
- Vectorized `ld.global.v4.f32` / `st.global.v4.f32` loads/stores in PTX and OpenCL GEMM.
- Shared-memory tiled SPIR-V `matmul` kernel for AMD Cezanne iGPU (`RADV RENOIR`).
- Real Vulkan rendering frame-time benchmark (replacing deadline-tagged GEMM).

## Documentation & Logs

- [`LPI.md`](LPI.md) — Full experiment log (Iterations 001–014)
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Design notes & boundaries vs vendor runtimes
- [`data/`](data/) — Raw benchmark logs, autotune CSVs, and ROCm ISA reports
- `ugpu_v0.2.zip` – `ugpu_v0.7.zip` — Preserved versioned archives

## Contributing & License

Issues, PRs, and physical benchmark logs (especially on AMD Instinct / Radeon ROCm, Intel Arc, or systems with `cuBLAS`/`rocBLAS`) are welcome. Please keep raw logs and exact hardware/driver details attached to every benchmark claim.

No formal license file has been added yet (all rights reserved by default until a LICENSE is chosen by the repository owner).
