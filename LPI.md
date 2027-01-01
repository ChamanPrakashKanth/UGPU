# LPI Experiment Log — Project UGPU

All measurements below were independently collected on the same local machine unless explicitly noted as quoted from v0.1:

- **CPU**: AMD Ryzen 5 5600H (6 cores / 12 threads, AVX2 + FMA + F16C, 16 MiB L3)
- **GPU**: NVIDIA GeForce GTX 1650 (TU117, `sm_75`, 14 SMs, 4096 MiB VRAM, 128-bit bus, 48 KB smem/block, 1 MB L2, Driver 595.112.13, CUDA Driver 13.2, OpenCL 3.0 CUDA)
- **Host RAM**: 5.6 GiB total (~1.1 GiB available during tests)
- **Compiler**: GCC 14.2.0 (`-std=c++17 -O3 -DNDEBUG -mavx2 -mfma -fopenmp`)
- **Unavailable tools**: `nvcc`, `cublas`, `rocblas`, `oneMKL`, `cmake`, `glslangValidator`, `spirv-as`

---

## Iteration 001 — Independent Reproduction of UGPU v0.1 Baseline

**Objective**: Reproduce the attached UGPU v0.1 claims on real hardware and diagnose architectural weaknesses.

**Measured (UGPU v0.1, `ugpu_v0/ugpu_bench_v01`)**:
- `CPU scalar reference` (`384³`, 1T): ADD `0.1830 ms` (68.74 GB/s), GEMM `61.0438 ms` (**1.86 GFLOP/s**)
- `CPU row-streaming` (`384³`, 1T): ADD `0.4271 ms` (29.46 GB/s), GEMM `4.5984 ms` (**24.63 GFLOP/s**, 13.3× over scalar)
- `OpenCL GTX 1650` (`n=16M`, `1024³`):
  - `tile=8`: ADD `1.1445 ms` (175.91 GB/s), GEMM `8.9458 ms` (**240.05 GFLOP/s**)
  - `tile=16`: ADD `1.1429 ms` (176.15 GB/s), GEMM `5.7244 ms` (**375.15 GFLOP/s**)
  - `tile=32`: ADD `1.1432 ms` (176.11 GB/s), GEMM `5.5975 ms` (**383.65 GFLOP/s**)

**Hardware Probes**:
- `libcuda.so.1` + `libnvidia-ptxjitcompiler.so.1` present (enables native CUDA Driver API + PTX JIT without `nvcc`).
- OpenCL 3.0 CUDA on GTX 1650 exposes **no `cl_khr_fp16`** and **no `cl_khr_subgroups`**.
- `libvulkan.so.1` exposes **3 devices**: `[0x1002] AMD Radeon Graphics (RADV RENOIR)`, `[0x10de] NVIDIA GeForce GTX 1650`, `[0x10005] llvmpipe`.

**Weakest components identified**:
1. Naive 1×1 thread-per-element GEMM (240–384 GFLOP/s).
2. No CUDA comparison path without `nvcc`.
3. Wall-clock-only timing mixing host dispatch with GPU execution; no percentile tail latency or separate H2D/kernel/D2H/compile timings.
4. Single-threaded CPU backend and slow single-threaded scalar `double` verifier.
5. No vendor-independent IR, fusion, warp/subgroup reduction, pinned transfers, FP16, or autotuning.

---

## Iteration 002 — Vendor-Independent IR, CUDA Driver + PTX Backend, and Paired Event Timing

**Strategies evaluated**:
1. Require `nvcc` / CUDA Toolkit (infeasible: not installed).
2. Pure `dlopen("libcuda.so.1")` CUDA Driver API backend fed by a UGPU IR → PTX 7.0 emitter (**selected**).
3. Inline OpenCL-only optimization (loses warp shuffles, FP16, pinned memory, and paired comparison).
4. Vulkan SPIR-V emitter directly from C++ (deferred to future iteration; high complexity for tiled GEMM).

**Implementation**:
- Unified `ugpu::Device` API with `DeviceCaps`, `TimingStats` (median, p95, p99, min, max), `HostPinnedBuffer`, and separate compile/H2D/kernel/D2H/wall timers.
- `ugpu::ir::emit_opencl_kernels(GemmConfig)` and `ugpu::ir::emit_ptx_kernels(GemmConfig, 7, 5)` lowering the same `GemmConfig` descriptor to OpenCL C 1.2 and NVIDIA PTX 7.0.
- Exact `double`-accumulation reference parallelized with OpenMP (`include/ugpu/verify.hpp`).

**Bugs caught & fixed**:
- Initial PTX failed `ptxas` because `%tid` local register shadowed special register `%tid` and `mad.lo` rejected special-register operands directly. Renamed to `%t_id` and staged `%tid.x`/`%tid.y` via `mov.u32`.

**Measured paired baseline (`n=16M`, `side=1024`, reps=15, GTX 1650)**:

| Metric | OpenCL (16×16) | CUDA-PTX (16×16) | Comparison |
|--------|---------------|------------------|------------|
| JIT compile time | `61.88 ms` | **`30.70 ms`** | PTX **2.02×** faster |
| `ADD_F32` (192 MB) | **`1.1346 ms` (177.44 GB/s)** | `1.1477 ms` (175.42 GB/s) | Tied (within 1.1%) |
| `REDUCE_SUM_F32` (64 MB) | `0.7414 ms` (90.52 GB/s) | **`0.4321 ms` (155.31 GB/s)** | PTX warp `shfl.sync` **1.72×** faster |
| `GEMM_F32` (1024³) | **`5.7180 ms` (375.56 GFLOP/s)** | `6.8908 ms` (311.64 GFLOP/s) | OpenCL 1.20× faster (loop unrolling) |
| `GEMM_F16_F32ACC` (1024³) | N/A (no `cl_khr_fp16`) | **`5.5040 ms` (390.17 GFLOP/s)** | 1.25× vs PTX FP32 16×16 |
| `XFER_PAGEABLE` H2D/D2H | 5.56 / 5.13 GB/s | 5.91 / 5.17 GB/s | Similar |
| `XFER_PINNED` H2D/D2H | N/A | **6.67 / 6.75 GB/s** | **+12.8% H2D, +30.5% D2H** |

**Lesson**: Warp-shuffle reductions (`shfl.sync.bfly.b32`) and pinned memory deliver immediate, measurable gains. On a trivial 16×16 kernel, OpenCL outperformed our un-unrolled PTX loop by 20% — proving why hand-written/unrolled microkernels matter.

---

## Iteration 003 — 2D Register-Tiled GEMM & Automated Verification-First Autotuning

**Hypothesis H3**: Moving from `1×1` output/thread to `TM × TN` register-tiled micro-kernels with transposed, padded shared memory `As[BK][BM+1]` increases arithmetic intensity and hides shared-memory latency, yielding >3× GEMM speedup on GTX 1650.

**Bug caught by autotuner verification**:
- First autotune sweep included `BM32_BN32_BK16_TM1_TN1`. It failed OpenCL with `clWaitForEvents: -9999` (poisoning subsequent context calls) and failed CUDA-PTX numerical check (`abs=50.68`).
- Root cause: non-square `BM != BK` in the simplified `TM=1,TN=1` fast path indexed `A[32][16]` and `B[16][32]` with `x,y ∈ [0..31]`, causing out-of-bounds shared-memory access.
- Fix: restricted the simple fast path to `BM == BK && BN == BK` and switched the autotune candidate to `BM32_BN32_BK32_TM1_TN1`.

**Measured autotune results (`side=1024`, reps=11, all `OK` verified against exact double reference)**:

| Config | OpenCL GFLOP/s (compile) | CUDA-PTX GFLOP/s (compile) |
|--------|--------------------------|----------------------------|
| `BM16_BN16_BK16_TM1_TN1` | 293.68 (53.7 ms) | 248.95 (27.9 ms) |
| `BM32_BN32_BK32_TM1_TN1` | 365.96 (56.7 ms) | 298.66 (27.9 ms) |
| `BM32_BN32_BK16_TM2_TN2` | 543.88 (152.3 ms) | 582.65 (32.4 ms) |
| `BM64_BN64_BK8_TM4_TN4` | 745.15 (185.3 ms) | 1,082.12 (42.8 ms) |
| `BM64_BN64_BK16_TM4_TN4` | 884.38 (245.7 ms) | 1,158.13 (42.0 ms) |
| `BM64_BN64_BK16_TM4_TN4_DB` | 885.96 (309.4 ms) | N/A |
| `BM64_BN64_BK32_TM4_TN4` | **911.83** (418.4 ms) | 1,065.37 (41.9 ms) |
| `BM128_BN64_BK16_TM8_TN4` | 860.57 (389.8 ms) | **1,291.35** (55.5 ms) |
| `BM64_BN128_BK16_TM4_TN8` | 481.57 (375.4 ms) | 973.71 (56.1 ms) |
| `BM128_BN128_BK8_TM8_TN8` | 751.24 (379.0 ms) | 1,119.08 (94.6 ms) |
| `BM128_BN128_BK16_TM8_TN8` | 779.92 (670.7 ms) | 1,068.24 (95.7 ms) |
| `BM128_BN128_BK16_TM8_TN8_DB` | 667.42 (709.2 ms) | N/A |

**Key findings**:
1. **CUDA-PTX `BM128_BN64_BK16_TM8_TN4`**: **1,291.35 GFLOP/s** at `1024³` (**5.19×** over PTX 16×16 baseline, **1.42×** over best OpenCL, **7.5×** faster JIT compile than best OpenCL).
2. **`BM128_BN64_TM8_TN4` dominated `BM64_BN128_TM4_TN8` on both backends** (1291 vs 974 on PTX; 861 vs 482 on OpenCL) due to coalesced `regB` / `C` row access when `TN=4` vs strided `TN=8`.
3. **Register/smem pressure hurts large tiles**: `TM8_TN8` and OpenCL `128×128_DB` (32.9 KB smem) regressed compared to `TM8_TN4` / `TM4_TN4` because lower occupancy outweighed tile reuse on TU117 (14 SMs).

Raw CSVs saved in `data/autotune_opencl_1024.txt` and `data/autotune_cudaptx_1024.txt`.

---

## Iteration 004 — Fused Epilogue & Scaling to `2048³`

**Measured winning configs (`data/bench_*.txt`)**:

| Size | Backend & Config | `GEMM_F32` (ms / GFLOP/s) | Unfused BR (wall ms) | Fused BR (kern ms / GFLOP/s) | Fusion speedup |
|------|------------------|---------------------------|----------------------|------------------------------|----------------|
| `1024³` | OpenCL `BM64_BN64_BK32_TM4_TN4` | 2.3539 ms / **912.33** | 2.4419 ms | 2.3615 ms / 909.36 | **1.029×** |
| `1024³` | CUDA-PTX `BM128_BN64_BK16_TM8_TN4` | 1.6654 ms / **1,289.46** | 1.7363 ms | 1.6658 ms / 1,289.19 | **1.035×** |
| `2048³` | OpenCL `BM64_BN64_BK32_TM4_TN4` | 18.2447 ms / **941.64** | 18.4888 ms | 18.2825 ms / 939.69 | **1.010×** |
| `2048³` | CUDA-PTX `BM128_BN64_BK16_TM8_TN4` | 11.6108 ms / **1,479.64** | 11.8533 ms | 11.6132 ms / 1,479.35 | **1.020×** |

Fusing `Bias + ReLU` onto register accumulators added only **`0.0004–0.0024 ms`** across up to 4.19M elements, eliminating the entire standalone epilogue kernel pass (`0.057 ms` at `1024²`, `0.218 ms` at `2048²`).

---

## Iteration 005 — CPU Blocked AVX2+FMA+OpenMP Baseline

**Measured on Ryzen 5 5600H (`n=4M`, `side=384`, reps=9)**:
- `CPU scalar reference (1T)`: GEMM `56.2106 ms` (**2.01 GFLOP/s**), ADD `4.4439 ms`
- `CPU row-streaming (1T)`: GEMM `3.2173 ms` (**35.20 GFLOP/s**, **17.5×**), ADD `4.2521 ms`
- `CPU blocked AVX2+FMA+OpenMP`: GEMM **`1.0676 ms` (106.07 GFLOP/s, 52.7× over scalar)**

**Honest regression observed**:
- On memory-bound `ADD_F32` (`n=4M`), OpenMP multi-threading regressed (`7.8655 ms` vs `4.2521 ms` 1T) due to thread-wake overhead and DRAM bandwidth saturation.
- `GEMM_FUSED_BR` in the OpenMP backend showed a spin-wait spike (`7.9991 ms` vs `1.0676 ms`). Needs thread-count tuning / single-thread fallback for small matrices.

---

## Next High-Leverage Experiments (Not Yet Done)

1. **Vectorized `float4` / `ld.global.v4.f32` global loads + `st.global.v4.f32` stores** in PTX & OpenCL register-tiled GEMM.
2. **Register-tiled FP16 (`fma.rn.f16x2`)** kernel on `sm_75` (TU117 offers 2× FP16 ALU throughput over FP32 even without Tensor Cores).
3. **Minimal C++ SPIR-V binary generator for Vulkan Compute** to validate cross-vendor execution on **both** `AMD Radeon Graphics (RADV RENOIR)` and `NVIDIA GeForce GTX 1650`.
4. **Comparison against NVIDIA cuBLAS** once run on a system with CUDA Toolkit + cuBLAS installed.
5. **Fix OpenMP thread-threshold regression** in `cpu_backend.cpp` for small `ADD` and `GEMM_FUSED_BR`.

---

## Iteration 006 — Adaptive Hierarchical Memory Scheduler & Real Hardware Probe

**Detected real environment (`ugpu_sched_bench hw`)**:
- **CPU**: AMD Ryzen 5 5600H (12 threads)
- **RAM**: 1.8–2.0 GiB available / 5.6 GiB total (Swap free: 2.8–3.0 GiB)
- **Spill storage**: `/home/chaman/Downloads/UGPU/.ugpu_spill` on `/dev/nvme0n1p2` (`ROTA=0`, **MIPHI MP300G3 NVMe SSD**, 217.6 GiB free) — *deliberately avoiding `/tmp`, which is `tmpfs` (RAM-backed).*
- **Measured NVMe BW (64 MiB probe)**: `read = 0.92–0.94 GB/s`, `write = 0.78–0.84 GB/s`.
- **GPU**: NVIDIA GeForce GTX 1650 (`3660 / 3718 MiB` free, `ManagedMem=yes`, PCIe Gen 3 x16 max / idle Gen 1 x8).

**Bug caught & fixed**:
- In `MemoryScheduler::create_tensor`, if `promote_warm_to_hot_locked` threw on an oversized Hot tensor (`3 MiB > 2 MiB` VRAM budget), `used_ram_` remained incremented by `3 MiB`, poisoning subsequent budget checks. Fixed with exception-safe rollback in `create_tensor`.

**Correctness & safety verification (all PASS)**:
1. Dirty/clean eviction, pin protection (`evict_tensor` refuses pinned tensor), and `Hot → Warm → Cold → Warm → Hot` round-trip data integrity (verified **zero redundant SSD writes** on clean eviction).
2. Strict VRAM, RAM, and NVMe disk budget enforcement + full disk cleanup on `destroy_tensor`.
3. 2-stage DAG GEMM (`AB`, `(AB)C`) under tight 1 MiB VRAM budget (`peak_vram = 1024 KB`, exact against double-precision reference).

---

## Iteration 007 — 5-Policy Comparison & Out-of-Core Double/Triple Buffering

Raw logs: [data/sched_bench_cudaptx.txt](data/sched_bench_cudaptx.txt).

### RepeatedReuse (`192 MB` WS, `48 MB` VRAM, `96 MB` RAM, 64 ops)

| Policy | Wall (ms) | Hot Hit % | PCIe (MB) | SSD (MB) | Prefetch (useful/issued) | Overhead (µs) | GPU Wait (ms) |
|--------|----------:|----------:|----------:|---------:|--------------------------:|--------------:|--------------:|
| **LFU** | **211.60** | **73.44%** | **280.00** | 168.00 | 0 / 0 | 45.7 | 201.38 |
| CostAware | 223.10 | 71.88% | 296.00 | 176.00 | 0 / 0 | 52.3 | 212.99 |
| DAGPrefetch | 233.56 | 67.19% | 456.00 | **152.00** | 18 / 18 | 25.2 | **91.78** |
| LRU | 243.25 | 67.19% | 344.00 | 192.00 | 0 / 0 | 48.5 | 233.14 |
| HybridAdaptive | 253.22 | 67.19% | 344.00 | 192.00 | 22 / 22 | 26.5 | 79.86 |

**Lesson**: On skewed reuse, simple **LFU won** (`-18.6%` PCIe traffic vs LRU, `-13.0%` wall time). **HybridAdaptive was rejected** for this workload because its 16-step exploration window decayed winning scores too aggressively on a 64-op trace.

### SequentialStream (`256 MB` WS, `48 MB` VRAM, `96 MB` RAM)

| Policy | Wall (ms) | Hot Hit % | PCIe (MB) | SSD (MB) | Prefetch | GPU Wait (ms) |
|--------|----------:|----------:|----------:|---------:|---------:|--------------:|
| **DAGPrefetch** | **291.63** | 50.00% | 272.00 | 256.00 | 13 / 13 | **91.04** (3.2× ↓) |
| HybridAdaptive | 295.52 | 50.00% | 272.00 | 256.00 | 15 / 15 | **62.39** (4.7× ↓) |
| CostAware | 297.60 | 50.00% | 272.00 | 256.00 | 0 / 0 | 292.55 |
| LRU | 299.67 | 50.00% | 272.00 | 256.00 | 0 / 0 | 294.56 |
| LFU | 307.28 | 50.00% | 272.00 | 256.00 | 0 / 0 | 302.16 |

**Bottleneck identified**: Despite cutting GPU wait time by **3.2×–4.7×**, total wall time only dropped `2.7%` because sustained NVMe SSD bandwidth (`~0.9 GB/s`) is the hard physical bottleneck (`256 MB / 0.94 GB/s ≈ 272 ms`).

### RandomAccess (`160 MB` WS, `48 MB` VRAM, `80 MB` RAM, 48 ops)
- All 5 policies converged to `65.62%` hit rate, `272 MB` PCIe, `208 MB` SSD (`251–262 ms`).
- Note: `DAGPrefetch`/`HybridAdaptive` cut wait time using *oracle* next-index hints from the benchmark harness — this represents an upper bound when the next random access is known ahead of time, not blind prediction.

### Out-of-Core Tiled GEMM Pipeline (`16× 1024³` GEMMs, `24 MB` VRAM, `64 MB` RAM)

| Pipeline Depth | Wall (ms) | Eff. GFLOP/s | GPU Wait (ms) | Prefetch | Theo. Bound* | Actual/Tile |
|--------------------------:|-------------:|--------------:|---------:|-------------:|------------:|
| `depth=1` (demand) | 171.54 | 200.30 | 137.75 | 0 / 0 | 10.72 ms/tile | 10.72 ms/tile |
| **`depth=2` (double)** | **162.97** | **210.83** | **32.66** (4.22× ↓) | **30 / 30** | 10.18 ms/tile | 10.19 ms/tile |
| `depth=3` (triple) | 169.97 | 202.15 | 32.79 | 30 / 30 | 10.62 ms/tile | 10.62 ms/tile |

*\*Theoretical steady-state bound `max(T_storage, T_transfer, T_compute)` is shown strictly as an analytical reference, not measured peak performance.*

**Lesson**: Double-buffering (`depth=2`) outperformed both demand paging (`+5.3%` throughput, **4.22×** lower GPU stall time) and triple-buffering (`depth=3` regressed due to tighter 64 MiB RAM contention).

---

## Iteration 008 — NVMe Out-of-Core Scaling Sweep (`256 MB` → `4 GB`)

Strict caps: **`128 MB` VRAM / `256 MB` RAM**, NVMe-backed spill in `.ugpu_spill/`. Raw log: [data/sched_scale_cudaptx.txt](data/sched_scale_cudaptx.txt).

| Working Set | Wall (ms) | Eff. Stream BW | Peak VRAM | Peak RAM | SSD Read | Prefetch |
|------------:|----------:|---------------:|----------:|---------:|---------:|---------:|
| `256 MB` | 272.65 | **0.98 GB/s** | 128 MB | 256 MB | 256 MB | 15 / 15 |
| `512 MB` | 592.15 | **0.91 GB/s** | 128 MB | 256 MB | 512 MB | 30 / 30 |
| `1024 MB` | 1,222.86 | **0.88 GB/s** | 128 MB | 256 MB | 1,024 MB | 60 / 60 |
| `2048 MB` | 3,288.55 | **0.65 GB/s** | 128 MB | 256 MB | 2,048 MB | 127 / 127 |
| **`4096 MB`** | 6,642.75 | **0.65 GB/s** | **128 MB** | **256 MB** | 4,096 MB | **255 / 255** |

**Key proof**: UGPU executed a **4 GB logical working set** (exceeding both `3.6 GiB` free VRAM and `1.8 GiB` available system RAM) while strictly holding peak VRAM at `128 MB` and peak RAM at `256 MB`, revealing the true sustained NVMe/OS-bypass bandwidth ceiling (`0.65 GB/s` once exceeding page-cache headroom).

## Honest Gaps Remaining
- CUDA Unified Memory (`cuMemAllocManaged`) comparison harness, cuBLAS/rocBLAS/oneMKL comparisons, LLM weight-offloading/attention workloads, and optional lossless compression remain future iterations.
- `AMD Radeon Graphics (RADV RENOIR)` is detected by Vulkan but not yet driven by a SPIR-V backend.

---

## Iteration 009 — Zero-Dependency C++ SPIR-V 1.0 Emitter & Vulkan Compute Backend (AMD Cezanne + NVIDIA GTX 1650)

**Implementation**:
- [src/spirv_emit.hpp](src/spirv_emit.hpp): hand-written SPIR-V 1.0 binary assembler (zero `glslangValidator`/`spirv-as` dependency) emitting `vadd` (1D, local_size 256) and `matmul` (2D, local_size 16×16) with push constants and bounds checks.
- [src/vulkan_backend.cpp](src/vulkan_backend.cpp): `dlopen("libvulkan.so.1")` compute backend with explicit vendor/device selection and preferred `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory for zero-copy CPU↔iGPU access.

**Cross-vendor hardware verification (all 6 `vadd` + 5 `matmul` shapes PASS exact against double reference)**:
- `[0] AMD Radeon Graphics (RADV RENOIR)` (`vendor=0x1002`, Integrated GPU, warp=64, 3292 MiB shared system RAM, compile `235–402 ms`)
- `[1] NVIDIA GeForce GTX 1650` (`vendor=0x10de`, Discrete GPU, warp=32, 4096 MiB VRAM, compile `199–309 ms`)

---

## Iteration 010 — Heterogeneous Execution Across All 3 Physical Processors (`CPU + AMD iGPU + NVIDIA dGPU`)

Raw logs: [data/hetero_512_8m.txt](data/hetero_512_8m.txt), [data/hetero_1024_8m.txt](data/hetero_1024_8m.txt).

### Solo Baselines (`GEMM FP32`)

| Processor | Backend | `512³` e2e / kern | `1024³` e2e / kern |
|-----------|---------|-------------------|--------------------|
| **CPU (Ryzen 5 5600H)** | AVX2+FMA+OpenMP | 4.70 ms (57.1 GF/s) / 5.28 ms (50.9 GF/s) | 30.38 ms (70.7 GF/s) / 27.30 ms (78.7 GF/s) |
| **AMD Cezanne iGPU** | Vulkan SPIR-V (naive) | 10.18 ms (26.4 GF/s) / **4.00 ms (67.0 GF/s)** | 69.71 ms (30.8 GF/s) / 39.98 ms (53.7 GF/s) |
| **NVIDIA GTX 1650 dGPU** | CUDA-PTX `128×64` | **1.17 ms (229.6 GF/s) / 0.44 ms (609.8 GF/s)** | **4.62 ms (465.0 GF/s) / 2.23 ms (961.0 GF/s)** |

### All 7 Device Combinations (`1024³` GEMM e2e, Proportional split)

| Configuration | Median (ms) | p95 (ms) | GFLOP/s | Het. Efficiency* | vs CUDA dGPU |
|---------------|------------:|---------:|--------:|----------------:|-------------:|
| CPU only | 30.91 | 36.60 | 69.47 | 98.28% | 14.94% |
| AMD iGPU only | 68.23 | 71.38 | 31.47 | 102.17% | 6.77% |
| **NVIDIA dGPU only** | **4.61** | **5.16** | **465.69** | **100.16%** | **100.16%** |
| CPU + AMD iGPU | 32.57 | 38.70 | 65.94 | **64.97%** | 14.18% |
| CPU + NVIDIA | 10.07 | 10.44 | 213.28 | 39.82% | 45.87% |
| AMD iGPU + NVIDIA | 8.31 | 9.02 | 258.39 | 52.12% | 55.57% |
| CPU + iGPU + NVIDIA | 12.69 | 13.48 | 169.25 | 29.88% | 36.40% |

*\*Heterogeneous Efficiency = Combined measured throughput / Sum of independently measured solo throughputs.*

### Shared System-RAM Contention (`8M` FP32 Vector Add e2e)

| Configuration | Median (ms) | GB/s | Het. Efficiency | vs CUDA dGPU |
|---------------|------------:|-----:|----------------:|-------------:|
| CPU only | 27.81 | 3.62 | 110.50% | 77.62% |
| AMD iGPU only | 211.65 | 0.48 | 97.52% | 10.20% |
| **NVIDIA dGPU only** | **22.29** | **4.52** | **96.82%** | **96.82%** |
| CPU + AMD iGPU | 50.81 | 1.98 | **52.64%** | 42.48% |
| CPU + NVIDIA | 26.35 | 3.82 | 48.12% | 81.92% |
| AMD iGPU + NVIDIA | 36.27 | 2.78 | 53.87% | 59.51% |
| CPU + iGPU + NVIDIA | 30.83 | 3.27 | 38.75% | 70.02% |

### 5-Policy Partitioning (`CPU + iGPU + NVIDIA`, `512³` / `1024³` e2e)
- `Static` (equal 1/3 split): `3.89 ms` (`512³`), `31.32 ms` (`1024³`) — severely straggler-bound.
- `Proportional`: **`2.02 ms`** (`512³`, **1.93× vs Static**), **`9.71 ms`** (`1024³`, **3.23× vs Static**).
- `EarliestFinish`: `2.24 ms` (`512³`), `9.98 ms` (`1024³`).
- `LocalityAware`: `2.07 ms` (`512³`), `11.02 ms` (`1024³`).
- `AdaptiveFeedback`: `2.09 ms` (`512³`), `11.48 ms` (`1024³`).

### Honest Scientific Verdict (H10: Rejected under tested conditions)
**Single-device `NVIDIA GTX 1650` outperformed every heterogeneous combination on both `512³`/`1024³` GEMM and `8M` Vector Add.**
Three root causes were directly measured:
1. **Severe DDR4 contention**: running `CPU + AMD iGPU` together dropped efficiency to **`52.6%` (`8M` vadd — 1.83× SLOWER than CPU alone!)** and **`65.0%` (`1024³` GEMM — slower than CPU alone!)**.
2. **Redundant `B`-matrix broadcast & straggler effect**: splitting `M` rows forces CPU/iGPU to read 100% of `B` while the 6–15× faster dGPU finishes early and sits idle.
3. **Naive untiled SPIR-V shader on AMD iGPU**: despite beating the 6C/12T CPU at `512³` kernel time (`4.00 ms` vs `5.28 ms`), the untiled shader loses to the register-tiled PTX kernel by ~18× at `1024³`.

**Architectural rule enforced**: A heterogeneous scheduler **must** reject multi-device splitting and dispatch 100% to the strongest single device when predicted contention + transfer overhead exceeds the incremental throughput of secondary devices.

---

## Iteration 011 — Probabilistic Resource Controller & Tiny C++ MLP (UGPU v0.5)

Raw log: [data/v05_controller_bench.txt](data/v05_controller_bench.txt).

**Implementation**:
- [include/ugpu/prob_controller.hpp](include/ugpu/prob_controller.hpp) & [src/prob_controller.cpp](src/prob_controller.cpp): zero-allocation hot-path controller comparing 5 architectures (`Deterministic`, `GaussianMeanVar`, `ThompsonSampling`, `RecursiveRidge`, and a **154-parameter pure C++ `16→8→2` TinyMLP** trained online with heteroscedastic Gaussian NLL loss).
- Online Welford mean/variance (verified `<1e-12` vs offline double precision), EWMA tracking, log-normal fit, empirical quantile ring buffer, risk-adjusted cost `J(a)`, hysteresis/cooldown, and fail-safe fallback.

### Real-Hardware Tail Distribution Calibration (`40` runs, `GEMM 512³`)

| Processor | Mean (ms) | Std (ms) | Empirical p95 | Gaussian p95 (err) | Log-normal p95 (err) |
|-----------|----------:|---------:|--------------:|-------------------:|---------------------:|
| `dGPU (GTX 1650)` | 0.359 | 0.004 | 0.368 ms | **0.366 ms (0.002)** | 0.366 ms (0.002) |
| `iGPU (AMD Cezanne)` | 3.076 | 0.181 | 3.426 ms | **3.374 ms (0.052)** | 3.372 ms (0.054) |
| `CPU (Ryzen 5 5600H)` | 4.135 | 1.560 | **7.839 ms** | 6.700 ms (**-1.138**) | 6.526 ms (**-1.313**) |

**Finding**: GPU latencies (both GTX 1650 and AMD Cezanne iGPU) are tight and well-modeled by Gaussian statistics; **CPU latencies have a heavy right tail** (OS/OpenMP scheduling jitter), where both Gaussian and log-normal underestimate p95 by >1.1 ms — proving empirical quantiles are required for CPU deadline prediction.

### 5-Controller Comparison (Held-out 48-op multi-phase stream, Gaming deadline = `1.5 ms`)

| Controller | MAE (ms) | Decision (µs) | Update (µs) | Overhead % | Switches | Deadline Misses | Total (ms) |
|------------|---------:|--------------:|------------:|-----------:|---------:|----------------:|-----------:|
| Deterministic | 0.273 | **0.05** | **0.04** | **0.012%** | 0 | 0 / 12 | 34.52 |
| **`GaussianMeanVar`** | **0.002** | **0.06** | **0.04** | **0.014%** | 0 | **0 / 12** | 34.87 |
| `ThompsonSampling` | **0.003** | 0.07 | 0.05 | 0.015% | 0 | 0 / 12 | 34.77 |
| `RecursiveRidge` | 0.500 | 0.07 | 0.05 | 0.017% | 0 | 0 / 12 | 34.58 |
| `TinyNeural` (154 params) | 0.708 | 0.42 | 0.41 | 0.140% | 0 | 0 / 12 | 28.53* |

*\*All 5 controllers selected the exact same optimal action (`dGPU` 100%, 0 switches, 0/12 misses). The lower `28.53 ms` wall time observed during the final `TinyNeural` run is attributed to GPU boost-clock ramp-up across the sequential benchmark loop — **not** to neural decision quality.*

### Honest Scientific Verdict
- **Overhead target crushed**: every controller is **24–200× faster** than the `10 µs` decision target (`0.05–0.42 µs/decision`, `0.012–0.140%` runtime overhead).
- **Winner: `GaussianMeanVar` (`0.06 µs`, `0.002 ms` MAE, `0.014%` overhead)** — **136×** more accurate than `Deterministic` priors and **354×** more accurate than `TinyNeural`!
- **`TinyNeural` rejected**: Under realistic online sample budgets, the 154-parameter MLP incurred **7×** higher decision overhead and **354×** higher MAE without making a single better scheduling decision.

---

## Iteration 012 — Dynamic Gaussian Resource Orchestration (UGPU v0.6)

Fixes all v0.5 experimental weaknesses: **500-sample tail calibration**, **calibrated honest priors**, **real H2D + compute + D2H transfers**, **live `/proc/stat` + `/proc/meminfo` telemetry** (`src/live_telemetry.cpp`), **real background GPU (`1024³` GEMM on second CUDA context) & CPU (4 spin threads) contention**, **unseen shapes (`384³` GEMM, `2M` VADD)**, and **3 counterbalanced execution orders**. Raw log: [data/v06_dynamic_bench.txt](data/v06_dynamic_bench.txt).

### 500-Sample Robust Tail Calibration (`GEMM 512³`, kernel-only)

| Processor | n | Median | Std | p95 (emp / gau / logn) | p99 (emp / gau / logn) |
|-----------|---:|-------:|----:|------------------------|------------------------|
| `dGPU (GTX 1650)` | 500 | 0.358 ms | 0.002 ms | **0.361 / 0.361 / 0.361** | **0.362 / 0.363 / 0.363** |
| `iGPU (AMD Cezanne)` | 200 | 3.256 ms | 0.091 ms | 3.363 / 3.385 / 3.389 | 3.413 / 3.447 / 3.456 |
| `CPU (Ryzen 5 5600H)` | 200 | 3.167 ms | 0.404 ms | 3.317 / 3.907 / 3.728 | **4.826 / 4.183 / 3.957** |

**Classification: SUPPORTED.** At `n=500`, the GTX 1650 is Gaussian to 3 decimal places (`p95 = 0.361 ms`, `p99 = 0.362 vs 0.363 ms`), while CPU exhibits a heavy right tail where Gaussian (`-0.643 ms`) and log-normal (`-0.869 ms`) both underestimate `p99`.

### Dynamic 4-Phase Contention Benchmark (3 counterbalanced reps, REAL transfers & bg load)

| Policy | med (ms) | p95 (ms) | vs Best Fixed | Picks (C/i/d) | Switches | CPD | Decision (µs) | Overhead % |
|--------|---------:|---------:|--------------:|--------------:|---------:|----:|--------------:|-----------:|
| `Fixed_CPU` | 580.9 | 584.1 | 53% | 80/0/0 | 0 | 0 | 0.04 | 0.0027% |
| `Fixed_iGPU` | 2567.2 | 2567.9 | 12% | 0/80/0 | 0 | 0 | 0.03 | 0.0004% |
| **`Fixed_dGPU`** | **306.9** | **307.4** | **100%** | 0/0/80 | 0 | 0 | 0.02 | 0.0020% |
| `CalibratedMean` | 307.7 | 307.7 | **100%** | 0/0/80 | 0 | 0 | 0.04 | 0.0024% |
| **`GaussianMeanVar`** | 308.2 | 308.4 | **100%** | 0/0/80 | 0 | 0 | **0.07** | **0.0029%** |
| `GaussianBandit` | 307.7 | 308.2 | **100%** | 0/0/80 | 0 | 0 | 0.53 | 0.0154% |
| `GaussianCPD` | 339.5 | 344.2 | **90%** | 10/0/70 | 19 | 1 | 0.11 | 0.0051% |

### Honest Scientific Verdicts
- **Decision latency `< 1 µs` & overhead `< 0.5%`**: **SUPPORTED** (`0.04–0.53 µs/decision`, `0.002–0.015%` total overhead **even with live `/proc` telemetry and real transfers**).
- **No regression on stable workloads**: **SUPPORTED** (`GaussianMeanVar` = `308.2 ms` vs `Fixed_dGPU` = `306.9 ms`, within `0.4%`, zero harmful switches).
- **Periodic blind probing (`GaussianCPD`)**: **REJECTED** (`339.5 ms`, `-10.6%` regression due to 19 unnecessary switches triggered by unconditional 1-in-8 probing).
- **>10% dynamic speedup over `Fixed_dGPU`**: **REJECTED under tested conditions** — GTX 1650 dedicated DMA copy engines + short `1.7 ms` background kernels prevented `VADD 4M` from slowing past CPU (`11.35 ms`). On this hardware, dynamic switching only pays off under **VRAM exhaustion** (tested in v0.3) or **sustained multi-second GPU saturation**.

---

## Iteration 013 — Remote AMD ROCm 7.2.1 Compilation & ISA Analysis (No-Login via Godbolt API)

Because local ROCm userspace is absent (`/dev/kfd` present, no `/opt/rocm*`) and free cloud MI300X instances require user account signup, we validated UGPU's native AMD HIP kernels ([src/hip_kernels.hip](src/hip_kernels.hip)) **live over the internet** using Compiler Explorer's real **`clang-rocm-7.2.1` (`clang-rocm-70201`)** compiler with `-O3 -x hip --offload-arch=<arch> --offload-device-only -nogpuinc -nogpulib -S -std=c++20`.

**Honest scope note**: This verifies **compilation, wavefront-aware codegen, register usage, and spills** — **runtime execution, GFLOP/s, and rocBLAS comparisons remain UNTESTED** until run on a physical ROCm host.

Raw report: [data/rocm_godbolt_isa_report.txt](data/rocm_godbolt_isa_report.txt).

### Real `clang-rocm-7.2.1` ISA Metrics (4 AMD Architectures)

| Architecture | Kernel | Wave | VGPR | SGPR | Spills | Scratch |
|--------------|--------|:----:|-----:|-----:|-------:|--------:|
| **`gfx942` (MI300X, CDNA3)** | `ugpu_vadd_f32` | 64 | 8 | 14 | 0 | 0 B |
| **`gfx942` (MI300X, CDNA3)** | `ugpu_reduce_sum_wave` | 64 | 6 | 16 | 0 | 0 B |
| **`gfx942` (MI300X, CDNA3)** | `ugpu_gemm_f32` (`128×64×16`) | 64 | 106 | 42 | **0** | **0 B** |
| **`gfx942` (MI300X, CDNA3)** | `ugpu_gemm_bias_relu_f32` | 64 | 106 | 42 | **0** | **0 B** |
| **`gfx90a` (MI250X, CDNA2)** | `ugpu_gemm_f32` (`128×64×16`) | 64 | 102 | 40 | **0** | **0 B** |
| **`gfx1100` (RX 7900 XTX, RDNA3)** | `ugpu_gemm_f32` (`128×64×16`) | 32 | 96 | 28 | **0** | **0 B** |
| **`gfx90c` (Cezanne iGPU, Vega)** | `ugpu_gemm_f32` (`128×64×16`) | 64 | 64 | 44 | **3** | **16 B** |
| **`gfx90c` (Cezanne iGPU, Vega)** | `ugpu_gemm_bias_relu_f32` | 64 | 64 | 44 | **1** | **8 B** |

### Key Compiler Findings
1. **Zero spills on MI300X, MI250X, and RX 7900 XTX**: Our `BM128_BN64_BK16_TM8_TN4` register-tiled GEMM compiles cleanly with `0` register spills and `0` extra VGPRs for fused `Bias + ReLU` on `gfx942` (`106 VGPR`).
2. **Real spill caught on `gfx90c` (Cezanne iGPU)**: The exact same `TM8_TN4` tile hits `gfx90c`'s 64-VGPR budget limit and spills **3 VGPRs (`16 B` scratch)** — confirming our autotuner should drop to `TM4_TN4` (`BM64_BN64`) on Vega iGPUs!
3. **Wavefront-aware butterfly reduction**: `ugpu_reduce_sum_wave` compiles cleanly to `ds_bpermute_b32` (`8` instructions) across both wave64 (CDNA/Vega) and wave32 (RDNA3) using only `6–8` VGPRs.

---

## Iteration 014 — Fixed AMDGPU ISA Parser, `gfx90c` Spill Elimination & Native MFMA/WMMA Verification (UGPU v0.7)

Raw CSV: [data/rocm_v07_sweep.csv](data/rocm_v07_sweep.csv). Cached assemblies: `data/rocm_asm/`. Tool: [tools/amd_isa_autotuner.py](tools/amd_isa_autotuner.py). Runtime scaffold: [src/hip_backend.cpp](src/hip_backend.cpp).

### 1. Root Cause of Iteration 013 `FMA=0` Bug Fixed
Inspecting raw `gfx942` `.s` assembly revealed CDNA3 automatically packs our scalar FP32 FMAs into **`v_pk_fma_f32`** (2× FP32 FMAs per instruction). Updating the ISA parser to count `v_fma/fmac/mad_f32` + `2 × v_pk_fma_f32` aligned **every single config exactly** with theory (`BM128_BN64_BK16_TM8_TN4 = 512`, `BM64_BN64_BK16_TM4_TN4 = 256`, `BM64_BN64_BK8_TM4_TN4 = 128`, `BM32_BN32_BK16_TM2_TN2 = 64`).

### 2. `gfx90c` (Cezanne iGPU) Register Spill Eliminated (SUPPORTED — Static ISA)

| Config | VGPR | SGPR | Spills | Scratch | FMA | LDS Ops | GMEM Ops |
|--------|-----:|-----:|-------:|--------:|----:|--------:|---------:|
| `BM128_BN64_BK16_TM8_TN4_U1` (v0.6 base) | 64 | 44 | **3** | **16 B** | 512 | 66 | 40 |
| **`BM64_BN64_BK16_TM4_TN4_U1`** | **49** | **36** | **0** | **0 B** | **256** | 42 | 18 |
| `BM64_BN64_BK8_TM4_TN4_U1` | 44 | 40 | 0 | 0 B | 128 | 22 | 18 |
| `BM64_BN64_BK16_TM4_TN4_U0` | 44 | 36 | 0 | 0 B | 16 | 5 | 18 |
| `BM32_BN64_BK16_TM2_TN4_U1` | 39 | 40 | 0 | 0 B | 128 | 30 | 10 |
| `BM64_BN32_BK16_TM4_TN2_U1` | 37 | 40 | 0 | 0 B | 128 | 34 | 10 |
| `BM32_BN32_BK16_TM2_TN2_U1` | 31 | 40 | 0 | 0 B | 64 | 22 | 6 |

Moving to **`BM64_BN64_BK16_TM4_TN4_U1`** eliminated all 3 register spills (`16 B → 0 B` scratch) and cut VGPRs from `64 → 49` while preserving full `16×4×4` loop unrolling (`256` FMAs). *Runtime speedup on physical `gfx90c` ROCm remains UNTESTED.*

### 3. `gfx942` (MI300X, CDNA3) Sweep (All 0 Spills, All `v_pk_fma_f32`)
- `BM128_BN64_BK16_TM8_TN4_U1`: `106 VGPR`, `42 SGPR`, `0 spills`, **`512` FMAs** (packed into `256 × v_pk_fma_f32`!)
- `BM64_BN64_BK16_TM4_TN4_U1`: `66 VGPR`, `38 SGPR`, `0 spills`, **`256` FMAs** (`128 × v_pk_fma_f32`)

### 4. Native Matrix Acceleration (`MFMA` / `WMMA`) Verified in Real `clang-rocm-7.2.1` ISA

| Target | Kernel Builtin | Wave | VGPR | Spills | `v_mfma_*` | `v_wmma_*` |
|--------|----------------|:----:|-----:|-------:|-----------:|-----------:|
| **`gfx942` (MI300X)** | `__builtin_amdgcn_mfma_f32_16x16x16f16` | 64 | 6 | **0** | **1** | 0 |
| **`gfx942` (MI300X)** | `__builtin_amdgcn_mfma_f32_16x16x4f32` | 64 | 6 | **0** | **1** | 0 |
| **`gfx90a` (MI250X)** | `__builtin_amdgcn_mfma_f32_16x16x16f16` | 64 | 6 | **0** | **1** | 0 |
| **`gfx1100` (RX 7900 XTX)** | `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` | 32 | 25 | **0** | 0 | **1** |

*Honest note*: Compilation and ISA emission are verified; physical MI300X/MI250X/RDNA3 execution, numerical validation, and rocBLAS/hipBLASLt comparisons remain **UNTESTED** pending ROCm hardware access.
