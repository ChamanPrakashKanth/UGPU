# UGPU v0.1 — experimental C++17 cross-vendor compute runtime

Goal: establish a reproducible correctness and performance baseline before attempting native drivers, compiler infrastructure or production GPU libraries. This is **not** a CUDA/ROCm replacement or CUDA source-compatible implementation. It delegates GPU allocation, compilation and dispatch to an installed OpenCL implementation. The optional CUDA backend provides a matched hand-written FP32 baseline, not the cuBLAS or tensor-core performance ceiling.

## Build and run (Linux)

Requirements: CMake >=3.18, C++17 compiler, POSIX dynamic loader. GPU use also requires a working vendor OpenCL ICD, device access and OpenCL C 1.2 support. No OpenCL SDK headers are required by this prototype. NVIDIA, AMD and Intel GPUs are candidate targets, not certified devices; other vendors may work if they provide compatible drivers. Apple Metal, Windows, mobile GPUs and non-OpenCL hardware are not supported by this build.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
./build/ugpu_bench cpu-ref bench
./build/ugpu_bench cpu bench
./build/ugpu_bench opencl bench 16 0
```

CLI: `ugpu_bench BACKEND [test|bench] [tile] [device_index] [matrix_side] [vector_elements] [repetitions]`. Defaults: CPU, test, 16, 0, 384, 1048576, 9. OpenCL tile options 8/16/32. A GPU error is explicit, never silently replaced by CPU results. Run `clinfo -l` to identify OpenCL devices if available.

## Matched CUDA comparison

Requires CUDA toolkit, supported NVIDIA driver, and a working OpenCL installation for the same GPU. For a GTX 1650 (compute capability 7.5), use a CUDA toolkit that supports sm_75:

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DUGPU_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-cuda -j4
python3 compare.py --exe ./build-cuda/ugpu_bench --side 1024 --reps 15
```

For other GPUs, select the correct architecture rather than 75. Ensure both device indices point to the same physical GPU; compare.py cannot verify PCI identity. The CUDA backend is authored but has not been compiled in the supplied environment (nvcc absent). A successful run prints a CUDA-relative throughput percentage for each operation and timing scope. No GPU speedup or CUDA-relative result is reported without successful correctness tests and paired measurements.

## Runtime API example

```cpp
#include "runtime.hpp"
int main() {
    auto d = ugpu::opencl(); // use ugpu::cpu() for CPU
    auto a = d->alloc(3), b = d->alloc(3), c = d->alloc(3);
    float x[]={1,2,3}, y[]={4,5,6}, z[3];
    d->upload(*a,x,3); d->upload(*b,y,3);
    d->add(*a,*b,*c,3);
    d->download(*c,z,3); // 5,7,9
}
```

Device allocations are RAII buffers. Keep devices alive while using their buffers; single-threaded API, one in-order queue. FP32 row-major GEMM overwrites output, no alpha/beta, no transpose flag. Explicit host transfers, no implicit GPU fallback. Buffer bounds and ownership checks are basic prototype protections, not a security boundary. No arbitrary user kernel language, stream API, JIT frontend, multi-GPU communication, tensors/autograd, memory pooling, or native ISA compiler yet.

## Benchmark protocol

Deterministic random inputs, independent double-accumulation GEMM reference, tolerances, non-multiple dimensions, invalid input tests, in-place vector add. Two warmups followed by median wall time. `sync_ms` includes host dispatch and synchronization; `transfer_ms` includes upload of both inputs, execution and download, but excludes allocation and initial kernel compilation. Effective bandwidth = 12 bytes per FP32 vector element / time; GEMM throughput = 2*M*N*K / time. These are effective operation rates, not hardware-counter measurements. Compare same hardware, precision, shapes, timing scope, driver versions, power settings. Do not interpret CPU gains as GPU gains. Add cuBLAS/rocBLAS/oneMKL baselines for a production-level comparison.

See `LPI.md` and `results.txt` for the initial experiment and blockers.
