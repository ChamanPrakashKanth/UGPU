# LPI experiment log — iteration 001

Objective: create a working common runtime with a measurable matched baseline. Acceptance: CPU build succeeds, correctness cases pass independently, GPU failure is explicit, same workload and timing definitions available for CUDA/OpenCL. GPU parity itself is not an acceptance claim until measured.

Approaches considered:
- Native ISA compiler + driver stack: highest potential control; infeasible for a first experiment across undocumented/vendor-specific devices.
- Existing heterogeneous interface (OpenCL): fastest practical cross-vendor starting point; vendor implementation still required. Selected.
- CUDA/HIP-only abstraction: useful production path but limits initial independence. Native CUDA retained as a comparison backend.

Hypothesis H1: streaming through contiguous row-major B and C improves CPU GEMM over the scalar i-j-k baseline. Change only loop order, retaining input data, operation, precision and timing scope. Both checked against independent double accumulation.

Measured first run (shared AMD EPYC 9V74 environment; GCC 14.2 release; single CPU thread; 384^3 FP32; median of 9 after two warmups): scalar 55.1417 ms, row-streaming 6.2083 ms; 8.88x time speedup. Supported under these conditions only. Vector add uses the same algorithm in both; differences are measurement variation, not a proposed optimization.

Correctness: both CPU backends passed 12 shape cases (6 also checked in-place add), plus 6 rejection cases each; CTest 2/2. OpenCL C compiler syntax checks passed TILE=8/16/32; not equivalent to GPU kernel compilation or execution. OpenCL discovery returned -1001 (no platform); native CUDA compiler/device absent. GPU H2 (OpenCL vs CUDA parity) is UNTESTED. No GPU performance score is assigned.

Next experiment: on an NVIDIA GPU with both APIs, run paired benchmark, record driver/compiler/device, then sweep workgroup sizes, compare against tuned cuBLAS, and repeat on AMD and Intel. Retain changes only if correctness survives and repeated matched benchmarks show improved performance. Do not claim universal compatibility from one device.
