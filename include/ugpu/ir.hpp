#pragma once
#include "ugpu/runtime.hpp"
#include <string>

namespace ugpu::ir {

// Vendor-independent UGPU compute IR descriptors.
// Both OpenCL C and NVIDIA PTX code generators lower from the same GemmConfig.
// Note: Final machine ISA lowering is performed by vendor JIT compilers
// (libnvidia-opencl.so.1 / libnvidia-ptxjitcompiler.so.1 / etc.).

std::string emit_opencl_kernels(const GemmConfig& cfg);
std::string emit_ptx_kernels(const GemmConfig& cfg, int sm_major = 7, int sm_minor = 5);

} // namespace ugpu::ir
