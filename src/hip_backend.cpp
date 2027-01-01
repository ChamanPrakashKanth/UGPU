#include "ugpu/runtime.hpp"
#include <chrono>
#include <dlfcn.h>
#include <stdexcept>
#include <string>

namespace ugpu {
namespace hip {

using hipError_t = int;
using hipDeviceptr_t = void*;
using hipModule_t = void*;
using hipFunction_t = void*;
using hipEvent_t = void*;
using hipStream_t = void*;

// Zero-header dynamic AMD HIP Runtime ABI wrapper (loads libamdhip64.so via dlopen).
// Ready for immediate execution on physical ROCm hosts (MI300X, MI250X, Radeon).
struct API {
    void* so = nullptr;
#define FN(ret, name, ...) ret (*name)(__VA_ARGS__) = nullptr;
    FN(hipError_t, hipInit, unsigned int)
    FN(hipError_t, hipGetDeviceCount, int*)
    FN(hipError_t, hipSetDevice, int)
    FN(hipError_t, hipDeviceGetAttribute, int*, int, int)
    FN(hipError_t, hipMalloc, void**, size_t)
    FN(hipError_t, hipFree, void*)
    FN(hipError_t, hipHostMalloc, void**, size_t, unsigned int)
    FN(hipError_t, hipHostFree, void*)
    FN(hipError_t, hipMemcpy, void*, const void*, size_t, int)
    FN(hipError_t, hipDeviceSynchronize)
    FN(hipError_t, hipModuleLoadData, hipModule_t*, const void*)
    FN(hipError_t, hipModuleUnload, hipModule_t)
    FN(hipError_t, hipModuleGetFunction, hipFunction_t*, hipModule_t, const char*)
    FN(hipError_t, hipModuleLaunchKernel, hipFunction_t,
       unsigned int, unsigned int, unsigned int,
       unsigned int, unsigned int, unsigned int,
       unsigned int, hipStream_t, void**, void**)
    FN(hipError_t, hipEventCreate, hipEvent_t*)
    FN(hipError_t, hipEventDestroy, hipEvent_t)
    FN(hipError_t, hipEventRecord, hipEvent_t, hipStream_t)
    FN(hipError_t, hipEventSynchronize, hipEvent_t)
    FN(hipError_t, hipEventElapsedTime, float*, hipEvent_t, hipEvent_t)
    FN(const char*, hipGetErrorString, hipError_t)
#undef FN

    API() {
        so = dlopen("libamdhip64.so", RTLD_NOW | RTLD_LOCAL);
        if (!so) so = dlopen("libamdhip64.so.6", RTLD_NOW | RTLD_LOCAL);
        if (!so) so = dlopen("libamdhip64.so.5", RTLD_NOW | RTLD_LOCAL);
        if (!so) throw std::runtime_error("AMD ROCm HIP runtime (libamdhip64.so) not found");
#define LOAD(x) x = reinterpret_cast<decltype(x)>(dlsym(so, #x)); if (!x) throw std::runtime_error("Missing HIP symbol: " #x);
        LOAD(hipInit) LOAD(hipGetDeviceCount) LOAD(hipSetDevice) LOAD(hipDeviceGetAttribute)
        LOAD(hipMalloc) LOAD(hipFree) LOAD(hipHostMalloc) LOAD(hipHostFree)
        LOAD(hipMemcpy) LOAD(hipDeviceSynchronize)
        LOAD(hipModuleLoadData) LOAD(hipModuleUnload) LOAD(hipModuleGetFunction)
        LOAD(hipModuleLaunchKernel)
        LOAD(hipEventCreate) LOAD(hipEventDestroy) LOAD(hipEventRecord)
        LOAD(hipEventSynchronize) LOAD(hipEventElapsedTime) LOAD(hipGetErrorString)
#undef LOAD
    }
    ~API() { if (so) dlclose(so); }
    API(const API&) = delete;

    void ok(hipError_t e, const char* where) const {
        if (e != 0) {
            const char* msg = hipGetErrorString ? hipGetErrorString(e) : "unknown";
            throw std::runtime_error(std::string(where) + ": HIP error " +
                                     std::to_string(e) + " (" + (msg ? msg : "?") + ")");
        }
    }
};

struct Mem final : Buffer {
    std::shared_ptr<API> api;
    void* ptr = nullptr;
    Mem(const void* o, size n, size bytes, std::shared_ptr<API> a, void* p)
        : Buffer(o, n, bytes), api(std::move(a)), ptr(p) {}
    ~Mem() override { if (ptr) api->hipFree(ptr); }
};

} // namespace hip

// Runtime probe: returns true only when libamdhip64.so loads and finds >= 1 AMD GPU.
bool hip_runtime_available() {
    try {
        hip::API api;
        int cnt = 0;
        if (api.hipInit(0) != 0) return false;
        if (api.hipGetDeviceCount(&cnt) != 0) return false;
        return cnt > 0;
    } catch (...) {
        return false;
    }
}

} // namespace ugpu
