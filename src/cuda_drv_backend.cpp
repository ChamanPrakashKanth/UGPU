#include "ugpu/ir.hpp"
#include "ugpu/runtime.hpp"
#include <chrono>
#include <dlfcn.h>
#include <vector>

namespace ugpu {
namespace cudrv {

using CUresult = int;
using CUdevice = int;
using CUdeviceptr = uint64_t;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUevent = void*;

// Minimal CUDA Driver API ABI loaded dynamically via dlopen("libcuda.so.1").
// Zero CUDA toolkit headers or nvcc required.
struct API {
    void* so = nullptr;
#define FN(ret, name, ...) ret (*name)(__VA_ARGS__) = nullptr;
    FN(CUresult, cuInit, unsigned int)
    FN(CUresult, cuDeviceGetCount, int*)
    FN(CUresult, cuDeviceGet, CUdevice*, int)
    FN(CUresult, cuDeviceGetName, char*, int, CUdevice)
    FN(CUresult, cuDeviceGetAttribute, int*, int, CUdevice)
    FN(CUresult, cuDeviceTotalMem_v2, size_t*, CUdevice)
    FN(CUresult, cuDriverGetVersion, int*)
    FN(CUresult, cuCtxCreate_v2, CUcontext*, unsigned int, CUdevice)
    FN(CUresult, cuCtxDestroy_v2, CUcontext)
    FN(CUresult, cuCtxSetCurrent, CUcontext)
    FN(CUresult, cuCtxSynchronize)
    FN(CUresult, cuModuleLoadDataEx, CUmodule*, const void*, unsigned int, int*, void**)
    FN(CUresult, cuModuleUnload, CUmodule)
    FN(CUresult, cuModuleGetFunction, CUfunction*, CUmodule, const char*)
    FN(CUresult, cuMemAlloc_v2, CUdeviceptr*, size_t)
    FN(CUresult, cuMemFree_v2, CUdeviceptr)
    FN(CUresult, cuMemAllocHost_v2, void**, size_t)
    FN(CUresult, cuMemFreeHost, void*)
    FN(CUresult, cuMemcpyHtoD_v2, CUdeviceptr, const void*, size_t)
    FN(CUresult, cuMemcpyDtoH_v2, void*, CUdeviceptr, size_t)
    FN(CUresult, cuMemcpyHtoDAsync_v2, CUdeviceptr, const void*, size_t, CUstream)
    FN(CUresult, cuMemcpyDtoHAsync_v2, void*, CUdeviceptr, size_t, CUstream)
    FN(CUresult, cuLaunchKernel, CUfunction,
       unsigned int, unsigned int, unsigned int,
       unsigned int, unsigned int, unsigned int,
       unsigned int, CUstream, void**, void**)
    FN(CUresult, cuEventCreate, CUevent*, unsigned int)
    FN(CUresult, cuEventDestroy_v2, CUevent)
    FN(CUresult, cuEventRecord, CUevent, CUstream)
    FN(CUresult, cuEventSynchronize, CUevent)
    FN(CUresult, cuEventElapsedTime, float*, CUevent, CUevent)
    FN(CUresult, cuGetErrorString, CUresult, const char**)
#undef FN

    API() {
        so = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!so) throw std::runtime_error("CUDA driver libcuda.so.1 not found");
        try {
#define LOAD(x) x = reinterpret_cast<decltype(x)>(dlsym(so, #x)); if (!x) throw std::runtime_error("Missing CUDA symbol: " #x);
            LOAD(cuInit)
            LOAD(cuDeviceGetCount)
            LOAD(cuDeviceGet)
            LOAD(cuDeviceGetName)
            LOAD(cuDeviceGetAttribute)
            LOAD(cuDeviceTotalMem_v2)
            LOAD(cuDriverGetVersion)
            LOAD(cuCtxCreate_v2)
            LOAD(cuCtxDestroy_v2)
            LOAD(cuCtxSetCurrent)
            LOAD(cuCtxSynchronize)
            LOAD(cuModuleLoadDataEx)
            LOAD(cuModuleUnload)
            LOAD(cuModuleGetFunction)
            LOAD(cuMemAlloc_v2)
            LOAD(cuMemFree_v2)
            LOAD(cuMemAllocHost_v2)
            LOAD(cuMemFreeHost)
            LOAD(cuMemcpyHtoD_v2)
            LOAD(cuMemcpyDtoH_v2)
            LOAD(cuMemcpyHtoDAsync_v2)
            LOAD(cuMemcpyDtoHAsync_v2)
            LOAD(cuLaunchKernel)
            LOAD(cuEventCreate)
            LOAD(cuEventDestroy_v2)
            LOAD(cuEventRecord)
            LOAD(cuEventSynchronize)
            LOAD(cuEventElapsedTime)
            LOAD(cuGetErrorString)
#undef LOAD
        } catch (...) {
            dlclose(so);
            throw;
        }
    }
    ~API() { dlclose(so); }
    API(const API&) = delete;

    void ok(CUresult e, const char* where) const {
        if (e != 0) {
            const char* msg = "unknown";
            cuGetErrorString(e, &msg);
            throw std::runtime_error(std::string(where) + ": CUDA error " +
                                     std::to_string(e) + " (" + (msg ? msg : "?") + ")");
        }
    }
};

struct Mem final : Buffer {
    std::shared_ptr<API> api;
    CUdeviceptr ptr;
    Mem(const void* o, size n, size bytes, std::shared_ptr<API> a, CUdeviceptr p)
        : Buffer(o, n, bytes), api(std::move(a)), ptr(p) {}
    ~Mem() override { api->cuMemFree_v2(ptr); }
};

} // namespace cudrv

class CudaDrvDevice final : public Device {
    std::shared_ptr<cudrv::API> api_ = std::make_shared<cudrv::API>();
    cudrv::CUdevice dev_ = 0;
    cudrv::CUcontext ctx_ = nullptr;
    cudrv::CUmodule mod_ = nullptr;
    cudrv::CUfunction fn_add_ = nullptr;
    cudrv::CUfunction fn_bias_relu_ = nullptr;
    cudrv::CUfunction fn_reduce_ = nullptr;
    cudrv::CUfunction fn_gemm_ = nullptr;
    cudrv::CUfunction fn_gemm_br_ = nullptr;
    cudrv::CUfunction fn_gemm_f16_ = nullptr;
    cudrv::CUevent ev_start_ = nullptr;
    cudrv::CUevent ev_stop_ = nullptr;
    int sm_maj_ = 7, sm_min_ = 5;
    GemmConfig cfg_;
    DeviceCaps caps_{};
    double last_compile_ms_ = 0.0;
    mutable double last_kernel_ms_ = 0.0;
    mutable double last_h2d_ms_ = 0.0;
    mutable double last_d2h_ms_ = 0.0;

    static cudrv::CUdeviceptr dptr(const Buffer& b) {
        return static_cast<const cudrv::Mem&>(b).ptr;
    }

    int attr(int a) const {
        int v = 0;
        api_->ok(api_->cuDeviceGetAttribute(&v, a, dev_), "cuDeviceGetAttribute");
        return v;
    }

    void compile(const GemmConfig& cfg) {
        if (!cfg.valid(caps_.max_workgroup, caps_.shared_mem_per_block)) {
            throw std::invalid_argument("GemmConfig exceeds CUDA device limits: " + cfg.label());
        }
        auto t0 = std::chrono::steady_clock::now();
        std::string ptx = ir::emit_ptx_kernels(cfg, sm_maj_, sm_min_);

        char err_log[8192] = {};
        char info_log[4096] = {};
        int opts[] = {
            5, // CU_JIT_ERROR_LOG_BUFFER
            6, // CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
            3, // CU_JIT_INFO_LOG_BUFFER
            4, // CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES
            2  // CU_JIT_OPTIMIZATION_LEVEL
        };
        void* opt_vals[] = {
            err_log,
            reinterpret_cast<void*>(uintptr_t(sizeof(err_log))),
            info_log,
            reinterpret_cast<void*>(uintptr_t(sizeof(info_log))),
            reinterpret_cast<void*>(uintptr_t(4)) // -O4 max JIT opt
        };

        cudrv::CUmodule m = nullptr;
        auto e = api_->cuModuleLoadDataEx(&m, ptx.c_str(), 5, opts, opt_vals);
        if (e != 0) {
            throw std::runtime_error("PTX JIT failed (" + std::to_string(e) + "): " +
                                     std::string(err_log));
        }

        if (mod_) {
            api_->cuModuleUnload(mod_);
            mod_ = nullptr;
        }
        mod_ = m;
        api_->ok(api_->cuModuleGetFunction(&fn_add_, mod_, "vadd_f32"), "vadd_f32");
        api_->ok(api_->cuModuleGetFunction(&fn_bias_relu_, mod_, "bias_relu_f32"), "bias_relu_f32");
        api_->ok(api_->cuModuleGetFunction(&fn_reduce_, mod_, "reduce_sum_warp"), "reduce_sum_warp");
        api_->ok(api_->cuModuleGetFunction(&fn_gemm_, mod_, "matmul_f32"), "matmul_f32");
        api_->ok(api_->cuModuleGetFunction(&fn_gemm_br_, mod_, "matmul_bias_relu_f32"), "matmul_bias_relu_f32");
        api_->ok(api_->cuModuleGetFunction(&fn_gemm_f16_, mod_, "matmul_f16_f32acc"), "matmul_f16_f32acc");

        cfg_ = cfg;
        last_compile_ms_ = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }

    float stop_event_ms() const {
        api_->ok(api_->cuEventRecord(ev_stop_, nullptr), "cuEventRecord stop");
        api_->ok(api_->cuEventSynchronize(ev_stop_), "cuEventSynchronize");
        float ms = 0.0f;
        api_->ok(api_->cuEventElapsedTime(&ms, ev_start_, ev_stop_), "cuEventElapsedTime");
        return ms;
    }

public:
    CudaDrvDevice(unsigned index, const GemmConfig& cfg) : cfg_(cfg) {
        api_->ok(api_->cuInit(0), "cuInit");
        int count = 0;
        api_->ok(api_->cuDeviceGetCount(&count), "cuDeviceGetCount");
        if (int(index) >= count || count <= 0)
            throw std::runtime_error("Requested CUDA device index not found");
        api_->ok(api_->cuDeviceGet(&dev_, int(index)), "cuDeviceGet");

        char nm[256] = {};
        api_->ok(api_->cuDeviceGetName(nm, sizeof(nm), dev_), "cuDeviceGetName");
        sm_maj_ = attr(75);
        sm_min_ = attr(76);
        int ver = 0;
        api_->cuDriverGetVersion(&ver);

        caps_.name = nm;
        caps_.vendor = "NVIDIA";
        caps_.backend = "cuda-ptx";
        caps_.driver_info = "CUDA Driver " + std::to_string(ver / 1000) + "." +
                            std::to_string((ver % 1000) / 10) +
                            " sm_" + std::to_string(sm_maj_) + std::to_string(sm_min_);
        caps_.is_gpu = true;
        caps_.compute_units = uint32_t(attr(16)); // MULTIPROCESSOR_COUNT
        caps_.warp_size = uint32_t(attr(10));     // WARP_SIZE
        caps_.max_workgroup = size(attr(1));      // MAX_THREADS_PER_BLOCK
        caps_.shared_mem_per_block = size(attr(8)); // MAX_SHARED_MEMORY_PER_BLOCK
        size_t tot = 0;
        api_->cuDeviceTotalMem_v2(&tot, dev_);
        caps_.global_mem_bytes = tot;
        caps_.supports_fp16 = (sm_maj_ >= 6 || (sm_maj_ == 5 && sm_min_ >= 3));
        caps_.supports_device_events = true;
        caps_.supports_pinned_host = true;
        caps_.supports_warp_shuffle = (sm_maj_ >= 3);

        api_->ok(api_->cuCtxCreate_v2(&ctx_, 0, dev_), "cuCtxCreate_v2");
        api_->ok(api_->cuEventCreate(&ev_start_, 0), "cuEventCreate start");
        api_->ok(api_->cuEventCreate(&ev_stop_, 0), "cuEventCreate stop");

        try {
            compile(cfg);
        } catch (...) {
            if (ev_stop_) api_->cuEventDestroy_v2(ev_stop_);
            if (ev_start_) api_->cuEventDestroy_v2(ev_start_);
            if (ctx_) api_->cuCtxDestroy_v2(ctx_);
            throw;
        }
    }

    ~CudaDrvDevice() override {
        if (ctx_) api_->cuCtxSetCurrent(ctx_);
        if (mod_) api_->cuModuleUnload(mod_);
        if (ev_stop_) api_->cuEventDestroy_v2(ev_stop_);
        if (ev_start_) api_->cuEventDestroy_v2(ev_start_);
        if (ctx_) api_->cuCtxDestroy_v2(ctx_);
    }

    std::string name() const override {
        return "CUDA-PTX: " + caps_.name + " (sm_" + std::to_string(sm_maj_) +
               std::to_string(sm_min_) + ") [" + cfg_.label() + "]";
    }

    DeviceCaps caps() const override { return caps_; }
    double last_compile_ms() const override { return last_compile_ms_; }
    double last_kernel_ms() const override { return last_kernel_ms_; }
    double last_h2d_ms() const override { return last_h2d_ms_; }
    double last_d2h_ms() const override { return last_d2h_ms_; }

    void set_gemm_config(const GemmConfig& cfg) override {
        api_->ok(api_->cuCtxSetCurrent(ctx_), "cuCtxSetCurrent");
        compile(cfg);
    }
    GemmConfig gemm_config() const override { return cfg_; }
    bool supports_fp16_gemm() const override { return caps_.supports_fp16; }

    HostPinnedBuffer alloc_pinned(size bytes) override {
        api_->ok(api_->cuCtxSetCurrent(ctx_), "cuCtxSetCurrent");
        void* p = nullptr;
        api_->ok(api_->cuMemAllocHost_v2(&p, bytes), "cuMemAllocHost_v2");
        auto api_keep = api_;
        return HostPinnedBuffer(p, bytes, true, [api_keep](void* ptr) {
            api_keep->cuMemFreeHost(ptr);
        });
    }

    void sync() override {
        api_->ok(api_->cuCtxSetCurrent(ctx_), "cuCtxSetCurrent");
        api_->ok(api_->cuCtxSynchronize(), "cuCtxSynchronize");
    }

protected:
    BufferPtr allocate_bytes(size n, size bytes) override {
        api_->ok(api_->cuCtxSetCurrent(ctx_), "cuCtxSetCurrent");
        cudrv::CUdeviceptr p = 0;
        api_->ok(api_->cuMemAlloc_v2(&p, bytes), "cuMemAlloc_v2");
        try {
            return std::make_unique<cudrv::Mem>(this, n, bytes, api_, p);
        } catch (...) {
            api_->cuMemFree_v2(p);
            throw;
        }
    }

    void write_bytes(Buffer& b, const void* p, size bytes) override {
        api_->ok(api_->cuCtxSetCurrent(ctx_), "cuCtxSetCurrent");
        api_->ok(api_->cuEventRecord(ev_start_, nullptr), "event start");
        api_->ok(api_->cuMemcpyHtoD_v2(dptr(b), p, bytes), "cuMemcpyHtoD_v2");
        last_h2d_ms_ = stop_event_ms();
    }

    void read_bytes(const Buffer& b, void* p, size bytes) override {
        api_->ok(api_->cuCtxSetCurrent(ctx_), "cuCtxSetCurrent");
        api_->ok(api_->cuEventRecord(ev_start_, nullptr), "event start");
        api_->ok(api_->cuMemcpyDtoH_v2(p, dptr(b), bytes), "cuMemcpyDtoH_v2");
        last_d2h_ms_ = stop_event_ms();
    }

    void add_impl(const Buffer& a, const Buffer& b, Buffer& c, size n) override {
        api_->ok(api_->cuCtxSetCurrent(ctx_), "cuCtxSetCurrent");
        uint64_t pa = dptr(a), pb = dptr(b), pc = dptr(c), ln = n;
        void* args[] = {&pa, &pb, &pc, &ln};
        unsigned int gx = unsigned((n + 255) / 256);
        api_->ok(api_->cuEventRecord(ev_start_, nullptr), "event start");
        api_->ok(api_->cuLaunchKernel(fn_add_, gx, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr), "vadd_f32");
        last_kernel_ms_ = stop_event_ms();
    }

    void bias_relu_impl(const Buffer& x, const Buffer& bias, Buffer& y,
                        size m, size n) override {
        api_->ok(api_->cuCtxSetCurrent(ctx_), "cuCtxSetCurrent");
        uint64_t px = dptr(x), pb = dptr(bias), py = dptr(y), lm = m, ln = n;
        void* args[] = {&px, &pb, &py, &lm, &ln};
        unsigned int gx = unsigned((n + 15) / 16);
        unsigned int gy = unsigned((m + 15) / 16);
        api_->ok(api_->cuEventRecord(ev_start_, nullptr), "event start");
        api_->ok(api_->cuLaunchKernel(fn_bias_relu_, gx, gy, 1, 16, 16, 1, 0, nullptr, args, nullptr), "bias_relu_f32");
        last_kernel_ms_ = stop_event_ms();
    }

    void reduce_sum_impl(const Buffer& a, Buffer& out, size n) override {
        api_->ok(api_->cuCtxSetCurrent(ctx_), "cuCtxSetCurrent");
        size blocks = (n + 511) / 512;
        if (!blocks) blocks = 1;
        auto tmp = allocate_bytes(blocks, blocks * sizeof(float));
        uint64_t pa = dptr(a), po = dptr(*tmp), ln = n;
        void* args[] = {&pa, &po, &ln};
        api_->ok(api_->cuEventRecord(ev_start_, nullptr), "event start");
        api_->ok(api_->cuLaunchKernel(fn_reduce_, unsigned(blocks), 1, 1, 256, 1, 1, 0, nullptr, args, nullptr), "reduce_sum_warp");
        last_kernel_ms_ = stop_event_ms();
        std::vector<float> partials(blocks);
        read_bytes(*tmp, partials.data(), blocks * sizeof(float));
        double total = 0.0;
        for (float v : partials) total += double(v);
        float res = float(total);
        write_bytes(out, &res, sizeof(float));
    }

    void launch_gemm(cudrv::CUfunction fn, const Buffer& a, const Buffer& b,
                     const Buffer* bias, Buffer& c, size m, size n, size k) {
        api_->ok(api_->cuCtxSetCurrent(ctx_), "cuCtxSetCurrent");
        uint64_t pa = dptr(a), pb = dptr(b), pc = dptr(c);
        uint64_t pbi = bias ? dptr(*bias) : pc;
        uint64_t lm = m, ln = n, lk = k;
        void* args[] = {&pa, &pb, &pc, &pbi, &lm, &ln, &lk};
        unsigned int tx = cfg_.threads_x();
        unsigned int ty = cfg_.threads_y();
        unsigned int gx = unsigned((n + cfg_.bn - 1) / cfg_.bn);
        unsigned int gy = unsigned((m + cfg_.bm - 1) / cfg_.bm);
        api_->ok(api_->cuEventRecord(ev_start_, nullptr), "event start");
        api_->ok(api_->cuLaunchKernel(fn, gx, gy, 1, tx, ty, 1, 0, nullptr, args, nullptr), "matmul_f32");
        last_kernel_ms_ = stop_event_ms();
    }

    void gemm_impl(const Buffer& a, const Buffer& b, Buffer& c,
                   size m, size n, size k) override {
        launch_gemm(fn_gemm_, a, b, nullptr, c, m, n, k);
    }

    void gemm_bias_relu_impl(const Buffer& a, const Buffer& b, const Buffer& bias,
                             Buffer& c, size m, size n, size k) override {
        launch_gemm(fn_gemm_br_, a, b, &bias, c, m, n, k);
    }

    void gemm_fp16(const Buffer& a, const Buffer& b, Buffer& c,
                   size m, size n, size k) override {
        if (a.owner != this || b.owner != this || c.owner != this)
            throw std::invalid_argument("buffer ownership mismatch");
        if (a.bytes < checked_mul(checked_mul(m, k), 2) ||
            b.bytes < checked_mul(checked_mul(k, n), 2) ||
            c.bytes < checked_mul(checked_mul(m, n), 4))
            throw std::invalid_argument("fp16 buffer too small");
        api_->ok(api_->cuCtxSetCurrent(ctx_), "cuCtxSetCurrent");
        uint64_t pa = dptr(a), pb = dptr(b), pc = dptr(c);
        uint64_t lm = m, ln = n, lk = k;
        void* args[] = {&pa, &pb, &pc, &lm, &ln, &lk};
        unsigned int gx = unsigned((n + 15) / 16);
        unsigned int gy = unsigned((m + 15) / 16);
        api_->ok(api_->cuEventRecord(ev_start_, nullptr), "event start");
        api_->ok(api_->cuLaunchKernel(fn_gemm_f16_, gx, gy, 1, 16, 16, 1, 0, nullptr, args, nullptr), "matmul_f16_f32acc");
        last_kernel_ms_ = stop_event_ms();
    }
};

std::unique_ptr<Device> make_cuda_drv_device(unsigned index, const GemmConfig& cfg) {
    return std::make_unique<CudaDrvDevice>(index, cfg);
}

} // namespace ugpu
