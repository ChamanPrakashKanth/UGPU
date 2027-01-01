#include "ugpu/ir.hpp"
#include "ugpu/runtime.hpp"
#include <chrono>
#include <dlfcn.h>
#include <vector>

namespace ugpu {
namespace cl {

using I = int32_t;
using U = uint32_t;
using L = uint64_t;
using P = void*;
using IP = intptr_t;

// OpenCL 1.2 minimal ABI loaded dynamically via dlopen (zero header deps).
struct API {
    P so = nullptr;
#define FN(ret, name, ...) ret (*name)(__VA_ARGS__) = nullptr;
    FN(I, clGetPlatformIDs, U, P*, U*)
    FN(I, clGetPlatformInfo, P, U, size, void*, size*)
    FN(I, clGetDeviceIDs, P, L, U, P*, U*)
    FN(I, clGetDeviceInfo, P, U, size, void*, size*)
    FN(P, clCreateContext, const IP*, U, const P*,
       void (*)(const char*, const void*, size, void*), void*, I*)
    FN(P, clCreateCommandQueue, P, P, L, I*)
    FN(P, clCreateProgramWithSource, P, U, const char**, const size*, I*)
    FN(I, clBuildProgram, P, U, const P*, const char*, void (*)(P, void*), void*)
    FN(I, clGetProgramBuildInfo, P, P, U, size, void*, size*)
    FN(P, clCreateKernel, P, const char*, I*)
    FN(P, clCreateBuffer, P, L, size, void*, I*)
    FN(I, clSetKernelArg, P, U, size, const void*)
    FN(I, clEnqueueWriteBuffer, P, P, U, size, size, const void*, U, const P*, P*)
    FN(I, clEnqueueReadBuffer, P, P, U, size, size, void*, U, const P*, P*)
    FN(I, clEnqueueNDRangeKernel, P, P, U, const size*, const size*, const size*, U, const P*, P*)
    FN(I, clWaitForEvents, U, const P*)
    FN(I, clGetEventProfilingInfo, P, U, size, void*, size*)
    FN(I, clReleaseEvent, P)
    FN(I, clFinish, P)
    FN(I, clReleaseMemObject, P)
    FN(I, clReleaseKernel, P)
    FN(I, clReleaseProgram, P)
    FN(I, clReleaseCommandQueue, P)
    FN(I, clReleaseContext, P)
#undef FN

    API() {
        so = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!so) throw std::runtime_error("OpenCL loader libOpenCL.so.1 not found");
        try {
#define LOAD(x) x = reinterpret_cast<decltype(x)>(dlsym(so, #x)); if (!x) throw std::runtime_error("Missing OpenCL symbol: " #x);
            LOAD(clGetPlatformIDs)
            LOAD(clGetPlatformInfo)
            LOAD(clGetDeviceIDs)
            LOAD(clGetDeviceInfo)
            LOAD(clCreateContext)
            LOAD(clCreateCommandQueue)
            LOAD(clCreateProgramWithSource)
            LOAD(clBuildProgram)
            LOAD(clGetProgramBuildInfo)
            LOAD(clCreateKernel)
            LOAD(clCreateBuffer)
            LOAD(clSetKernelArg)
            LOAD(clEnqueueWriteBuffer)
            LOAD(clEnqueueReadBuffer)
            LOAD(clEnqueueNDRangeKernel)
            LOAD(clWaitForEvents)
            LOAD(clGetEventProfilingInfo)
            LOAD(clReleaseEvent)
            LOAD(clFinish)
            LOAD(clReleaseMemObject)
            LOAD(clReleaseKernel)
            LOAD(clReleaseProgram)
            LOAD(clReleaseCommandQueue)
            LOAD(clReleaseContext)
#undef LOAD
        } catch (...) {
            dlclose(so);
            throw;
        }
    }
    ~API() { dlclose(so); }
    API(const API&) = delete;
};

inline void ok(I e, const char* where) {
    if (e != 0) throw std::runtime_error(std::string(where) + ": OpenCL error " + std::to_string(e));
}

struct Mem final : Buffer {
    std::shared_ptr<API> api;
    P handle;
    Mem(const void* o, size n, size bytes, std::shared_ptr<API> a, P h)
        : Buffer(o, n, bytes), api(std::move(a)), handle(h) {}
    ~Mem() override { api->clReleaseMemObject(handle); }
};

} // namespace cl

class OpenCLDevice final : public Device {
    std::shared_ptr<cl::API> api_ = std::make_shared<cl::API>();
    cl::P dev_ = nullptr;
    cl::P ctx_ = nullptr;
    cl::P q_ = nullptr;
    cl::P program_ = nullptr;
    cl::P k_add_ = nullptr;
    cl::P k_add4_ = nullptr;
    cl::P k_bias_relu_ = nullptr;
    cl::P k_reduce_ = nullptr;
    cl::P k_gemm_ = nullptr;
    cl::P k_gemm_br_ = nullptr;
    GemmConfig cfg_;
    DeviceCaps caps_{};
    double last_compile_ms_ = 0.0;
    mutable double last_kernel_ms_ = 0.0;
    mutable double last_h2d_ms_ = 0.0;
    mutable double last_d2h_ms_ = 0.0;

    void release_kernels() {
        if (k_gemm_br_) { api_->clReleaseKernel(k_gemm_br_); k_gemm_br_ = nullptr; }
        if (k_gemm_) { api_->clReleaseKernel(k_gemm_); k_gemm_ = nullptr; }
        if (k_reduce_) { api_->clReleaseKernel(k_reduce_); k_reduce_ = nullptr; }
        if (k_bias_relu_) { api_->clReleaseKernel(k_bias_relu_); k_bias_relu_ = nullptr; }
        if (k_add4_) { api_->clReleaseKernel(k_add4_); k_add4_ = nullptr; }
        if (k_add_) { api_->clReleaseKernel(k_add_); k_add_ = nullptr; }
        if (program_) { api_->clReleaseProgram(program_); program_ = nullptr; }
    }

    void release_all() {
        if (q_) api_->clFinish(q_);
        release_kernels();
        if (q_) { api_->clReleaseCommandQueue(q_); q_ = nullptr; }
        if (ctx_) { api_->clReleaseContext(ctx_); ctx_ = nullptr; }
    }

    static cl::P ptr(const Buffer& b) {
        return static_cast<const cl::Mem&>(b).handle;
    }

    template <class T>
    void set_arg(cl::P k, cl::U i, const T& v) {
        cl::ok(api_->clSetKernelArg(k, i, sizeof(T), &v), "clSetKernelArg");
    }

    double event_ms(cl::P ev) const {
        cl::ok(api_->clWaitForEvents(1, &ev), "clWaitForEvents");
        cl::L start = 0, end = 0;
        cl::ok(api_->clGetEventProfilingInfo(ev, 0x1282, sizeof(start), &start, nullptr), "prof start");
        cl::ok(api_->clGetEventProfilingInfo(ev, 0x1283, sizeof(end), &end, nullptr), "prof end");
        api_->clReleaseEvent(ev);
        return double(end - start) * 1e-6;
    }

    std::string dev_string(cl::U param) const {
        size len = 0;
        cl::ok(api_->clGetDeviceInfo(dev_, param, 0, nullptr, &len), "clGetDeviceInfo len");
        std::vector<char> buf(len + 1, 0);
        if (len) cl::ok(api_->clGetDeviceInfo(dev_, param, len, buf.data(), nullptr), "clGetDeviceInfo");
        return std::string(buf.data());
    }

    void compile(const GemmConfig& cfg) {
        if (!cfg.valid(caps_.max_workgroup, caps_.shared_mem_per_block)) {
            throw std::invalid_argument("GemmConfig exceeds OpenCL device limits: " + cfg.label());
        }
        auto t0 = std::chrono::steady_clock::now();
        std::string src = ir::emit_opencl_kernels(cfg);
        const char* csrc = src.c_str();
        size len = src.size();
        cl::I e = 0;
        cl::P prog = api_->clCreateProgramWithSource(ctx_, 1, &csrc, &len, &e);
        cl::ok(e, "clCreateProgramWithSource");
        std::string flags = "-cl-std=CL1.2";
        if (cfg.fast_math) flags += " -cl-fast-relaxed-math -cl-mad-enable";
        e = api_->clBuildProgram(prog, 1, &dev_, flags.c_str(), nullptr, nullptr);
        if (e != 0) {
            size n = 0;
            api_->clGetProgramBuildInfo(prog, dev_, 0x1183, 0, nullptr, &n);
            std::vector<char> log(n + 1, 0);
            if (n) api_->clGetProgramBuildInfo(prog, dev_, 0x1183, n, log.data(), nullptr);
            api_->clReleaseProgram(prog);
            throw std::runtime_error("OpenCL compile failed: " + std::string(log.data()));
        }
        release_kernels();
        program_ = prog;
        k_add_ = api_->clCreateKernel(program_, "vadd", &e); cl::ok(e, "vadd");
        k_add4_ = api_->clCreateKernel(program_, "vadd_vec4", &e); cl::ok(e, "vadd_vec4");
        k_bias_relu_ = api_->clCreateKernel(program_, "bias_relu", &e); cl::ok(e, "bias_relu");
        k_reduce_ = api_->clCreateKernel(program_, "reduce_sum", &e); cl::ok(e, "reduce_sum");
        k_gemm_ = api_->clCreateKernel(program_, "matmul", &e); cl::ok(e, "matmul");
        if (cfg.tm > 1 || cfg.tn > 1 || cfg.double_buffer) {
            if (cfg.epilogue == Epilogue::BiasReLU) {
                k_gemm_br_ = k_gemm_;
            } else {
                k_gemm_br_ = api_->clCreateKernel(program_, "matmul_bias_relu", &e);
                cl::ok(e, "matmul_bias_relu");
            }
        }
        cfg_ = cfg;
        last_compile_ms_ = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }

public:
    OpenCLDevice(unsigned index, const GemmConfig& cfg) : cfg_(cfg) {
        try {
            cl::U np = 0;
            cl::ok(api_->clGetPlatformIDs(0, nullptr, &np), "clGetPlatformIDs");
            if (!np) throw std::runtime_error("No OpenCL platforms");
            std::vector<cl::P> platforms(np), devices;
            cl::ok(api_->clGetPlatformIDs(np, platforms.data(), nullptr), "clGetPlatformIDs");
            for (auto p : platforms) {
                cl::U nd = 0;
                auto e = api_->clGetDeviceIDs(p, 4 /* GPU */, 0, nullptr, &nd);
                if (e == -1) continue;
                cl::ok(e, "clGetDeviceIDs");
                if (!nd) continue;
                std::vector<cl::P> d(nd);
                cl::ok(api_->clGetDeviceIDs(p, 4, nd, d.data(), nullptr), "clGetDeviceIDs");
                devices.insert(devices.end(), d.begin(), d.end());
            }
            if (index >= devices.size())
                throw std::runtime_error("Requested OpenCL GPU index not found");
            dev_ = devices[index];

            caps_.name = dev_string(0x102B);
            caps_.vendor = dev_string(0x102C);
            caps_.driver_info = dev_string(0x102D) + " / " + dev_string(0x102F);
            caps_.backend = "opencl";
            caps_.is_gpu = true;
            caps_.supports_device_events = true;
            caps_.supports_pinned_host = false;
            cl::U cu = 0;
            cl::ok(api_->clGetDeviceInfo(dev_, 0x1002, sizeof(cu), &cu, nullptr), "CUs");
            caps_.compute_units = cu;
            size wg = 0;
            cl::ok(api_->clGetDeviceInfo(dev_, 0x1004, sizeof(wg), &wg, nullptr), "max_wg");
            caps_.max_workgroup = wg;
            cl::L lmem = 0, gmem = 0;
            cl::ok(api_->clGetDeviceInfo(dev_, 0x1023, sizeof(lmem), &lmem, nullptr), "local_mem");
            cl::ok(api_->clGetDeviceInfo(dev_, 0x101F, sizeof(gmem), &gmem, nullptr), "global_mem");
            caps_.shared_mem_per_block = size(lmem);
            caps_.global_mem_bytes = size(gmem);
            std::string exts = dev_string(0x1030);
            caps_.supports_fp16 = (exts.find("cl_khr_fp16") != std::string::npos);

            cl::I e = 0;
            ctx_ = api_->clCreateContext(nullptr, 1, &dev_, nullptr, nullptr, &e);
            cl::ok(e, "clCreateContext");
            // CL_QUEUE_PROFILING_ENABLE = 1 << 1
            q_ = api_->clCreateCommandQueue(ctx_, dev_, 2, &e);
            cl::ok(e, "clCreateCommandQueue");

            compile(cfg);
        } catch (...) {
            release_all();
            throw;
        }
    }

    ~OpenCLDevice() override { release_all(); }

    std::string name() const override {
        return "OpenCL: " + caps_.name + " [" + cfg_.label() + "]";
    }

    DeviceCaps caps() const override { return caps_; }
    double last_compile_ms() const override { return last_compile_ms_; }
    double last_kernel_ms() const override { return last_kernel_ms_; }
    double last_h2d_ms() const override { return last_h2d_ms_; }
    double last_d2h_ms() const override { return last_d2h_ms_; }

    void set_gemm_config(const GemmConfig& cfg) override {
        compile(cfg);
    }
    GemmConfig gemm_config() const override { return cfg_; }

    void sync() override {
        cl::ok(api_->clFinish(q_), "clFinish");
    }

protected:
    BufferPtr allocate_bytes(size n, size bytes) override {
        cl::I e = 0;
        cl::P h = api_->clCreateBuffer(ctx_, 1 /* CL_MEM_READ_WRITE */, bytes, nullptr, &e);
        cl::ok(e, "clCreateBuffer");
        try {
            return std::make_unique<cl::Mem>(this, n, bytes, api_, h);
        } catch (...) {
            api_->clReleaseMemObject(h);
            throw;
        }
    }

    void write_bytes(Buffer& b, const void* p, size bytes) override {
        cl::P ev = nullptr;
        cl::ok(api_->clEnqueueWriteBuffer(q_, ptr(b), 1, 0, bytes, p, 0, nullptr, &ev), "upload");
        if (ev) last_h2d_ms_ = event_ms(ev);
    }

    void read_bytes(const Buffer& b, void* p, size bytes) override {
        cl::P ev = nullptr;
        cl::ok(api_->clEnqueueReadBuffer(q_, ptr(b), 1, 0, bytes, p, 0, nullptr, &ev), "download");
        if (ev) last_d2h_ms_ = event_ms(ev);
    }

    void add_impl(const Buffer& a, const Buffer& b, Buffer& c, size n) override {
        cl::P ev = nullptr;
        if (n % 4 == 0 && cfg_.vec == 4) {
            cl::L n4 = n / 4;
            set_arg(k_add4_, 0, ptr(a));
            set_arg(k_add4_, 1, ptr(b));
            set_arg(k_add4_, 2, ptr(c));
            set_arg(k_add4_, 3, n4);
            size global = ((n4 + 255) / 256) * 256;
            size local = 256;
            cl::ok(api_->clEnqueueNDRangeKernel(q_, k_add4_, 1, nullptr, &global, &local, 0, nullptr, &ev), "vadd_vec4");
        } else {
            cl::L ln = n;
            set_arg(k_add_, 0, ptr(a));
            set_arg(k_add_, 1, ptr(b));
            set_arg(k_add_, 2, ptr(c));
            set_arg(k_add_, 3, ln);
            size global = ((n + 255) / 256) * 256;
            size local = 256;
            cl::ok(api_->clEnqueueNDRangeKernel(q_, k_add_, 1, nullptr, &global, &local, 0, nullptr, &ev), "vadd");
        }
        if (ev) last_kernel_ms_ = event_ms(ev);
    }

    void bias_relu_impl(const Buffer& x, const Buffer& bias, Buffer& y,
                        size m, size n) override {
        set_arg(k_bias_relu_, 0, ptr(x));
        set_arg(k_bias_relu_, 1, ptr(bias));
        set_arg(k_bias_relu_, 2, ptr(y));
        set_arg(k_bias_relu_, 3, cl::L(m));
        set_arg(k_bias_relu_, 4, cl::L(n));
        size local[2] = {16, 16};
        size global[2] = {((n + 15) / 16) * 16, ((m + 15) / 16) * 16};
        cl::P ev = nullptr;
        cl::ok(api_->clEnqueueNDRangeKernel(q_, k_bias_relu_, 2, nullptr, global, local, 0, nullptr, &ev), "bias_relu");
        if (ev) last_kernel_ms_ = event_ms(ev);
    }

    void reduce_sum_impl(const Buffer& a, Buffer& out, size n) override {
        size blocks = (n + 511) / 512;
        if (blocks == 0) blocks = 1;
        auto tmp = allocate_bytes(blocks, blocks * sizeof(float));
        set_arg(k_reduce_, 0, ptr(a));
        set_arg(k_reduce_, 1, ptr(*tmp));
        set_arg(k_reduce_, 2, cl::L(n));
        size local = 256;
        size global = blocks * 256;
        cl::P ev = nullptr;
        cl::ok(api_->clEnqueueNDRangeKernel(q_, k_reduce_, 1, nullptr, &global, &local, 0, nullptr, &ev), "reduce_sum");
        if (ev) last_kernel_ms_ = event_ms(ev);
        std::vector<float> partials(blocks);
        read_bytes(*tmp, partials.data(), blocks * sizeof(float));
        double total = 0.0;
        for (float v : partials) total += double(v);
        float res = float(total);
        write_bytes(out, &res, sizeof(float));
    }

    void launch_gemm(cl::P kernel, const Buffer& a, const Buffer& b,
                     const Buffer* bias, Buffer& c, size m, size n, size k) {
        cl::P bp = bias ? ptr(*bias) : ptr(c); // unused when !fuse
        set_arg(kernel, 0, ptr(a));
        set_arg(kernel, 1, ptr(b));
        set_arg(kernel, 2, ptr(c));
        set_arg(kernel, 3, bp);
        set_arg(kernel, 4, cl::L(m));
        set_arg(kernel, 5, cl::L(n));
        set_arg(kernel, 6, cl::L(k));
        size tx = cfg_.threads_x();
        size ty = cfg_.threads_y();
        size gx = ((n + cfg_.bn - 1) / cfg_.bn) * tx;
        size gy = ((m + cfg_.bm - 1) / cfg_.bm) * ty;
        size global[2] = {gx, gy};
        size local[2] = {tx, ty};
        cl::P ev = nullptr;
        cl::ok(api_->clEnqueueNDRangeKernel(q_, kernel, 2, nullptr, global, local, 0, nullptr, &ev), "gemm");
        if (ev) last_kernel_ms_ = event_ms(ev);
    }

    void gemm_impl(const Buffer& a, const Buffer& b, Buffer& c,
                   size m, size n, size k) override {
        launch_gemm(k_gemm_, a, b, nullptr, c, m, n, k);
    }

    void gemm_bias_relu_impl(const Buffer& a, const Buffer& b, const Buffer& bias,
                             Buffer& c, size m, size n, size k) override {
        if (!k_gemm_br_) {
            // Fallback for simple TM=1,TN=1 baseline config: unfused (sum both kernel event times)
            gemm_impl(a, b, c, m, n, k);
            double t1 = last_kernel_ms_;
            bias_relu_impl(c, bias, c, m, n);
            last_kernel_ms_ = t1 + last_kernel_ms_;
            return;
        }
        launch_gemm(k_gemm_br_, a, b, &bias, c, m, n, k);
    }
};

std::unique_ptr<Device> make_opencl_device(unsigned index, const GemmConfig& cfg) {
    return std::make_unique<OpenCLDevice>(index, cfg);
}

} // namespace ugpu
