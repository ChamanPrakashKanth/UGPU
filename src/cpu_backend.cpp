#include "ugpu/runtime.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace ugpu {
namespace {

struct HostBuffer final : Buffer {
    std::vector<uint8_t> data;
    HostBuffer(const void* o, size count_elems, size byte_len)
        : Buffer(o, count_elems, byte_len), data(byte_len, 0) {}
    float* f32() { return reinterpret_cast<float*>(data.data()); }
    const float* f32() const { return reinterpret_cast<const float*>(data.data()); }
};

class CPUDevice final : public Device {
    int mode_; // 0=scalar, 1=row-streaming, 2=blocked AVX2+FMA+OpenMP
    mutable double last_kernel_ms_ = 0.0;

    static const float* fptr(const Buffer& b) {
        return static_cast<const HostBuffer&>(b).f32();
    }
    static float* fptr(Buffer& b) {
        return static_cast<HostBuffer&>(b).f32();
    }

public:
    explicit CPUDevice(int mode) : mode_(mode) {}

    std::string name() const override {
        if (mode_ == 0) return "CPU scalar reference (1T)";
        if (mode_ == 1) return "CPU row-streaming (1T)";
#if defined(__AVX2__) && defined(__FMA__)
        return "CPU blocked AVX2+FMA+OpenMP";
#else
        return "CPU blocked OpenMP";
#endif
    }

    DeviceCaps caps() const override {
        DeviceCaps c;
        c.name = name();
        c.backend = "cpu";
        c.vendor = "host";
        c.driver_info = "g++ -O3";
        c.is_gpu = false;
        c.supports_device_events = false;
        c.supports_pinned_host = false;
        c.supports_fp16 = false;
        c.warp_size = 8; // AVX2 256-bit = 8x FP32
        return c;
    }

    double last_kernel_ms() const override { return last_kernel_ms_; }

    void sync() override {}

protected:
    BufferPtr allocate_bytes(size n, size bytes) override {
        return std::make_unique<HostBuffer>(this, n, bytes);
    }

    void write_bytes(Buffer& b, const void* p, size bytes) override {
        std::memcpy(static_cast<HostBuffer&>(b).data.data(), p, bytes);
    }

    void read_bytes(const Buffer& b, void* p, size bytes) override {
        std::memcpy(p, static_cast<const HostBuffer&>(b).data.data(), bytes);
    }

    void add_impl(const Buffer& a, const Buffer& b, Buffer& c, size n) override {
        auto t0 = std::chrono::steady_clock::now();
        const float* x = fptr(a);
        const float* y = fptr(b);
        float* z = fptr(c);
        if (mode_ == 2) {
            #pragma omp parallel for schedule(static) if(n >= 65536)
            for (size i = 0; i < n; ++i) z[i] = x[i] + y[i];
        } else {
            for (size i = 0; i < n; ++i) z[i] = x[i] + y[i];
        }
        last_kernel_ms_ = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }

    void bias_relu_impl(const Buffer& x, const Buffer& bias, Buffer& y,
                        size m, size n) override {
        auto t0 = std::chrono::steady_clock::now();
        const float* xp = fptr(x);
        const float* bp = fptr(bias);
        float* yp = fptr(y);
        #pragma omp parallel for schedule(static) if(m * n >= 65536)
        for (size i = 0; i < m; ++i) {
            const float* xr = xp + i * n;
            float* yr = yp + i * n;
            for (size j = 0; j < n; ++j) {
                float v = xr[j] + bp[j];
                yr[j] = v > 0.0f ? v : 0.0f;
            }
        }
        last_kernel_ms_ = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }

    void reduce_sum_impl(const Buffer& a, Buffer& out, size n) override {
        auto t0 = std::chrono::steady_clock::now();
        const float* x = fptr(a);
        double s = 0.0;
        #pragma omp parallel for reduction(+:s) schedule(static) if(n >= 65536)
        for (size i = 0; i < n; ++i) s += double(x[i]);
        fptr(out)[0] = float(s);
        last_kernel_ms_ = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }

    void gemm_impl(const Buffer& a, const Buffer& b, Buffer& c,
                   size m, size n, size k) override {
        gemm_core(a, b, nullptr, false, c, m, n, k);
    }

    void gemm_bias_relu_impl(const Buffer& a, const Buffer& b, const Buffer& bias,
                             Buffer& c, size m, size n, size k) override {
        gemm_core(a, b, &bias, true, c, m, n, k);
    }

    void gemm_core(const Buffer& a, const Buffer& b, const Buffer* bias,
                   bool relu, Buffer& c, size m, size n, size k) {
        auto t0 = std::chrono::steady_clock::now();
        const float* A = fptr(a);
        const float* B = fptr(b);
        const float* BI = bias ? fptr(*bias) : nullptr;
        float* C = fptr(c);

        if (mode_ == 0) {
            for (size i = 0; i < m; ++i) {
                for (size j = 0; j < n; ++j) {
                    float s = 0.0f;
                    for (size t = 0; t < k; ++t) s += A[i * k + t] * B[t * n + j];
                    if (BI) s += BI[j];
                    if (relu && s < 0.0f) s = 0.0f;
                    C[i * n + j] = s;
                }
            }
        } else if (mode_ == 1) {
            std::fill_n(C, m * n, 0.0f);
            for (size i = 0; i < m; ++i) {
                for (size t = 0; t < k; ++t) {
                    const float v = A[i * k + t];
                    for (size j = 0; j < n; ++j) C[i * n + j] += v * B[t * n + j];
                }
                if (BI || relu) {
                    for (size j = 0; j < n; ++j) {
                        float s = C[i * n + j];
                        if (BI) s += BI[j];
                        if (relu && s < 0.0f) s = 0.0f;
                        C[i * n + j] = s;
                    }
                }
            }
        } else {
            // Cache-blocked i-k-j with AVX2+FMA and OpenMP over row tiles
            std::fill_n(C, m * n, 0.0f);
            constexpr size BM = 64;
            constexpr size BK = 64;
            constexpr size BN = 128;

            #pragma omp parallel for schedule(static) if(m * n * k >= 131072)
            for (size i0 = 0; i0 < m; i0 += BM) {
                size imax = std::min(i0 + BM, m);
                for (size k0 = 0; k0 < k; k0 += BK) {
                    size kmax = std::min(k0 + BK, k);
                    for (size j0 = 0; j0 < n; j0 += BN) {
                        size jmax = std::min(j0 + BN, n);
                        for (size i = i0; i < imax; ++i) {
                            float* crow = C + i * n;
                            for (size t = k0; t < kmax; ++t) {
                                const float av = A[i * k + t];
                                const float* brow = B + t * n;
                                size j = j0;
#if defined(__AVX2__) && defined(__FMA__)
                                const __m256 va = _mm256_set1_ps(av);
                                for (; j + 8 <= jmax; j += 8) {
                                    __m256 vc = _mm256_loadu_ps(crow + j);
                                    __m256 vb = _mm256_loadu_ps(brow + j);
                                    vc = _mm256_fmadd_ps(va, vb, vc);
                                    _mm256_storeu_ps(crow + j, vc);
                                }
#endif
                                for (; j < jmax; ++j) {
                                    crow[j] += av * brow[j];
                                }
                            }
                        }
                    }
                }
                if (BI || relu) {
                    for (size i = i0; i < imax; ++i) {
                        float* crow = C + i * n;
                        for (size j = 0; j < n; ++j) {
                            float s = crow[j];
                            if (BI) s += BI[j];
                            if (relu && s < 0.0f) s = 0.0f;
                            crow[j] = s;
                        }
                    }
                }
            }
        }
        last_kernel_ms_ = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
};

} // namespace

std::unique_ptr<Device> make_cpu_device(int mode) {
    return std::make_unique<CPUDevice>(mode);
}

} // namespace ugpu
