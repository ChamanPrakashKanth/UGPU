#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ugpu {

using size = std::size_t;

inline size checked_mul(size a, size b) {
    if (a && b > std::numeric_limits<size>::max() / a) {
        throw std::overflow_error("size overflow");
    }
    return a * b;
}

enum class DType : uint8_t {
    F32 = 0,
    F16 = 1,
};

inline size dtype_bytes(DType t) {
    return (t == DType::F16) ? 2 : 4;
}

enum class Epilogue : uint8_t {
    None = 0,
    BiasReLU = 1,
};

struct GemmConfig {
    uint32_t bm = 64;        // Tile rows in C
    uint32_t bn = 64;        // Tile cols in C
    uint32_t bk = 16;        // Tile depth along K
    uint32_t tm = 4;         // Outputs per thread along M
    uint32_t tn = 4;         // Outputs per thread along N
    uint32_t vec = 1;        // Vector load width (1 or 4)
    bool double_buffer = false;
    bool transpose_a = true; // Store A tile transposed in shared memory [bk][bm]
    bool fast_math = false;
    Epilogue epilogue = Epilogue::None;
    DType dtype = DType::F32;

    uint32_t threads_x() const { return bn / tn; }
    uint32_t threads_y() const { return bm / tm; }
    uint32_t block_threads() const { return threads_x() * threads_y(); }
    size shared_bytes() const {
        size elem = dtype_bytes(dtype);
        size stages = double_buffer ? 2 : 1;
        // Pad by 1 float (4 bytes) when transposing A to avoid bank conflicts
        size a_elems = transpose_a ? size(bk) * (bm + (dtype == DType::F32 ? 1 : 0))
                                   : size(bm) * bk;
        size b_elems = size(bk) * bn;
        return stages * (a_elems + b_elems) * elem;
    }

    std::string label() const {
        return "BM" + std::to_string(bm) + "_BN" + std::to_string(bn) +
               "_BK" + std::to_string(bk) + "_TM" + std::to_string(tm) +
               "_TN" + std::to_string(tn) + "_V" + std::to_string(vec) +
               (double_buffer ? "_DB" : "") +
               (epilogue == Epilogue::BiasReLU ? "_BiasReLU" : "") +
               (dtype == DType::F16 ? "_F16" : "_F32");
    }

    bool valid(size max_threads, size max_shared) const {
        if (!bm || !bn || !bk || !tm || !tn) return false;
        if (bm % tm != 0 || bn % tn != 0) return false;
        if (vec != 1 && vec != 2 && vec != 4) return false;
        uint32_t tx = threads_x(), ty = threads_y();
        if (!tx || !ty) return false;
        size total_t = size(tx) * ty;
        if (total_t > max_threads) return false;
        if (shared_bytes() > max_shared) return false;
        if (double_buffer && bk < 4) return false;
        return true;
    }
};

struct TimingStats {
    double median_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    double mean_ms = 0.0;
    size_t samples = 0;
};

struct DeviceCaps {
    std::string name;
    std::string backend;
    std::string vendor;
    std::string driver_info;
    uint32_t compute_units = 0;
    uint32_t warp_size = 0;
    size max_workgroup = 0;
    size shared_mem_per_block = 0;
    size global_mem_bytes = 0;
    bool supports_fp16 = false;
    bool supports_device_events = false;
    bool supports_pinned_host = false;
    bool supports_warp_shuffle = false;
    bool is_gpu = false;
};

struct Buffer {
    const void* owner;
    size n;       // number of elements (in sizeof(float) or dtype units)
    size bytes;   // byte capacity
    Buffer(const void* o, size count_elems, size byte_len)
        : owner(o), n(count_elems), bytes(byte_len) {}
    virtual ~Buffer() = default;
};

using BufferPtr = std::unique_ptr<Buffer>;

struct HostPinnedBuffer {
    void* ptr = nullptr;
    size bytes = 0;
    bool pinned = false;
    std::function<void(void*)> deleter;

    HostPinnedBuffer() = default;
    HostPinnedBuffer(void* p, size b, bool pin, std::function<void(void*)> d)
        : ptr(p), bytes(b), pinned(pin), deleter(std::move(d)) {}
    ~HostPinnedBuffer() {
        if (ptr && deleter) deleter(ptr);
    }
    HostPinnedBuffer(const HostPinnedBuffer&) = delete;
    HostPinnedBuffer& operator=(const HostPinnedBuffer&) = delete;
    HostPinnedBuffer(HostPinnedBuffer&& o) noexcept
        : ptr(o.ptr), bytes(o.bytes), pinned(o.pinned), deleter(std::move(o.deleter)) {
        o.ptr = nullptr;
        o.bytes = 0;
        o.pinned = false;
    }
    HostPinnedBuffer& operator=(HostPinnedBuffer&& o) noexcept {
        if (this != &o) {
            if (ptr && deleter) deleter(ptr);
            ptr = o.ptr;
            bytes = o.bytes;
            pinned = o.pinned;
            deleter = std::move(o.deleter);
            o.ptr = nullptr;
            o.bytes = 0;
            o.pinned = false;
        }
        return *this;
    }
    float* as_f32() { return static_cast<float*>(ptr); }
    const float* as_f32() const { return static_cast<const float*>(ptr); }
};

class Device {
public:
    virtual ~Device() = default;
    virtual std::string name() const = 0;
    virtual DeviceCaps caps() const = 0;
    virtual double last_compile_ms() const { return 0.0; }
    virtual double last_kernel_ms() const { return 0.0; }
    virtual double last_h2d_ms() const { return 0.0; }
    virtual double last_d2h_ms() const { return 0.0; }

    BufferPtr alloc(size n) {
        if (!n) throw std::invalid_argument("zero length buffer");
        return allocate_bytes(n, checked_mul(n, sizeof(float)));
    }
    BufferPtr alloc_bytes(size n, size bytes) {
        if (!n || !bytes) throw std::invalid_argument("zero length buffer");
        return allocate_bytes(n, bytes);
    }

    void upload(Buffer& b, const float* p, size n) {
        check(b, n);
        if (!p) throw std::invalid_argument("null source");
        write_bytes(b, p, checked_mul(n, sizeof(float)));
    }
    void download(const Buffer& b, float* p, size n) {
        check(b, n);
        if (!p) throw std::invalid_argument("null destination");
        read_bytes(b, p, checked_mul(n, sizeof(float)));
    }
    void upload_bytes(Buffer& b, const void* p, size bytes) {
        if (b.owner != this || bytes > b.bytes || !bytes)
            throw std::invalid_argument("invalid buffer or byte size");
        if (!p) throw std::invalid_argument("null source");
        write_bytes(b, p, bytes);
    }
    void download_bytes(const Buffer& b, void* p, size bytes) {
        if (b.owner != this || bytes > b.bytes || !bytes)
            throw std::invalid_argument("invalid buffer or byte size");
        if (!p) throw std::invalid_argument("null destination");
        read_bytes(b, p, bytes);
    }

    void add(const Buffer& a, const Buffer& b, Buffer& c, size n) {
        check(a, n);
        check(b, n);
        check(c, n);
        add_impl(a, b, c, n);
    }

    void bias_relu(const Buffer& x, const Buffer& bias, Buffer& y, size m, size n) {
        if (!m || !n) throw std::invalid_argument("zero dimension");
        check(x, checked_mul(m, n));
        check(bias, n);
        check(y, checked_mul(m, n));
        bias_relu_impl(x, bias, y, m, n);
    }

    void gemm(const Buffer& a, const Buffer& b, Buffer& c, size m, size n, size k) {
        if (!m || !n || !k) throw std::invalid_argument("zero matrix dimension");
        check(a, checked_mul(m, k));
        check(b, checked_mul(k, n));
        check(c, checked_mul(m, n));
        if (&a == &c || &b == &c)
            throw std::invalid_argument("GEMM output aliases input");
        gemm_impl(a, b, c, m, n, k);
    }

    void gemm_bias_relu(const Buffer& a, const Buffer& b, const Buffer& bias,
                        Buffer& c, size m, size n, size k) {
        if (!m || !n || !k) throw std::invalid_argument("zero matrix dimension");
        check(a, checked_mul(m, k));
        check(b, checked_mul(k, n));
        check(bias, n);
        check(c, checked_mul(m, n));
        if (&a == &c || &b == &c || &bias == &c)
            throw std::invalid_argument("GEMM output aliases input");
        gemm_bias_relu_impl(a, b, bias, c, m, n, k);
    }

    void reduce_sum(const Buffer& a, Buffer& out, size n) {
        check(a, n);
        check(out, 1);
        reduce_sum_impl(a, out, n);
    }

    virtual void set_gemm_config(const GemmConfig& cfg) {
        (void)cfg;
        throw std::runtime_error("backend does not support configurable GEMM");
    }
    virtual GemmConfig gemm_config() const { return GemmConfig{}; }
    virtual bool supports_fp16_gemm() const { return false; }
    virtual void gemm_fp16(const Buffer& a, const Buffer& b, Buffer& c,
                           size m, size n, size k) {
        (void)a; (void)b; (void)c; (void)m; (void)n; (void)k;
        throw std::runtime_error("FP16 GEMM not supported on this backend");
    }

    virtual HostPinnedBuffer alloc_pinned(size bytes) {
        void* p = std::malloc(bytes);
        if (!p) throw std::bad_alloc();
        return HostPinnedBuffer(p, bytes, false, [](void* ptr) { std::free(ptr); });
    }

    virtual void sync() = 0;

protected:
    void check(const Buffer& b, size n) const {
        if (b.owner != this || n > b.n || !n)
            throw std::invalid_argument("invalid buffer or size");
    }
    virtual BufferPtr allocate_bytes(size n, size bytes) = 0;
    virtual void write_bytes(Buffer&, const void*, size) = 0;
    virtual void read_bytes(const Buffer&, void*, size) = 0;
    virtual void add_impl(const Buffer&, const Buffer&, Buffer&, size) = 0;
    virtual void bias_relu_impl(const Buffer&, const Buffer&, Buffer&, size, size) {
        throw std::runtime_error("bias_relu not implemented on this backend");
    }
    virtual void gemm_impl(const Buffer&, const Buffer&, Buffer&, size, size, size) = 0;
    virtual void gemm_bias_relu_impl(const Buffer&, const Buffer&, const Buffer&,
                                     Buffer&, size, size, size) {
        throw std::runtime_error("fused gemm_bias_relu not implemented on this backend");
    }
    virtual void reduce_sum_impl(const Buffer&, Buffer&, size) {
        throw std::runtime_error("reduce_sum not implemented on this backend");
    }
};

// Factories
std::unique_ptr<Device> make_cpu_device(int mode = 2); // 0=scalar, 1=row-streaming, 2=AVX2+OpenMP blocked
std::unique_ptr<Device> make_opencl_device(unsigned index = 0, const GemmConfig& cfg = GemmConfig{16, 16, 16, 1, 1, 1, false, false, false});
std::unique_ptr<Device> make_cuda_drv_device(unsigned index = 0, const GemmConfig& cfg = GemmConfig{16, 16, 16, 1, 1, 1, false, false, false});
std::unique_ptr<Device> make_vulkan_device(unsigned index = 0);

} // namespace ugpu
