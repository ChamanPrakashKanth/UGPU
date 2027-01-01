#include "ugpu/ir.hpp"
#include "ugpu/runtime.hpp"
#include "ugpu/verify.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace ugpu;
using namespace ugpu::verify;
using Clock = std::chrono::steady_clock;

namespace {

template <class F>
void expect_reject(F fn, const char* label) {
    bool rejected = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected) {
        throw std::runtime_error(std::string("Expected rejection failed: ") + label);
    }
}

void print_caps(const Device& d) {
    auto c = d.caps();
    std::cout << "BACKEND: " << d.name() << "\n"
              << "  vendor=" << c.vendor << " driver=" << c.driver_info
              << " CUs=" << c.compute_units << " warp=" << c.warp_size
              << " max_wg=" << c.max_workgroup
              << " smem=" << (c.shared_mem_per_block / 1024) << "KB"
              << " vram=" << (c.global_mem_bytes / (1024 * 1024)) << "MB"
              << " fp16=" << (c.supports_fp16 ? "yes" : "no")
              << " events=" << (c.supports_device_events ? "yes" : "no")
              << " pinned=" << (c.supports_pinned_host ? "yes" : "no")
              << " shfl=" << (c.supports_warp_shuffle ? "yes" : "no")
              << " compile_ms=" << std::fixed << std::setprecision(3) << d.last_compile_ms()
              << "\n";
}

void run_tests(Device& d, bool test_extra = true) {
    unsigned cases = 0;

    // 1. Vector add (including in-place aliasing & non-multiples)
    for (size_t n : {1ul, 7ul, 255ul, 256ul, 257ul, 4099ul}) {
        auto x = random_f32(n, 42);
        auto y = random_f32(n, 51);
        F32Vec z(n), exp(n);
        for (size_t i = 0; i < n; ++i) exp[i] = x[i] + y[i];
        auto a = d.alloc(n), b = d.alloc(n), c = d.alloc(n);
        d.upload(*a, x.data(), n);
        d.upload(*b, y.data(), n);
        d.add(*a, *b, *c, n);
        d.download(*c, z.data(), n);
        check_close(z, exp, 1e-6f, 1e-6f, "vadd");
        d.add(*a, *b, *a, n); // in-place
        d.download(*a, z.data(), n);
        check_close(z, exp, 1e-6f, 1e-6f, "vadd_inplace");
        ++cases;
    }

    // 2. GEMM + fused GEMM+Bias+ReLU across aligned and unaligned shapes
    std::vector<std::array<size_t, 3>> shapes = {
        {1, 1, 1}, {3, 5, 7}, {16, 16, 16}, {17, 19, 23},
        {31, 33, 65}, {65, 7, 129}, {128, 128, 128}
    };
    float max_gemm_err = 0.0f;
    for (auto sh : shapes) {
        auto [m, n, k] = sh;
        auto x = random_f32(m * k, 72);
        auto y = random_f32(k * n, 83);
        auto bi = random_f32(n, 91, -0.5f, 0.5f);
        F32Vec z(m * n);
        auto a = d.alloc(x.size()), b = d.alloc(y.size()), c = d.alloc(z.size());
        d.upload(*a, x.data(), x.size());
        d.upload(*b, y.data(), y.size());
        d.gemm(*a, *b, *c, m, n, k);
        d.download(*c, z.data(), z.size());
        auto ref = ref_gemm(x, y, m, n, k);
        auto em = check_close(z, ref, 2e-4f, 2e-5f, "gemm");
        max_gemm_err = std::max(max_gemm_err, em.max_abs);

        if (test_extra) {
            auto dbias = d.alloc(n);
            d.upload(*dbias, bi.data(), n);
            d.gemm_bias_relu(*a, *b, *dbias, *c, m, n, k);
            d.download(*c, z.data(), z.size());
            auto ref_br = ref_gemm(x, y, m, n, k, &bi, true);
            check_close(z, ref_br, 2e-4f, 2e-5f, "gemm_bias_relu");
        }
        ++cases;
    }

    // 3. Reduction sum
    if (test_extra) {
        for (size_t n : {1ul, 31ul, 32ul, 256ul, 513ul, 4099ul, 65536ul}) {
            auto x = random_f32(n, 123, -0.5f, 0.5f);
            double exp = 0.0;
            for (float v : x) exp += double(v);
            auto a = d.alloc(n), out = d.alloc(1);
            d.upload(*a, x.data(), n);
            d.reduce_sum(*a, *out, n);
            float got = 0.0f;
            d.download(*out, &got, 1);
            float tol = 1e-3f + 1e-4f * float(std::abs(exp));
            if (!std::isfinite(got) || std::abs(got - float(exp)) > tol) {
                throw std::runtime_error("reduce_sum mismatch n=" + std::to_string(n) +
                                         " got=" + std::to_string(got) +
                                         " exp=" + std::to_string(exp));
            }
            ++cases;
        }
    }

    // 4. FP16 GEMM (if supported by backend)
    float fp16_err = -1.0f;
    if (test_extra && d.supports_fp16_gemm()) {
        size_t m = 65, n = 67, k = 129;
        auto x = random_f32(m * k, 201, -0.5f, 0.5f);
        auto y = random_f32(k * n, 202, -0.5f, 0.5f);
        std::vector<uint16_t> xh(x.size()), yh(y.size());
        for (size_t i = 0; i < x.size(); ++i) xh[i] = f32_to_f16(x[i]);
        for (size_t i = 0; i < y.size(); ++i) yh[i] = f32_to_f16(y[i]);
        auto ah = d.alloc_bytes(xh.size(), xh.size() * 2);
        auto bh = d.alloc_bytes(yh.size(), yh.size() * 2);
        auto c = d.alloc(m * n);
        d.upload_bytes(*ah, xh.data(), xh.size() * 2);
        d.upload_bytes(*bh, yh.data(), yh.size() * 2);
        d.gemm_fp16(*ah, *bh, *c, m, n, k);
        F32Vec z(m * n);
        d.download(*c, z.data(), z.size());
        // Compare against reference using rounded FP16 inputs
        F32Vec xr(x.size()), yr(y.size());
        for (size_t i = 0; i < x.size(); ++i) xr[i] = f16_to_f32(xh[i]);
        for (size_t i = 0; i < y.size(); ++i) yr[i] = f16_to_f32(yh[i]);
        auto ref = ref_gemm(xr, yr, m, n, k);
        auto em = check_close(z, ref, 1e-3f, 1e-3f, "gemm_fp16");
        fp16_err = em.max_abs;
        ++cases;
    }

    // 5. Invalid-input rejection tests
    auto p = d.alloc(4), q = d.alloc(4);
    auto other = make_cpu_device(1);
    auto foreign = other->alloc(4);
    float dummy[4] = {};
    expect_reject([&] { d.alloc(0); }, "alloc(0)");
    expect_reject([&] { d.upload(*p, dummy, 5); }, "upload overflow");
    expect_reject([&] { d.upload(*p, nullptr, 1); }, "upload null");
    expect_reject([&] { d.add(*p, *foreign, *q, 4); }, "foreign buffer");
    expect_reject([&] { d.gemm(*p, *q, *p, 2, 2, 2); }, "gemm alias");
    expect_reject([&] { d.gemm(*p, *q, *q, 0, 2, 2); }, "gemm zero dim");

    std::cout << "PASS " << d.name() << ": " << cases << " cases, 6 rejections"
              << ", max_gemm_abs_err=" << std::scientific << std::setprecision(2) << max_gemm_err;
    if (fp16_err >= 0.0f) std::cout << ", max_fp16_abs_err=" << fp16_err;
    std::cout << std::fixed << "\n";
}

void print_stats_line(const std::string& label, const TimingStats& kstats,
                      const TimingStats& wstats, double metric, const char* unit) {
    std::cout << std::fixed << std::setprecision(4)
              << "  " << std::left << std::setw(24) << label
              << " kern_med=" << std::setw(9) << kstats.median_ms
              << " p95=" << std::setw(9) << kstats.p95_ms
              << " wall_med=" << std::setw(9) << wstats.median_ms
              << " " << unit << "=" << std::setprecision(2) << metric << "\n";
}

template <class F>
std::pair<TimingStats, TimingStats> measure(Device& d, F fn, int warmups, int reps) {
    for (int i = 0; i < warmups; ++i) { fn(); d.sync(); }
    std::vector<double> kern, wall;
    kern.reserve(reps);
    wall.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        auto t0 = Clock::now();
        fn();
        d.sync();
        double w = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        wall.push_back(w);
        kern.push_back(d.last_kernel_ms() > 0.0 ? d.last_kernel_ms() : w);
    }
    return {compute_stats(kern), compute_stats(wall)};
}

void run_bench(Device& d, size_t n, size_t side, int reps) {
    std::cout << "\n--- BENCHMARK: " << d.name() << " (n=" << n << ", side=" << side << ", reps=" << reps << ") ---\n";

    // 1. Vector Add
    {
        auto x = random_f32(n, 100);
        auto y = random_f32(n, 101);
        F32Vec z(n), exp(n);
        for (size_t i = 0; i < n; ++i) exp[i] = x[i] + y[i];
        auto a = d.alloc(n), b = d.alloc(n), c = d.alloc(n);
        d.upload(*a, x.data(), n);
        d.upload(*b, y.data(), n);
        auto [ks, ws] = measure(d, [&] { d.add(*a, *b, *c, n); }, 3, reps);
        d.download(*c, z.data(), n);
        check_close(z, exp, 1e-6f, 1e-6f, "bench_vadd");
        double gbps = 3.0 * double(n) * 4.0 / (ks.median_ms * 1e6);
        print_stats_line("ADD_F32", ks, ws, gbps, "GB/s");

        // Transfer benchmark: pageable vs pinned (if supported)
        std::vector<double> h2d_p, d2h_p;
        for (int i = 0; i < reps; ++i) {
            d.upload(*a, x.data(), n);
            h2d_p.push_back(d.last_h2d_ms());
            d.download(*c, z.data(), n);
            d2h_p.push_back(d.last_d2h_ms());
        }
        auto h2ds = compute_stats(h2d_p);
        auto d2hs = compute_stats(d2h_p);
        double bytes_gb = double(n) * 4.0 / 1e6;
        if (h2ds.median_ms > 0.0) {
            std::cout << std::fixed << std::setprecision(4)
                      << "  " << std::left << std::setw(24) << "XFER_PAGEABLE"
                      << " h2d_med=" << std::setw(9) << h2ds.median_ms
                      << " (" << std::setprecision(2) << (bytes_gb / h2ds.median_ms) << " GB/s)"
                      << std::setprecision(4) << " d2h_med=" << std::setw(9) << d2hs.median_ms
                      << " (" << std::setprecision(2) << (bytes_gb / d2hs.median_ms) << " GB/s)\n";
        }
        if (d.caps().supports_pinned_host) {
            auto px = d.alloc_pinned(n * sizeof(float));
            auto pz = d.alloc_pinned(n * sizeof(float));
            std::memcpy(px.ptr, x.data(), n * sizeof(float));
            std::vector<double> h2d_pin, d2h_pin;
            for (int i = 0; i < reps; ++i) {
                d.upload(*a, px.as_f32(), n);
                h2d_pin.push_back(d.last_h2d_ms());
                d.download(*c, pz.as_f32(), n);
                d2h_pin.push_back(d.last_d2h_ms());
            }
            auto h2d_ps = compute_stats(h2d_pin);
            auto d2h_ps = compute_stats(d2h_pin);
            std::cout << std::fixed << std::setprecision(4)
                      << "  " << std::left << std::setw(24) << "XFER_PINNED"
                      << " h2d_med=" << std::setw(9) << h2d_ps.median_ms
                      << " (" << std::setprecision(2) << (bytes_gb / h2d_ps.median_ms) << " GB/s)"
                      << std::setprecision(4) << " d2h_med=" << std::setw(9) << d2h_ps.median_ms
                      << " (" << std::setprecision(2) << (bytes_gb / d2h_ps.median_ms) << " GB/s)\n";
        }
    }

    // 2. Reduction Sum
    {
        auto x = random_f32(n, 105, -0.1f, 0.1f);
        auto a = d.alloc(n), out = d.alloc(1);
        d.upload(*a, x.data(), n);
        auto [ks, ws] = measure(d, [&] { d.reduce_sum(*a, *out, n); }, 2, reps);
        double gbps = double(n) * 4.0 / (ks.median_ms * 1e6);
        print_stats_line("REDUCE_SUM_F32", ks, ws, gbps, "GB/s");
    }

    // 3. GEMM FP32
    {
        auto x = random_f32(side * side, 102);
        auto y = random_f32(side * side, 103);
        auto bi = random_f32(side, 104, -0.5f, 0.5f);
        F32Vec z(side * side);
        auto a = d.alloc(x.size()), b = d.alloc(y.size()), c = d.alloc(z.size());
        auto dbias = d.alloc(side);
        d.upload(*a, x.data(), x.size());
        d.upload(*b, y.data(), y.size());
        d.upload(*dbias, bi.data(), side);

        auto [ks, ws] = measure(d, [&] { d.gemm(*a, *b, *c, side, side, side); }, 3, reps);
        d.download(*c, z.data(), z.size());
        auto ref = ref_gemm(x, y, side, side, side);
        check_close(z, ref, 5e-4f, 5e-5f, "bench_gemm");
        double gflops = 2.0 * double(side) * double(side) * double(side) / (ks.median_ms * 1e6);
        print_stats_line("GEMM_F32", ks, ws, gflops, "GFLOP/s");

        // Unfused vs Fused GEMM+Bias+ReLU
        auto [ku, wu] = measure(d, [&] {
            d.gemm(*a, *b, *c, side, side, side);
            d.bias_relu(*c, *dbias, *c, side, side);
        }, 3, reps);
        double gu = 2.0 * double(side) * double(side) * double(side) / (wu.median_ms * 1e6);
        print_stats_line("GEMM_UNFUSED_BR", ku, wu, gu, "GFLOP/s(wall)");

        auto [kf, wf] = measure(d, [&] {
            d.gemm_bias_relu(*a, *b, *dbias, *c, side, side, side);
        }, 3, reps);
        d.download(*c, z.data(), z.size());
        auto ref_br = ref_gemm(x, y, side, side, side, &bi, true);
        check_close(z, ref_br, 5e-4f, 5e-5f, "bench_gemm_br");
        double gf = 2.0 * double(side) * double(side) * double(side) / (kf.median_ms * 1e6);
        print_stats_line("GEMM_FUSED_BR", kf, wf, gf, "GFLOP/s");

        double fusion_speedup = wu.median_ms / wf.median_ms;
        std::cout << std::fixed << std::setprecision(3)
                  << "  -> Fused vs Unfused wall speedup: " << fusion_speedup << "x\n";

        // 4. FP16 GEMM (if supported)
        if (d.supports_fp16_gemm()) {
            std::vector<uint16_t> xh(x.size()), yh(y.size());
            for (size_t i = 0; i < x.size(); ++i) xh[i] = f32_to_f16(x[i]);
            for (size_t i = 0; i < y.size(); ++i) yh[i] = f32_to_f16(y[i]);
            auto ah = d.alloc_bytes(xh.size(), xh.size() * 2);
            auto bh = d.alloc_bytes(yh.size(), yh.size() * 2);
            d.upload_bytes(*ah, xh.data(), xh.size() * 2);
            d.upload_bytes(*bh, yh.data(), yh.size() * 2);
            auto [k16, w16] = measure(d, [&] {
                d.gemm_fp16(*ah, *bh, *c, side, side, side);
            }, 3, reps);
            d.download(*c, z.data(), z.size());
            double g16 = 2.0 * double(side) * double(side) * double(side) / (k16.median_ms * 1e6);
            print_stats_line("GEMM_F16_F32ACC", k16, w16, g16, "GFLOP/s");
        }
    }
}

void run_autotune(Device& d, size_t side, int reps) {
    std::cout << "\n--- AUTOTUNE: " << d.caps().backend << " / " << d.caps().name
              << " (side=" << side << ", reps=" << reps << ") ---\n";

    std::vector<GemmConfig> candidates = {
        {16, 16, 16, 1, 1, 1, false, false, false},
        {32, 32, 32, 1, 1, 1, false, false, false},
        {32, 32, 16, 2, 2, 1, false, true, false},
        {64, 64, 8,  4, 4, 1, false, true, false},
        {64, 64, 16, 4, 4, 1, false, true, false},
        {64, 64, 16, 4, 4, 1, true,  true, false},
        {64, 64, 32, 4, 4, 1, false, true, false},
        {128, 64, 16, 8, 4, 1, false, true, false},
        {64, 128, 16, 4, 8, 1, false, true, false},
        {128, 128, 8, 8, 8, 1, false, true, false},
        {128, 128, 16, 8, 8, 1, false, true, false},
        {128, 128, 16, 8, 8, 1, true,  true, false},
    };

    // Prepare matrices once
    auto x = random_f32(side * side, 301);
    auto y = random_f32(side * side, 302);
    auto ref = ref_gemm(x, y, side, side, side);
    F32Vec z(side * side);
    auto a = d.alloc(x.size()), b = d.alloc(y.size()), c = d.alloc(z.size());
    d.upload(*a, x.data(), x.size());
    d.upload(*b, y.data(), y.size());

    double best_gflops = 0.0;
    GemmConfig best_cfg{};

    std::cout << "config,threads,smem_bytes,compile_ms,kern_med_ms,kern_p95_ms,gflops,status\n";
    for (const auto& cfg : candidates) {
        if (!cfg.valid(d.caps().max_workgroup, d.caps().shared_mem_per_block)) {
            std::cout << cfg.label() << "," << cfg.block_threads() << ","
                      << cfg.shared_bytes() << ",0,0,0,0,SKIP_LIMITS\n";
            continue;
        }
        // Double buffer only implemented in OpenCL emitter right now; skip duplicate on CUDA-PTX
        if (d.caps().backend == "cuda-ptx" && cfg.double_buffer) {
            std::cout << cfg.label() << "," << cfg.block_threads() << ","
                      << cfg.shared_bytes() << ",0,0,0,0,SKIP_NA\n";
            continue;
        }
        try {
            d.set_gemm_config(cfg);
            auto [ks, ws] = measure(d, [&] { d.gemm(*a, *b, *c, side, side, side); }, 2, reps);
            d.download(*c, z.data(), z.size());
            check_close(z, ref, 5e-4f, 5e-5f, cfg.label().c_str());
            double gflops = 2.0 * double(side) * double(side) * double(side) / (ks.median_ms * 1e6);
            std::cout << std::fixed << std::setprecision(4)
                      << cfg.label() << "," << cfg.block_threads() << ","
                      << cfg.shared_bytes() << "," << d.last_compile_ms() << ","
                      << ks.median_ms << "," << ks.p95_ms << ","
                      << std::setprecision(2) << gflops << ",OK\n";
            if (gflops > best_gflops) {
                best_gflops = gflops;
                best_cfg = cfg;
            }
        } catch (const std::exception& e) {
            std::cout << cfg.label() << "," << cfg.block_threads() << ","
                      << cfg.shared_bytes() << ",0,0,0,0,ERR:" << e.what() << "\n";
        }
    }
    std::cout << std::fixed << std::setprecision(2)
              << "BEST: " << best_cfg.label() << " -> " << best_gflops << " GFLOP/s\n";
}

std::unique_ptr<Device> create_backend(const std::string& name, unsigned index) {
    GemmConfig base{16, 16, 16, 1, 1, 1, false, false, false};
    if (name == "cpu-ref") return make_cpu_device(0);
    if (name == "cpu-row") return make_cpu_device(1);
    if (name == "cpu") return make_cpu_device(2);
    if (name == "opencl") return make_opencl_device(index, base);
    if (name == "opencl-opt") return make_opencl_device(index, {64, 64, 32, 4, 4, 1, false, true, false});
    if (name == "opencl-128") return make_opencl_device(index, {128, 64, 16, 8, 4, 1, false, true, false});
    if (name == "cuda-ptx") return make_cuda_drv_device(index, base);
    if (name == "cuda-ptx-opt") return make_cuda_drv_device(index, {64, 64, 16, 4, 4, 1, false, true, false});
    if (name == "cuda-ptx-128") return make_cuda_drv_device(index, {128, 64, 16, 8, 4, 1, false, true, false});
    throw std::invalid_argument("Unknown backend: " + name);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string backend = argc > 1 ? argv[1] : "cpu";
        std::string mode = argc > 2 ? argv[2] : "test";
        unsigned index = argc > 3 ? unsigned(std::stoul(argv[3])) : 0;
        size_t side = argc > 4 ? std::stoull(argv[4]) : 512;
        size_t n = argc > 5 ? std::stoull(argv[5]) : 4194304;
        int reps = argc > 6 ? std::stoi(argv[6]) : 11;

        if (mode == "dump-ir") {
            GemmConfig cfg{64, 64, 16, 4, 4, 1, false, true, false};
            std::cout << "=== OPENCL C ===\n" << ir::emit_opencl_kernels(cfg) << "\n";
            std::cout << "=== PTX (sm_75) ===\n" << ir::emit_ptx_kernels(cfg, 7, 5) << "\n";
            return 0;
        }

        auto d = create_backend(backend, index);
        print_caps(*d);

        if (mode == "test") {
            run_tests(*d);
        } else if (mode == "bench") {
            run_tests(*d);
            run_bench(*d, n, side, reps);
        } else if (mode == "tune") {
            run_autotune(*d, side, reps);
        } else {
            throw std::invalid_argument("mode must be test, bench, tune, or dump-ir");
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
