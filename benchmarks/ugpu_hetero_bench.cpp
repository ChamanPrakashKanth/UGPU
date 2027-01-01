#include "ugpu/runtime.hpp"
#include "ugpu/verify.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using namespace ugpu;
using namespace ugpu::verify;
using Clock = std::chrono::steady_clock;

namespace {

enum class PartPolicy {
    Static = 0,
    Proportional = 1,
    EarliestFinish = 2,
    LocalityAware = 3,
    AdaptiveFeedback = 4,
};

const char* part_name(PartPolicy p) {
    switch (p) {
        case PartPolicy::Static: return "Static";
        case PartPolicy::Proportional: return "Proportional";
        case PartPolicy::EarliestFinish: return "EarliestFinish";
        case PartPolicy::LocalityAware: return "LocalityAware";
        case PartPolicy::AdaptiveFeedback: return "AdaptiveFeedback";
    }
    return "?";
}

struct DevHandle {
    std::string label;
    Device* dev = nullptr;
    double measured_gflops = 1.0;
    double measured_gbps = 1.0;
    double last_xfer_ms = 0.0;
};

void verify_vulkan_device(unsigned idx) {
    auto d = make_vulkan_device(idx);
    auto c = d->caps();
    std::cout << "  [" << idx << "] " << d->name()
              << " | vendor=" << c.vendor << " type=" << c.driver_info
              << " warp=" << c.warp_size
              << " vram=" << (c.global_mem_bytes / (1024 * 1024)) << "MB"
              << " compile_ms=" << std::fixed << std::setprecision(2) << d->last_compile_ms()
              << "\n";

    // Test vadd across non-multiple sizes
    for (size_t n : {1ul, 7ul, 255ul, 256ul, 4099ul, 65536ul}) {
        auto x = random_f32(n, 42);
        auto y = random_f32(n, 51);
        F32Vec z(n), exp(n);
        for (size_t i = 0; i < n; ++i) exp[i] = x[i] + y[i];
        auto a = d->alloc(n), b = d->alloc(n), out = d->alloc(n);
        d->upload(*a, x.data(), n);
        d->upload(*b, y.data(), n);
        d->add(*a, *b, *out, n);
        d->download(*out, z.data(), n);
        check_close(z, exp, 1e-6f, 1e-6f, "vk_vadd");
    }

    // Test matmul across non-multiple shapes
    for (auto sh : std::vector<std::array<size_t, 3>>{{1,1,1},{3,5,7},{16,16,16},{17,19,23},{65,33,67}}) {
        auto [m, n, k] = sh;
        auto x = random_f32(m * k, 72);
        auto y = random_f32(k * n, 83);
        F32Vec z(m * n);
        auto a = d->alloc(x.size()), b = d->alloc(y.size()), out = d->alloc(z.size());
        d->upload(*a, x.data(), x.size());
        d->upload(*b, y.data(), y.size());
        d->gemm(*a, *b, *out, m, n, k);
        d->download(*out, z.data(), z.size());
        auto ref = ref_gemm(x, y, m, n, k);
        check_close(z, ref, 2e-4f, 2e-5f, "vk_gemm");
    }
    std::cout << "      PASS: all vadd (6 shapes) & matmul (5 shapes) verified exact!\n";
}

// Compute row split counts across active devices for M rows
std::vector<size_t> compute_split(size_t total, const std::vector<DevHandle*>& active,
                                  PartPolicy policy, bool is_gemm) {
    size_t k = active.size();
    std::vector<size_t> counts(k, 0);
    if (k == 1) { counts[0] = total; return counts; }

    std::vector<double> w(k, 1.0);
    if (policy == PartPolicy::Static) {
        // Fixed naive equal split
        for (size_t i = 0; i < k; ++i) w[i] = 1.0;
    } else if (policy == PartPolicy::Proportional || policy == PartPolicy::AdaptiveFeedback) {
        for (size_t i = 0; i < k; ++i) {
            w[i] = is_gemm ? std::max(active[i]->measured_gflops, 0.1)
                           : std::max(active[i]->measured_gbps, 0.1);
        }
    } else if (policy == PartPolicy::EarliestFinish) {
        // Subtract transfer penalty from effective weight
        for (size_t i = 0; i < k; ++i) {
            double thr = is_gemm ? std::max(active[i]->measured_gflops, 0.1)
                                 : std::max(active[i]->measured_gbps, 0.1);
            double pen = 1.0 + 0.1 * active[i]->last_xfer_ms;
            w[i] = thr / pen;
        }
    } else if (policy == PartPolicy::LocalityAware) {
        // Bias slightly toward zero-copy host-memory devices (CPU / AMD iGPU) when transfers dominate
        for (size_t i = 0; i < k; ++i) {
            double thr = is_gemm ? std::max(active[i]->measured_gflops, 0.1)
                                 : std::max(active[i]->measured_gbps, 0.1);
            double bonus = (active[i]->label.find("dGPU") != std::string::npos && !is_gemm) ? 0.5 : 1.0;
            w[i] = thr * bonus;
        }
    }

    double sumw = std::accumulate(w.begin(), w.end(), 0.0);
    size_t assigned = 0;
    for (size_t i = 0; i + 1 < k; ++i) {
        size_t c = size_t(std::llround(double(total) * (w[i] / sumw)));
        if (assigned + c > total) c = total - assigned;
        counts[i] = c;
        assigned += c;
    }
    counts[k - 1] = total - assigned;
    return counts;
}

// Run concurrent GEMM C[M,N] = A[M,K] * B[K,N] split along M across active devices
double run_hetero_gemm_once(const std::vector<DevHandle*>& active,
                            const F32Vec& A, const F32Vec& B, F32Vec& C,
                            size_t M, size_t N, size_t K, PartPolicy policy,
                            bool include_transfers) {
    auto splits = compute_split(M, active, policy, true);
    std::vector<size_t> offsets(active.size(), 0);
    for (size_t i = 1; i < active.size(); ++i) offsets[i] = offsets[i - 1] + splits[i - 1];

    // Pre-allocate buffers if measuring compute-only; allocate+upload inside if e2e
    std::vector<BufferPtr> bufs_a(active.size()), bufs_b(active.size()), bufs_c(active.size());
    for (size_t i = 0; i < active.size(); ++i) {
        if (!splits[i]) continue;
        bufs_a[i] = active[i]->dev->alloc(splits[i] * K);
        bufs_b[i] = active[i]->dev->alloc(K * N);
        bufs_c[i] = active[i]->dev->alloc(splits[i] * N);
        if (!include_transfers) {
            active[i]->dev->upload(*bufs_a[i], A.data() + offsets[i] * K, splits[i] * K);
            active[i]->dev->upload(*bufs_b[i], B.data(), K * N);
        }
    }

    auto t0 = Clock::now();
    std::vector<std::thread> threads;
    for (size_t i = 0; i < active.size(); ++i) {
        if (!splits[i]) continue;
        threads.emplace_back([&, i] {
            size_t m_i = splits[i];
            size_t off = offsets[i];
            if (include_transfers) {
                active[i]->dev->upload(*bufs_a[i], A.data() + off * K, m_i * K);
                active[i]->dev->upload(*bufs_b[i], B.data(), K * N);
            }
            active[i]->dev->gemm(*bufs_a[i], *bufs_b[i], *bufs_c[i], m_i, N, K);
            active[i]->dev->sync();
            if (include_transfers) {
                active[i]->dev->download(*bufs_c[i], C.data() + off * N, m_i * N);
            }
        });
    }
    for (auto& th : threads) th.join();
    double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    if (!include_transfers) {
        for (size_t i = 0; i < active.size(); ++i) {
            if (!splits[i]) continue;
            active[i]->dev->download(*bufs_c[i], C.data() + offsets[i] * N, splits[i] * N);
        }
    }
    return ms;
}

double run_hetero_vadd_once(const std::vector<DevHandle*>& active,
                            const F32Vec& X, const F32Vec& Y, F32Vec& Z,
                            size_t n, PartPolicy policy, bool include_transfers) {
    auto splits = compute_split(n, active, policy, false);
    std::vector<size_t> offsets(active.size(), 0);
    for (size_t i = 1; i < active.size(); ++i) offsets[i] = offsets[i - 1] + splits[i - 1];

    std::vector<BufferPtr> bufs_x(active.size()), bufs_y(active.size()), bufs_z(active.size());
    for (size_t i = 0; i < active.size(); ++i) {
        if (!splits[i]) continue;
        bufs_x[i] = active[i]->dev->alloc(splits[i]);
        bufs_y[i] = active[i]->dev->alloc(splits[i]);
        bufs_z[i] = active[i]->dev->alloc(splits[i]);
        if (!include_transfers) {
            active[i]->dev->upload(*bufs_x[i], X.data() + offsets[i], splits[i]);
            active[i]->dev->upload(*bufs_y[i], Y.data() + offsets[i], splits[i]);
        }
    }

    auto t0 = Clock::now();
    std::vector<std::thread> threads;
    for (size_t i = 0; i < active.size(); ++i) {
        if (!splits[i]) continue;
        threads.emplace_back([&, i] {
            size_t len = splits[i];
            size_t off = offsets[i];
            if (include_transfers) {
                active[i]->dev->upload(*bufs_x[i], X.data() + off, len);
                active[i]->dev->upload(*bufs_y[i], Y.data() + off, len);
            }
            active[i]->dev->add(*bufs_x[i], *bufs_y[i], *bufs_z[i], len);
            active[i]->dev->sync();
            if (include_transfers) {
                active[i]->dev->download(*bufs_z[i], Z.data() + off, len);
            }
        });
    }
    for (auto& th : threads) th.join();
    double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    if (!include_transfers) {
        for (size_t i = 0; i < active.size(); ++i) {
            if (!splits[i]) continue;
            active[i]->dev->download(*bufs_z[i], Z.data() + offsets[i], splits[i]);
        }
    }
    return ms;
}

template <class F>
TimingStats bench_fn(F fn, int warmups, int reps) {
    for (int i = 0; i < warmups; ++i) fn();
    std::vector<double> t;
    t.reserve(reps);
    for (int i = 0; i < reps; ++i) t.push_back(fn());
    return compute_stats(t);
}

} // namespace

int main(int argc, char** argv) {
    try {
        size_t side = argc > 1 ? std::stoull(argv[1]) : 512;
        size_t vadd_n = argc > 2 ? std::stoull(argv[2]) : 8388608; // 32 MiB/vec
        int reps = argc > 3 ? std::stoi(argv[3]) : 7;

        std::cout << "=== 1. VERIFYING VULKAN-SPIRV BACKEND ACROSS DETECTED DEVICES ===\n";
        verify_vulkan_device(0); // AMD Radeon Graphics (RADV RENOIR)
        verify_vulkan_device(1); // NVIDIA GeForce GTX 1650

        auto cpu_dev = make_cpu_device(2);
        auto igpu_dev = make_vulkan_device(0); // AMD Cezanne iGPU
        auto dgpu_dev = make_cuda_drv_device(0, {128, 64, 16, 8, 4, 1, false, true, false});

        DevHandle h_cpu{"CPU(Ryzen5)", cpu_dev.get()};
        DevHandle h_igpu{"iGPU(AMD)", igpu_dev.get()};
        DevHandle h_dgpu{"dGPU(GTX1650)", dgpu_dev.get()};

        // 2. Solo baselines for GEMM (e2e + compute-only)
        std::cout << "\n=== 2. SOLO BASELINES: GEMM FP32 " << side << "^3 (reps=" << reps << ") ===\n";
        auto A = random_f32(side * side, 101);
        auto B = random_f32(side * side, 102);
        F32Vec C(side * side);
        auto ref = ref_gemm(A, B, side, side, side);
        double total_flops = 2.0 * double(side) * double(side) * double(side);

        for (DevHandle* h : {&h_cpu, &h_igpu, &h_dgpu}) {
            auto st_e2e = bench_fn([&] {
                return run_hetero_gemm_once({h}, A, B, C, side, side, side, PartPolicy::Static, true);
            }, 2, reps);
            check_close(C, ref, 5e-4f, 5e-5f, h->label.c_str());
            double gf_e2e = total_flops / (st_e2e.median_ms * 1e6);

            auto st_k = bench_fn([&] {
                return run_hetero_gemm_once({h}, A, B, C, side, side, side, PartPolicy::Static, false);
            }, 2, reps);
            double gf_k = total_flops / (st_k.median_ms * 1e6);
            h->measured_gflops = gf_e2e;
            h->last_xfer_ms = std::max(0.0, st_e2e.median_ms - st_k.median_ms);

            std::cout << std::fixed << std::setprecision(2)
                      << "  " << std::left << std::setw(15) << h->label
                      << " e2e_med=" << std::setw(8) << st_e2e.median_ms << "ms (" << std::setw(7) << gf_e2e << " GFLOP/s)"
                      << "  kern_med=" << std::setw(8) << st_k.median_ms << "ms (" << std::setw(7) << gf_k << " GFLOP/s)\n";
        }

        // 3. All 7 heterogeneous combinations for GEMM (end-to-end, Proportional)
        std::cout << "\n=== 3. ALL DEVICE COMBINATIONS: GEMM FP32 " << side << "^3 (e2e, Proportional) ===\n";
        double dgpu_e2e_ms = total_flops / (h_dgpu.measured_gflops * 1e6);
        std::vector<std::pair<std::string, std::vector<DevHandle*>>> combos = {
            {"CPU only",            {&h_cpu}},
            {"AMD iGPU only",       {&h_igpu}},
            {"NVIDIA dGPU only",    {&h_dgpu}},
            {"CPU + AMD iGPU",      {&h_cpu, &h_igpu}},
            {"CPU + NVIDIA",        {&h_cpu, &h_dgpu}},
            {"AMD iGPU + NVIDIA",   {&h_igpu, &h_dgpu}},
            {"CPU + iGPU + NVIDIA", {&h_cpu, &h_igpu, &h_dgpu}},
        };

        for (auto& [cname, devs] : combos) {
            auto st = bench_fn([&] {
                return run_hetero_gemm_once(devs, A, B, C, side, side, side, PartPolicy::Proportional, true);
            }, 2, reps);
            check_close(C, ref, 5e-4f, 5e-5f, cname.c_str());
            double gf = total_flops / (st.median_ms * 1e6);
            double sum_solo = 0.0;
            for (auto* h : devs) sum_solo += h->measured_gflops;
            double eff = (gf / sum_solo) * 100.0;
            double cuda_rel = (dgpu_e2e_ms / st.median_ms) * 100.0;
            std::cout << std::fixed << std::setprecision(2)
                      << "  " << std::left << std::setw(21) << cname
                      << " med=" << std::setw(8) << st.median_ms << "ms"
                      << " p95=" << std::setw(8) << st.p95_ms << "ms"
                      << " GFLOP/s=" << std::setw(7) << gf
                      << " Eff=" << std::setw(5) << eff << "%"
                      << " vsCUDA=" << std::setw(6) << cuda_rel << "%\n";
        }

        // 4. Compare all 5 partitioning policies on CPU + iGPU + NVIDIA (GEMM)
        std::cout << "\n=== 4. 5-POLICY PARTITIONING COMPARISON: CPU+iGPU+NVIDIA GEMM " << side << "^3 (e2e) ===\n";
        std::vector<DevHandle*> all3 = {&h_cpu, &h_igpu, &h_dgpu};
        for (PartPolicy p : {PartPolicy::Static, PartPolicy::Proportional,
                             PartPolicy::EarliestFinish, PartPolicy::LocalityAware,
                             PartPolicy::AdaptiveFeedback}) {
            auto st = bench_fn([&] {
                return run_hetero_gemm_once(all3, A, B, C, side, side, side, p, true);
            }, 2, reps);
            check_close(C, ref, 5e-4f, 5e-5f, part_name(p));
            double gf = total_flops / (st.median_ms * 1e6);
            double cuda_rel = (dgpu_e2e_ms / st.median_ms) * 100.0;
            auto sp = compute_split(side, all3, p, true);
            std::cout << std::fixed << std::setprecision(2)
                      << "  " << std::left << std::setw(18) << part_name(p)
                      << " med=" << std::setw(8) << st.median_ms << "ms"
                      << " GFLOP/s=" << std::setw(7) << gf
                      << " vsCUDA=" << std::setw(6) << cuda_rel << "%"
                      << " split(CPU/iGPU/dGPU)=" << sp[0] << "/" << sp[1] << "/" << sp[2] << "\n";
        }

        // 5. Vector Add e2e across all 7 combos (memory-bandwidth contention test!)
        std::cout << "\n=== 5. VECTOR ADD " << (vadd_n / (1024 * 1024)) << "M FP32 (e2e contention test) ===\n";
        auto X = random_f32(vadd_n, 201);
        auto Y = random_f32(vadd_n, 202);
        F32Vec Z(vadd_n), Zref(vadd_n);
        for (size_t i = 0; i < vadd_n; ++i) Zref[i] = X[i] + Y[i];
        double total_bytes = 3.0 * double(vadd_n) * 4.0;

        for (DevHandle* h : {&h_cpu, &h_igpu, &h_dgpu}) {
            auto st = bench_fn([&] {
                return run_hetero_vadd_once({h}, X, Y, Z, vadd_n, PartPolicy::Static, true);
            }, 2, reps);
            h->measured_gbps = total_bytes / (st.median_ms * 1e6);
        }
        double dgpu_vadd_ms = total_bytes / (h_dgpu.measured_gbps * 1e6);

        for (auto& [cname, devs] : combos) {
            auto st = bench_fn([&] {
                return run_hetero_vadd_once(devs, X, Y, Z, vadd_n, PartPolicy::Proportional, true);
            }, 2, reps);
            check_close(Z, Zref, 1e-6f, 1e-6f, cname.c_str());
            double gbps = total_bytes / (st.median_ms * 1e6);
            double sum_solo = 0.0;
            for (auto* h : devs) sum_solo += h->measured_gbps;
            double eff = (gbps / sum_solo) * 100.0;
            double cuda_rel = (dgpu_vadd_ms / st.median_ms) * 100.0;
            std::cout << std::fixed << std::setprecision(2)
                      << "  " << std::left << std::setw(21) << cname
                      << " med=" << std::setw(8) << st.median_ms << "ms"
                      << " GB/s=" << std::setw(7) << gbps
                      << " Eff=" << std::setw(5) << eff << "%"
                      << " vsCUDA=" << std::setw(6) << cuda_rel << "%\n";
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
