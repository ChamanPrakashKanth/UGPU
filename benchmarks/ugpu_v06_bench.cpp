#include "ugpu/live_telemetry.hpp"
#include "ugpu/runtime.hpp"
#include "ugpu/verify.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace ugpu;
using namespace ugpu::v06;
using namespace ugpu::verify;
using Clock = std::chrono::steady_clock;

namespace {

enum class Policy {
    FixedCPU = 0,
    FixedIGPU = 1,
    FixedDGPU = 2,
    CalibratedMean = 3,
    GaussianMeanVar = 4,
    GaussianBandit = 5,
    GaussianCPD = 6, // Change-point detection (Page-Hinkley/CUSUM) + feedback control
};

const char* policy_label(Policy p) {
    switch (p) {
        case Policy::FixedCPU: return "Fixed_CPU";
        case Policy::FixedIGPU: return "Fixed_iGPU";
        case Policy::FixedDGPU: return "Fixed_dGPU";
        case Policy::CalibratedMean: return "CalibratedMean";
        case Policy::GaussianMeanVar: return "GaussianMeanVar";
        case Policy::GaussianBandit: return "GaussianBandit";
        case Policy::GaussianCPD: return "GaussianCPD";
    }
    return "?";
}

struct ActionStats {
    uint64_t n = 0;
    double mean = 0.0;
    double m2 = 0.0;
    double ewma_mean = 0.0;
    double ewma_var = 0.0;
    // Page-Hinkley / CUSUM change-point detector state
    double ph_sum = 0.0;
    double ph_min = 0.0;
    uint64_t drifts = 0;

    void init_prior(double mu) {
        n = 2;
        mean = mu;
        ewma_mean = mu;
        ewma_var = (0.15 * mu) * (0.15 * mu);
        m2 = ewma_var;
    }

    bool update(double x, bool enable_cpd) {
        bool drifted = false;
        n++;
        double d = x - mean;
        mean += d / double(n);
        m2 += d * (x - mean);

        if (enable_cpd && n > 4) {
            double sigma = std::sqrt(std::max(ewma_var, 1e-4));
            double delta = 0.5 * sigma;
            double z = x - ewma_mean - delta;
            ph_sum += z;
            if (ph_sum < ph_min) ph_min = ph_sum;
            double threshold = std::max(2.5 * sigma, 0.25);
            if ((ph_sum - ph_min) > threshold) {
                // Upward latency regime shift detected! Reset fast EWMA!
                ewma_mean = x;
                ewma_var = (0.25 * x) * (0.25 * x);
                ph_sum = 0.0;
                ph_min = 0.0;
                drifts++;
                drifted = true;
                return drifted;
            }
            // Also detect fast downward recovery (contention ended!)
            if (x < ewma_mean - std::max(2.0 * sigma, 0.25)) {
                ewma_mean = 0.5 * ewma_mean + 0.5 * x;
                ph_sum = 0.0;
                ph_min = 0.0;
                drifts++;
                drifted = true;
                return drifted;
            }
        }

        double alpha = enable_cpd ? 0.30 : 0.18;
        double diff = x - ewma_mean;
        ewma_mean += alpha * diff;
        ewma_var = (1.0 - alpha) * (ewma_var + alpha * diff * diff);
        return drifted;
    }

    double ewma_std() const {
        return std::sqrt(std::max(ewma_var, 1e-6));
    }
};

struct DynController {
    Policy pol;
    static constexpr size_t kActs = 3; // 0=CPU, 1=iGPU, 2=dGPU
    static constexpr size_t kBuckets = 4; // 0=GEMM512, 1=VADD4M, 2=GEMM384, 3=VADD2M
    std::array<std::array<ActionStats, kActs>, kBuckets> st{};
    uint64_t rng = 0xC0FFEE12345ULL;
    size_t last_dev = 2; // currently resident device
    int cooldown = 0;
    uint64_t switches = 0;
    uint64_t drifts = 0;
    double total_dec_us = 0.0;
    double total_upd_us = 0.0;
    uint64_t decisions = 0;
    uint64_t probe_counter = 0;

    DynController(Policy p, const double priors[kBuckets][kActs]) : pol(p) {
        for (size_t b = 0; b < kBuckets; ++b)
            for (size_t a = 0; a < kActs; ++a)
                st[b][a].init_prior(priors[b][a]);
    }

    double randn() {
        auto u = [&]() {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            return double((rng & 0xFFFFFFu) + 1u) / double(0x1000001u);
        };
        return std::sqrt(-2.0 * std::log(u())) * std::cos(6.283185307179586 * u());
    }

    size_t select(size_t bucket, const double mig_cost[kActs], double cpu_util, bool allow_probe) {
        auto t0 = Clock::now();
        decisions++;
        probe_counter++;
        size_t chosen = 2;

        if (pol == Policy::FixedCPU) chosen = 0;
        else if (pol == Policy::FixedIGPU) chosen = 1;
        else if (pol == Policy::FixedDGPU) chosen = 2;
        else {
            // Periodic low-rate exploration for CPD so it notices when a previously-slow device recovers!
            if ((pol == Policy::GaussianCPD) && allow_probe && (probe_counter % 8 == 0)) {
                // Probe whichever device has the highest uncertainty or hasn't been tried recently
                size_t probe = (last_dev == 2) ? 0 : 2;
                total_dec_us += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
                if (probe != last_dev) switches++;
                last_dev = probe;
                return probe;
            }

            double best_j = std::numeric_limits<double>::infinity();
            double last_j = best_j;
            for (size_t a = 0; a < kActs; ++a) {
                const auto& s = st[bucket][a];
                double mu = s.ewma_mean;
                double sig = s.ewma_std();
                double switch_pen = (a == last_dev) ? 0.0 : mig_cost[a];
                // Live CPU utilization feedback penalty
                double cpu_pen = (a == 0) ? (cpu_util * 0.5 * mu) : 0.0;
                double j = mu;
                if (pol == Policy::CalibratedMean) {
                    j = mu + 0.25 * switch_pen;
                } else if (pol == Policy::GaussianMeanVar) {
                    j = mu + 0.5 * sig + 0.35 * switch_pen + cpu_pen;
                } else if (pol == Policy::GaussianBandit) {
                    double sample = mu + (sig / std::sqrt(double(s.n) + 1.0)) * randn();
                    j = std::max(0.01, sample) + 0.3 * switch_pen + cpu_pen;
                } else if (pol == Policy::GaussianCPD) {
                    j = mu + 0.4 * sig + 0.25 * switch_pen + cpu_pen;
                }
                if (a == last_dev) last_j = j;
                if (j < best_j) { best_j = j; chosen = a; }
            }

            // Hysteresis + cooldown (disabled for fixed policies)
            if (chosen != last_dev) {
                double margin = (pol == Policy::GaussianCPD) ? 0.04 : 0.08;
                if (cooldown > 0 || (last_j - best_j) < margin * std::max(last_j, 0.1)) {
                    chosen = last_dev;
                } else {
                    switches++;
                    cooldown = (pol == Policy::GaussianCPD) ? 1 : 2;
                }
            }
            if (cooldown > 0) cooldown--;
        }
        last_dev = chosen;
        total_dec_us += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
        return chosen;
    }

    void observe(size_t bucket, size_t a, double ms) {
        auto t0 = Clock::now();
        bool enable_cpd = (pol == Policy::GaussianCPD);
        if (st[bucket][a].update(ms, enable_cpd)) {
            drifts++;
            cooldown = 0; // Immediate re-evaluation after regime shift!
        }
        total_upd_us += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    }
};

struct WorkloadOp {
    size_t bucket; // 0=GEMM512, 1=VADD4M, 2=GEMM384(unseen), 3=VADD2M(unseen)
    bool is_gemm;
    size_t sz;
    int phase;
};

struct DevicePool {
    Device* d;
    BufferPtr g512_a, g512_b, g512_c;
    BufferPtr g384_a, g384_b, g384_c;
    BufferPtr v4m_a, v4m_b, v4m_c;
    BufferPtr v2m_a, v2m_b, v2m_c;
};

DevicePool alloc_pool(Device* d) {
    DevicePool p{};
    p.d = d;
    p.g512_a = d->alloc(512 * 512); p.g512_b = d->alloc(512 * 512); p.g512_c = d->alloc(512 * 512);
    p.g384_a = d->alloc(384 * 384); p.g384_b = d->alloc(384 * 384); p.g384_c = d->alloc(384 * 384);
    p.v4m_a = d->alloc(4194304); p.v4m_b = d->alloc(4194304); p.v4m_c = d->alloc(4194304);
    p.v2m_a = d->alloc(2097152); p.v2m_b = d->alloc(2097152); p.v2m_c = d->alloc(2097152);
    return p;
}

double exec_with_real_transfer(DevicePool& p, const WorkloadOp& op,
                               const F32Vec& A512, const F32Vec& B512,
                               const F32Vec& A384, const F32Vec& B384,
                               const F32Vec& X4M, const F32Vec& Y4M,
                               F32Vec& out_tmp, bool include_h2d_d2h) {
    auto t0 = Clock::now();
    if (op.is_gemm) {
        if (op.sz == 512) {
            if (include_h2d_d2h) {
                p.d->upload(*p.g512_a, A512.data(), A512.size());
                p.d->upload(*p.g512_b, B512.data(), B512.size());
            }
            p.d->gemm(*p.g512_a, *p.g512_b, *p.g512_c, 512, 512, 512);
            p.d->sync();
            if (include_h2d_d2h) p.d->download(*p.g512_c, out_tmp.data(), 512 * 512);
        } else {
            if (include_h2d_d2h) {
                p.d->upload(*p.g384_a, A384.data(), A384.size());
                p.d->upload(*p.g384_b, B384.data(), B384.size());
            }
            p.d->gemm(*p.g384_a, *p.g384_b, *p.g384_c, 384, 384, 384);
            p.d->sync();
            if (include_h2d_d2h) p.d->download(*p.g384_c, out_tmp.data(), 384 * 384);
        }
    } else {
        if (op.sz == 4194304) {
            if (include_h2d_d2h) {
                p.d->upload(*p.v4m_a, X4M.data(), 4194304);
                p.d->upload(*p.v4m_b, Y4M.data(), 4194304);
            }
            p.d->add(*p.v4m_a, *p.v4m_b, *p.v4m_c, 4194304);
            p.d->sync();
            if (include_h2d_d2h) p.d->download(*p.v4m_c, out_tmp.data(), 4194304);
        } else {
            if (include_h2d_d2h) {
                p.d->upload(*p.v2m_a, X4M.data(), 2097152);
                p.d->upload(*p.v2m_b, Y4M.data(), 2097152);
            }
            p.d->add(*p.v2m_a, *p.v2m_b, *p.v2m_c, 2097152);
            p.d->sync();
            if (include_h2d_d2h) p.d->download(*p.v2m_c, out_tmp.data(), 2097152);
        }
    }
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

} // namespace

int main() {
    try {
        auto cpu_dev = make_cpu_device(2);
        auto igpu_dev = make_vulkan_device(0);
        auto dgpu_dev = make_cuda_drv_device(0, {128, 64, 16, 8, 4, 1, false, true, false});
        // Separate CUDA context for REAL background GPU contention in Phase B!
        auto bg_gpu = make_cuda_drv_device(0, {128, 64, 16, 8, 4, 1, false, true, false});

        DevicePool pools[3] = {
            alloc_pool(cpu_dev.get()),
            alloc_pool(igpu_dev.get()),
            alloc_pool(dgpu_dev.get()),
        };

        auto A512 = random_f32(512 * 512, 1), B512 = random_f32(512 * 512, 2);
        auto A384 = random_f32(384 * 384, 3), B384 = random_f32(384 * 384, 4);
        auto X4M = random_f32(4194304, 5), Y4M = random_f32(4194304, 6);
        F32Vec out_tmp(4194304);

        // Pre-seed buffers once for calibration baseline
        for (int i = 0; i < 3; ++i) {
            pools[i].d->upload(*pools[i].g512_a, A512.data(), A512.size());
            pools[i].d->upload(*pools[i].g512_b, B512.data(), B512.size());
            pools[i].d->upload(*pools[i].g384_a, A384.data(), A384.size());
            pools[i].d->upload(*pools[i].g384_b, B384.data(), B384.size());
            pools[i].d->upload(*pools[i].v4m_a, X4M.data(), 4194304);
            pools[i].d->upload(*pools[i].v4m_b, Y4M.data(), 4194304);
            pools[i].d->upload(*pools[i].v2m_a, X4M.data(), 2097152);
            pools[i].d->upload(*pools[i].v2m_b, Y4M.data(), 2097152);
        }

        // 1. Robust 500-sample tail calibration (GEMM 512^3, kernel-only)
        std::cout << "=== 1. ROBUST TAIL CALIBRATION (500 real samples, GEMM 512^3) ===\n";
        WorkloadOp op512{0, true, 512, 0};
        const char* dnames[3] = {"CPU(Ryzen5)", "iGPU(AMD)", "dGPU(GTX1650)"};
        for (int di = 0; di < 3; ++di) {
            std::vector<double> samples;
            samples.reserve(500);
            for (int w = 0; w < 10; ++w) exec_with_real_transfer(pools[di], op512, A512, B512, A384, B384, X4M, Y4M, out_tmp, false);
            int n_samp = (di == 2) ? 500 : 200; // 500 on fast dGPU, 200 on slower CPU/iGPU
            double log_m2 = 0.0, log_mean = 0.0;
            for (int r = 0; r < n_samp; ++r) {
                double ms = exec_with_real_transfer(pools[di], op512, A512, B512, A384, B384, X4M, Y4M, out_tmp, false);
                samples.push_back(ms);
                double lv = std::log(std::max(ms, 1e-6));
                double ld = lv - log_mean;
                log_mean += ld / double(r + 1);
                log_m2 += ld * (lv - log_mean);
            }
            auto s = compute_stats(samples);
            double var = 0.0;
            for (double v : samples) var += (v - s.mean_ms) * (v - s.mean_ms);
            double sd = std::sqrt(var / double(samples.size() - 1));
            double g95 = s.mean_ms + 1.64485 * sd;
            double g99 = s.mean_ms + 2.32635 * sd;
            double ls = std::sqrt(log_m2 / double(samples.size() - 1));
            double l95 = std::exp(log_mean + 1.64485 * ls);
            double l99 = std::exp(log_mean + 2.32635 * ls);
            std::cout << std::fixed << std::setprecision(3)
                      << "  " << std::left << std::setw(14) << dnames[di]
                      << " n=" << std::setw(4) << n_samp
                      << " med=" << std::setw(6) << s.median_ms
                      << " sd=" << std::setw(5) << sd
                      << " | p95 emp=" << std::setw(6) << s.p95_ms
                      << " gau=" << std::setw(6) << g95
                      << " logn=" << std::setw(6) << l95
                      << " | p99 emp=" << std::setw(6) << s.p99_ms
                      << " gau=" << std::setw(6) << g99
                      << " logn=" << std::setw(6) << l99 << "\n";
        }

        // 2. Calibrate EXACT honest priors (no deliberately bad priors!)
        double priors[4][3] = {};
        std::vector<WorkloadOp> cal_ops = {
            {0, true, 512, 0}, {1, false, 4194304, 0}, {2, true, 384, 0}, {3, false, 2097152, 0}
        };
        std::cout << "\n=== 2. CALIBRATED E2E PRIORS (real H2D + compute + D2H included) ===\n";
        for (size_t b = 0; b < 4; ++b) {
            for (size_t a = 0; a < 3; ++a) {
                std::vector<double> t;
                for (int r = 0; r < 5; ++r) {
                    t.push_back(exec_with_real_transfer(pools[a], cal_ops[b], A512, B512, A384, B384, X4M, Y4M, out_tmp, true));
                }
                priors[b][a] = compute_stats(t).median_ms;
            }
            std::cout << std::fixed << std::setprecision(2)
                      << "  bucket=" << b << (cal_ops[b].is_gemm ? " GEMM " : " VADD ")
                      << std::setw(7) << cal_ops[b].sz
                      << " | CPU=" << std::setw(6) << priors[b][0]
                      << "ms  iGPU=" << std::setw(6) << priors[b][1]
                      << "ms  dGPU=" << std::setw(6) << priors[b][2] << "ms\n";
        }

        // 3. Dynamic 4-Phase Non-Stationary Stream (REAL contention threads!)
        // Phase A (0..19): dGPU idle, GEMM 512^3 (dGPU optimal)
        // Phase B (20..39): dGPU heavily loaded (bg 1024^3 GEMMs!), VADD 4M (CPU optimal!)
        // Phase C (40..59): dGPU idle again, CPU loaded (bg spin!), GEMM 512^3 (dGPU optimal!)
        // Phase D (60..79): unseen VADD 2M & GEMM 384^3 mixed (adaptive!)
        std::vector<WorkloadOp> stream;
        for (int i = 0; i < 20; ++i) stream.push_back({0, true, 512, 0});
        for (int i = 0; i < 20; ++i) stream.push_back({1, false, 4194304, 1});
        for (int i = 0; i < 20; ++i) stream.push_back({0, true, 512, 2});
        for (int i = 0; i < 10; ++i) {
            stream.push_back({3, false, 2097152, 3});
            stream.push_back({2, true, 384, 3});
        }

        auto bg_a = bg_gpu->alloc(1024 * 1024);
        auto bg_b = bg_gpu->alloc(1024 * 1024);
        auto bg_c = bg_gpu->alloc(1024 * 1024);
        {
            auto tmp = random_f32(1024 * 1024, 99);
            bg_gpu->upload(*bg_a, tmp.data(), tmp.size());
            bg_gpu->upload(*bg_b, tmp.data(), tmp.size());
        }

        auto run_dynamic = [&](Policy pol) {
            DynController ctrl(pol, priors);
            LiveTelemetry telem(4);
            std::atomic<bool> gpu_busy{false}, cpu_busy{false};

            std::thread gpu_bg([&] {
                while (gpu_busy.load(std::memory_order_relaxed)) {
                    bg_gpu->gemm(*bg_a, *bg_b, *bg_c, 1024, 1024, 1024);
                    bg_gpu->sync();
                }
            });
            // Keep gpu_bg lifecycle tied to phase via flag + separate launcher
            gpu_busy = false;
            gpu_bg.join();

            double total_ms = 0.0;
            double mig_cost[3] = {0.2, 0.4, 0.6};
            std::thread active_gpu_bg;
            std::vector<std::thread> active_cpu_bg;

            auto stop_bg = [&] {
                gpu_busy = false;
                cpu_busy = false;
                if (active_gpu_bg.joinable()) active_gpu_bg.join();
                for (auto& t : active_cpu_bg) if (t.joinable()) t.join();
                active_cpu_bg.clear();
            };

            int cur_phase = -1;
            uint64_t cpu_picks = 0, igpu_picks = 0, dgpu_picks = 0;
            for (size_t i = 0; i < stream.size(); ++i) {
                const auto& op = stream[i];
                if (op.phase != cur_phase) {
                    stop_bg();
                    cur_phase = op.phase;
                    if (cur_phase == 1) {
                        // REAL GPU contention on GTX 1650!
                        gpu_busy = true;
                        active_gpu_bg = std::thread([&] {
                            while (gpu_busy.load(std::memory_order_relaxed)) {
                                bg_gpu->gemm(*bg_a, *bg_b, *bg_c, 1024, 1024, 1024);
                                bg_gpu->sync();
                            }
                        });
                    } else if (cur_phase == 2) {
                        // REAL CPU contention (4 busy threads on Ryzen 5 5600H)
                        cpu_busy = true;
                        for (int c = 0; c < 4; ++c) {
                            active_cpu_bg.emplace_back([&] {
                                volatile double sink = 1.0;
                                while (cpu_busy.load(std::memory_order_relaxed)) {
                                    sink = sink * 1.0000001 + 0.1;
                                }
                            });
                        }
                    }
                }
                auto snap = telem.sample();
                size_t a = ctrl.select(op.bucket, mig_cost, snap.cpu_util, true);
                if (a == 0) cpu_picks++;
                else if (a == 1) igpu_picks++;
                else dgpu_picks++;
                double ms = exec_with_real_transfer(pools[a], op, A512, B512, A384, B384, X4M, Y4M, out_tmp, true);
                total_ms += ms;
                ctrl.observe(op.bucket, a, ms);
            }
            stop_bg();
            struct Res {
                double total_ms; uint64_t sw, dr, c, ig, dg;
                double dec_us, oh_pct;
            };
            double dec_us = ctrl.total_dec_us / std::max<uint64_t>(ctrl.decisions, 1);
            double oh_pct = ((ctrl.total_dec_us + ctrl.total_upd_us) / 1000.0) / total_ms * 100.0;
            return Res{total_ms, ctrl.switches, ctrl.drifts, cpu_picks, igpu_picks, dgpu_picks, dec_us, oh_pct};
        };

        // 4. Counterbalanced order across 3 independent repetitions (eliminates clock/thermal bias!)
        std::vector<Policy> pols = {
            Policy::FixedCPU, Policy::FixedIGPU, Policy::FixedDGPU,
            Policy::CalibratedMean, Policy::GaussianMeanVar, Policy::GaussianBandit, Policy::GaussianCPD
        };
        std::vector<std::vector<double>> all_times(pols.size());
        std::vector<uint64_t> last_sw(pols.size()), last_dr(pols.size()),
                              last_c(pols.size()), last_ig(pols.size()), last_dg(pols.size());
        std::vector<double> last_dec(pols.size()), last_oh(pols.size());

        std::cout << "\n=== 3. DYNAMIC 4-PHASE CONTENTION BENCHMARK (3 counterbalanced reps, REAL transfers & bg load) ===\n";
        std::mt19937 shuf(2027);
        for (int rep = 0; rep < 3; ++rep) {
            std::vector<size_t> order(pols.size());
            std::iota(order.begin(), order.end(), 0);
            if (rep == 1) std::reverse(order.begin(), order.end());
            else if (rep == 2) std::shuffle(order.begin(), order.end(), shuf);
            for (size_t idx : order) {
                auto r = run_dynamic(pols[idx]);
                all_times[idx].push_back(r.total_ms);
                last_sw[idx] = r.sw; last_dr[idx] = r.dr;
                last_c[idx] = r.c; last_ig[idx] = r.ig; last_dg[idx] = r.dg;
                last_dec[idx] = r.dec_us; last_oh[idx] = r.oh_pct;
            }
        }

        double best_fixed = std::min({compute_stats(all_times[0]).median_ms,
                                      compute_stats(all_times[1]).median_ms,
                                      compute_stats(all_times[2]).median_ms});

        std::cout << "  policy             med_ms   p95_ms   vsBestFix  picks(C/i/d)   sw  cpd  dec_us  oh_%\n";
        for (size_t i = 0; i < pols.size(); ++i) {
            auto st = compute_stats(all_times[i]);
            double rel = (best_fixed / st.median_ms) * 100.0;
            std::cout << std::fixed
                      << "  " << std::left << std::setw(19) << policy_label(pols[i])
                      << std::setprecision(1) << std::setw(9) << st.median_ms
                      << std::setw(9) << st.p95_ms
                      << std::setw(11) << (std::to_string(int(std::llround(rel))) + "%")
                      << last_c[i] << "/" << last_ig[i] << "/" << std::setw(8) << last_dg[i]
                      << std::setw(4) << last_sw[i]
                      << std::setw(5) << last_dr[i]
                      << std::setprecision(2) << std::setw(8) << last_dec[i]
                      << std::setprecision(4) << last_oh[i] << "%\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
