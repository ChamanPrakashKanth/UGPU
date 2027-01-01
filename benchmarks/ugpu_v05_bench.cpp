#include "ugpu/prob_controller.hpp"
#include "ugpu/runtime.hpp"
#include "ugpu/verify.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace ugpu;
using namespace ugpu::intel;
using namespace ugpu::verify;
using Clock = std::chrono::steady_clock;

namespace {

void expect(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("TEST FAIL: ") + msg);
}

void run_unit_tests() {
    std::cout << "=== 1. UNIT TESTS: WELFORD, TINY MLP, STABILITY ===\n";
    // Welford exactness check vs offline double-precision
    std::vector<double> vals = {1.2, 1.5, 1.1, 2.8, 1.3, 1.4, 5.1, 1.25, 1.35, 1.45};
    WelfordStats ws;
    for (double v : vals) ws.update(v);
    double m = 0.0;
    for (double v : vals) m += v;
    m /= double(vals.size());
    double s2 = 0.0;
    for (double v : vals) s2 += (v - m) * (v - m);
    s2 /= double(vals.size() - 1);
    expect(std::abs(ws.mean - m) < 1e-12, "Welford mean mismatch");
    expect(std::abs(ws.variance() - s2) < 1e-12, "Welford variance mismatch");

    // TinyMLP parameter count & online learning convergence
    static_assert(TinyMLP::param_count() == 154, "Expected 154 MLP params");
    expect(TinyMLP::param_count() < 1000, "MLP must stay below 1000 params");
    TinyMLP mlp(7, 0.02);
    TelemetryContext ctx;
    ctx.x.fill(0.0);
    ctx.x[0] = 0.8; ctx.x[1] = 0.6; ctx.x[15] = 1.0;
    double mu0 = 0.0, s0 = 0.0;
    mlp.predict(ctx.x, mu0, s0);
    for (int i = 0; i < 120; ++i) mlp.update(ctx.x, 2.5);
    double mu1 = 0.0, s1 = 0.0;
    mlp.predict(ctx.x, mu1, s1);
    expect(std::abs(mu1 - 2.5) < std::abs(mu0 - 2.5), "TinyMLP must reduce prediction error");

    // Feasibility & fallback check
    ProbController ctrl(ControllerKind::GaussianMeanVar, default_weights(AppMode::GamingDeadline));
    ActionSpec infeasible[2] = {{0, "cpu", false}, {1, "dgpu", false}};
    auto dec = ctrl.select_action(ctx, infeasible, 2);
    expect(dec.used_fallback, "Should trigger fail-safe fallback when no feasible action");

    std::cout << "  PASS: Welford exactness (<1e-12), TinyMLP params=" << TinyMLP::param_count()
              << " (err " << std::fixed << std::setprecision(2) << std::abs(mu0 - 2.5)
              << " -> " << std::abs(mu1 - 2.5) << " ms), fallback safety\n";
}

struct TaskItem {
    const char* label;
    uint32_t bucket; // 0=GEMM_512, 1=GEMM_256_DEADLINE, 2=VADD_4M, 3=GEMM_1024
    bool is_gemm;
    size_t size_param;
    double deadline_ms;
    TelemetryContext ctx;
};

struct PreallocDevice {
    const char* name;
    Device* dev;
    // Reusable buffers to keep measurements clean of allocator jitter
    BufferPtr g256_a, g256_b, g256_c;
    BufferPtr g512_a, g512_b, g512_c;
    BufferPtr g1024_a, g1024_b, g1024_c;
    BufferPtr v4m_a, v4m_b, v4m_c;

    double run_task(const TaskItem& t) {
        auto t0 = Clock::now();
        if (t.is_gemm) {
            if (t.size_param == 256) dev->gemm(*g256_a, *g256_b, *g256_c, 256, 256, 256);
            else if (t.size_param == 512) dev->gemm(*g512_a, *g512_b, *g512_c, 512, 512, 512);
            else dev->gemm(*g1024_a, *g1024_b, *g1024_c, 1024, 1024, 1024);
        } else {
            dev->add(*v4m_a, *v4m_b, *v4m_c, t.size_param);
        }
        dev->sync();
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
};

PreallocDevice init_dev(const char* name, Device* d) {
    PreallocDevice pd{};
    pd.name = name;
    pd.dev = d;
    auto init_buf = [&](BufferPtr& p, size_t n, unsigned seed) {
        p = d->alloc(n);
        auto v = random_f32(n, seed);
        d->upload(*p, v.data(), n);
    };
    init_buf(pd.g256_a, 256 * 256, 1); init_buf(pd.g256_b, 256 * 256, 2); pd.g256_c = d->alloc(256 * 256);
    init_buf(pd.g512_a, 512 * 512, 3); init_buf(pd.g512_b, 512 * 512, 4); pd.g512_c = d->alloc(512 * 512);
    init_buf(pd.g1024_a, 1024 * 1024, 5); init_buf(pd.g1024_b, 1024 * 1024, 6); pd.g1024_c = d->alloc(1024 * 1024);
    init_buf(pd.v4m_a, 4194304, 7); init_buf(pd.v4m_b, 4194304, 8); pd.v4m_c = d->alloc(4194304);
    d->sync();
    return pd;
}

TelemetryContext make_ctx(uint32_t bucket, bool is_gemm, size_t sz, double deadline) {
    TelemetryContext c{};
    c.workload_bucket = bucket;
    c.deadline_ms = deadline;
    c.x[0] = is_gemm ? 1.0 : 0.0;
    c.x[1] = std::log2(double(sz)) / 24.0;
    c.x[2] = is_gemm ? 0.9 : 0.1; // arithmetic intensity proxy
    c.x[3] = deadline > 0.0 ? 1.0 : 0.0;
    c.x[4] = double(bucket) / 4.0;
    c.x[15] = 1.0; // bias term
    return c;
}

std::array<ActionSpec, 3> actions_for(const TaskItem& t) {
    // Deliberately slightly imperfect analytical priors so online learning has real work to do!
    std::array<ActionSpec, 3> a{};
    if (t.is_gemm) {
        double flops = 2.0 * std::pow(double(t.size_param), 3.0);
        // Intentionally give conservative/rough roofline priors
        a[0] = {0, "CPU",  true, 0.45, 0.1, 0.1, flops / (80.0 * 1e6)};
        a[1] = {1, "iGPU", true, 0.35, 0.2, 0.2, flops / (90.0 * 1e6)}; // slightly optimistic!
        a[2] = {2, "dGPU", true, 0.85, 0.3, 0.0, flops / (700.0 * 1e6)};
    } else {
        double bytes = 3.0 * double(t.size_param) * 4.0;
        a[0] = {0, "CPU",  true, 0.45, 0.1, 0.1, bytes / (25.0 * 1e6)};
        a[1] = {1, "iGPU", true, 0.35, 0.2, 0.2, bytes / (15.0 * 1e6)};
        a[2] = {2, "dGPU", true, 0.85, 0.3, 0.0, bytes / (170.0 * 1e6)};
    }
    return a;
}

} // namespace

int main() {
    try {
        run_unit_tests();

        auto cpu_dev = make_cpu_device(2);
        auto igpu_dev = make_vulkan_device(0); // AMD Cezanne iGPU
        auto dgpu_dev = make_cuda_drv_device(0, {128, 64, 16, 8, 4, 1, false, true, false});

        PreallocDevice devs[3] = {
            init_dev("CPU(Ryzen5)", cpu_dev.get()),
            init_dev("iGPU(AMD)", igpu_dev.get()),
            init_dev("dGPU(GTX1650)", dgpu_dev.get()),
        };

        // 2. Distribution Calibration: Gaussian vs Log-normal vs Empirical p95 on real hardware!
        std::cout << "\n=== 2. TAIL DISTRIBUTION CALIBRATION (40 real runs, GEMM 512^3) ===\n";
        TaskItem cal_t{"GEMM_512", 0, true, 512, 0.0, make_ctx(0, true, 512, 0.0)};
        for (int i = 0; i < 3; ++i) {
            WelfordStats ws;
            for (int r = 0; r < 3; ++r) devs[i].run_task(cal_t); // warmup
            for (int r = 0; r < 40; ++r) ws.update(devs[i].run_task(cal_t));
            double emp95 = ws.empirical_quantile(0.95);
            double gau95 = ws.gaussian_p95();
            double log95 = ws.lognormal_p95();
            std::cout << std::fixed << std::setprecision(3)
                      << "  " << std::left << std::setw(14) << devs[i].name
                      << " mean=" << std::setw(7) << ws.mean
                      << " std=" << std::setw(6) << ws.stddev()
                      << " | emp_p95=" << std::setw(7) << emp95
                      << " gauss_p95=" << std::setw(7) << gau95 << " (err=" << std::abs(gau95 - emp95) << ")"
                      << " logn_p95=" << std::setw(7) << log95 << " (err=" << std::abs(log95 - emp95) << ")\n";
        }

        // Build calibration stream (32 mixed ops) and held-out evaluation stream (48 mixed ops)
        std::vector<TaskItem> calib_stream, eval_stream;
        for (int i = 0; i < 8; ++i) {
            calib_stream.push_back({"GEMM_512", 0, true, 512, 0.0, make_ctx(0, true, 512, 0.0)});
            calib_stream.push_back({"GEMM_256_DL", 1, true, 256, 1.5, make_ctx(1, true, 256, 1.5)});
            calib_stream.push_back({"VADD_4M", 2, false, 4194304, 0.0, make_ctx(2, false, 4194304, 0.0)});
            calib_stream.push_back({"GEMM_1024", 3, true, 1024, 0.0, make_ctx(3, true, 1024, 0.0)});
        }
        for (int i = 0; i < 12; ++i) {
            eval_stream.push_back({"GEMM_256_DL", 1, true, 256, 1.5, make_ctx(1, true, 256, 1.5)});
            eval_stream.push_back({"GEMM_512", 0, true, 512, 0.0, make_ctx(0, true, 512, 0.0)});
            eval_stream.push_back({"VADD_4M", 2, false, 4194304, 0.0, make_ctx(2, false, 4194304, 0.0)});
            eval_stream.push_back({"GEMM_1024", 3, true, 1024, 0.0, make_ctx(3, true, 1024, 0.0)});
        }

        // 3. Fixed Single-Device Baselines on held-out eval stream
        std::cout << "\n=== 3. FIXED SINGLE-DEVICE BASELINES (48-op held-out multi-phase stream) ===\n";
        double best_fixed_ms = 1e18;
        for (int di = 0; di < 3; ++di) {
            double total_ms = 0.0;
            size_t dl_miss = 0, dl_tot = 0;
            std::vector<double> frame_ms;
            for (const auto& t : eval_stream) {
                double ms = devs[di].run_task(t);
                total_ms += ms;
                if (t.deadline_ms > 0.0) {
                    dl_tot++;
                    frame_ms.push_back(ms);
                    if (ms > t.deadline_ms) dl_miss++;
                }
            }
            auto fs = compute_stats(frame_ms);
            double avg_fps = 1000.0 / std::max(fs.mean_ms, 1e-6);
            double low1_fps = 1000.0 / std::max(fs.p99_ms, 1e-6);
            if (total_ms < best_fixed_ms) best_fixed_ms = total_ms;
            std::cout << std::fixed << std::setprecision(2)
                      << "  " << std::left << std::setw(14) << devs[di].name
                      << " total=" << std::setw(8) << total_ms << "ms"
                      << " | Gaming(256^3,1.5ms): avgFPS=" << std::setw(6) << avg_fps
                      << " 1%low=" << std::setw(6) << low1_fps
                      << " miss=" << dl_miss << "/" << dl_tot << "\n";
        }

        // 4. All 5 Controllers: calibrate on calib_stream, then evaluate on held-out eval_stream
        std::cout << "\n=== 4. 5-CONTROLLER COMPARISON (held-out 48-op stream, gaming deadline=1.5ms) ===\n";
        std::cout << "  controller        total_ms  MAE_ms   dec_us   upd_us  oh_%   switches  miss  avgFPS  1%low   vsBestFix\n";
        for (ControllerKind kind : {ControllerKind::Deterministic, ControllerKind::GaussianMeanVar,
                                    ControllerKind::ThompsonSampling, ControllerKind::RecursiveRidge,
                                    ControllerKind::TinyNeural}) {
            CostWeights cw = default_weights(AppMode::Scientific);
            cw.lambda_risk = 0.6;
            ProbController ctrl(kind, cw, 2027);

            // Calibration phase (online updates on real hardware!)
            for (const auto& t : calib_stream) {
                auto acts = actions_for(t);
                auto dec = ctrl.select_action(t.ctx, acts.data(), acts.size());
                double ms = devs[dec.action_id].run_task(t);
                ctrl.observe(t.ctx, dec.action_id, ms);
            }

            // Held-out evaluation phase (disable exploration for Thompson during tight deadline)
            ctrl.reset_counters();
            ctrl.set_exploration_enabled(false);
            double total_ms = 0.0, abs_err_sum = 0.0;
            size_t dl_miss = 0, dl_tot = 0;
            std::vector<double> frame_ms;
            for (const auto& t : eval_stream) {
                auto acts = actions_for(t);
                auto dec = ctrl.select_action(t.ctx, acts.data(), acts.size());
                double ms = devs[dec.action_id].run_task(t);
                ctrl.observe(t.ctx, dec.action_id, ms);
                total_ms += ms;
                abs_err_sum += std::abs(dec.pred.mu_ms - ms);
                if (t.deadline_ms > 0.0) {
                    dl_tot++;
                    frame_ms.push_back(ms);
                    if (ms > t.deadline_ms) dl_miss++;
                }
            }
            auto fs = compute_stats(frame_ms);
            double avg_fps = 1000.0 / std::max(fs.mean_ms, 1e-6);
            double low1_fps = 1000.0 / std::max(fs.p99_ms, 1e-6);
            double mae = abs_err_sum / double(eval_stream.size());
            double dec_us = ctrl.total_decision_us() / double(ctrl.decisions());
            double upd_us = ctrl.total_update_us() / double(eval_stream.size());
            double oh_pct = ((ctrl.total_decision_us() + ctrl.total_update_us()) / 1000.0) / total_ms * 100.0;
            double rel_pct = (best_fixed_ms / total_ms) * 100.0;

            std::cout << std::fixed
                      << "  " << std::left << std::setw(18) << controller_name(kind)
                      << std::setprecision(2) << std::setw(10) << total_ms
                      << std::setprecision(3) << std::setw(9) << mae
                      << std::setprecision(2) << std::setw(9) << dec_us
                      << std::setw(8) << upd_us
                      << std::setprecision(4) << std::setw(7) << oh_pct
                      << std::setw(10) << ctrl.switches()
                      << dl_miss << "/" << std::setw(4) << dl_tot
                      << std::setprecision(1) << std::setw(8) << avg_fps
                      << std::setw(8) << low1_fps
                      << std::setprecision(1) << rel_pct << "%\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
