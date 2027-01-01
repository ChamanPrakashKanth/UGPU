#include "ugpu/hw_detect.hpp"
#include "ugpu/runtime.hpp"
#include "ugpu/scheduler.hpp"
#include "ugpu/verify.hpp"
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace ugpu;
using namespace ugpu::sched;
using namespace ugpu::verify;
using Clock = std::chrono::steady_clock;

namespace {

constexpr const char* SPILL_DIR = ".ugpu_spill";

void expect(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("ASSERT FAIL: ") + msg);
}

void run_tests(Device& dev) {
    std::cout << "\n=== SCHEDULER CORRECTNESS & SAFETY TESTS (" << dev.caps().backend << ") ===\n";

    // 1. Hot -> Warm -> Cold -> Warm -> Hot dirty writeback integrity
    {
        BudgetConfig bc;
        bc.vram_budget_bytes = 16ULL * 1024 * 1024;
        bc.ram_budget_bytes = 16ULL * 1024 * 1024;
        bc.disk_budget_bytes = 64ULL * 1024 * 1024;
        bc.spill_dir = SPILL_DIR;
        bc.use_pinned_warm = dev.caps().supports_pinned_host;
        MemoryScheduler sched(dev, bc);

        constexpr size_t N = 1024 * 256; // 1 MiB
        auto x = random_f32(N, 7);
        auto y = random_f32(N, 8);
        auto tx = sched.create_tensor("x", N, Tier::Cold, x.data());
        auto ty = sched.create_tensor("y", N, Tier::Warm, y.data());
        auto tz = sched.create_tensor("z", N, Tier::Warm, nullptr);

        expect(sched.tensor_tier(tx) == Tier::Cold, "x should start Cold");
        expect(sched.tensor_tier(ty) == Tier::Warm, "y should start Warm");

        {
            Buffer& bx = sched.acquire_hot(tx, false);
            Buffer& by = sched.acquire_hot(ty, false);
            Buffer& bz = sched.acquire_hot(tz, true);
            dev.add(bx, by, bz, N);
            dev.sync();
            // Pinned tensors must NOT be evictable while acquired
            expect(!sched.evict_tensor(tx, Tier::Warm), "pinned tensor must refuse eviction");
            sched.release_tensor(tx);
            sched.release_tensor(ty);
            sched.release_tensor(tz);
        }

        // Force dirty tz down to Cold and back
        expect(sched.evict_tensor(tz, Tier::Cold), "evict dirty z to Cold");
        expect(sched.tensor_tier(tz) == Tier::Cold, "z should be Cold");
        uint64_t ssd_writes_after_dirty = sched.stats().bytes_ssd_write;
        expect(ssd_writes_after_dirty >= N * 4, "dirty tensor must write to SSD");

        // Promote back to Hot and immediately evict clean copy: MUST NOT rewrite SSD!
        Buffer& bz2 = sched.acquire_hot(tz, false);
        (void)bz2;
        sched.release_tensor(tz);
        expect(sched.evict_tensor(tz, Tier::Cold), "evict clean z to Cold");
        expect(sched.stats().bytes_ssd_write == ssd_writes_after_dirty,
               "clean eviction must NOT rewrite SSD");
        expect(sched.stats().evictions_dropped_clean >= 1,
               "clean eviction counter should increment");

        F32Vec got(N), exp(N);
        for (size_t i = 0; i < N; ++i) exp[i] = x[i] + y[i];
        sched.read_to_host(tz, got.data(), N);
        check_close(got, exp, 1e-6f, 1e-6f, "roundtrip_dirty_clean");
        std::cout << "  PASS: dirty/clean eviction, pin protection, Hot<->Warm<->Cold integrity\n";
    }

    // 2. Strict budget enforcement
    {
        BudgetConfig bc;
        bc.vram_budget_bytes = 2ULL * 1024 * 1024;
        bc.ram_budget_bytes = 4ULL * 1024 * 1024;
        bc.disk_budget_bytes = 4ULL * 1024 * 1024;
        bc.spill_dir = SPILL_DIR;
        bc.use_pinned_warm = dev.caps().supports_pinned_host;
        MemoryScheduler sched(dev, bc);

        bool threw = false;
        try {
            // 3 MiB tensor > 2 MiB VRAM budget
            auto t = sched.create_tensor("too_big", 3 * 256 * 1024, Tier::Hot);
            (void)t;
        } catch (const std::runtime_error&) {
            threw = true;
        }
        expect(threw, "oversized Hot tensor must throw");

        // Fill disk budget and verify overflow is rejected
        auto t1 = sched.create_tensor("d1", 1024 * 1024, Tier::Cold); // 4 MiB
        bool disk_threw = false;
        try {
            auto t2 = sched.create_tensor("d2", 256 * 1024, Tier::Cold); // +1 MiB > 4 MiB
            (void)t2;
        } catch (const std::runtime_error&) {
            disk_threw = true;
        }
        expect(disk_threw, "disk budget overflow must throw");
        sched.destroy_tensor(t1);
        expect(sched.used_disk() == 0, "destroy_tensor must reclaim disk space");
        std::cout << "  PASS: strict VRAM/RAM/disk budget enforcement & spill cleanup\n";
    }

    // 3. DAG execution correctness under VRAM pressure (multiple GEMMs)
    {
        constexpr size_t S = 256; // 256x256 FP32 = 256 KiB each
        BudgetConfig bc;
        bc.vram_budget_bytes = 1024ULL * 1024; // Fits only 4 matrices at once
        bc.ram_budget_bytes = 4ULL * 1024 * 1024;
        bc.disk_budget_bytes = 32ULL * 1024 * 1024;
        bc.spill_dir = SPILL_DIR;
        bc.prefetch_depth = 2;
        bc.policy = Policy::DAGPrefetch;
        bc.use_pinned_warm = dev.caps().supports_pinned_host;
        MemoryScheduler sched(dev, bc);

        auto ha = random_f32(S * S, 11);
        auto hb = random_f32(S * S, 12);
        auto hc = random_f32(S * S, 13);
        auto ta = sched.create_tensor("A", S * S, Tier::Cold, ha.data());
        auto tb = sched.create_tensor("B", S * S, Tier::Cold, hb.data());
        auto tc = sched.create_tensor("C", S * S, Tier::Cold, hc.data());
        auto t_ab = sched.create_tensor("AB", S * S, Tier::Warm);
        auto t_out = sched.create_tensor("OUT", S * S, Tier::Warm);

        std::vector<DagNode> nodes;
        nodes.push_back({0, "gemm_AB", {ta, tb}, {t_ab}, {}, [&](MemoryScheduler& s) {
            Buffer& ba = s.acquire_hot(ta);
            Buffer& bb = s.acquire_hot(tb);
            Buffer& bab = s.acquire_hot(t_ab, true);
            dev.gemm(ba, bb, bab, S, S, S);
            s.release_tensor(ta); s.release_tensor(tb); s.release_tensor(t_ab);
        }});
        nodes.push_back({1, "gemm_AB_C", {t_ab, tc}, {t_out}, {0}, [&](MemoryScheduler& s) {
            Buffer& bab = s.acquire_hot(t_ab);
            Buffer& bc_buf = s.acquire_hot(tc);
            Buffer& bo = s.acquire_hot(t_out, true);
            dev.gemm(bab, bc_buf, bo, S, S, S);
            s.release_tensor(t_ab); s.release_tensor(tc); s.release_tensor(t_out);
        }});
        sched.execute_dag(nodes);

        F32Vec got(S * S);
        sched.read_to_host(t_out, got.data(), S * S);
        auto ref_ab = ref_gemm(ha, hb, S, S, S);
        auto ref_out = ref_gemm(ref_ab, hc, S, S, S);
        check_close(got, ref_out, 5e-3f, 5e-4f, "dag_2gemm");
        expect(sched.stats().peak_vram_bytes <= bc.vram_budget_bytes, "peak VRAM exceeded budget");
        std::cout << "  PASS: DAG 2-stage GEMM correctness under tight VRAM budget"
                  << " (peak_vram=" << (sched.stats().peak_vram_bytes / 1024) << "KB"
                  << ", prefetches=" << sched.stats().prefetches_issued << ")\n";
    }
}

void print_policy_row(const char* workload, Policy p, double wall_ms, const SchedulerStats& st) {
    double mb = [](double b){ return b / (1024.0 * 1024.0); }(0);
    (void)mb;
    std::cout << std::fixed << std::setprecision(2)
              << "  " << std::left << std::setw(15) << policy_name(p)
              << " wall=" << std::setw(8) << wall_ms << "ms"
              << " hit=" << std::setw(5) << (st.hot_hit_rate() * 100.0) << "%"
              << " pcie=" << std::setw(7) << (double(st.bytes_pcie_h2d + st.bytes_pcie_d2h) / 1048576.0) << "MB"
              << " ssd=" << std::setw(7) << (double(st.bytes_ssd_read + st.bytes_ssd_write) / 1048576.0) << "MB"
              << " pf=" << st.prefetches_useful << "/" << st.prefetches_issued
              << " oh=" << std::setprecision(1) << st.scheduler_overhead_us << "us"
              << " wait=" << std::setprecision(2) << st.total_wait_ms << "ms\n";
    (void)workload;
}

void run_policy_comparison(Device& dev) {
    const std::vector<Policy> policies = {
        Policy::LRU, Policy::LFU, Policy::DAGPrefetch, Policy::CostAware, Policy::HybridAdaptive
    };

    // Workload 1: RepeatedReuse (skewed hot core + cold scan)
    // 24 tensors x 8 MiB = 192 MiB logical working set; VRAM=48 MiB (6 tensors), RAM=96 MiB (12 tensors)
    {
        constexpr size_t NT = 24;
        constexpr size_t T_ELEMS = 2ULL * 1024 * 1024; // 8 MiB
        std::mt19937 rng(42);
        std::vector<size_t> trace;
        for (int i = 0; i < 64; ++i) {
            // 65% hits to hot core [0..3], 35% scan over [4..23]
            if ((rng() % 100) < 65) trace.push_back(rng() % 4);
            else trace.push_back(4 + (rng() % (NT - 4)));
        }

        std::cout << "\n=== POLICY COMPARISON: RepeatedReuse (192MB WS, 48MB VRAM, 96MB RAM, 64 ops) ===\n";
        for (Policy p : policies) {
            BudgetConfig bc;
            bc.vram_budget_bytes = 48ULL * 1024 * 1024;
            bc.ram_budget_bytes = 96ULL * 1024 * 1024;
            bc.disk_budget_bytes = 512ULL * 1024 * 1024;
            bc.spill_dir = SPILL_DIR;
            bc.policy = p;
            bc.prefetch_depth = (p == Policy::DAGPrefetch || p == Policy::HybridAdaptive) ? 2 : 1;
            bc.use_pinned_warm = dev.caps().supports_pinned_host;
            MemoryScheduler sched(dev, bc);

            std::vector<TensorId> ids;
            for (size_t i = 0; i < NT; ++i) {
                ids.push_back(sched.create_tensor("t" + std::to_string(i), T_ELEMS, Tier::Cold));
            }
            sched.reset_stats();
            auto out = sched.create_tensor("out", T_ELEMS, Tier::Hot);

            auto t0 = Clock::now();
            for (size_t step = 0; step < trace.size(); ++step) {
                // Compute next-use hint for DAGPrefetch/HybridAdaptive
                if (p == Policy::DAGPrefetch || p == Policy::HybridAdaptive) {
                    for (size_t tid = 0; tid < NT; ++tid) {
                        uint64_t next = UINT64_MAX;
                        for (size_t f = step + 1; f < trace.size(); ++f) {
                            if (trace[f] == tid) { next = f; break; }
                        }
                        sched.set_next_use(ids[tid], next);
                    }
                    if (step + 1 < trace.size()) sched.prefetch_async(ids[trace[step + 1]], Tier::Warm);
                }
                Buffer& bx = sched.acquire_hot(ids[trace[step]], false);
                Buffer& bo = sched.acquire_hot(out, true);
                dev.add(bx, bo, bo, T_ELEMS);
                dev.sync();
                sched.release_tensor(ids[trace[step]]);
                sched.release_tensor(out);
                sched.advance_step();
            }
            sched.wait_all_transfers();
            double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            print_policy_row("RepeatedReuse", p, ms, sched.stats());
        }
    }

    // Workload 2: Adversarial RandomAccess (no reuse structure)
    {
        constexpr size_t NT = 20;
        constexpr size_t T_ELEMS = 2ULL * 1024 * 1024; // 8 MiB (160 MiB WS)
        std::mt19937 rng(99);
        std::vector<size_t> trace;
        for (int i = 0; i < 48; ++i) trace.push_back(rng() % NT);

        std::cout << "\n=== POLICY COMPARISON: RandomAccess (160MB WS, 48MB VRAM, 80MB RAM, 48 ops) ===\n";
        for (Policy p : policies) {
            BudgetConfig bc;
            bc.vram_budget_bytes = 48ULL * 1024 * 1024;
            bc.ram_budget_bytes = 80ULL * 1024 * 1024;
            bc.disk_budget_bytes = 512ULL * 1024 * 1024;
            bc.spill_dir = SPILL_DIR;
            bc.policy = p;
            bc.prefetch_depth = (p == Policy::DAGPrefetch || p == Policy::HybridAdaptive) ? 2 : 1;
            bc.use_pinned_warm = dev.caps().supports_pinned_host;
            MemoryScheduler sched(dev, bc);

            std::vector<TensorId> ids;
            for (size_t i = 0; i < NT; ++i) {
                ids.push_back(sched.create_tensor("r" + std::to_string(i), T_ELEMS, Tier::Cold));
            }
            sched.reset_stats();
            auto out = sched.create_tensor("out", T_ELEMS, Tier::Hot);

            auto t0 = Clock::now();
            for (size_t step = 0; step < trace.size(); ++step) {
                if ((p == Policy::DAGPrefetch || p == Policy::HybridAdaptive) && step + 1 < trace.size()) {
                    sched.prefetch_async(ids[trace[step + 1]], Tier::Warm);
                }
                Buffer& bx = sched.acquire_hot(ids[trace[step]], false);
                Buffer& bo = sched.acquire_hot(out, true);
                dev.add(bx, bo, bo, T_ELEMS);
                dev.sync();
                sched.release_tensor(ids[trace[step]]);
                sched.release_tensor(out);
                sched.advance_step();
            }
            sched.wait_all_transfers();
            double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            print_policy_row("RandomAccess", p, ms, sched.stats());
        }
    }

    // Workload 3: SequentialStream (16 tensors x 16 MiB = 256 MiB, VRAM=48 MiB, RAM=96 MiB)
    {
        constexpr size_t NT = 16;
        constexpr size_t T_ELEMS = 4ULL * 1024 * 1024; // 16 MiB each
        std::cout << "\n=== POLICY COMPARISON: SequentialStream (256MB WS, 48MB VRAM, 96MB RAM) ===\n";
        for (Policy p : policies) {
            BudgetConfig bc;
            bc.vram_budget_bytes = 48ULL * 1024 * 1024;
            bc.ram_budget_bytes = 96ULL * 1024 * 1024;
            bc.disk_budget_bytes = 512ULL * 1024 * 1024;
            bc.spill_dir = SPILL_DIR;
            bc.policy = p;
            bc.prefetch_depth = (p == Policy::DAGPrefetch || p == Policy::HybridAdaptive) ? 2 : 1;
            bc.use_pinned_warm = dev.caps().supports_pinned_host;
            MemoryScheduler sched(dev, bc);

            std::vector<TensorId> ids;
            for (size_t i = 0; i < NT; ++i) {
                ids.push_back(sched.create_tensor("s" + std::to_string(i), T_ELEMS, Tier::Cold));
            }
            sched.reset_stats();
            auto out = sched.create_tensor("out", T_ELEMS, Tier::Hot);

            auto t0 = Clock::now();
            for (size_t i = 0; i < NT; ++i) {
                if ((p == Policy::DAGPrefetch || p == Policy::HybridAdaptive) && i + 1 < NT) {
                    sched.prefetch_async(ids[i + 1], Tier::Warm);
                }
                Buffer& bx = sched.acquire_hot(ids[i], false);
                Buffer& bo = sched.acquire_hot(out, true);
                dev.add(bx, bo, bo, T_ELEMS);
                dev.sync();
                sched.release_tensor(ids[i]);
                sched.release_tensor(out);
                sched.advance_step();
            }
            sched.wait_all_transfers();
            double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            print_policy_row("SequentialStream", p, ms, sched.stats());
        }
    }
}

void run_ooc_pipeline_bench(Device& dev) {
    // Out-of-core tiled GEMM stream: 16 tiles of 1024x1024 (4 MiB each -> 16*4*2 = 128 MiB inputs)
    // Strict VRAM budget = 24 MiB, RAM budget = 64 MiB.
    // Compare prefetch_depth = 1 (demand), 2 (double-buffer), 3 (triple-buffer).
    constexpr size_t TILES = 16;
    constexpr size_t SIDE = 1024;
    constexpr size_t ELEMS = SIDE * SIDE; // 4 MiB

    std::cout << "\n=== OUT-OF-CORE TILED GEMM PIPELINE (16x 1024^3 GEMMs, 24MB VRAM, 64MB RAM) ===\n";
    for (int depth : {1, 2, 3}) {
        BudgetConfig bc;
        bc.vram_budget_bytes = 24ULL * 1024 * 1024;
        bc.ram_budget_bytes = 64ULL * 1024 * 1024;
        bc.disk_budget_bytes = 512ULL * 1024 * 1024;
        bc.spill_dir = SPILL_DIR;
        bc.policy = (depth == 1) ? Policy::LRU : Policy::DAGPrefetch;
        bc.prefetch_depth = depth;
        bc.use_pinned_warm = dev.caps().supports_pinned_host;
        MemoryScheduler sched(dev, bc);

        std::vector<TensorId> A, B;
        for (size_t i = 0; i < TILES; ++i) {
            A.push_back(sched.create_tensor("A" + std::to_string(i), ELEMS, Tier::Cold));
            B.push_back(sched.create_tensor("B" + std::to_string(i), ELEMS, Tier::Cold));
        }
        auto C = sched.create_tensor("C", ELEMS, Tier::Hot);
        sched.reset_stats();

        std::vector<DagNode> nodes;
        for (size_t i = 0; i < TILES; ++i) {
            nodes.push_back({i, "gemm_" + std::to_string(i), {A[i], B[i]}, {C}, {},
                             [&, i](MemoryScheduler& s) {
                Buffer& ba = s.acquire_hot(A[i]);
                Buffer& bb = s.acquire_hot(B[i]);
                Buffer& bc_buf = s.acquire_hot(C, true);
                dev.gemm(ba, bb, bc_buf, SIDE, SIDE, SIDE);
                s.release_tensor(A[i]); s.release_tensor(B[i]); s.release_tensor(C);
            }});
        }

        auto t0 = Clock::now();
        sched.execute_dag(nodes);
        double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        const auto& st = sched.stats();
        double total_gflops = double(TILES) * 2.0 * double(SIDE) * SIDE * SIDE / (wall_ms * 1e6);
        double t_tile_compute = st.total_compute_ms / double(TILES);
        double t_tile_ssd = (double(st.bytes_ssd_read) / 1e6) / std::max(bc.ssd_read_gbps, 0.1) / double(TILES);
        double t_tile_pcie = (double(st.bytes_pcie_h2d) / 1e6) / std::max(bc.pcie_bw_gbps, 0.1) / double(TILES);
        double t_bound = MemoryScheduler::theoretical_tile_bound_ms(t_tile_ssd, t_tile_pcie, t_tile_compute);

        std::cout << std::fixed << std::setprecision(2)
                  << "  depth=" << depth << (depth == 1 ? "(demand)  " : depth == 2 ? "(double)  " : "(triple)  ")
                  << " wall=" << wall_ms << "ms"
                  << " eff_GFLOP/s=" << total_gflops
                  << " wait=" << st.total_wait_ms << "ms"
                  << " pf=" << st.prefetches_useful << "/" << st.prefetches_issued
                  << " | THEO_BOUND=" << t_bound << "ms/tile (actual=" << (wall_ms / TILES) << "ms/tile)\n";
    }
}

void run_ooc_scale_sweep(Device& dev, const HardwareInfo& hw) {
    std::cout << "\n=== OUT-OF-CORE WORKING-SET SCALING SWEEP (NVMe-backed, strict 128MB VRAM / 256MB RAM) ===\n";
    // Test 256 MB, 512 MB, 1 GB, 2 GB, 4 GB (skip anything exceeding safe free disk budget)
    const std::vector<size_t> ws_mb_list = {256, 512, 1024, 2048, 4096};
    constexpr size_t CHUNK_MB = 16;
    constexpr size_t CHUNK_ELEMS = CHUNK_MB * 1024 * 1024 / sizeof(float);

    for (size_t ws_mb : ws_mb_list) {
        uint64_t ws_bytes = uint64_t(ws_mb) * 1024ULL * 1024ULL;
        if (ws_bytes > hw.disk_free_bytes / 4) {
            std::cout << "  WS=" << ws_mb << "MB: SKIP (exceeds safe 25% free disk limit)\n";
            continue;
        }
        BudgetConfig bc;
        bc.vram_budget_bytes = 128ULL * 1024 * 1024;
        bc.ram_budget_bytes = 256ULL * 1024 * 1024;
        bc.disk_budget_bytes = ws_bytes + 64ULL * 1024 * 1024;
        bc.spill_dir = SPILL_DIR;
        bc.policy = Policy::DAGPrefetch;
        bc.prefetch_depth = 2;
        bc.use_pinned_warm = dev.caps().supports_pinned_host;
        MemoryScheduler sched(dev, bc);

        size_t num_chunks = ws_mb / CHUNK_MB;
        std::vector<TensorId> ids;
        ids.reserve(num_chunks);
        for (size_t i = 0; i < num_chunks; ++i) {
            ids.push_back(sched.create_tensor("w" + std::to_string(i), CHUNK_ELEMS, Tier::Cold));
        }
        auto acc = sched.create_tensor("acc", CHUNK_ELEMS, Tier::Hot);
        sched.reset_stats();

        auto t0 = Clock::now();
        for (size_t i = 0; i < num_chunks; ++i) {
            if (i + 1 < num_chunks) sched.prefetch_async(ids[i + 1], Tier::Warm);
            Buffer& bx = sched.acquire_hot(ids[i], false);
            Buffer& ba = sched.acquire_hot(acc, true);
            dev.add(bx, ba, ba, CHUNK_ELEMS);
            dev.sync();
            sched.release_tensor(ids[i]);
            sched.release_tensor(acc);
            sched.advance_step();
        }
        sched.wait_all_transfers();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        const auto& st = sched.stats();
        double eff_gbps = (double(ws_bytes) / 1e6) / ms;
        std::cout << std::fixed << std::setprecision(2)
                  << "  WS=" << std::setw(4) << ws_mb << "MB"
                  << " wall=" << std::setw(8) << ms << "ms"
                  << " eff_stream=" << std::setw(5) << eff_gbps << "GB/s"
                  << " peak_vram=" << (st.peak_vram_bytes / 1048576) << "MB"
                  << " peak_ram=" << (st.peak_ram_bytes / 1048576) << "MB"
                  << " ssd_r=" << (st.bytes_ssd_read / 1048576) << "MB"
                  << " pf=" << st.prefetches_useful << "/" << st.prefetches_issued << "\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string mode = argc > 1 ? argv[1] : "all";
        std::string backend = argc > 2 ? argv[2] : "cuda-ptx";

        auto hw = detect_hardware(SPILL_DIR, mode == "hw" || mode == "all");
        print_hardware_info(hw);
        if (mode == "hw") return 0;

        std::unique_ptr<Device> dev;
        if (backend == "cuda-ptx") {
            dev = make_cuda_drv_device(0, {128, 64, 16, 8, 4, 1, false, true, false});
        } else if (backend == "opencl") {
            dev = make_opencl_device(0, {64, 64, 32, 4, 4, 1, false, true, false});
        } else if (backend == "cpu") {
            dev = make_cpu_device(2);
        } else {
            throw std::invalid_argument("backend must be cuda-ptx, opencl, or cpu");
        }
        std::cout << "DEVICE  : " << dev->name() << "\n";

        if (mode == "test" || mode == "all") run_tests(*dev);
        if (mode == "policies" || mode == "all") run_policy_comparison(*dev);
        if (mode == "ooc" || mode == "all") run_ooc_pipeline_bench(*dev);
        if (mode == "scale") run_ooc_scale_sweep(*dev, hw);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
