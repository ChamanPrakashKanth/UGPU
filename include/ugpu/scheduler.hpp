#pragma once
#include "ugpu/runtime.hpp"
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ugpu::sched {

using TensorId = uint64_t;

enum class Tier : uint8_t {
    Unallocated = 0,
    Hot = 1,   // Dedicated GPU VRAM
    Warm = 2,  // System RAM (pinned when supported)
    Cold = 3,  // NVMe / SSD backing file
};

inline const char* tier_name(Tier t) {
    switch (t) {
        case Tier::Hot: return "HOT(VRAM)";
        case Tier::Warm: return "WARM(RAM)";
        case Tier::Cold: return "COLD(SSD)";
        default: return "UNALLOC";
    }
}

enum class Policy : uint8_t {
    LRU = 0,
    LFU = 1,
    DAGPrefetch = 2,
    CostAware = 3,
    HybridAdaptive = 4,
};

inline const char* policy_name(Policy p) {
    switch (p) {
        case Policy::LRU: return "LRU";
        case Policy::LFU: return "LFU";
        case Policy::DAGPrefetch: return "DAGPrefetch";
        case Policy::CostAware: return "CostAware";
        case Policy::HybridAdaptive: return "HybridAdaptive";
        default: return "Unknown";
    }
}

struct BudgetConfig {
    uint64_t vram_budget_bytes = 512ULL * 1024 * 1024;
    uint64_t ram_budget_bytes = 512ULL * 1024 * 1024;
    uint64_t disk_budget_bytes = 8ULL * 1024 * 1024 * 1024;
    std::string spill_dir = ".ugpu_spill";
    bool use_pinned_warm = true;
    int prefetch_depth = 2; // 1=none, 2=double-buffer, 3=triple-buffer
    Policy policy = Policy::HybridAdaptive;

    // Cost model parameters (updated dynamically from measured transfers)
    double pcie_bw_gbps = 6.5;
    double ssd_read_gbps = 2.0;
    double ssd_write_gbps = 1.5;
};

struct SchedulerStats {
    uint64_t hits_hot = 0;
    uint64_t hits_warm = 0;
    uint64_t hits_cold = 0;

    uint64_t bytes_ssd_read = 0;
    uint64_t bytes_ssd_write = 0;
    uint64_t bytes_pcie_h2d = 0;
    uint64_t bytes_pcie_d2h = 0;

    uint64_t evictions_hot_to_warm = 0;
    uint64_t evictions_warm_to_cold = 0;
    uint64_t evictions_dropped_clean = 0;

    uint64_t prefetches_issued = 0;
    uint64_t prefetches_useful = 0;
    uint64_t prefetches_wasted = 0;

    uint64_t peak_vram_bytes = 0;
    uint64_t peak_ram_bytes = 0;
    uint64_t peak_disk_bytes = 0;

    double total_compute_ms = 0.0;
    double total_wait_ms = 0.0;
    double total_transfer_ms = 0.0;
    double scheduler_overhead_us = 0.0;
    uint64_t policy_switches = 0;

    double hot_hit_rate() const {
        uint64_t tot = hits_hot + hits_warm + hits_cold;
        return tot ? double(hits_hot) / double(tot) : 0.0;
    }
    double prefetch_accuracy() const {
        uint64_t tot = prefetches_useful + prefetches_wasted;
        return tot ? double(prefetches_useful) / double(tot) : 0.0;
    }
};

struct TensorEntry {
    TensorId id = 0;
    std::string name;
    size_t elem_count = 0;
    size_t bytes = 0;
    Tier tier = Tier::Unallocated;
    bool dirty = false;          // Modified since last sync to lower tier
    bool has_cold_copy = false;  // Valid backing file exists on SSD
    uint64_t version = 0;
    uint64_t cold_version = 0;
    uint64_t warm_version = 0;
    int pin_count = 0;           // >0 prevents eviction while in flight

    // Access metadata for scheduling policies
    uint64_t access_count = 0;
    uint64_t last_access_step = 0;
    uint64_t next_use_step = UINT64_MAX;
    double ema_reuse_interval = 100.0;
    bool prefetched = false;
    bool prefetch_consumed = false;

    // Backing storage handles (owned by manager)
    BufferPtr dev_buf;
    HostPinnedBuffer host_buf;
    std::string ssd_path;
};

struct DagNode {
    uint64_t id = 0;
    std::string label;
    std::vector<TensorId> reads;
    std::vector<TensorId> writes;
    std::vector<uint64_t> deps;
    std::function<void(class MemoryScheduler&)> fn;
};

class MemoryScheduler {
public:
    MemoryScheduler(Device& dev, BudgetConfig cfg);
    ~MemoryScheduler();

    MemoryScheduler(const MemoryScheduler&) = delete;
    MemoryScheduler& operator=(const MemoryScheduler&) = delete;

    // Register a new managed tensor (initially unallocated until written/initialized)
    TensorId create_tensor(const std::string& name, size_t float_count,
                           Tier initial_tier = Tier::Warm,
                           const float* init_data = nullptr);

    // Ensure tensor is resident in Hot (VRAM). Returns device Buffer reference.
    // Pins the tensor until release_tensor(id) is called.
    Buffer& acquire_hot(TensorId id, bool will_write = false);
    void release_tensor(TensorId id);

    // Read tensor contents back to host pointer (does not disturb tier unless needed)
    void read_to_host(TensorId id, float* dst, size_t float_count);

    // Explicitly hint next use step for DAG/predictive policies
    void set_next_use(TensorId id, uint64_t step);
    void advance_step();

    // Asynchronous prefetch request (runs on background transfer thread)
    void prefetch_async(TensorId id, Tier target_tier = Tier::Hot);
    void wait_all_transfers();

    // Execute a dependency-aware DAG with predictive lookahead prefetching
    void execute_dag(std::vector<DagNode>& nodes);

    // Drop a tensor and free all its backing storage (VRAM, RAM, SSD)
    void destroy_tensor(TensorId id);

    // Switch scheduling policy & reset stats
    void set_policy(Policy p);
    Policy active_policy() const { return active_policy_; }
    void reset_stats();

    const SchedulerStats& stats() const { return stats_; }
    const BudgetConfig& budget() const { return cfg_; }
    uint64_t used_vram() const { return used_vram_; }
    uint64_t used_ram() const { return used_ram_; }
    uint64_t used_disk() const { return used_disk_; }
    Tier tensor_tier(TensorId id) const;
    size_t tensor_bytes(TensorId id) const;

    // Force eviction of a specific tensor to target tier (for tests)
    bool evict_tensor(TensorId id, Tier target_tier);

    // Helper: theoretical steady-state tile bound (strictly labeled theoretical!)
    static double theoretical_tile_bound_ms(double t_storage, double t_transfer, double t_compute) {
        return std::max(t_storage, std::max(t_transfer, t_compute));
    }

private:
    struct PrefetchJob {
        TensorId id;
        Tier target;
    };

    Device& dev_;
    BudgetConfig cfg_;
    Policy active_policy_;
    uint64_t next_id_ = 1;
    uint64_t step_ = 0;

    mutable std::mutex mu_;
    std::unordered_map<TensorId, std::unique_ptr<TensorEntry>> tensors_;
    uint64_t used_vram_ = 0;
    uint64_t used_ram_ = 0;
    uint64_t used_disk_ = 0;
    SchedulerStats stats_{};

    // Online hybrid adaptive bandit state (sliding window)
    uint64_t win_hits_ = 0;
    uint64_t win_misses_ = 0;
    uint64_t win_steps_ = 0;
    std::vector<double> policy_ema_score_ = {0.5, 0.5, 0.5, 0.5};

    // Background async transfer thread (SSD<->RAM prefetch)
    std::thread worker_;
    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::condition_variable q_done_cv_;
    std::queue<PrefetchJob> job_q_;
    bool stop_worker_ = false;
    std::atomic<int> inflight_jobs_{0};

    void worker_loop();
    void ensure_vram_space_locked(size_t needed, TensorId exclude_id);
    void ensure_ram_space_locked(size_t needed, TensorId exclude_id);
    void ensure_disk_space_locked(size_t needed);
    TensorId select_victim_locked(Tier tier, TensorId exclude_id);
    double eviction_score_locked(const TensorEntry& e, Tier tier) const;

    void spill_warm_to_cold_locked(TensorEntry& e);
    void load_cold_to_warm_locked(TensorEntry& e);
    void demote_hot_to_warm_locked(TensorEntry& e);
    void promote_warm_to_hot_locked(TensorEntry& e);
    void update_peaks_locked();
    void maybe_adapt_policy_locked(bool was_hit);
};

} // namespace ugpu::sched
