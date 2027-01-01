#include "ugpu/scheduler.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <unistd.h>

namespace ugpu::sched {

namespace {
using Clock = std::chrono::steady_clock;

void write_all_fd(int fd, const void* buf, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < bytes) {
        ssize_t w = ::pwrite(fd, p + done, bytes - done, off_t(done));
        if (w <= 0) {
            throw std::runtime_error("SSD pwrite failed");
        }
        done += size_t(w);
    }
}

void read_all_fd(int fd, void* buf, size_t bytes) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < bytes) {
        ssize_t r = ::pread(fd, p + done, bytes - done, off_t(done));
        if (r <= 0) {
            throw std::runtime_error("SSD pread failed");
        }
        done += size_t(r);
    }
}

} // namespace

MemoryScheduler::MemoryScheduler(Device& dev, BudgetConfig cfg)
    : dev_(dev), cfg_(std::move(cfg)), active_policy_(cfg_.policy) {
    std::filesystem::create_directories(cfg_.spill_dir);
    worker_ = std::thread(&MemoryScheduler::worker_loop, this);
}

MemoryScheduler::~MemoryScheduler() {
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        stop_worker_ = true;
    }
    q_cv_.notify_all();
    if (worker_.joinable()) worker_.join();

    std::lock_guard<std::mutex> lk(mu_);
    for (auto& kv : tensors_) {
        if (!kv.second->ssd_path.empty()) {
            std::error_code ec;
            std::filesystem::remove(kv.second->ssd_path, ec);
        }
    }
    tensors_.clear();
}

void MemoryScheduler::worker_loop() {
    while (true) {
        PrefetchJob job{};
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            q_cv_.wait(lk, [&] { return stop_worker_ || !job_q_.empty(); });
            if (stop_worker_ && job_q_.empty()) return;
            job = job_q_.front();
            job_q_.pop();
        }
        try {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = tensors_.find(job.id);
            if (it != tensors_.end()) {
                TensorEntry& e = *it->second;
                // Async worker performs Cold(SSD) -> Warm(RAM) prefetch safely
                // (VRAM transfers stay on the device-owning thread for driver safety)
                if (e.tier == Tier::Cold && e.has_cold_copy && e.pin_count == 0) {
                    if (e.bytes <= cfg_.ram_budget_bytes) {
                        ensure_ram_space_locked(e.bytes, e.id);
                        load_cold_to_warm_locked(e);
                        e.prefetched = true;
                        e.prefetch_consumed = false;
                        stats_.prefetches_issued++;
                    }
                }
            }
        } catch (...) {
            // Prefetch is best-effort; demand path will handle errors explicitly
        }
        if (--inflight_jobs_ == 0) {
            std::lock_guard<std::mutex> lk(q_mu_);
            q_done_cv_.notify_all();
        }
    }
}

void MemoryScheduler::update_peaks_locked() {
    if (used_vram_ > stats_.peak_vram_bytes) stats_.peak_vram_bytes = used_vram_;
    if (used_ram_ > stats_.peak_ram_bytes) stats_.peak_ram_bytes = used_ram_;
    if (used_disk_ > stats_.peak_disk_bytes) stats_.peak_disk_bytes = used_disk_;
}

void MemoryScheduler::ensure_disk_space_locked(size_t needed) {
    if (used_disk_ + needed > cfg_.disk_budget_bytes) {
        throw std::runtime_error("Disk spill budget exceeded (need " +
                                 std::to_string(needed) + " bytes, used " +
                                 std::to_string(used_disk_) + "/" +
                                 std::to_string(cfg_.disk_budget_bytes) + ")");
    }
}

void MemoryScheduler::spill_warm_to_cold_locked(TensorEntry& e) {
    auto t0 = Clock::now();
    if (!e.host_buf.ptr) {
        throw std::runtime_error("Cannot spill tensor without host buffer: " + e.name);
    }
    if (e.ssd_path.empty()) {
        e.ssd_path = cfg_.spill_dir + "/tensor_" + std::to_string(e.id) + ".bin";
    }
    bool need_write = (!e.has_cold_copy || e.cold_version != e.version);
    if (need_write) {
        if (!e.has_cold_copy) ensure_disk_space_locked(e.bytes);
        int fd = ::open(e.ssd_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
        if (fd < 0) throw std::runtime_error("Failed to open spill file: " + e.ssd_path);
        try {
            write_all_fd(fd, e.host_buf.ptr, e.bytes);
        } catch (...) {
            ::close(fd);
            throw;
        }
        ::close(fd);
        if (!e.has_cold_copy) used_disk_ += e.bytes;
        e.has_cold_copy = true;
        e.cold_version = e.version;
        stats_.bytes_ssd_write += e.bytes;
        stats_.evictions_warm_to_cold++;
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        stats_.total_transfer_ms += ms;
        if (ms > 0.01) cfg_.ssd_write_gbps = 0.7 * cfg_.ssd_write_gbps + 0.3 * ((double(e.bytes) / 1e6) / ms);
    } else {
        stats_.evictions_dropped_clean++;
    }
    e.host_buf = HostPinnedBuffer{};
    used_ram_ -= e.bytes;
    e.tier = Tier::Cold;
    e.dirty = false;
    update_peaks_locked();
}

void MemoryScheduler::load_cold_to_warm_locked(TensorEntry& e) {
    auto t0 = Clock::now();
    if (!e.has_cold_copy || e.ssd_path.empty()) {
        throw std::runtime_error("Cold copy missing for tensor: " + e.name);
    }
    HostPinnedBuffer hb = cfg_.use_pinned_warm ? dev_.alloc_pinned(e.bytes)
                                               : HostPinnedBuffer(std::malloc(e.bytes), e.bytes, false,
                                                                  [](void* p) { std::free(p); });
    if (!hb.ptr) throw std::bad_alloc();
    int fd = ::open(e.ssd_path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("Failed to open spill file for read: " + e.ssd_path);
    try {
        read_all_fd(fd, hb.ptr, e.bytes);
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
    e.host_buf = std::move(hb);
    used_ram_ += e.bytes;
    e.tier = Tier::Warm;
    e.warm_version = e.cold_version;
    e.dirty = false;
    stats_.bytes_ssd_read += e.bytes;
    double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    stats_.total_transfer_ms += ms;
    if (ms > 0.01) cfg_.ssd_read_gbps = 0.7 * cfg_.ssd_read_gbps + 0.3 * ((double(e.bytes) / 1e6) / ms);
    update_peaks_locked();
}

void MemoryScheduler::demote_hot_to_warm_locked(TensorEntry& e) {
    auto t0 = Clock::now();
    bool need_d2h = (!e.host_buf.ptr || e.warm_version != e.version || e.dirty);
    if (need_d2h) {
        if (!e.host_buf.ptr) {
            ensure_ram_space_locked(e.bytes, e.id);
            e.host_buf = cfg_.use_pinned_warm ? dev_.alloc_pinned(e.bytes)
                                              : HostPinnedBuffer(std::malloc(e.bytes), e.bytes, false,
                                                                 [](void* p) { std::free(p); });
            if (!e.host_buf.ptr) throw std::bad_alloc();
            used_ram_ += e.bytes;
        }
        dev_.download_bytes(*e.dev_buf, e.host_buf.ptr, e.bytes);
        e.warm_version = e.version;
        stats_.bytes_pcie_d2h += e.bytes;
        stats_.evictions_hot_to_warm++;
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        stats_.total_transfer_ms += ms;
        if (ms > 0.01) cfg_.pcie_bw_gbps = 0.7 * cfg_.pcie_bw_gbps + 0.3 * ((double(e.bytes) / 1e6) / ms);
    } else {
        stats_.evictions_dropped_clean++;
    }
    e.dev_buf.reset();
    used_vram_ -= e.bytes;
    e.tier = Tier::Warm;
    e.dirty = false;
    update_peaks_locked();
}

void MemoryScheduler::promote_warm_to_hot_locked(TensorEntry& e) {
    auto t0 = Clock::now();
    ensure_vram_space_locked(e.bytes, e.id);
    BufferPtr db = dev_.alloc_bytes(e.elem_count, e.bytes);
    dev_.upload_bytes(*db, e.host_buf.ptr, e.bytes);
    e.dev_buf = std::move(db);
    used_vram_ += e.bytes;
    // Keep warm copy only if we have room; mark clean so future eviction can drop it for free
    e.warm_version = e.version;
    e.tier = Tier::Hot;
    e.dirty = false;
    stats_.bytes_pcie_h2d += e.bytes;
    double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    stats_.total_transfer_ms += ms;
    if (ms > 0.01) cfg_.pcie_bw_gbps = 0.7 * cfg_.pcie_bw_gbps + 0.3 * ((double(e.bytes) / 1e6) / ms);
    update_peaks_locked();
}

double MemoryScheduler::eviction_score_locked(const TensorEntry& e, Tier tier) const {
    // LOWER score = MORE likely to be evicted
    Policy p = active_policy_;
    if (p == Policy::HybridAdaptive) {
        // Pick best-performing heuristic based on EMA score
        int best = 0;
        for (int i = 1; i < 4; ++i) {
            if (policy_ema_score_[i] > policy_ema_score_[best]) best = i;
        }
        p = static_cast<Policy>(best);
    }

    switch (p) {
        case Policy::LRU:
            return double(e.last_access_step);
        case Policy::LFU:
            return double(e.access_count) + 1e-6 * double(e.last_access_step);
        case Policy::DAGPrefetch: {
            // Belady MIN approximation: evict tensor whose next use is farthest away
            if (e.next_use_step == UINT64_MAX) return -1e12 + double(e.last_access_step);
            if (e.next_use_step <= step_) return 1e12;
            double dist = double(e.next_use_step - step_);
            return 1.0 / (1.0 + dist);
        }
        case Policy::CostAware:
        default: {
            double size_mb = std::max(double(e.bytes) / (1024.0 * 1024.0), 0.001);
            double bw_gbps = (tier == Tier::Hot) ? std::max(cfg_.pcie_bw_gbps, 0.5)
                                                 : std::max(cfg_.ssd_write_gbps, 0.2);
            double reload_ms = (size_mb / 1000.0) / bw_gbps * 1000.0;
            double dirty_penalty = e.dirty ? (reload_ms * 1.5) : 0.0;
            double reuse_prob = 1.0 / (1.0 + std::max(e.ema_reuse_interval, 1.0));
            if (e.next_use_step != UINT64_MAX && e.next_use_step > step_) {
                reuse_prob = std::max(reuse_prob, 2.0 / (1.0 + double(e.next_use_step - step_)));
            }
            double freq = double(e.access_count);
            double pressure = (tier == Tier::Hot)
                ? double(used_vram_) / std::max(double(cfg_.vram_budget_bytes), 1.0)
                : double(used_ram_) / std::max(double(cfg_.ram_budget_bytes), 1.0);
            return ((reuse_prob * freq + 0.1) * (reload_ms + dirty_penalty)) /
                   (size_mb * (1.0 + pressure));
        }
    }
}

TensorId MemoryScheduler::select_victim_locked(Tier tier, TensorId exclude_id) {
    auto t0 = Clock::now();
    TensorId best_id = 0;
    double best_score = std::numeric_limits<double>::infinity();
    for (const auto& kv : tensors_) {
        const TensorEntry& e = *kv.second;
        if (e.id == exclude_id) continue;
        if (e.tier != tier) continue;
        if (e.pin_count > 0) continue;
        double s = eviction_score_locked(e, tier);
        if (s < best_score) {
            best_score = s;
            best_id = e.id;
        }
    }
    stats_.scheduler_overhead_us +=
        std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    return best_id;
}

void MemoryScheduler::ensure_vram_space_locked(size_t needed, TensorId exclude_id) {
    if (needed > cfg_.vram_budget_bytes) {
        throw std::runtime_error("Tensor exceeds VRAM budget");
    }
    while (used_vram_ + needed > cfg_.vram_budget_bytes) {
        TensorId vid = select_victim_locked(Tier::Hot, exclude_id);
        if (vid == 0) {
            throw std::runtime_error("VRAM budget exhausted: all Hot tensors are pinned");
        }
        demote_hot_to_warm_locked(*tensors_.at(vid));
    }
}

void MemoryScheduler::ensure_ram_space_locked(size_t needed, TensorId exclude_id) {
    if (needed > cfg_.ram_budget_bytes) {
        throw std::runtime_error("Tensor exceeds RAM budget");
    }
    while (used_ram_ + needed > cfg_.ram_budget_bytes) {
        TensorId vid = select_victim_locked(Tier::Warm, exclude_id);
        if (vid == 0) {
            // Try spilling a Warm copy of a Hot tensor? Only evict Tier::Warm directly
            throw std::runtime_error("RAM budget exhausted: all Warm tensors are pinned");
        }
        spill_warm_to_cold_locked(*tensors_.at(vid));
    }
}

void MemoryScheduler::maybe_adapt_policy_locked(bool was_hit) {
    if (cfg_.policy != Policy::HybridAdaptive) return;
    if (was_hit) win_hits_++;
    else win_misses_++;
    win_steps_++;
    if (win_steps_ >= 16) {
        double hit_rate = double(win_hits_) / double(win_steps_);
        int cur = 0;
        for (int i = 1; i < 4; ++i) {
            if (policy_ema_score_[i] > policy_ema_score_[cur]) cur = i;
        }
        policy_ema_score_[cur] = 0.6 * policy_ema_score_[cur] + 0.4 * hit_rate;
        if (hit_rate < 0.35) {
            // Exploration: gently decay current winner so another heuristic can be tried
            policy_ema_score_[cur] *= 0.7;
            stats_.policy_switches++;
        }
        win_hits_ = 0;
        win_misses_ = 0;
        win_steps_ = 0;
    }
}

TensorId MemoryScheduler::create_tensor(const std::string& name, size_t float_count,
                                        Tier initial_tier, const float* init_data) {
    if (!float_count) throw std::invalid_argument("zero-element tensor");
    size_t bytes = float_count * sizeof(float);
    std::lock_guard<std::mutex> lk(mu_);
    auto e = std::make_unique<TensorEntry>();
    e->id = next_id_++;
    e->name = name;
    e->elem_count = float_count;
    e->bytes = bytes;
    e->version = 1;
    e->last_access_step = step_;
    TensorId id = e->id;

    // Populate into Warm first if we have initial data
    ensure_ram_space_locked(bytes, id);
    e->host_buf = cfg_.use_pinned_warm ? dev_.alloc_pinned(bytes)
                                       : HostPinnedBuffer(std::malloc(bytes), bytes, false,
                                                          [](void* p) { std::free(p); });
    if (!e->host_buf.ptr) throw std::bad_alloc();
    if (init_data) {
        std::memcpy(e->host_buf.ptr, init_data, bytes);
    } else {
        std::memset(e->host_buf.ptr, 0, bytes);
    }
    used_ram_ += bytes;
    e->warm_version = e->version;
    e->tier = Tier::Warm;
    e->dirty = true;
    update_peaks_locked();

    try {
        if (initial_tier == Tier::Hot) {
            promote_warm_to_hot_locked(*e);
        } else if (initial_tier == Tier::Cold) {
            spill_warm_to_cold_locked(*e);
        }
    } catch (...) {
        // Exception-safe rollback so leaked bytes never poison budgets
        if (e->dev_buf) { used_vram_ -= e->bytes; e->dev_buf.reset(); }
        if (e->host_buf.ptr) { used_ram_ -= e->bytes; e->host_buf = HostPinnedBuffer{}; }
        if (e->has_cold_copy && !e->ssd_path.empty()) {
            std::error_code ec;
            std::filesystem::remove(e->ssd_path, ec);
            used_disk_ -= e->bytes;
        }
        throw;
    }

    tensors_.emplace(id, std::move(e));
    return id;
}

Buffer& MemoryScheduler::acquire_hot(TensorId id, bool will_write) {
    auto t0 = Clock::now();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = tensors_.find(id);
    if (it == tensors_.end()) throw std::invalid_argument("unknown tensor id");
    TensorEntry& e = *it->second;

    bool was_hit = (e.tier == Tier::Hot);
    if (e.tier == Tier::Hot) {
        stats_.hits_hot++;
    } else if (e.tier == Tier::Warm) {
        stats_.hits_warm++;
        if (e.prefetched && !e.prefetch_consumed) {
            e.prefetch_consumed = true;
            stats_.prefetches_useful++;
        }
        promote_warm_to_hot_locked(e);
    } else if (e.tier == Tier::Cold) {
        stats_.hits_cold++;
        ensure_ram_space_locked(e.bytes, e.id);
        load_cold_to_warm_locked(e);
        promote_warm_to_hot_locked(e);
    }

    if (e.access_count > 0 && step_ >= e.last_access_step) {
        double interval = double(step_ - e.last_access_step);
        e.ema_reuse_interval = 0.7 * e.ema_reuse_interval + 0.3 * interval;
    }
    e.access_count++;
    e.last_access_step = step_;
    e.pin_count++;
    if (will_write) {
        e.version++;
        e.dirty = true;
    }
    maybe_adapt_policy_locked(was_hit);

    double wait_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (!was_hit) stats_.total_wait_ms += wait_ms;
    return *e.dev_buf;
}

void MemoryScheduler::release_tensor(TensorId id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = tensors_.find(id);
    if (it == tensors_.end()) return;
    if (it->second->pin_count > 0) it->second->pin_count--;
}

void MemoryScheduler::read_to_host(TensorId id, float* dst, size_t float_count) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = tensors_.find(id);
    if (it == tensors_.end()) throw std::invalid_argument("unknown tensor id");
    TensorEntry& e = *it->second;
    if (float_count > e.elem_count) throw std::invalid_argument("read_to_host overflow");
    size_t bytes = float_count * sizeof(float);
    if (e.tier == Tier::Hot) {
        dev_.download_bytes(*e.dev_buf, dst, bytes);
        stats_.bytes_pcie_d2h += bytes;
    } else if (e.tier == Tier::Warm) {
        std::memcpy(dst, e.host_buf.ptr, bytes);
    } else if (e.tier == Tier::Cold) {
        int fd = ::open(e.ssd_path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("open failed for read_to_host");
        read_all_fd(fd, dst, bytes);
        ::close(fd);
        stats_.bytes_ssd_read += bytes;
    }
}

void MemoryScheduler::set_next_use(TensorId id, uint64_t step) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = tensors_.find(id);
    if (it != tensors_.end()) it->second->next_use_step = step;
}

void MemoryScheduler::advance_step() {
    std::lock_guard<std::mutex> lk(mu_);
    step_++;
}

void MemoryScheduler::prefetch_async(TensorId id, Tier target_tier) {
    if (cfg_.prefetch_depth <= 1) return;
    inflight_jobs_++;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        job_q_.push(PrefetchJob{id, target_tier});
    }
    q_cv_.notify_one();
}

void MemoryScheduler::wait_all_transfers() {
    std::unique_lock<std::mutex> lk(q_mu_);
    q_done_cv_.wait(lk, [&] { return inflight_jobs_.load() == 0; });
}

void MemoryScheduler::execute_dag(std::vector<DagNode>& nodes) {
    // 1. Pre-compute next-use steps for all tensors from the DAG
    std::unordered_map<TensorId, std::deque<uint64_t>> uses;
    for (size_t i = 0; i < nodes.size(); ++i) {
        for (TensorId t : nodes[i].reads) uses[t].push_back(i);
        for (TensorId t : nodes[i].writes) uses[t].push_back(i);
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& kv : uses) {
            auto it = tensors_.find(kv.first);
            if (it != tensors_.end() && !kv.second.empty()) {
                it->second->next_use_step = kv.second.front();
            }
        }
    }

    // 2. Execute nodes in order with lookahead async prefetching
    for (size_t i = 0; i < nodes.size(); ++i) {
        // Issue predictive prefetches up to prefetch_depth steps ahead
        if (active_policy_ == Policy::DAGPrefetch || active_policy_ == Policy::HybridAdaptive) {
            for (int ahead = 1; ahead < cfg_.prefetch_depth && (i + ahead) < nodes.size(); ++ahead) {
                for (TensorId t : nodes[i + ahead].reads) {
                    prefetch_async(t, Tier::Warm);
                }
            }
        }

        auto t0 = Clock::now();
        nodes[i].fn(*this);
        dev_.sync();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

        std::lock_guard<std::mutex> lk(mu_);
        stats_.total_compute_ms += ms;
        step_ = i + 1;
        // Update next_use_step for tensors touched by node i
        auto update_next = [&](TensorId t) {
            auto uit = uses.find(t);
            if (uit != uses.end()) {
                while (!uit->second.empty() && uit->second.front() <= i) {
                    uit->second.pop_front();
                }
                auto tit = tensors_.find(t);
                if (tit != tensors_.end()) {
                    tit->second->next_use_step =
                        uit->second.empty() ? UINT64_MAX : uit->second.front();
                }
            }
        };
        for (TensorId t : nodes[i].reads) update_next(t);
        for (TensorId t : nodes[i].writes) update_next(t);
    }
    wait_all_transfers();
}

void MemoryScheduler::destroy_tensor(TensorId id) {
    wait_all_transfers();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = tensors_.find(id);
    if (it == tensors_.end()) return;
    TensorEntry& e = *it->second;
    if (e.dev_buf) {
        used_vram_ -= e.bytes;
        e.dev_buf.reset();
    }
    if (e.host_buf.ptr) {
        used_ram_ -= e.bytes;
        e.host_buf = HostPinnedBuffer{};
    }
    if (e.has_cold_copy && !e.ssd_path.empty()) {
        std::error_code ec;
        std::filesystem::remove(e.ssd_path, ec);
        used_disk_ -= e.bytes;
    }
    tensors_.erase(it);
}

void MemoryScheduler::set_policy(Policy p) {
    std::lock_guard<std::mutex> lk(mu_);
    cfg_.policy = p;
    active_policy_ = p;
    policy_ema_score_ = {0.5, 0.5, 0.5, 0.5};
    win_hits_ = win_misses_ = win_steps_ = 0;
}

void MemoryScheduler::reset_stats() {
    std::lock_guard<std::mutex> lk(mu_);
    stats_ = SchedulerStats{};
    stats_.peak_vram_bytes = used_vram_;
    stats_.peak_ram_bytes = used_ram_;
    stats_.peak_disk_bytes = used_disk_;
}

Tier MemoryScheduler::tensor_tier(TensorId id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = tensors_.find(id);
    return (it == tensors_.end()) ? Tier::Unallocated : it->second->tier;
}

size_t MemoryScheduler::tensor_bytes(TensorId id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = tensors_.find(id);
    return (it == tensors_.end()) ? 0 : it->second->bytes;
}

bool MemoryScheduler::evict_tensor(TensorId id, Tier target_tier) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = tensors_.find(id);
    if (it == tensors_.end()) return false;
    TensorEntry& e = *it->second;
    if (e.pin_count > 0) return false;
    if (target_tier == Tier::Warm && e.tier == Tier::Hot) {
        demote_hot_to_warm_locked(e);
        return true;
    }
    if (target_tier == Tier::Cold) {
        if (e.tier == Tier::Hot) demote_hot_to_warm_locked(e);
        if (e.tier == Tier::Warm) spill_warm_to_cold_locked(e);
        return true;
    }
    return false;
}

} // namespace ugpu::sched
