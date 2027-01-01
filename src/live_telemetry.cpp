#include "ugpu/live_telemetry.hpp"
#include <chrono>
#include <fstream>
#include <sstream>
#include <string>

namespace ugpu::v06 {

namespace {
using Clock = std::chrono::steady_clock;

bool read_cpu_jiffies(uint64_t& total, uint64_t& idle) {
    std::ifstream f("/proc/stat");
    std::string tag;
    if (!(f >> tag) || tag != "cpu") return false;
    uint64_t user = 0, nice = 0, sys = 0, id = 0, iowait = 0, irq = 0, soft = 0, steal = 0;
    f >> user >> nice >> sys >> id >> iowait >> irq >> soft >> steal;
    idle = id + iowait;
    total = user + nice + sys + id + iowait + irq + soft + steal;
    return total > 0;
}

bool read_ram(uint64_t& avail_bytes, uint64_t& total_bytes) {
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t val = 0;
    std::string unit;
    avail_bytes = 0;
    total_bytes = 0;
    while (f >> key >> val >> unit) {
        if (key == "MemTotal:") total_bytes = val * 1024ULL;
        else if (key == "MemAvailable:") avail_bytes = val * 1024ULL;
        if (total_bytes && avail_bytes) break;
    }
    return total_bytes > 0;
}

} // namespace

LiveSnapshot LiveTelemetry::sample(bool force) {
    call_count_++;
    if (!force && call_count_ > 1 && (call_count_ % sample_every_) != 0) {
        return cached_;
    }
    auto t0 = Clock::now();
    LiveSnapshot s = cached_;

    uint64_t tot = 0, idle = 0;
    if (read_cpu_jiffies(tot, idle)) {
        if (prev_total_ > 0 && tot > prev_total_) {
            double dt = double(tot - prev_total_);
            double di = double(idle - prev_idle_);
            double u = 1.0 - di / dt;
            s.cpu_util = u < 0.0 ? 0.0 : (u > 1.0 ? 1.0 : u);
            s.cpu_measured = true;
        }
        prev_total_ = tot;
        prev_idle_ = idle;
    }

    uint64_t avail = 0, rtot = 0;
    if (read_ram(avail, rtot)) {
        s.ram_avail_bytes = avail;
        s.ram_total_bytes = rtot;
        s.ram_pressure = 1.0 - double(avail) / double(rtot);
        s.ram_measured = true;
    }

    s.sample_us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    cached_ = s;
    return s;
}

} // namespace ugpu::v06
