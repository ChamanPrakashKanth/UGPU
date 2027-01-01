#pragma once
#include <cstdint>

namespace ugpu::v06 {

struct LiveSnapshot {
    double cpu_util = 0.0;        // [0..1] measured from /proc/stat delta
    double ram_pressure = 0.0;    // [0..1] measured from /proc/meminfo
    double vram_pressure = 0.0;   // [0..1] estimated/cached
    uint64_t ram_avail_bytes = 0;
    uint64_t ram_total_bytes = 0;
    double sample_us = 0.0;       // measured overhead of this sample
    bool cpu_measured = false;
    bool ram_measured = false;
};

class LiveTelemetry {
    uint64_t prev_total_ = 0;
    uint64_t prev_idle_ = 0;
    uint64_t call_count_ = 0;
    uint64_t sample_every_ = 4; // Amortize /proc reads every N calls
    LiveSnapshot cached_{};

public:
    explicit LiveTelemetry(uint64_t sample_every = 4) : sample_every_(sample_every ? sample_every : 1) {}
    LiveSnapshot sample(bool force = false);
    const LiveSnapshot& last() const { return cached_; }
};

} // namespace ugpu::v06
