#pragma once
#include "ugpu/runtime.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ugpu::verify {

using F32Vec = std::vector<float>;

inline F32Vec random_f32(size_t n, unsigned seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    F32Vec v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

inline uint16_t f32_to_f16(float f) {
    // IEEE 754 round-to-nearest-even conversion
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t sticky = (mant & (round_bit - 1)) != 0;
        uint32_t val = mant >> shift;
        if ((mant & round_bit) && (sticky || (val & 1u))) val++;
        return uint16_t(sign | val);
    } else if (exp >= 31) {
        if (exp == 143 && mant != 0) return uint16_t(sign | 0x7E00u); // NaN
        return uint16_t(sign | 0x7C00u); // Inf
    }
    uint32_t round_bit = 1u << 12;
    uint32_t sticky = (mant & (round_bit - 1)) != 0;
    uint32_t val = mant >> 13;
    if ((mant & round_bit) && (sticky || (val & 1u))) {
        val++;
        if (val == 0x400u) {
            val = 0;
            exp++;
            if (exp >= 31) return uint16_t(sign | 0x7C00u);
        }
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | val);
}

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

struct ErrorMetrics {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    size_t worst_idx = 0;
};

inline ErrorMetrics check_close(const F32Vec& actual, const F32Vec& expected,
                                float atol, float rtol, const char* label = "") {
    if (actual.size() != expected.size()) {
        throw std::runtime_error(std::string(label) + " size mismatch: " +
                                 std::to_string(actual.size()) + " vs " +
                                 std::to_string(expected.size()));
    }
    ErrorMetrics m{};
    for (size_t i = 0; i < actual.size(); ++i) {
        float a = actual[i], e = expected[i];
        if (!std::isfinite(a)) {
            throw std::runtime_error(std::string(label) + " non-finite at " +
                                     std::to_string(i));
        }
        float diff = std::abs(a - e);
        float rel = diff / std::max(std::abs(e), 1e-12f);
        if (diff > m.max_abs) {
            m.max_abs = diff;
            m.worst_idx = i;
        }
        if (rel > m.max_rel) m.max_rel = rel;
        if (diff > atol + rtol * std::abs(e)) {
            throw std::runtime_error(std::string(label) + " mismatch at " +
                                     std::to_string(i) + " got " + std::to_string(a) +
                                     " expected " + std::to_string(e) +
                                     " (abs=" + std::to_string(diff) + ")");
        }
    }
    return m;
}

// Exact double-precision accumulation GEMM reference, parallelized with OpenMP.
inline F32Vec ref_gemm(const F32Vec& a, const F32Vec& b, size_t m, size_t n, size_t k,
                       const F32Vec* bias = nullptr, bool relu = false) {
    F32Vec c(m * n, 0.0f);
    #pragma omp parallel for schedule(static) if(m * n * k >= 65536)
    for (size_t i = 0; i < m; ++i) {
        std::vector<double> acc(n, 0.0);
        for (size_t t = 0; t < k; ++t) {
            double av = double(a[i * k + t]);
            const float* brow = &b[t * n];
            for (size_t j = 0; j < n; ++j) {
                acc[j] += av * double(brow[j]);
            }
        }
        for (size_t j = 0; j < n; ++j) {
            double v = acc[j];
            if (bias) v += double((*bias)[j]);
            if (relu && v < 0.0) v = 0.0;
            c[i * n + j] = float(v);
        }
    }
    return c;
}

inline TimingStats compute_stats(std::vector<double> samples) {
    TimingStats s{};
    if (samples.empty()) return s;
    std::sort(samples.begin(), samples.end());
    s.samples = samples.size();
    s.min_ms = samples.front();
    s.max_ms = samples.back();
    s.median_ms = samples[samples.size() / 2];
    size_t i95 = std::min(samples.size() - 1, size_t(std::ceil(0.95 * samples.size()) - 1));
    size_t i99 = std::min(samples.size() - 1, size_t(std::ceil(0.99 * samples.size()) - 1));
    s.p95_ms = samples[i95];
    s.p99_ms = samples[i99];
    double sum = 0.0;
    for (double v : samples) sum += v;
    s.mean_ms = sum / double(samples.size());
    return s;
}

} // namespace ugpu::verify
