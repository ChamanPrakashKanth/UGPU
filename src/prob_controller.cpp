#include "ugpu/prob_controller.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace ugpu::intel {

namespace {
using Clock = std::chrono::steady_clock;

inline double normal_cdf(double z) {
    return 0.5 * std::erfc(-z * 0.7071067811865475244);
}

inline double clamp_d(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
} // namespace

void WelfordStats::update(double val, double ewma_alpha) {
    val = std::max(val, 1e-6);
    count++;
    double delta = val - mean;
    mean += delta / double(count);
    double delta2 = val - mean;
    m2 += delta * delta2;

    if (count == 1) {
        ewma_mean = val;
        ewma_var = (0.2 * val) * (0.2 * val);
    } else {
        double diff = val - ewma_mean;
        ewma_mean += ewma_alpha * diff;
        ewma_var = (1.0 - ewma_alpha) * (ewma_var + ewma_alpha * diff * diff);
    }

    double lv = std::log(val);
    double ld = lv - log_mean;
    log_mean += ld / double(count);
    log_m2 += ld * (lv - log_mean);

    ring[ring_pos] = val;
    ring_pos = (ring_pos + 1) % kQuantileWindow;
    if (ring_len < kQuantileWindow) ring_len++;
}

double WelfordStats::stddev() const {
    return count > 1 ? std::sqrt(std::max(0.0, variance())) : std::max(0.25 * mean, 0.1);
}

double WelfordStats::ewma_stddev() const {
    return count > 1 ? std::sqrt(std::max(0.0, ewma_var)) : std::max(0.25 * ewma_mean, 0.1);
}

double WelfordStats::gaussian_p95() const {
    return mean + 1.6448536269514722 * stddev();
}

double WelfordStats::lognormal_p95() const {
    double ls = count > 1 ? std::sqrt(std::max(0.0, log_m2 / double(count - 1))) : 0.25;
    return std::exp(log_mean + 1.6448536269514722 * ls);
}

double WelfordStats::empirical_quantile(double q) const {
    if (ring_len == 0) return 0.0;
    std::array<double, kQuantileWindow> tmp{};
    for (size_t i = 0; i < ring_len; ++i) tmp[i] = ring[i];
    std::sort(tmp.begin(), tmp.begin() + ring_len);
    size_t idx = std::min(ring_len - 1, size_t(std::ceil(q * double(ring_len)) - 1.0));
    return tmp[idx];
}

double WelfordStats::prob_exceeds_gaussian(double threshold) const {
    double s = std::max(ewma_stddev(), 1e-4);
    double z = (threshold - ewma_mean) / s;
    return 1.0 - normal_cdf(z);
}

double WelfordStats::prob_exceeds_empirical(double threshold) const {
    if (ring_len == 0) return 0.0;
    size_t miss = 0;
    for (size_t i = 0; i < ring_len; ++i) {
        if (ring[i] > threshold) miss++;
    }
    return double(miss) / double(ring_len);
}

TinyMLP::TinyMLP(uint32_t seed, double lr) : lr_(lr) {
    uint64_t s = seed ? seed : 1;
    auto next_u = [&]() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return double(s & 0xFFFFFFu) / double(0x1000000u) - 0.5;
    };
    double scale1 = std::sqrt(2.0 / double(kNumFeatures + kHidden));
    double scale2 = std::sqrt(2.0 / double(kHidden + 2));
    for (auto& v : w1_) v = next_u() * 2.0 * scale1;
    for (auto& v : b1_) v = 0.0;
    for (auto& v : w2_) v = next_u() * 2.0 * scale2;
    b2_[0] = 0.5;   // initial mu ~0.5 ms
    b2_[1] = -0.5;  // initial log_sigma
}

void TinyMLP::predict(const std::array<double, kNumFeatures>& x,
                      double& mu_out, double& sigma_out) const {
    double h[kHidden];
    for (size_t j = 0; j < kHidden; ++j) {
        double sum = b1_[j];
        for (size_t i = 0; i < kNumFeatures; ++i) sum += w1_[i * kHidden + j] * x[i];
        h[j] = std::tanh(sum);
    }
    double y0 = b2_[0], y1 = b2_[1];
    for (size_t j = 0; j < kHidden; ++j) {
        y0 += w2_[j * 2 + 0] * h[j];
        y1 += w2_[j * 2 + 1] * h[j];
    }
    // Keep mu positive & sigma bounded for numerical safety
    mu_out = std::max(0.01, std::log1p(std::exp(clamp_d(y0, -10.0, 10.0))) * 5.0);
    sigma_out = std::exp(clamp_d(y1, -4.0, 3.0));
}

void TinyMLP::update(const std::array<double, kNumFeatures>& x, double target_ms) {
    // Forward pass
    double h[kHidden];
    double dtanh[kHidden];
    for (size_t j = 0; j < kHidden; ++j) {
        double sum = b1_[j];
        for (size_t i = 0; i < kNumFeatures; ++i) sum += w1_[i * kHidden + j] * x[i];
        double th = std::tanh(sum);
        h[j] = th;
        dtanh[j] = 1.0 - th * th;
    }
    double y0 = b2_[0], y1 = b2_[1];
    for (size_t j = 0; j < kHidden; ++j) {
        y0 += w2_[j * 2 + 0] * h[j];
        y1 += w2_[j * 2 + 1] * h[j];
    }
    double c0 = clamp_d(y0, -10.0, 10.0);
    double sig_y0 = 1.0 / (1.0 + std::exp(-c0));
    double mu = std::max(0.01, std::log1p(std::exp(c0)) * 5.0);
    double c1 = clamp_d(y1, -4.0, 3.0);
    double sigma = std::exp(c1);
    double var = std::max(sigma * sigma, 1e-4);

    // Heteroscedastic Gaussian NLL gradients: 0.5 * ((t - mu)^2 / var + log(var))
    double err = mu - target_ms;
    double d_mu = clamp_d(err / var, -5.0, 5.0);
    double d_y0 = d_mu * (5.0 * sig_y0);
    double d_y1 = clamp_d(1.0 - (err * err) / var, -5.0, 5.0);

    // Backprop to hidden
    double d_h[kHidden];
    for (size_t j = 0; j < kHidden; ++j) {
        d_h[j] = (d_y0 * w2_[j * 2 + 0] + d_y1 * w2_[j * 2 + 1]) * dtanh[j];
        w2_[j * 2 + 0] -= lr_ * (d_y0 * h[j] + 1e-4 * w2_[j * 2 + 0]);
        w2_[j * 2 + 1] -= lr_ * (d_y1 * h[j] + 1e-4 * w2_[j * 2 + 1]);
    }
    b2_[0] -= lr_ * d_y0;
    b2_[1] -= lr_ * d_y1;

    for (size_t i = 0; i < kNumFeatures; ++i) {
        double xi = x[i];
        for (size_t j = 0; j < kHidden; ++j) {
            w1_[i * kHidden + j] -= lr_ * (d_h[j] * xi + 1e-4 * w1_[i * kHidden + j]);
        }
    }
    for (size_t j = 0; j < kHidden; ++j) b1_[j] -= lr_ * d_h[j];
    updates_++;
}

ProbController::ProbController(ControllerKind kind, CostWeights weights, uint32_t seed)
    : kind_(kind), w_(weights), rng_state_(seed ? seed : 1) {
    for (size_t a = 0; a < kMaxActions; ++a) {
        mlps_[a] = TinyMLP(seed + uint32_t(a * 97), 0.006);
        for (size_t i = 0; i < kNumFeatures; ++i) ridge_w_[a][i] = 0.0;
    }
}

double ProbController::rand_normal() {
    auto next_u = [&]() {
        rng_state_ ^= rng_state_ << 13;
        rng_state_ ^= rng_state_ >> 7;
        rng_state_ ^= rng_state_ << 17;
        return double((rng_state_ & 0xFFFFFFu) + 1u) / double(0x1000001u);
    };
    double u1 = next_u(), u2 = next_u();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.2831853071795864769 * u2);
}

Prediction ProbController::predict_one(const TelemetryContext& ctx, const ActionSpec& a) {
    Prediction p;
    uint32_t b = ctx.workload_bucket % kBuckets;
    uint32_t ai = a.id % kMaxActions;
    const WelfordStats& st = stats_[b][ai];

    if (kind_ == ControllerKind::Deterministic || st.count == 0) {
        p.mu_ms = a.analytical_ms;
        p.sigma_ms = 0.25 * a.analytical_ms;
    } else if (kind_ == ControllerKind::GaussianMeanVar) {
        p.mu_ms = st.ewma_mean;
        p.sigma_ms = st.ewma_stddev();
    } else if (kind_ == ControllerKind::ThompsonSampling) {
        p.mu_ms = st.ewma_mean;
        p.sigma_ms = st.ewma_stddev();
        // Uncertainty-aware sample (disabled during tight deadline eval)
        if (explore_) {
            double post_std = p.sigma_ms / std::sqrt(double(st.count) + 1.0);
            p.mu_ms = std::max(0.01, p.mu_ms + post_std * rand_normal());
        }
    } else if (kind_ == ControllerKind::RecursiveRidge) {
        double y = 0.0;
        for (size_t i = 0; i < kNumFeatures; ++i) y += ridge_w_[ai][i] * ctx.x[i];
        p.mu_ms = std::max(0.01, y > 0.0 ? y : st.ewma_mean);
        p.sigma_ms = st.ewma_stddev();
    } else { // TinyNeural
        mlps_[ai].predict(ctx.x, p.mu_ms, p.sigma_ms);
    }

    // Dimensionally reconciled risk-adjusted cost (scale norm terms by analytical scale)
    double scale = std::max(a.analytical_ms, 0.5);
    double deadline = ctx.deadline_ms > 0.0 ? ctx.deadline_ms : w_.deadline_ms;
    if (deadline > 0.0 && st.count >= 4) {
        p.p_miss_deadline = st.prob_exceeds_empirical(deadline);
    } else if (deadline > 0.0) {
        p.p_miss_deadline = (p.mu_ms > deadline) ? 1.0 : 0.0;
    }

    p.risk_cost = p.mu_ms
                + w_.lambda_risk * p.sigma_ms
                + w_.alpha_energy * a.est_energy_norm * scale
                + w_.beta_memory * a.est_mem_pressure * scale
                + w_.gamma_contend * a.est_contention * scale
                + (deadline > 0.0 ? p.p_miss_deadline * deadline * 2.0 : 0.0);
    return p;
}

Decision ProbController::select_action(const TelemetryContext& ctx,
                                       const ActionSpec* actions,
                                       size_t num_actions) {
    auto t0 = Clock::now();
    Decision dec{};
    double best_cost = std::numeric_limits<double>::infinity();
    bool found = false;

    Prediction last_pred{};
    bool last_feasible = false;

    for (size_t i = 0; i < num_actions; ++i) {
        if (!actions[i].feasible) continue;
        Prediction pr = predict_one(ctx, actions[i]);
        if (actions[i].id == last_action_ && ctx.workload_bucket == last_bucket_) {
            last_pred = pr;
            last_feasible = true;
        }
        if (pr.risk_cost < best_cost) {
            best_cost = pr.risk_cost;
            dec.pred = pr;
            dec.action_id = actions[i].id;
            found = true;
        }
    }

    if (!found) {
        // Fail-safe fallback to action 0
        dec.action_id = actions[0].id;
        dec.used_fallback = true;
        fallbacks_++;
    } else if (last_feasible && dec.action_id != last_action_) {
        // Hysteresis + cooldown to prevent oscillation / thrashing
        bool improvement_small =
            (last_pred.risk_cost - best_cost) < w_.hysteresis * std::max(last_pred.risk_cost, 1e-6);
        if (cooldown_left_ > 0 || improvement_small) {
            dec.action_id = last_action_;
            dec.pred = last_pred;
        } else {
            switches_++;
            cooldown_left_ = w_.cooldown_steps;
        }
    }

    if (cooldown_left_ > 0) cooldown_left_--;
    last_action_ = dec.action_id;
    last_bucket_ = ctx.workload_bucket;
    decisions_++;

    double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    dec.decision_us = us;
    total_decision_us_ += us;
    return dec;
}

void ProbController::observe(const TelemetryContext& ctx, uint32_t action_id, double measured_ms) {
    auto t0 = Clock::now();
    uint32_t b = ctx.workload_bucket % kBuckets;
    uint32_t ai = action_id % kMaxActions;
    stats_[b][ai].update(measured_ms);

    if (kind_ == ControllerKind::RecursiveRidge) {
        double y = 0.0;
        for (size_t i = 0; i < kNumFeatures; ++i) y += ridge_w_[ai][i] * ctx.x[i];
        double err = clamp_d(measured_ms - y, -20.0, 20.0);
        constexpr double lr = 0.08;
        constexpr double l2 = 1e-3;
        for (size_t i = 0; i < kNumFeatures; ++i) {
            ridge_w_[ai][i] += lr * (err * ctx.x[i] - l2 * ridge_w_[ai][i]);
        }
    } else if (kind_ == ControllerKind::TinyNeural) {
        mlps_[ai].update(ctx.x, measured_ms);
    }

    total_update_us_ += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

const WelfordStats& ProbController::stats(uint32_t bucket, uint32_t action_id) const {
    return stats_[bucket % kBuckets][action_id % kMaxActions];
}

void ProbController::reset_counters() {
    switches_ = 0;
    fallbacks_ = 0;
    decisions_ = 0;
    total_decision_us_ = 0.0;
    total_update_us_ = 0.0;
}

} // namespace ugpu::intel
