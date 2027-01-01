#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ugpu::intel {

static constexpr size_t kNumFeatures = 16;
static constexpr size_t kMaxActions = 8;
static constexpr size_t kQuantileWindow = 64;
static constexpr size_t kHidden = 8;

// Tiny C++ MLP parameter count: 16*8 + 8 + 8*2 + 2 = 154 (< 1000)
static constexpr size_t kTinyMLPParams =
    kNumFeatures * kHidden + kHidden + kHidden * 2 + 2;

enum class ControllerKind : uint8_t {
    Deterministic = 0,
    GaussianMeanVar = 1,
    ThompsonSampling = 2,
    RecursiveRidge = 3,
    TinyNeural = 4,
};

inline const char* controller_name(ControllerKind k) {
    switch (k) {
        case ControllerKind::Deterministic: return "Deterministic";
        case ControllerKind::GaussianMeanVar: return "GaussianMeanVar";
        case ControllerKind::ThompsonSampling: return "ThompsonSampling";
        case ControllerKind::RecursiveRidge: return "RecursiveRidge";
        case ControllerKind::TinyNeural: return "TinyNeural";
    }
    return "Unknown";
}

enum class AppMode : uint8_t {
    Scientific = 0,
    AITraining = 1,
    LLMInference = 2,
    GamingDeadline = 3,
    VideoPipeline = 4,
};

struct CostWeights {
    double lambda_risk = 0.5;   // uncertainty penalty (sigma)
    double alpha_energy = 0.05; // normalized energy penalty
    double beta_memory = 0.1;   // memory pressure & transfer cost
    double gamma_contend = 0.1; // contention & scheduling overhead
    double deadline_ms = 0.0;   // >0 enables deadline-miss penalty
    double hysteresis = 0.05;   // min fractional improvement to switch
    int cooldown_steps = 2;     // min steps between switches
};

inline CostWeights default_weights(AppMode m) {
    switch (m) {
        case AppMode::GamingDeadline: return {1.5, 0.05, 0.1, 0.15, 1.5, 0.08, 3};
        case AppMode::LLMInference:   return {0.8, 0.10, 0.25, 0.10, 0.0, 0.05, 2};
        case AppMode::AITraining:     return {0.3, 0.10, 0.20, 0.10, 0.0, 0.05, 2};
        case AppMode::VideoPipeline:  return {1.0, 0.08, 0.15, 0.10, 16.6, 0.06, 2};
        case AppMode::Scientific:
        default:                      return {0.4, 0.02, 0.10, 0.05, 0.0, 0.04, 1};
    }
}

struct TelemetryContext {
    std::array<double, kNumFeatures> x{}; // Normalized features [0..1]
    uint32_t workload_bucket = 0;         // 0=GEMM, 1=VADD, 2=SmallDeadline, 3=Stream
    double raw_flops = 0.0;
    double raw_bytes = 0.0;
    double deadline_ms = 0.0;
};

struct ActionSpec {
    uint32_t id = 0;
    const char* name = "";
    bool feasible = true;
    double est_energy_norm = 0.5;   // relative power draw estimate (explicitly estimated)
    double est_mem_pressure = 0.1;  // normalized memory pressure
    double est_contention = 0.0;    // normalized bus contention
    double analytical_ms = 1.0;     // deterministic roofline estimate
};

struct WelfordStats {
    uint64_t count = 0;
    double mean = 0.0;
    double m2 = 0.0;
    double ewma_mean = 0.0;
    double ewma_var = 0.0;
    double log_mean = 0.0;
    double log_m2 = 0.0;

    std::array<double, kQuantileWindow> ring{};
    size_t ring_pos = 0;
    size_t ring_len = 0;

    void update(double val, double ewma_alpha = 0.2);
    double variance() const { return count > 1 ? m2 / double(count - 1) : 0.0; }
    double stddev() const;
    double ewma_stddev() const;
    double gaussian_p95() const;
    double lognormal_p95() const;
    double empirical_quantile(double q) const;
    double prob_exceeds_gaussian(double threshold) const;
    double prob_exceeds_empirical(double threshold) const;
};

struct Prediction {
    double mu_ms = 0.0;
    double sigma_ms = 0.0;
    double risk_cost = 0.0;
    double p_miss_deadline = 0.0;
};

struct Decision {
    uint32_t action_id = 0;
    Prediction pred{};
    bool used_fallback = false;
    double decision_us = 0.0;
};

class TinyMLP {
    // 16 -> 8 (tanh) -> 2 (mu, log_sigma)
    std::array<double, kNumFeatures * kHidden> w1_{};
    std::array<double, kHidden> b1_{};
    std::array<double, kHidden * 2> w2_{};
    std::array<double, 2> b2_{};
    double lr_ = 0.01;
    uint64_t updates_ = 0;

public:
    explicit TinyMLP(uint32_t seed = 42, double lr = 0.008);
    void predict(const std::array<double, kNumFeatures>& x,
                 double& mu_out, double& sigma_out) const;
    void update(const std::array<double, kNumFeatures>& x, double target_ms);
    uint64_t updates() const { return updates_; }
    static constexpr size_t param_count() { return kTinyMLPParams; }
};

class ProbController {
public:
    ProbController(ControllerKind kind, CostWeights weights, uint32_t seed = 1337);

    // Choose best feasible action from candidates (zero heap allocation in hot path)
    Decision select_action(const TelemetryContext& ctx,
                           const ActionSpec* actions,
                           size_t num_actions);

    // Record measured outcome and update online statistics / models
    void observe(const TelemetryContext& ctx, uint32_t action_id, double measured_ms);

    const WelfordStats& stats(uint32_t bucket, uint32_t action_id) const;
    ControllerKind kind() const { return kind_; }
    uint64_t switches() const { return switches_; }
    uint64_t fallbacks() const { return fallbacks_; }
    double total_decision_us() const { return total_decision_us_; }
    double total_update_us() const { return total_update_us_; }
    uint64_t decisions() const { return decisions_; }
    void set_exploration_enabled(bool en) { explore_ = en; }
    void reset_counters();

private:
    static constexpr size_t kBuckets = 8;

    ControllerKind kind_;
    CostWeights w_;
    uint64_t rng_state_;
    bool explore_ = true;

    // Fixed-size tables -> zero heap allocation during scheduling
    std::array<std::array<WelfordStats, kMaxActions>, kBuckets> stats_{};
    std::array<std::array<double, kNumFeatures>, kMaxActions> ridge_w_{};
    std::array<TinyMLP, kMaxActions> mlps_;

    // Hysteresis / cooldown state
    uint32_t last_action_ = UINT32_MAX;
    uint32_t last_bucket_ = UINT32_MAX;
    int cooldown_left_ = 0;
    uint64_t switches_ = 0;
    uint64_t fallbacks_ = 0;
    uint64_t decisions_ = 0;
    double total_decision_us_ = 0.0;
    double total_update_us_ = 0.0;

    double rand_normal();
    Prediction predict_one(const TelemetryContext& ctx, const ActionSpec& a);
};

} // namespace ugpu::intel
