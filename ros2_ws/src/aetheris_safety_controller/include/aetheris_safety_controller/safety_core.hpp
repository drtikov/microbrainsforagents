#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#ifdef AETHERIS_HAVE_NATIVE_GATE
#include "aetheris_rt_core.h"
#endif

namespace aetheris_safety_controller::safety {

inline double watchdog(double age, double ttl, double ramp) noexcept {
  if (!std::isfinite(age) || !std::isfinite(ttl) || age < 0 || ttl < 0) return 0;
  if (age <= ttl) return 1;
  if (!std::isfinite(ramp) || ramp <= 0) return 0;
  return std::clamp(1.0 - (age - ttl) / ramp, 0.0, 1.0);
}

inline double separation_speed(double distance, double human, double reaction,
                               double stop, double brake) noexcept {
  if (!std::isfinite(distance) || !std::isfinite(human) || !std::isfinite(reaction) ||
      !std::isfinite(stop) || !std::isfinite(brake) || reaction < 0 || stop < 0 || brake <= 0)
    return 0;
  const double margin = distance - std::max(0.0, human) * (reaction + stop);
  if (!std::isfinite(margin) || margin <= 0) return 0;
  const double x = brake * reaction;
  const double disc = x*x + 2*brake*margin;
  return std::isfinite(disc) ? std::max(0.0, std::sqrt(disc)-x) : 0;
}

inline double blend(std::uint32_t step, std::uint32_t count) noexcept {
  if (step >= count) return 1;
  return 0.5 * (1 - std::cos(3.14159265358979323846 * step / count));
}

struct Config {
  double ttl_ms, ramp_ms, human_mps, reaction_s, stop_s, brake_mps2, damping;
  std::uint32_t fade_steps;
  double stop_damping = 0.0;
  double nominal_speed_mps = 0.0;
  double max_link_radius_m = 0.0;
  double over_speed_gain = 0.0;

  bool valid() const noexcept {
    for (double v : {ttl_ms, ramp_ms, human_mps, reaction_s, stop_s, brake_mps2, damping,
                     stop_damping, nominal_speed_mps, max_link_radius_m, over_speed_gain})
      if (!std::isfinite(v) || v < 0) return false;
    return brake_mps2 > 0 && std::isfinite(ttl_ms + ramp_ms);
  }
};

enum class Status { waiting, recovering, tracking, decaying, expired, stop, invalid, write_failed };

template<std::size_t Max>
class Controller {
  std::array<double, Max> held_{}, previous_{};
  double activation_ = 0, last_ = 0, seq_ = 0, stamp_ = 0, distance_ = 0;
  std::uint32_t fade_ = 0;
  unsigned dwell_ = 0;
  bool active_ = false, usable_ = false;

  void inhibit() noexcept {
    previous_.fill(0);
    dwell_ = fade_ = 0;
    usable_ = false;
  }

public:
  void reset(double now_ms) noexcept {
    *this = Controller{};
    active_ = std::isfinite(now_ms) && now_ms >= 0;
    activation_ = last_ = now_ms;
  }

  // Serial producer writes efforts, separation and monotonic sample time before sequence.
  // Never consume a changed effort vector under an old generation.
  template<class Writer>
  Status tick(const Config& cfg, double now, double seq, double stamp, double separation,
              const double* effort, const double* velocity, std::size_t n, Writer write) noexcept {
    auto zero = [&](Status status) {
      inhibit();
      for (std::size_t i = 0; i < std::min(n, Max); ++i)
        if (!write(i, 0.0)) status = Status::write_failed;
      return status;
    };
    if (!active_ || !std::isfinite(now) || now < last_ || !cfg.valid() ||
        !n || n > Max || !effort || !velocity) {
      active_ = false;
      return zero(Status::invalid);
    }
    const double gap = now - last_;
    last_ = now;
    if (gap > cfg.ttl_ms) inhibit();
    if (seq == 0 && seq_ == 0) return zero(Status::waiting);
    if (!std::isfinite(seq) || seq < 1 || seq > 9007199254740991.0 ||
        seq != std::floor(seq) || seq < seq_ || !std::isfinite(stamp) ||
        stamp < activation_ || stamp > now || !std::isfinite(separation) || separation < 0)
      return zero(Status::invalid);
    const bool fresh = seq > seq_;
    if ((fresh && seq_ && stamp <= stamp_) ||
        (!fresh && (stamp != stamp_ || separation != distance_)))
      return zero(Status::invalid);
    for (std::size_t i = 0; i < n; ++i)
      if (!std::isfinite(effort[i]) || !std::isfinite(velocity[i]) ||
          (!fresh && effort[i] != held_[i])) return zero(Status::invalid);

    if (fresh) {
      if (seq_ && stamp - stamp_ > cfg.ttl_ms) inhibit();
      seq_ = seq;
      stamp_ = stamp;
      distance_ = separation;
      std::copy_n(effort, n, held_.begin());
      if (now - stamp > cfg.ttl_ms) return zero(Status::expired);
      usable_ = true;
      dwell_ = std::min(2u, dwell_ + 1);
    }
    const double age = now - stamp_;
    if (!usable_) return zero(Status::expired);
#ifdef AETHERIS_HAVE_NATIVE_GATE
    const double scale = aetheris_rt_cbf_watchdog_scale(age, cfg.ttl_ms, cfg.ramp_ms);
    const double limit = aetheris_rt_iso15066_ssm_speed(distance_, cfg.human_mps,
        cfg.reaction_s, cfg.stop_s, cfg.brake_mps2, 0, 0);
    const double weight = aetheris_rt_raised_cosine_blend(fade_, cfg.fade_steps);
#else
    const double scale = watchdog(age, cfg.ttl_ms, cfg.ramp_ms);
    const double limit = separation_speed(distance_, cfg.human_mps, cfg.reaction_s,
                                          cfg.stop_s, cfg.brake_mps2);
    const double weight = blend(fade_, cfg.fade_steps);
#endif
    if (!std::isfinite(limit) || !std::isfinite(scale) || !std::isfinite(weight) ||
        scale < 0 || scale > 1 || weight < 0 || weight > 1) return zero(Status::invalid);
    // Stop requests bypass crossfade. No Cartesian speed guarantee from effort-only feedback.
    if (limit <= 1e-6) {
      if (cfg.stop_damping > 0.0) {
        inhibit();
        std::array<double, Max> damp{};
        for (std::size_t i = 0; i < n; ++i) {
          damp[i] = -cfg.stop_damping * velocity[i];
          if (!std::isfinite(damp[i])) return zero(Status::invalid);
        }
        Status st = Status::stop;
        for (std::size_t i = 0; i < n; ++i)
          if (!write(i, damp[i])) st = Status::write_failed;
        return st;
      }
      return zero(Status::stop);
    }
    if (dwell_ < 2) {
      if (age > cfg.ttl_ms) return zero(Status::expired);
      for (std::size_t i=0; i<n; ++i)
        if (!write(i, 0.0)) return zero(Status::write_failed);
      return Status::recovering;
    }
    const double ssm_scale =
        (cfg.nominal_speed_mps > 0.0) ? std::clamp(limit / cfg.nominal_speed_mps, 0.0, 1.0) : 1.0;
    const double eff_scale = scale * ssm_scale;
    std::array<double, Max> output{};
    for (std::size_t i = 0; i < n; ++i) {
      const double tracking = previous_[i]*(1-weight) + held_[i]*weight;
      double val = eff_scale*tracking - (1-eff_scale)*cfg.damping*velocity[i];
      if (cfg.max_link_radius_m > 0.0 && cfg.over_speed_gain > 0.0) {
        const double dq_cap = limit / cfg.max_link_radius_m;
        const double excess = velocity[i] - std::clamp(velocity[i], -dq_cap, dq_cap);
        val -= cfg.over_speed_gain * excess;
      }
      output[i] = val;
      if (!std::isfinite(output[i])) return zero(Status::invalid);
    }
    for (std::size_t i = 0; i < n; ++i)
      if (!write(i, output[i])) return zero(Status::write_failed);
    previous_ = output;
    if (fade_ < cfg.fade_steps) ++fade_;
    return scale == 0 ? Status::expired : scale < 1 ? Status::decaying : Status::tracking;
  }
};

// Binary-compatible, zero-allocation reader for Python CertifiedPrefixSlot (`APFX` v1).
// Layout: seq(u64), magic("APFX"), version(u32), t_issued_ns(u64), step_dt_ns(u64),
// k_safe(u64), min_barrier_slack(f64), fallback_kd(f64), max_steps(u32), control_dim(u32),
// waypoints[max_steps * control_dim](f64).
template<class T>
inline T read_le(const std::uint8_t* p) noexcept {
  T val{};
  std::memcpy(&val, p, sizeof(T));
  return val;
}

inline bool sample_apfx_prefix(const std::uint8_t* buf, std::size_t len,
                               std::uint64_t now_ns, const double* dq,
                               std::size_t n, double* out) noexcept {
  constexpr std::size_t kHeaderSize = 8 + 4 + 4 + 8 + 8 + 8 + 8 + 8 + 4 + 4;  // 64 bytes
  auto damp = [&](double kd) {
    if (!out) return false;
    for (std::size_t i = 0; i < n; ++i) {
      const double v = (dq && std::isfinite(dq[i]) && std::isfinite(kd) && kd >= 0.0) ? (-kd * dq[i]) : 0.0;
      out[i] = std::isfinite(v) ? v : 0.0;
    }
    return false;
  };
  if (!buf || !out || len < kHeaderSize) return damp(2.0);
  const std::uint64_t seq1 = read_le<std::uint64_t>(buf);
  if (seq1 == 0 || (seq1 & 1u) != 0) return damp(2.0);
  if (std::memcmp(buf + 8, "APFX", 4) != 0) return damp(2.0);
  const std::uint32_t version = read_le<std::uint32_t>(buf + 12);
  const std::uint64_t t_issued = read_le<std::uint64_t>(buf + 16);
  const std::uint64_t step_dt = read_le<std::uint64_t>(buf + 24);
  const std::uint64_t k_safe = read_le<std::uint64_t>(buf + 32);
  const double fallback_kd = read_le<double>(buf + 48);
  const std::uint32_t max_steps = read_le<std::uint32_t>(buf + 56);
  const std::uint32_t c_dim = read_le<std::uint32_t>(buf + 60);
  if (version != 1 || c_dim != n || k_safe == 0 || k_safe > max_steps || step_dt == 0 ||
      !std::isfinite(fallback_kd) || fallback_kd < 0.0) {
    return damp(2.0);
  }
  const std::size_t needed = kHeaderSize + static_cast<std::size_t>(max_steps) * c_dim * sizeof(double);
  if (len < needed) return damp(fallback_kd);
  if (now_ns < t_issued) return damp(fallback_kd);
  const std::uint64_t elapsed = now_ns - t_issued;
  if (elapsed / step_dt >= k_safe) return damp(fallback_kd);
  const std::size_t idx = static_cast<std::size_t>(elapsed / step_dt);
  const std::uint8_t* wp = buf + kHeaderSize + idx * c_dim * sizeof(double);
  for (std::size_t i = 0; i < n; ++i) {
    const double val = read_le<double>(wp + i * sizeof(double));
    if (!std::isfinite(val)) return damp(fallback_kd);
    out[i] = val;
  }
  const std::uint64_t seq2 = read_le<std::uint64_t>(buf);
  if (seq1 != seq2) return damp(fallback_kd);
  return true;
}

// Zero-allocation cuMotion JointTrajectory + nvblox ESDF clearance + SSM velocity gate (`v0.13`).
// Returns the index of the first unsafe waypoint, or `steps` when all waypoints are valid.
inline std::size_t validate_trajectory_waypoints(
    const double* waypoints,
    const double* q_min,
    const double* q_max,
    const double* dq_max,
    const double* esdf_clearances,
    double min_esdf_clearance_m,
    double dt_s,
    double ssm_speed_limit_mps,
    double max_link_radius_m,
    std::size_t steps,
    std::size_t n) noexcept {
  if (!waypoints || !q_min || !q_max || !dq_max || steps == 0 || n == 0 ||
      !std::isfinite(dt_s) || dt_s <= 0.0 ||
      !std::isfinite(min_esdf_clearance_m) || min_esdf_clearance_m < 0.0 ||
      !std::isfinite(ssm_speed_limit_mps) || ssm_speed_limit_mps < 0.0 ||
      !std::isfinite(max_link_radius_m) || max_link_radius_m < 0.0) {
    return 0;
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(q_min[i]) || !std::isfinite(q_max[i]) || !std::isfinite(dq_max[i]) ||
        q_min[i] > q_max[i] || dq_max[i] < 0.0) {
      return 0;
    }
  }
  const double ssm_dq_cap =
      (max_link_radius_m > 0.0) ? (ssm_speed_limit_mps / max_link_radius_m) : 1e300;
  for (std::size_t k = 0; k < steps; ++k) {
    if (esdf_clearances) {
      const double clr = esdf_clearances[k];
      if (!std::isfinite(clr) || clr < min_esdf_clearance_m) return k;
    }
    const double* row = waypoints + k * n;
    for (std::size_t i = 0; i < n; ++i) {
      const double q = row[i];
      if (!std::isfinite(q) || q < q_min[i] || q > q_max[i]) return k;
      if (k > 0) {
        const double dq = std::abs(q - waypoints[(k - 1) * n + i]) / dt_s;
        if (!std::isfinite(dq) || dq > dq_max[i] + 1e-9 || dq > ssm_dq_cap + 1e-9) return k;
      }
    }
  }
  return steps;
}

// Zero-allocation Motor-PD + optional Rust CBF-QP bridge (`v0.13`).
// Delegates directly to `aetheris_rt_motor_pd_step` when `AETHERIS_HAVE_NATIVE_GATE` is defined,
// otherwise executes exact clamped PD + feedforward torque with NaN fail-closed to 0.0.
inline int32_t motor_pd_step(
    const double* q,
    const double* dq,
    const double* q_des,
    const double* dq_des,
    const double* kp,
    const double* kd,
    const double* tau_ff,
    const double* dq_err_max,
    const double* tau_max,
    std::size_t dim,
    double* tau_out) noexcept {
  if (!q || !dq || !q_des || !dq_des || !kp || !kd || !tau_ff || !dq_err_max || !tau_max ||
      !tau_out || dim == 0 || dim > 64) {
    if (tau_out) {
      for (std::size_t i = 0; i < dim; ++i) tau_out[i] = 0.0;
    }
    return -1;
  }
#ifdef AETHERIS_HAVE_NATIVE_GATE
  return aetheris_rt_motor_pd_step(
      q, dq, q_des, dq_des, kp, kd, tau_ff, dq_err_max, tau_max,
      nullptr, nullptr, 0, dim, 64, 1e-6, tau_out, nullptr, nullptr, nullptr);
#else
  for (std::size_t i = 0; i < dim; ++i) {
    if (!std::isfinite(q[i]) || !std::isfinite(dq[i]) || !std::isfinite(q_des[i]) ||
        !std::isfinite(dq_des[i]) || !std::isfinite(kp[i]) || !std::isfinite(kd[i]) ||
        !std::isfinite(tau_ff[i]) || !std::isfinite(dq_err_max[i]) || !std::isfinite(tau_max[i]) ||
        kp[i] < 0.0 || kd[i] < 0.0 || dq_err_max[i] < 0.0 || tau_max[i] < 0.0) {
      for (std::size_t j = 0; j < dim; ++j) tau_out[j] = 0.0;
      return -1;
    }
    const double pos_err = std::clamp(q_des[i] - q[i], -dq_err_max[i], dq_err_max[i]);
    const double raw_tau = kp[i] * pos_err + kd[i] * (dq_des[i] - dq[i]) + tau_ff[i];
    if (!std::isfinite(raw_tau)) {
      for (std::size_t j = 0; j < dim; ++j) tau_out[j] = 0.0;
      return -1;
    }
    tau_out[i] = std::clamp(raw_tau, -tau_max[i], tau_max[i]);
  }
  return 0;
#endif
}
}  // namespace aetheris_safety_controller::safety
