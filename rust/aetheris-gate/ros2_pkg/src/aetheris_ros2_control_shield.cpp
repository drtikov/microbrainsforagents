// Real-time ros2_control ChainableControllerInterface safety shield for NVIDIA Isaac / Unitree
// linked directly against Aetheris `aetheris_rt_gate.h` (#![no_std] CBF-QP + ESDF + watchdog).
// Zero dynamic heap allocations on the 1 kHz `update_and_write_commands` fast path.

#include "aetheris_rt_gate.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "controller_interface/chainable_controller_interface.hpp"
#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "rclcpp_lifecycle/state.hpp"

namespace aetheris_isaac_guard {

class AetherisRos2ControlShield : public controller_interface::ChainableControllerInterface {
public:
  controller_interface::CallbackReturn on_init() override
  {
    auto_declare<std::vector<std::string>>("joints", {});
    auto_declare<std::vector<double>>("q_min", {});
    auto_declare<std::vector<double>>("q_max", {});
    auto_declare<double>("watchdog_ttl_ms", 50.0);
    auto_declare<double>("watchdog_ramp_ms", 50.0);
    auto_declare<double>("simplex_kd", 2.0);
    return controller_interface::CallbackReturn::SUCCESS;
  }

  controller_interface::CallbackReturn on_configure(
    const rclcpp_lifecycle::State & /*previous_state*/) override
  {
    joint_names_ = get_node()->get_parameter("joints").as_string_array();
    q_min_ = get_node()->get_parameter("q_min").as_double_array();
    q_max_ = get_node()->get_parameter("q_max").as_double_array();
    ttl_ms_ = get_node()->get_parameter("watchdog_ttl_ms").as_double();
    ramp_ms_ = get_node()->get_parameter("watchdog_ramp_ms").as_double();
    kd_ = get_node()->get_parameter("simplex_kd").as_double();
    const size_t dim = std::min<size_t>(joint_names_.size(), AETHERIS_RT_CBF_MAX_DIM);
    if (!q_min_.empty() || !q_max_.empty()) {
      if (q_min_.size() != dim || q_max_.size() != dim) {
        return controller_interface::CallbackReturn::ERROR;
      }
      for (size_t i = 0; i < dim; ++i) {
        if (!std::isfinite(q_min_[i]) || !std::isfinite(q_max_[i]) || q_min_[i] > q_max_[i]) {
          return controller_interface::CallbackReturn::ERROR;
        }
      }
    }
    reference_interfaces_.assign(dim + 1, 0.0);
    reference_interfaces_[dim] = std::numeric_limits<double>::quiet_NaN();
    cmd_age_ms_ = 0.0;
    last_cmd_seq_ = std::numeric_limits<double>::quiet_NaN();
    prev_ref_.fill(0.0);
    has_prev_ref_ = false;
    return dim > 0 ? controller_interface::CallbackReturn::SUCCESS
                   : controller_interface::CallbackReturn::ERROR;
  }

  controller_interface::InterfaceConfiguration command_interface_configuration() const override
  {
    controller_interface::InterfaceConfiguration cfg;
    cfg.type = controller_interface::interface_configuration_type::INDIVIDUAL;
    for (const auto & j : joint_names_) {
      cfg.names.push_back(j + "/" + hardware_interface::HW_IF_POSITION);
    }
    return cfg;
  }

  controller_interface::InterfaceConfiguration state_interface_configuration() const override
  {
    controller_interface::InterfaceConfiguration cfg;
    cfg.type = controller_interface::interface_configuration_type::INDIVIDUAL;
    for (const auto & j : joint_names_) {
      cfg.names.push_back(j + "/" + hardware_interface::HW_IF_POSITION);
      cfg.names.push_back(j + "/" + hardware_interface::HW_IF_VELOCITY);
    }
    return cfg;
  }

protected:
  std::vector<hardware_interface::CommandInterface> on_export_reference_interfaces() override
  {
    std::vector<hardware_interface::CommandInterface> refs;
    const size_t dim = std::min<size_t>(joint_names_.size(), AETHERIS_RT_CBF_MAX_DIM);
    refs.reserve(dim + 1);
    for (size_t i = 0; i < dim && i < reference_interfaces_.size(); ++i) {
      refs.emplace_back(
        get_node()->get_name(),
        joint_names_[i] + "/" + hardware_interface::HW_IF_POSITION,
        &reference_interfaces_[i]);
    }
    if (reference_interfaces_.size() > dim) {
      refs.emplace_back(
        get_node()->get_name(),
        "watchdog/seq",
        &reference_interfaces_[dim]);
    }
    return refs;
  }

  bool on_set_chained_mode(bool /*chained_mode*/) override { return true; }

  controller_interface::return_type update_reference_from_subscribers() override
  {
    return controller_interface::return_type::OK;
  }

  controller_interface::return_type update_and_write_commands(
    const rclcpp::Time & /*time*/, const rclcpp::Duration & period) override
  {
    const size_t dim = std::min<size_t>(command_interfaces_.size(), AETHERIS_RT_CBF_MAX_DIM);
    if (dim == 0) {
      return controller_interface::return_type::OK;
    }

    const double dt_ms = std::max(0.0, period.seconds() * 1000.0);
    bool fresh_cmd = false;
    if (reference_interfaces_.size() > dim && std::isfinite(reference_interfaces_[dim])) {
      const double seq = reference_interfaces_[dim];
      if (!std::isfinite(last_cmd_seq_) || seq != last_cmd_seq_) {
        fresh_cmd = true;
        last_cmd_seq_ = seq;
      }
    } else if (std::isfinite(last_cmd_seq_)) {
      // watchdog/seq was invalidated (NaN): fail closed by letting cmd_age_ms_ advance
      fresh_cmd = false;
    } else {
      for (size_t i = 0; i < dim && i < reference_interfaces_.size(); ++i) {
        const double cur_ref = reference_interfaces_[i];
        if (std::isfinite(cur_ref) && (!has_prev_ref_ ? (cur_ref != 0.0) : (cur_ref != prev_ref_[i]))) {
          fresh_cmd = true;
          break;
        }
      }
    }
    for (size_t i = 0; i < dim && i < reference_interfaces_.size(); ++i) {
      prev_ref_[i] = reference_interfaces_[i];
    }
    has_prev_ref_ = true;

    cmd_age_ms_ = fresh_cmd ? 0.0 : (cmd_age_ms_ + dt_ms);
    const double auth = aetheris_rt_cbf_watchdog_scale(cmd_age_ms_, ttl_ms_, ramp_ms_);

    std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_nom{};
    std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_min{};
    std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_max{};
    std::array<double, AETHERIS_RT_CBF_MAX_DIM> q_dot{};
    std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_safe{};

    for (size_t i = 0; i < dim; ++i) {
      const double q_cur = state_interfaces_[2 * i].get_value();
      q_dot[i] = state_interfaces_[2 * i + 1].get_value();
      const double raw_u = reference_interfaces_[i];
      if (!std::isfinite(raw_u) || !std::isfinite(q_cur) || auth <= 0.0) {
        u_nom[i] = std::isfinite(q_cur) ? q_cur : 0.0;
      } else {
        u_nom[i] = q_cur + auth * (raw_u - q_cur);
      }
      u_min[i] = (i < q_min_.size()) ? q_min_[i] : -3.1416;
      u_max[i] = (i < q_max_.size()) ? q_max_[i] : 3.1416;
    }

    double min_slack = 0.0;
    size_t iters = 0;
    const int32_t rc = aetheris_rt_cbf_filter_or_brake(
      nullptr, nullptr, 0, dim,
      u_nom.data(), u_min.data(), u_max.data(), q_dot.data(),
      kd_, 64, 1e-6, u_safe.data(), &min_slack, &iters);

    for (size_t i = 0; i < dim; ++i) {
      const double q_cur = state_interfaces_[2 * i].get_value();
      const double q_hold = std::isfinite(q_cur) ? q_cur : 0.0;
      const double val =
        ((rc == AETHERIS_CBF_SAFE || rc == AETHERIS_CBF_SIMPLEX_FALLBACK) && std::isfinite(u_safe[i]))
          ? u_safe[i]
          : q_hold;
      command_interfaces_[i].set_value(val);
    }
    return controller_interface::return_type::OK;
  }

private:
  std::vector<std::string> joint_names_;
  std::vector<double> q_min_;
  std::vector<double> q_max_;
  double ttl_ms_ = 50.0;
  double ramp_ms_ = 50.0;
  double kd_ = 2.0;
  double cmd_age_ms_ = 0.0;
  double last_cmd_seq_ = std::numeric_limits<double>::quiet_NaN();
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> prev_ref_{};
  bool has_prev_ref_ = false;
};

}  // namespace aetheris_isaac_guard
