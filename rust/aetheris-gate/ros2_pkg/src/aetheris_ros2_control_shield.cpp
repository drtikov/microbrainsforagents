// Real-time ros2_control ChainableControllerInterface safety shield for NVIDIA Isaac / Unitree
// linked directly against Aetheris `aetheris_rt_gate.h` (#![no_std] CBF-QP + ESDF + watchdog).
// Zero dynamic heap allocations on the 1 kHz `update_and_write_commands` fast path.

#include "aetheris_rt_gate.h"

#include <algorithm>
#include <array>
#include <cmath>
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
    reference_interfaces_.assign(dim, 0.0);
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
    refs.reserve(joint_names_.size());
    for (size_t i = 0; i < joint_names_.size() && i < reference_interfaces_.size(); ++i) {
      refs.emplace_back(
        get_node()->get_name(),
        joint_names_[i] + "/" + hardware_interface::HW_IF_POSITION,
        &reference_interfaces_[i]);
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

    const double dt_ms = period.seconds() * 1000.0;
    const double auth = aetheris_rt_cbf_watchdog_scale(dt_ms, ttl_ms_, ramp_ms_);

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
      const double val =
        ((rc == AETHERIS_CBF_SAFE || rc == AETHERIS_CBF_SIMPLEX_FALLBACK) && std::isfinite(u_safe[i]))
          ? u_safe[i]
          : u_nom[i];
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
};

}  // namespace aetheris_isaac_guard
