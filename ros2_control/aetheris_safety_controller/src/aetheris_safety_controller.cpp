#include "aetheris_safety_controller/aetheris_safety_controller.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace aetheris_safety_controller
{

namespace
{

bool fill_per_joint_array(
  const std::vector<double> & src,
  std::size_t n_joints,
  double default_val,
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> & dst)
{
  if (src.empty()) {
    dst.fill(default_val);
    return true;
  }
  if (src.size() == 1U) {
    if (!std::isfinite(src[0])) {
      return false;
    }
    dst.fill(src[0]);
    return true;
  }
  if (src.size() != n_joints) {
    return false;
  }
  for (std::size_t i = 0; i < n_joints; ++i) {
    if (!std::isfinite(src[i])) {
      return false;
    }
    dst[i] = src[i];
  }
  return true;
}

}  // namespace

controller_interface::CallbackReturn AetherisSafetyController::on_init()
{
  try {
    auto_declare<std::vector<std::string>>("joints", std::vector<std::string>{});
    auto_declare<std::vector<std::string>>(
      "chained_command_interfaces", std::vector<std::string>{});
    auto_declare<std::string>("command_interface", "effort");
    auto_declare<std::string>("reference_topic", "~/reference");
    auto_declare<std::vector<double>>("u_min", std::vector<double>{-50.0});
    auto_declare<std::vector<double>>("u_max", std::vector<double>{50.0});
    auto_declare<std::vector<double>>("q_min", std::vector<double>{-3.141592653589793});
    auto_declare<std::vector<double>>("q_max", std::vector<double>{3.141592653589793});
    auto_declare<std::vector<double>>("dq_max", std::vector<double>{10.0});
    auto_declare<double>("watchdog_ttl_ms", 50.0);
    auto_declare<double>("watchdog_ramp_ms", 100.0);
    auto_declare<double>("simplex_kd", 2.5);
    auto_declare<double>("alpha1", 4.0);
    auto_declare<double>("alpha2", 8.0);
    auto_declare<double>("alpha_vel", 6.0);
    auto_declare<int>("cbf_max_iters", 200);
    auto_declare<double>("cbf_tol", 1e-9);
    auto_declare<bool>("use_weighted_qp", false);
    auto_declare<std::vector<double>>("qp_weights", std::vector<double>{1.0});
  } catch (const std::exception & e) {
    RCLCPP_ERROR(
      get_node()->get_logger(), "Exception during on_init parameter declaration: %s", e.what());
    return controller_interface::CallbackReturn::ERROR;
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::InterfaceConfiguration
AetherisSafetyController::command_interface_configuration() const
{
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  if (!chained_command_interfaces_.empty()) {
    config.names = chained_command_interfaces_;
    return config;
  }
  config.names.reserve(joints_.size());
  for (const auto & joint : joints_) {
    config.names.push_back(joint + "/" + command_interface_type_);
  }
  return config;
}

controller_interface::InterfaceConfiguration
AetherisSafetyController::state_interface_configuration() const
{
  controller_interface::InterfaceConfiguration config;
  config.type = controller_interface::interface_configuration_type::INDIVIDUAL;
  config.names.reserve(joints_.size() * 2U);
  for (const auto & joint : joints_) {
    config.names.push_back(joint + "/" + hardware_interface::HW_IF_POSITION);
    config.names.push_back(joint + "/" + hardware_interface::HW_IF_VELOCITY);
  }
  return config;
}

controller_interface::CallbackReturn AetherisSafetyController::on_configure(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  auto node = get_node();
  joints_ = node->get_parameter("joints").as_string_array();
  chained_command_interfaces_ = node->get_parameter("chained_command_interfaces").as_string_array();
  command_interface_type_ = node->get_parameter("command_interface").as_string();
  reference_topic_ = node->get_parameter("reference_topic").as_string();

  if (joints_.empty() || joints_.size() > AETHERIS_RT_CBF_MAX_DIM) {
    RCLCPP_ERROR(
      node->get_logger(),
      "Parameter 'joints' must contain between 1 and %d entries (got %zu).",
      AETHERIS_RT_CBF_MAX_DIM, joints_.size());
    return controller_interface::CallbackReturn::ERROR;
  }
  n_joints_ = joints_.size();

  if (!chained_command_interfaces_.empty() && chained_command_interfaces_.size() != n_joints_) {
    RCLCPP_ERROR(
      node->get_logger(),
      "Parameter 'chained_command_interfaces' length (%zu) must match 'joints' (%zu).",
      chained_command_interfaces_.size(), n_joints_);
    return controller_interface::CallbackReturn::ERROR;
  }

  if (command_interface_type_ != hardware_interface::HW_IF_EFFORT &&
    command_interface_type_ != hardware_interface::HW_IF_VELOCITY)
  {
    RCLCPP_ERROR(
      node->get_logger(),
      "Unsupported command_interface '%s' (expected 'effort' or 'velocity').",
      command_interface_type_.c_str());
    return controller_interface::CallbackReturn::ERROR;
  }
  is_effort_mode_ = (command_interface_type_ == hardware_interface::HW_IF_EFFORT);

  const auto u_min_vec = node->get_parameter("u_min").as_double_array();
  const auto u_max_vec = node->get_parameter("u_max").as_double_array();
  const auto q_min_vec = node->get_parameter("q_min").as_double_array();
  const auto q_max_vec = node->get_parameter("q_max").as_double_array();
  const auto dq_max_vec = node->get_parameter("dq_max").as_double_array();
  const auto weights_vec = node->get_parameter("qp_weights").as_double_array();

  if (!fill_per_joint_array(u_min_vec, n_joints_, -50.0, u_min_) ||
    !fill_per_joint_array(u_max_vec, n_joints_, 50.0, u_max_) ||
    !fill_per_joint_array(q_min_vec, n_joints_, -3.141592653589793, q_min_) ||
    !fill_per_joint_array(q_max_vec, n_joints_, 3.141592653589793, q_max_) ||
    !fill_per_joint_array(dq_max_vec, n_joints_, 10.0, dq_max_) ||
    !fill_per_joint_array(weights_vec, n_joints_, 1.0, qp_weights_))
  {
    RCLCPP_ERROR(
      node->get_logger(),
      "Per-joint limit/weight vectors must be scalar or length %zu with finite values.",
      n_joints_);
    return controller_interface::CallbackReturn::ERROR;
  }

  for (std::size_t i = 0; i < n_joints_; ++i) {
    if (u_min_[i] > u_max_[i] || q_min_[i] > q_max_[i] || dq_max_[i] < 0.0 ||
      qp_weights_[i] <= 0.0)
    {
      RCLCPP_ERROR(
        node->get_logger(),
        "Invalid bounds/weights on joint %zu (u_min <= u_max, q_min <= q_max, dq_max >= 0, w > 0).",
        i);
      return controller_interface::CallbackReturn::ERROR;
    }
    w_sqrt_[i] = std::sqrt(qp_weights_[i]);
    w_inv_sqrt_[i] = 1.0 / w_sqrt_[i];
  }

  watchdog_ttl_ms_ = node->get_parameter("watchdog_ttl_ms").as_double();
  watchdog_ramp_ms_ = node->get_parameter("watchdog_ramp_ms").as_double();
  simplex_kd_ = node->get_parameter("simplex_kd").as_double();
  alpha1_ = node->get_parameter("alpha1").as_double();
  alpha2_ = node->get_parameter("alpha2").as_double();
  alpha_vel_ = node->get_parameter("alpha_vel").as_double();
  use_weighted_qp_ = node->get_parameter("use_weighted_qp").as_bool();
  const int max_iters = node->get_parameter("cbf_max_iters").as_int();
  cbf_tol_ = node->get_parameter("cbf_tol").as_double();

  if (max_iters <= 0 || !std::isfinite(cbf_tol_) || cbf_tol_ < 0.0 ||
    !std::isfinite(watchdog_ttl_ms_) || watchdog_ttl_ms_ < 0.0 ||
    !std::isfinite(watchdog_ramp_ms_) || watchdog_ramp_ms_ < 0.0 ||
    !std::isfinite(simplex_kd_) || simplex_kd_ < 0.0)
  {
    RCLCPP_ERROR(node->get_logger(), "Invalid scalar safety filter / watchdog parameters.");
    return controller_interface::CallbackReturn::ERROR;
  }
  cbf_max_iters_ = static_cast<std::size_t>(max_iters);

  if (!is_effort_mode_) {
    for (std::size_t i = 0; i < n_joints_; ++i) {
      const double lo = std::max(u_min_[i], -dq_max_[i]);
      const double hi = std::min(u_max_[i], dq_max_[i]);
      if (lo > hi) {
        RCLCPP_ERROR(
          node->get_logger(),
          "Velocity box [u_min, u_max] does not intersect [-dq_max, dq_max] on joint %zu.",
          i);
        return controller_interface::CallbackReturn::ERROR;
      }
    }
  }

  ref_sub_ = node->create_subscription<std_msgs::msg::Float64MultiArray>(
    reference_topic_,
    rclcpp::SystemDefaultsQoS(),
    [this](const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
      this->reference_callback(msg);
    });

  return controller_interface::CallbackReturn::SUCCESS;
}

std::vector<hardware_interface::CommandInterface>
AetherisSafetyController::on_export_reference_interfaces()
{
  reference_interfaces_.assign(n_joints_, std::numeric_limits<double>::quiet_NaN());
  std::vector<hardware_interface::CommandInterface> interfaces;
  interfaces.reserve(n_joints_);
  const std::string prefix = get_node()->get_name();
  for (std::size_t i = 0; i < n_joints_; ++i) {
    interfaces.emplace_back(
      prefix,
      joints_[i] + "/" + command_interface_type_,
      &reference_interfaces_[i]);
  }
  return interfaces;
}

bool AetherisSafetyController::on_set_chained_mode(bool /*chained_mode*/)
{
  return true;
}

controller_interface::CallbackReturn AetherisSafetyController::on_activate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  if (state_interfaces_.size() != 2U * n_joints_ || command_interfaces_.size() != n_joints_) {
    RCLCPP_ERROR(
      get_node()->get_logger(),
      "Unexpected interface counts on activate: state=%zu (expected %zu), command=%zu (expected %zu).",
      state_interfaces_.size(), 2U * n_joints_, command_interfaces_.size(), n_joints_);
    return controller_interface::CallbackReturn::ERROR;
  }

  std::fill(
    reference_interfaces_.begin(),
    reference_interfaces_.end(),
    std::numeric_limits<double>::quiet_NaN());
  q_.fill(0.0);
  q_dot_.fill(0.0);
  u_nom_.fill(0.0);
  u_safe_.fill(0.0);
  has_sub_reference_ = false;
  last_sub_stamp_ns_ = 0;

  return controller_interface::CallbackReturn::SUCCESS;
}

controller_interface::CallbackReturn AetherisSafetyController::on_deactivate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  for (std::size_t i = 0; i < command_interfaces_.size(); ++i) {
    command_interfaces_[i].set_value(0.0);
  }
  return controller_interface::CallbackReturn::SUCCESS;
}

void AetherisSafetyController::reference_callback(
  const std_msgs::msg::Float64MultiArray::SharedPtr msg)
{
  if (!msg || msg->data.size() != n_joints_) {
    return;
  }
  for (std::size_t i = 0; i < n_joints_; ++i) {
    if (!std::isfinite(msg->data[i])) {
      return;
    }
  }
  const int64_t now_ns = get_node()->now().nanoseconds();
  sub_seq_.fetch_add(1U, std::memory_order_acq_rel);
  for (std::size_t i = 0; i < n_joints_; ++i) {
    sub_slot_.data[i] = msg->data[i];
  }
  sub_slot_.size = n_joints_;
  sub_slot_.stamp_ns = now_ns;
  sub_slot_.valid = true;
  sub_seq_.fetch_add(1U, std::memory_order_release);
}

controller_interface::return_type
AetherisSafetyController::update_reference_from_subscribers(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & /*period*/)
{
  // Zero heap allocations: wait-free seqlock read from pre-allocated ReferenceSlot.
  const uint64_t seq1 = sub_seq_.load(std::memory_order_acquire);
  if ((seq1 & 1ULL) == 0ULL) {
    const ReferenceSlot snapshot = sub_slot_;
    const uint64_t seq2 = sub_seq_.load(std::memory_order_acquire);
    if (seq1 == seq2 && snapshot.valid && snapshot.size == n_joints_) {
      for (std::size_t i = 0; i < n_joints_; ++i) {
        reference_interfaces_[i] = snapshot.data[i];
      }
      last_sub_stamp_ns_ = snapshot.stamp_ns;
      has_sub_reference_ = true;
    }
  }
  return controller_interface::return_type::OK;
}

std::size_t AetherisSafetyController::build_joint_barriers() noexcept
{
  a_flat_.fill(0.0);
  b_vec_.fill(0.0);

  std::size_t row = 0U;
  if (is_effort_mode_) {
    // 2nd-order HOCBF position barriers + 1st-order velocity barriers per joint
    // (4 rows/joint when n_joints <= 32, or 2 position HOCBF rows/joint for 33..64).
    const bool include_vel_barriers = (4U * n_joints_ <= AETHERIS_RT_CBF_MAX_BARRIERS);
    for (std::size_t i = 0; i < n_joints_; ++i) {
      const double pos_hi = q_max_[i] - q_[i];
      const double pos_lo = q_[i] - q_min_[i];

      // Upper position limit: -u_i >= (alpha1 + alpha2)*q_dot_i - alpha1*alpha2*(q_max - q)
      a_flat_[row * n_joints_ + i] = -1.0;
      b_vec_[row] = (alpha1_ + alpha2_) * q_dot_[i] - (alpha1_ * alpha2_) * pos_hi;
      ++row;

      // Lower position limit: +u_i >= -(alpha1 + alpha2)*q_dot_i - alpha1*alpha2*(q - q_min)
      a_flat_[row * n_joints_ + i] = 1.0;
      b_vec_[row] = -(alpha1_ + alpha2_) * q_dot_[i] - (alpha1_ * alpha2_) * pos_lo;
      ++row;

      if (include_vel_barriers) {
        // Upper velocity limit: -u_i >= -alpha_vel*(dq_max - q_dot)
        a_flat_[row * n_joints_ + i] = -1.0;
        b_vec_[row] = -alpha_vel_ * (dq_max_[i] - q_dot_[i]);
        ++row;

        // Lower velocity limit: +u_i >= -alpha_vel*(q_dot + dq_max)
        a_flat_[row * n_joints_ + i] = 1.0;
        b_vec_[row] = -alpha_vel_ * (q_dot_[i] + dq_max_[i]);
        ++row;
      }
    }
  } else {
    // Velocity command mode: 1st-order position barriers + tightened velocity box.
    for (std::size_t i = 0; i < n_joints_; ++i) {
      a_flat_[row * n_joints_ + i] = -1.0;
      b_vec_[row] = -alpha1_ * (q_max_[i] - q_[i]);
      ++row;

      a_flat_[row * n_joints_ + i] = 1.0;
      b_vec_[row] = -alpha1_ * (q_[i] - q_min_[i]);
      ++row;
    }
  }

  return row;
}

int32_t AetherisSafetyController::run_safety_filter(
  std::size_t m_barriers,
  double * out_min_slack,
  std::size_t * out_iters) noexcept
{
  const double * u_min_ptr = u_min_.data();
  const double * u_max_ptr = u_max_.data();
  if (!is_effort_mode_) {
    // In velocity mode, clamp command box simultaneously by [-dq_max, +dq_max].
    for (std::size_t i = 0; i < n_joints_; ++i) {
      u_min_scaled_[i] = std::max(u_min_[i], -dq_max_[i]);
      u_max_scaled_[i] = std::min(u_max_[i], dq_max_[i]);
    }
    u_min_ptr = u_min_scaled_.data();
    u_max_ptr = u_max_scaled_.data();
  }

  if (!use_weighted_qp_) {
    return aetheris_rt_cbf_filter_or_brake(
      a_flat_.data(),
      b_vec_.data(),
      m_barriers,
      n_joints_,
      u_nom_.data(),
      u_min_ptr,
      u_max_ptr,
      q_dot_.data(),
      simplex_kd_,
      cbf_max_iters_,
      cbf_tol_,
      u_safe_.data(),
      out_min_slack,
      out_iters);
  }

  // Exact diagonal weighted CBF-QP via change of variables z_i = sqrt(w_i) * u_i:
  // min (u - u_nom)^T W (u - u_nom) == min ||z - z_nom||^2 s.t. (A W^{-1/2}) z >= b.
  for (std::size_t i = 0; i < n_joints_; ++i) {
    u_nom_scaled_[i] = w_sqrt_[i] * u_nom_[i];
    u_min_scaled_[i] = w_sqrt_[i] * u_min_ptr[i];
    u_max_scaled_[i] = w_sqrt_[i] * u_max_ptr[i];
    q_dot_scaled_[i] = w_sqrt_[i] * q_dot_[i];
  }
  for (std::size_t r = 0; r < m_barriers; ++r) {
    const std::size_t row_off = r * n_joints_;
    for (std::size_t i = 0; i < n_joints_; ++i) {
      a_scaled_flat_[row_off + i] = a_flat_[row_off + i] * w_inv_sqrt_[i];
    }
  }

  const int32_t rc = aetheris_rt_cbf_filter_or_brake(
    a_scaled_flat_.data(),
    b_vec_.data(),
    m_barriers,
    n_joints_,
    u_nom_scaled_.data(),
    u_min_scaled_.data(),
    u_max_scaled_.data(),
    q_dot_scaled_.data(),
    simplex_kd_,
    cbf_max_iters_,
    cbf_tol_,
    u_out_scaled_.data(),
    out_min_slack,
    out_iters);

  for (std::size_t i = 0; i < n_joints_; ++i) {
    u_safe_[i] = u_out_scaled_[i] * w_inv_sqrt_[i];
  }
  return rc;
}

controller_interface::return_type AetherisSafetyController::update_and_write_commands(
  const rclcpp::Time & time, const rclcpp::Duration & /*period*/)
{
  // Zero heap allocations in the real-time update loop.
  for (std::size_t i = 0; i < n_joints_; ++i) {
    const double q_val = state_interfaces_[2U * i].get_value();
    const double dq_val = state_interfaces_[2U * i + 1U].get_value();
    q_[i] = std::isfinite(q_val) ? q_val : 0.0;
    q_dot_[i] = std::isfinite(dq_val) ? dq_val : 0.0;
  }

  bool refs_finite = true;
  for (std::size_t i = 0; i < n_joints_; ++i) {
    if (!std::isfinite(reference_interfaces_[i])) {
      refs_finite = false;
      break;
    }
  }

  double cmd_age_ms = watchdog_ttl_ms_ + watchdog_ramp_ms_ + 1.0;
  if (refs_finite) {
    if (is_in_chained_mode()) {
      cmd_age_ms = 0.0;
    } else if (has_sub_reference_) {
      const int64_t age_ns = time.nanoseconds() - last_sub_stamp_ns_;
      cmd_age_ms = (age_ns >= 0) ? (static_cast<double>(age_ns) * 1e-6) : 0.0;
    }
  }

  const double auth = aetheris_rt_cbf_watchdog_scale(
    cmd_age_ms, watchdog_ttl_ms_, watchdog_ramp_ms_);

  for (std::size_t i = 0; i < n_joints_; ++i) {
    u_nom_[i] = refs_finite ? (auth * reference_interfaces_[i]) : 0.0;
  }

  const std::size_t m_barriers = build_joint_barriers();
  double min_slack = 0.0;
  std::size_t iters = 0U;
  const int32_t rc = run_safety_filter(m_barriers, &min_slack, &iters);

  if (rc != AETHERIS_CBF_SAFE && rc != AETHERIS_CBF_SIMPLEX_FALLBACK) {
    // Fail closed with bounded active damping on any invalid/error return code.
    for (std::size_t i = 0; i < n_joints_; ++i) {
      const double u_brake = -simplex_kd_ * q_dot_[i];
      const double lo = is_effort_mode_ ? u_min_[i] : std::max(u_min_[i], -dq_max_[i]);
      const double hi = is_effort_mode_ ? u_max_[i] : std::min(u_max_[i], dq_max_[i]);
      u_safe_[i] = std::clamp(u_brake, lo, hi);
    }
  }

  for (std::size_t i = 0; i < n_joints_; ++i) {
    command_interfaces_[i].set_value(u_safe_[i]);
  }

  return controller_interface::return_type::OK;
}

}  // namespace aetheris_safety_controller

PLUGINLIB_EXPORT_CLASS(
  aetheris_safety_controller::AetherisSafetyController,
  controller_interface::ChainableControllerInterface)
