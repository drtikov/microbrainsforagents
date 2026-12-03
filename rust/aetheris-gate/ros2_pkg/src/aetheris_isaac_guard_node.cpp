// Zero-GIL ROS 2 / NVIDIA Isaac ROS real-time joint safety filter node
// backed by Aetheris `aetheris_rt_gate.h` (`#![no_std]` Rust CBF-QP + watchdog).

#include "aetheris_rt_gate.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"

class AetherisIsaacGuardNode : public rclcpp::Node {
public:
  AetherisIsaacGuardNode()
  : Node("aetheris_isaac_guard")
  {
    q_min_ = this->declare_parameter<std::vector<double>>("q_min", std::vector<double>(AETHERIS_RT_CBF_MAX_DIM, -3.1416));
    q_max_ = this->declare_parameter<std::vector<double>>("q_max", std::vector<double>(AETHERIS_RT_CBF_MAX_DIM, 3.1416));
    ttl_ms_ = this->declare_parameter<double>("watchdog_ttl_ms", 50.0);
    ramp_ms_ = this->declare_parameter<double>("watchdog_ramp_ms", 50.0);
    kd_brake_ = this->declare_parameter<double>("simplex_kd", 2.0);

    pub_cmd_ = this->create_publisher<sensor_msgs::msg::JointState>("/joint_command", 10);
    sub_state_ = this->create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", 10,
      [this](const sensor_msgs::msg::JointState::SharedPtr msg) { on_joint_state(*msg); });
    sub_cmd_ = this->create_subscription<sensor_msgs::msg::JointState>(
      "/joint_command_raw", 10,
      [this](const sensor_msgs::msg::JointState::SharedPtr msg) { on_joint_command(*msg); });
  }

private:
  void on_joint_state(const sensor_msgs::msg::JointState & msg)
  {
    last_state_time_ = this->now();
    has_state_ = true;
    const size_t n = std::min<size_t>(msg.position.size(), AETHERIS_RT_CBF_MAX_DIM);
    last_q_.assign(msg.position.begin(), msg.position.begin() + static_cast<std::ptrdiff_t>(n));
    last_dq_.assign(n, 0.0);
    for (size_t i = 0; i < std::min(n, msg.velocity.size()); ++i) {
      last_dq_[i] = msg.velocity[i];
    }
  }

  void on_joint_command(const sensor_msgs::msg::JointState & msg)
  {
    const size_t dim = std::min<size_t>(msg.position.size(), AETHERIS_RT_CBF_MAX_DIM);
    if (dim == 0) {
      return;
    }

    double age_ms = ttl_ms_ + ramp_ms_ + 1.0;
    if (has_state_) {
      age_ms = (this->now() - last_state_time_).seconds() * 1000.0;
    }
    const double auth = aetheris_rt_cbf_watchdog_scale(age_ms, ttl_ms_, ramp_ms_);

    std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_nom{};
    std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_min{};
    std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_max{};
    std::array<double, AETHERIS_RT_CBF_MAX_DIM> q_dot{};
    std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_safe{};

    bool all_finite = true;
    for (size_t i = 0; i < dim; ++i) {
      const double q_hold = (i < last_q_.size()) ? last_q_[i] : 0.0;
      const double raw_u = msg.position[i];
      if (!std::isfinite(raw_u) || !std::isfinite(q_hold)) {
        all_finite = false;
        break;
      }
      u_nom[i] = q_hold + auth * (raw_u - q_hold);
      u_min[i] = (i < q_min_.size()) ? q_min_[i] : -3.1416;
      u_max[i] = (i < q_max_.size()) ? q_max_[i] : 3.1416;
      q_dot[i] = (i < last_dq_.size()) ? last_dq_[i] : 0.0;
    }

    sensor_msgs::msg::JointState out = msg;
    out.header.stamp = this->now();
    if (!all_finite || auth <= 0.0) {
      out.position.resize(dim);
      for (size_t i = 0; i < dim; ++i) {
        out.position[i] = (i < last_q_.size() && std::isfinite(last_q_[i])) ? last_q_[i] : 0.0;
      }
      pub_cmd_->publish(out);
      return;
    }

    double min_slack = 0.0;
    size_t iters = 0;
    const int32_t rc = aetheris_rt_cbf_filter_or_brake(
      nullptr, nullptr, 0, dim,
      u_nom.data(), u_min.data(), u_max.data(), q_dot.data(),
      kd_brake_, 200, 1e-9,
      u_safe.data(), &min_slack, &iters);

    out.position.resize(dim);
    for (size_t i = 0; i < dim; ++i) {
      out.position[i] = (rc == AETHERIS_CBF_SAFE || rc == AETHERIS_CBF_SIMPLEX_FALLBACK)
        ? u_safe[i]
        : ((i < last_q_.size()) ? last_q_[i] : 0.0);
    }
    pub_cmd_->publish(out);
  }

  std::vector<double> q_min_;
  std::vector<double> q_max_;
  double ttl_ms_{50.0};
  double ramp_ms_{50.0};
  double kd_brake_{2.0};
  bool has_state_{false};
  rclcpp::Time last_state_time_{0, 0, RCL_ROS_TIME};
  std::vector<double> last_q_;
  std::vector<double> last_dq_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr pub_cmd_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr sub_state_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr sub_cmd_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<AetherisIsaacGuardNode>());
  rclcpp::shutdown();
  return 0;
}
