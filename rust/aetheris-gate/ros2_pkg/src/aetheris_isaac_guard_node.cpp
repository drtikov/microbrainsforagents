// Zero-GIL ROS 2 / NVIDIA Isaac ROS real-time joint safety filter node
// backed by Aetheris `aetheris_rt_gate.h` (`#![no_std]` Rust CBF-QP + watchdog).

#include "aetheris_rt_gate.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/float64.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"

class AetherisIsaacGuardNode : public rclcpp::Node {
public:
  AetherisIsaacGuardNode()
  : Node("aetheris_isaac_guard")
  {
    joint_names_ = this->declare_parameter<std::vector<std::string>>("joint_names", std::vector<std::string>{});
    for (size_t i = 0; i < joint_names_.size(); ++i) {
      canonical_index_[joint_names_[i]] = i;
    }
    q_min_ = this->declare_parameter<std::vector<double>>("q_min", std::vector<double>(AETHERIS_RT_CBF_MAX_DIM, -3.1416));
    q_max_ = this->declare_parameter<std::vector<double>>("q_max", std::vector<double>(AETHERIS_RT_CBF_MAX_DIM, 3.1416));
    ttl_ms_ = this->declare_parameter<double>("watchdog_ttl_ms", 50.0);
    ramp_ms_ = this->declare_parameter<double>("watchdog_ramp_ms", 50.0);
    kd_brake_ = this->declare_parameter<double>("simplex_kd", 2.0);
    dt_s_ = this->declare_parameter<double>("control_dt_s", 0.02);
    min_esdf_clearance_m_ = this->declare_parameter<double>("min_esdf_clearance_m", 0.12);
    cbf_alpha_ = this->declare_parameter<double>("cbf_alpha", 4.0);
    esdf_voxel_size_ = this->declare_parameter<double>("esdf_voxel_size", 0.1);
    esdf_origin_ = this->declare_parameter<std::vector<double>>("esdf_origin", {0.0, 0.0, 0.0});
    esdf_dims_ = this->declare_parameter<std::vector<int64_t>>("esdf_dims", {0, 0, 0});
    ee_jacobian_ = this->declare_parameter<std::vector<double>>("ee_jacobian", std::vector<double>{});
    lidar_ttl_ms_ = this->declare_parameter<double>("lidar_ttl_ms", 50.0);
    camera_ttl_ms_ = this->declare_parameter<double>("camera_ttl_ms", 100.0);

    pub_cmd_ = this->create_publisher<sensor_msgs::msg::JointState>("/joint_command", 10);
    sub_state_ = this->create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", 10,
      [this](const sensor_msgs::msg::JointState::SharedPtr msg) { on_joint_state(*msg); });
    sub_cmd_ = this->create_subscription<sensor_msgs::msg::JointState>(
      "/joint_command_raw", 10,
      [this](const sensor_msgs::msg::JointState::SharedPtr msg) { on_joint_command(*msg); });
    sub_esdf_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
      "/nvblox_esdf_flat", 10,
      [this](const std_msgs::msg::Float64MultiArray::SharedPtr msg) { on_esdf_slice(*msg); });
    sub_ee_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
      "/ee_pos", 10,
      [this](const std_msgs::msg::Float64MultiArray::SharedPtr msg) { on_ee_pos(*msg); });
    sub_lidar_stamp_ = this->create_subscription<std_msgs::msg::Float64>(
      "/lidar_stamp", 10,
      [this](const std_msgs::msg::Float64::SharedPtr msg) { on_lidar_stamp(*msg); });
    sub_camera_stamp_ = this->create_subscription<std_msgs::msg::Float64>(
      "/camera_stamp", 10,
      [this](const std_msgs::msg::Float64::SharedPtr msg) { on_camera_stamp(*msg); });
  }

private:
  void on_joint_state(const sensor_msgs::msg::JointState & msg)
  {
    last_state_time_ = this->now();
    has_state_ = true;
    const size_t n = std::min<size_t>(
      canonical_index_.empty() ? msg.position.size() : joint_names_.size(),
      AETHERIS_RT_CBF_MAX_DIM);
    if (canonical_index_.empty() || msg.name.size() != msg.position.size()) {
      last_q_.assign(msg.position.begin(), msg.position.begin() + static_cast<std::ptrdiff_t>(n));
      last_dq_.assign(n, 0.0);
      for (size_t i = 0; i < std::min(n, msg.velocity.size()); ++i) {
        last_dq_[i] = msg.velocity[i];
      }
      return;
    }
    last_q_.assign(n, 0.0);
    last_dq_.assign(n, 0.0);
    for (size_t i = 0; i < msg.name.size(); ++i) {
      auto it = canonical_index_.find(msg.name[i]);
      if (it != canonical_index_.end() && it->second < n) {
        last_q_[it->second] = msg.position[i];
        if (i < msg.velocity.size()) {
          last_dq_[it->second] = msg.velocity[i];
        }
      }
    }
  }

  void on_esdf_slice(const std_msgs::msg::Float64MultiArray & msg)
  {
    esdf_grid_ = msg.data;
    last_lidar_time_ = this->now();
    has_lidar_ = true;
  }

  void on_ee_pos(const std_msgs::msg::Float64MultiArray & msg)
  {
    if (msg.data.size() >= 3) {
      ee_pos_ = {msg.data[0], msg.data[1], msg.data[2]};
      has_ee_pos_ = true;
    }
  }

  void on_lidar_stamp(const std_msgs::msg::Float64 & /*msg*/)
  {
    last_lidar_time_ = this->now();
    has_lidar_ = true;
  }

  void on_camera_stamp(const std_msgs::msg::Float64 & /*msg*/)
  {
    last_camera_time_ = this->now();
    has_camera_ = true;
  }

  void publish_hold(const sensor_msgs::msg::JointState & msg, size_t dim)
  {
    sensor_msgs::msg::JointState out = msg;
    out.header.stamp = this->now();
    out.position.resize(dim);
    for (size_t i = 0; i < dim; ++i) {
      out.position[i] = (i < last_q_.size() && std::isfinite(last_q_[i])) ? last_q_[i] : 0.0;
    }
    pub_cmd_->publish(out);
  }

  void on_joint_command(const sensor_msgs::msg::JointState & msg)
  {
    const size_t dim = std::min<size_t>(msg.position.size(), AETHERIS_RT_CBF_MAX_DIM);
    if (dim == 0) {
      return;
    }

    const rclcpp::Time now_t = this->now();
    double state_age_ms = ttl_ms_ + ramp_ms_ + 1.0;
    if (has_state_) {
      state_age_ms = (now_t - last_state_time_).seconds() * 1000.0;
    }
    double auth = aetheris_rt_cbf_watchdog_scale(state_age_ms, ttl_ms_, ramp_ms_);

    const bool esdf_active =
      !esdf_grid_.empty() &&
      esdf_dims_.size() == 3 &&
      esdf_dims_[0] > 0 &&
      esdf_dims_[1] > 0 &&
      esdf_dims_[2] > 0 &&
      has_ee_pos_;

    if (esdf_active || has_lidar_) {
      double lidar_age_ms = lidar_ttl_ms_ + ramp_ms_ + 1.0;
      if (has_lidar_) {
        lidar_age_ms = (now_t - last_lidar_time_).seconds() * 1000.0;
      }
      auth = std::min(auth, aetheris_rt_cbf_watchdog_scale(lidar_age_ms, lidar_ttl_ms_, ramp_ms_));
    }
    if (has_camera_) {
      const double cam_age_ms = (now_t - last_camera_time_).seconds() * 1000.0;
      if (cam_age_ms > camera_ttl_ms_) {
        RCLCPP_WARN_THROTTLE(
          this->get_logger(), *this->get_clock(), 1000,
          "Auxiliary camera stream lagging (%.1f ms > %.1f ms); continuing with lidar+proprio quorum",
          cam_age_ms, camera_ttl_ms_);
      }
    }

    std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_nom{};
    std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_min{};
    std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_max{};
    std::array<double, AETHERIS_RT_CBF_MAX_DIM> q_dot{};
    std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_safe{};

    bool has_perm = false;
    std::vector<size_t> msg_to_canon;
    if (!canonical_index_.empty() && msg.name.size() == dim && joint_names_.size() >= dim) {
      msg_to_canon.assign(dim, 0);
      bool all_mapped = true;
      for (size_t i = 0; i < dim; ++i) {
        auto it = canonical_index_.find(msg.name[i]);
        if (it == canonical_index_.end() || it->second >= dim) {
          all_mapped = false;
          break;
        }
        msg_to_canon[i] = it->second;
      }
      has_perm = all_mapped;
    }

    bool all_finite = true;
    for (size_t i = 0; i < dim; ++i) {
      const size_t c_idx = has_perm ? msg_to_canon[i] : i;
      const double q_hold = (c_idx < last_q_.size()) ? last_q_[c_idx] : 0.0;
      const double raw_u = msg.position[i];
      if (!std::isfinite(raw_u) || !std::isfinite(q_hold)) {
        all_finite = false;
        break;
      }
      u_nom[c_idx] = q_hold + auth * (raw_u - q_hold);
      u_min[c_idx] = (c_idx < q_min_.size()) ? q_min_[c_idx] : -3.1416;
      u_max[c_idx] = (c_idx < q_max_.size()) ? q_max_[c_idx] : 3.1416;
      q_dot[c_idx] = (c_idx < last_dq_.size()) ? last_dq_[c_idx] : 0.0;
    }

    if (!all_finite || auth <= 0.0) {
      publish_hold(msg, dim);
      return;
    }

    std::array<double, AETHERIS_RT_CBF_MAX_DIM> a_row{};
    double rhs = 0.0;
    size_t m_barriers = 0;

    if (esdf_active) {
      const size_t nx = static_cast<size_t>(esdf_dims_[0]);
      const size_t ny = static_cast<size_t>(esdf_dims_[1]);
      const size_t nz = static_cast<size_t>(esdf_dims_[2]);
      if (esdf_grid_.size() < nx * ny * nz || esdf_origin_.size() < 3) {
        publish_hold(msg, dim);
        return;
      }
      double esdf_dist = 0.0;
      std::array<double, 3> grad{};
      int32_t in_bounds = 0;
      const int32_t q_rc = aetheris_rt_esdf_query(
        esdf_grid_.data(), nx, ny, nz, esdf_voxel_size_,
        esdf_origin_.data(), ee_pos_.data(),
        &esdf_dist, grad.data(), &in_bounds);
      if (q_rc != 0 || in_bounds == 0) {
        publish_hold(msg, dim);
        return;
      }
      rhs = -cbf_alpha_ * (esdf_dist - min_esdf_clearance_m_);
      if (ee_jacobian_.size() >= 3 * dim) {
        const double dt_safe = std::max(dt_s_, 1e-4);
        for (size_t c = 0; c < dim; ++c) {
          const double g_j =
            grad[0] * ee_jacobian_[0 * dim + c] +
            grad[1] * ee_jacobian_[1 * dim + c] +
            grad[2] * ee_jacobian_[2 * dim + c];
          a_row[c] = g_j / dt_safe;
          if (c < last_q_.size() && std::isfinite(last_q_[c])) {
            rhs += a_row[c] * last_q_[c];
          }
        }
        m_barriers = 1;
      } else if (dim >= 3) {
        a_row[0] = grad[0];
        a_row[1] = grad[1];
        a_row[2] = grad[2];
        m_barriers = 1;
      }
    }

    sensor_msgs::msg::JointState out = msg;
    out.header.stamp = now_t;
    double min_slack = 0.0;
    size_t iters = 0;
    const int32_t rc = aetheris_rt_cbf_filter_or_brake(
      m_barriers > 0 ? a_row.data() : nullptr,
      m_barriers > 0 ? &rhs : nullptr,
      m_barriers,
      dim,
      u_nom.data(), u_min.data(), u_max.data(), q_dot.data(),
      kd_brake_, 200, 1e-9,
      u_safe.data(), &min_slack, &iters);

    out.position.resize(dim);
    for (size_t i = 0; i < dim; ++i) {
      const size_t c_idx = has_perm ? msg_to_canon[i] : i;
      out.position[i] = (rc == AETHERIS_CBF_SAFE || rc == AETHERIS_CBF_SIMPLEX_FALLBACK)
        ? u_safe[c_idx]
        : ((c_idx < last_q_.size()) ? last_q_[c_idx] : 0.0);
    }
    pub_cmd_->publish(out);
  }

  std::vector<std::string> joint_names_;
  std::unordered_map<std::string, size_t> canonical_index_;
  std::vector<double> q_min_;
  std::vector<double> q_max_;
  double ttl_ms_{50.0};
  double ramp_ms_{50.0};
  double kd_brake_{2.0};
  double dt_s_{0.02};
  double min_esdf_clearance_m_{0.12};
  double cbf_alpha_{4.0};
  double esdf_voxel_size_{0.1};
  std::vector<double> esdf_origin_{0.0, 0.0, 0.0};
  std::vector<int64_t> esdf_dims_{0, 0, 0};
  std::vector<double> ee_jacobian_;
  double lidar_ttl_ms_{50.0};
  double camera_ttl_ms_{100.0};
  bool has_state_{false};
  bool has_lidar_{false};
  bool has_camera_{false};
  bool has_ee_pos_{false};
  rclcpp::Time last_state_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_lidar_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_camera_time_{0, 0, RCL_ROS_TIME};
  std::vector<double> last_q_;
  std::vector<double> last_dq_;
  std::vector<double> esdf_grid_;
  std::array<double, 3> ee_pos_{0.0, 0.0, 0.0};
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr pub_cmd_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr sub_state_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr sub_cmd_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr sub_esdf_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr sub_ee_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr sub_lidar_stamp_;
  rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr sub_camera_stamp_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<AetherisIsaacGuardNode>());
  rclcpp::shutdown();
  return 0;
}
