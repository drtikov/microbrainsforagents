#ifndef AETHERIS_SAFETY_CONTROLLER__AETHERIS_SAFETY_CONTROLLER_HPP_
#define AETHERIS_SAFETY_CONTROLLER__AETHERIS_SAFETY_CONTROLLER_HPP_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "aetheris_rt_gate.h"
#include "controller_interface/chainable_controller_interface.hpp"
#include "hardware_interface/handle.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/node_interfaces/lifecycle_node_interface.hpp"
#include "rclcpp_lifecycle/state.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"

namespace aetheris_safety_controller
{

class AetherisSafetyController : public controller_interface::ChainableControllerInterface
{
public:
  AetherisSafetyController() = default;
  ~AetherisSafetyController() override = default;

  controller_interface::CallbackReturn on_init() override;

  controller_interface::InterfaceConfiguration command_interface_configuration() const override;

  controller_interface::InterfaceConfiguration state_interface_configuration() const override;

  controller_interface::CallbackReturn on_configure(
    const rclcpp_lifecycle::State & previous_state) override;

  controller_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State & previous_state) override;

  controller_interface::CallbackReturn on_deactivate(
    const rclcpp_lifecycle::State & previous_state) override;

  controller_interface::return_type update_reference_from_subscribers(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

  controller_interface::return_type update_and_write_commands(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

protected:
  std::vector<hardware_interface::CommandInterface> on_export_reference_interfaces() override;

  bool on_set_chained_mode(bool chained_mode) override;

private:
  struct ReferenceSlot
  {
    std::array<double, AETHERIS_RT_CBF_MAX_DIM> data{};
    std::size_t size{0};
    int64_t stamp_ns{0};
    bool valid{false};
  };

  void reference_callback(const std_msgs::msg::Float64MultiArray::SharedPtr msg);
  std::size_t build_joint_barriers() noexcept;
  int32_t run_safety_filter(
    std::size_t m_barriers,
    double * out_min_slack,
    std::size_t * out_iters) noexcept;

  std::vector<std::string> joints_;
  std::vector<std::string> chained_command_interfaces_;
  std::string command_interface_type_{"effort"};
  std::string reference_topic_{"~/reference"};

  std::size_t n_joints_{0};
  double watchdog_ttl_ms_{50.0};
  double watchdog_ramp_ms_{100.0};
  double simplex_kd_{2.5};
  double alpha1_{4.0};
  double alpha2_{8.0};
  double alpha_vel_{6.0};
  std::size_t cbf_max_iters_{200};
  double cbf_tol_{1e-9};
  bool use_weighted_qp_{false};
  bool is_effort_mode_{true};

  // Pre-allocated fixed-size buffers: zero heap allocations in RT methods.
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> q_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> q_dot_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_nom_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_safe_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_min_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_max_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> q_min_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> q_max_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> dq_max_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> qp_weights_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> w_sqrt_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> w_inv_sqrt_{};

  std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_nom_scaled_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_min_scaled_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_max_scaled_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_min_eff_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_max_eff_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> qp_c_vec_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> q_dot_scaled_{};
  std::array<double, AETHERIS_RT_CBF_MAX_DIM> u_out_scaled_{};

  std::array<double, AETHERIS_RT_CBF_MAX_BARRIERS * AETHERIS_RT_CBF_MAX_DIM> a_flat_{};
  std::array<double, AETHERIS_RT_CBF_MAX_BARRIERS * AETHERIS_RT_CBF_MAX_DIM> a_scaled_flat_{};
  std::array<double, AETHERIS_RT_CBF_MAX_BARRIERS> b_vec_{};
  std::array<uint8_t, AETHERIS_RT_CBF_MAX_BARRIERS> hard_flags_{};

  // Wait-free seqlock buffer between subscriber callback and RT update_reference_from_subscribers.
  std::atomic<uint64_t> sub_seq_{0};
  ReferenceSlot sub_slot_{};
  int64_t last_sub_stamp_ns_{0};
  bool has_sub_reference_{false};

  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr ref_sub_;
};

}  // namespace aetheris_safety_controller

#endif  // AETHERIS_SAFETY_CONTROLLER__AETHERIS_SAFETY_CONTROLLER_HPP_
