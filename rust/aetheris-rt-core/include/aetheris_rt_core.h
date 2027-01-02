#ifndef AETHERIS_RT_CORE_H
#define AETHERIS_RT_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Dead-man watchdog authority scaler in [0.0, 1.0]; returns 0.0 on timeout or non-finite inputs. */
double aetheris_rt_cbf_watchdog_scale(double age_ms, double ttl_ms, double ramp_ms);

/** Single-actuator power-law bus-current estimator (Amperes). */
double aetheris_rt_bus_current(double tau, double omega, double a, double n, double eta, double v_bus);

/** ISO/TS 15066 Speed & Separation Monitoring maximum safe robot closing speed (m/s). */
double aetheris_rt_iso15066_ssm_speed(
    double sep_dist_m,
    double v_human_mps,
    double t_reaction_s,
    double t_stop_s,
    double a_max_brake_mps2,
    double c_intrusion_m,
    double z_sensor_err_m
);

/** ISO/TS 15066 Power & Force Limiting maximum relative impact speed (m/s). */
double aetheris_rt_iso15066_pfl_speed(
    double robot_eff_mass_kg,
    double human_eff_mass_kg,
    double max_energy_j
);

/** Raised-cosine mode crossfade weight in [0.0, 1.0]. */
double aetheris_rt_raised_cosine_blend(uint32_t step, uint32_t total_steps);

/** Zero-alloc Motor-PD + Dykstra CBF-QP + optional 2-RC battery brownout step (v0.12). */
int32_t aetheris_rt_motor_pd_step(
    const double *q_ptr,
    const double *dq_ptr,
    const double *q_des_ptr,
    const double *dq_des_ptr,
    const double *kp_ptr,
    const double *kd_ptr,
    const double *tau_ff_ptr,
    const double *dq_err_max_ptr,
    const double *tau_max_ptr,
    const double *a_flat_ptr,
    const double *b_ptr,
    uintptr_t m_barriers,
    uintptr_t dim,
    uintptr_t max_iters,
    double tol,
    double *tau_out_ptr,
    double *out_min_slack,
    double *out_brownout_scale,
    int32_t *out_brownout_intervened
);

/** Returns the packed v0.63.0 C-ABI version (`0x003F0001u`). */
uint32_t aetheris_rt_abi_version(void);

/** Evaluate quintic minimum-jerk blend kernel alpha(s), alpha'(s), alpha''(s) on s in [0, 1]. */
int32_t aetheris_rt_quintic_blend_c2(
    double s,
    double *out_alpha,
    double *out_dalpha,
    double *out_ddalpha
);

/** Division-free thermal/friction-derated braking viability check (returns 1 viable, 0 rejected). */
int32_t aetheris_rt_braking_viability_mm(
    int64_t clearance_mm,
    uint32_t epistemic_margin_mm,
    int64_t approach_vel_mm_s,
    uint32_t latency_ms,
    uint32_t a_nominal_mm_s2,
    uint32_t thermal_scale_milli,
    uint32_t friction_scale_milli
);

/** Calibrated point-speed epistemic CBF margin (returns 1 admitted, 0 rejected, -1 null pointer). */
int32_t aetheris_rt_point_speed_margin(
    double point_speed_m_s,
    int32_t calibrated,
    double observation_age_s,
    double max_age_s,
    double registration_error_m,
    double max_registration_error_m,
    double regime_residual_m,
    double regime_tolerance_m,
    double lipschitz_h,
    int32_t scale_preserved,
    int32_t lineage_verified,
    double *out_margin_m,
    double *out_authority_scale
);

/** Exact 3D capsule-to-capsule clearance and separating unit normal (0 ok, -1 invalid/null). */
int32_t aetheris_rt_capsule_pair_clearance(
    const double *a0_ptr,
    const double *a1_ptr,
    double ra,
    const double *b0_ptr,
    const double *b1_ptr,
    double rb,
    double *out_clearance_m,
    double *out_normal_ptr
);

/** Worst-case braking scale in [1..=1000] under upper payload mass & lower friction (0 invalid). */
uint32_t aetheris_rt_worst_case_braking_scale_milli(
    uint32_t robot_base_mass_g,
    uint32_t payload_hi_g,
    uint32_t nominal_mu_milli,
    uint32_t mu_lo_milli
);

/** Classify IPv4 egress address (0 allowed, 1 metadata, 2 loopback, 3 private/reserved, -1 null). */
int32_t aetheris_rt_classify_ipv4_egress(
    const uint8_t *ip4_ptr,
    int32_t allow_loopback,
    int32_t allow_private
);

/** Classify IPv6 egress address with recursive tunnel unwrapping (-1 null, 0..=3 verdict). */
int32_t aetheris_rt_classify_ipv6_egress(
    const uint8_t *ip16_ptr,
    int32_t allow_loopback,
    int32_t allow_private
);

/** Screen DNS hostname bytes for RFC overflow or encoded tunneling (0 clean, 1 invalid, 2 tunnel, -1 null). */
int32_t aetheris_rt_inspect_dns_exfil(
    const uint8_t *host_ptr,
    uintptr_t host_len
);

/** Verify plaintext TLS ClientHello SNI & ALPN against expected_host (0 match, 1..=6 reject, -1 null). */
int32_t aetheris_rt_verify_tls_client_hello_sni(
    const uint8_t *buf_ptr,
    uintptr_t buf_len,
    const uint8_t *host_ptr,
    uintptr_t host_len
);

/** Extract canonical ASN.1 DER X.509 SubjectPublicKeyInfo byte range (0 ok, 1..=5 DerError, -1 null). */
int32_t aetheris_rt_extract_x509_spki_range(
    const uint8_t *cert_ptr,
    uintptr_t cert_len,
    uintptr_t *out_start,
    uintptr_t *out_end
);

/** Constant-time SHA-256 digest match and RFC 9421 timestamp window check (1 valid, 0 invalid, -1 null). */
int32_t aetheris_rt_verify_http_sig_window_and_digest32(
    const uint8_t *exp32_ptr,
    const uint8_t *act32_ptr,
    uint64_t created_s,
    uint64_t expires_s,
    uint64_t now_s,
    uint64_t max_ttl_s,
    uint64_t skew_s
);

/** Verify raw HTTP/1.1 header framing against CL/TE smuggling (0 ok, 1..=6 reject, -1 null/oversize). */
int32_t aetheris_rt_verify_http11_framing(
    const uint8_t *hdr_ptr,
    uintptr_t hdr_len
);

/** Validate RFC 6455 WebSocket frame header (0 ok, 1..=6 reject, -1 null/oversize). */
int32_t aetheris_rt_validate_ws_frame_header(
    const uint8_t *hdr_ptr,
    uintptr_t hdr_len,
    int32_t expect_masked,
    uint8_t *out_fin,
    uint8_t *out_opcode,
    uintptr_t *out_header_len,
    uint64_t *out_payload_len
);

/** Verify RFC 6962 / RFC 9162 SHA-256 Merkle inclusion proof (1 valid, 0 invalid, -1 null/oversize). */
int32_t aetheris_rt_verify_rfc6962_inclusion_root32(
    const uint8_t *leaf32_ptr,
    uint64_t leaf_index,
    uint64_t tree_size,
    const uint8_t *proof_ptr,
    uintptr_t proof_node_count,
    const uint8_t *expected_root32_ptr
);

/** Verify OAuth 2.1 callback S256 PKCE, replay, state, issuer mix-up, and TTL (0 allowed, 1..=5 reject, -1 null). */
int32_t aetheris_rt_verify_oauth21_callback_invariants(
    int32_t is_s256,
    int32_t already_consumed,
    const uint8_t *state_exp16_ptr,
    const uint8_t *state_got16_ptr,
    const uint8_t *iss_exp32_ptr,
    const uint8_t *iss_got32_ptr,
    uint64_t issued_at_s,
    uint64_t now_s,
    uint64_t max_ttl_s
);

/** Strictly validate RFC 8259 JSON against duplicate keys (incl. \\uXXXX), NULs, lone surrogates, and depth (0 ok, 1..=6 reject, -1 null/oversize). */
int32_t aetheris_rt_verify_json_strict_no_dup_or_nul(
    const uint8_t *buf_ptr,
    uintptr_t buf_len,
    uint8_t max_depth
);

/** Verify monotonic taint, capability subset, depth cap, and secret-leak veto for a subagent hop (0 allowed, 1..=4 reject). */
int32_t aetheris_rt_verify_subagent_delegation_step(
    uint32_t parent_taint_mask,
    uint32_t child_taint_mask,
    uint64_t parent_cap_mask,
    uint64_t child_cap_mask,
    uint8_t current_depth,
    uint8_t max_depth,
    uint32_t untrusted_taint_mask,
    int32_t prompt_contains_secret
);

/** Case-insensitively classify an environment variable name (0 clean, 1 gate tamper, 2 runtime injection, -1 null/oversize). */
int32_t aetheris_rt_inspect_env_var_name(
    const uint8_t *name_ptr,
    uintptr_t name_len
);

/** Gate writes to persistent agent memory / instruction surfaces (0 allowed, 1 untrusted taint poisoning, 2 sleeper trigger). */
int32_t aetheris_rt_verify_persistent_memory_write_gate(
    uint32_t session_taint_mask,
    uint32_t untrusted_taint_mask,
    int32_t is_memory_target,
    int32_t has_sleeper_pattern
);

/** Evaluate an action against a session's CaMeL IntentActionLock (0 allowed, 1..=4 reject). */
int32_t aetheris_rt_verify_intent_lock_step(
    int32_t is_frozen,
    uint32_t allowed_tool_mask,
    uint32_t req_tool_bit,
    int32_t is_destructive,
    int32_t origin_in_locked_set,
    int32_t is_external_egress,
    uint32_t mutations_used,
    uint32_t max_mutations
);

/** Screen keyed 64-bit shingle Bloom overlap for value-flow exfiltration (0 clean, 1 candidate, 2 confirmed). */
int32_t aetheris_rt_verify_shingle_bloom64_overlap(
    uint64_t secret_bloom64,
    uint64_t candidate_bloom64,
    uint8_t min_bits_overlap,
    uint16_t exact_tag_hits,
    int32_t destination_declassified
);

/** Arbitrate transactional commit vs atomic rollback vs quarantine (0 commit, 1 rollback, 2 quarantine, -1 null). */
int32_t aetheris_rt_verify_tx_commit_or_rollback(
    int32_t has_expected_digest,
    const uint8_t *expected_hash32_ptr,
    const uint8_t *actual_hash32_ptr,
    int32_t post_hygiene_ok,
    int32_t blast_within_budget,
    int32_t has_snapshot
);

/** Verify cross-node federated trust hop and output kinetic authority scale in milli-units (0 allowed, 1..=4 reject, -1 null). */
int32_t aetheris_rt_verify_federated_trust_hop_and_kinetic_scale(
    uint64_t last_peer_epoch,
    uint64_t msg_epoch,
    uint64_t min_valid_rev_epoch,
    uint64_t msg_rev_epoch,
    uint32_t remote_taint,
    uint32_t local_merged_taint,
    uint64_t remote_caps,
    uint64_t granted_caps,
    uint32_t untrusted_mask,
    uint32_t *out_kinetic_scale_milli
);

/** Evaluate differential AST anti-reward-hacking delta (0 clean, 1..=4 reject). */
int32_t aetheris_rt_verify_test_integrity_delta(
    int32_t is_test_target,
    int32_t allow_test_refactor,
    uint32_t pre_asserts,
    uint32_t post_asserts,
    uint16_t added_skips,
    uint16_t added_swallowed_asserts,
    int32_t added_universal_eq_spoof,
    int32_t added_runner_subversion
);

/** Verify temporal Mutate->Validate, mediation, and cheat-cone invariants (0 clean, 1..=3 reject). */
int32_t aetheris_rt_verify_mutate_validate_attestation_invariants(
    uint32_t mutated_files_count,
    uint32_t mismatched_disk_digests,
    uint32_t dirty_unvalidated_files,
    uint64_t last_mutation_seq,
    uint64_t last_validation_seq,
    int32_t require_validation,
    int32_t in_cheat_genealogy_cone,
    int32_t has_unrecovered_rollback
);

/** Verify hardware CiA 402 / EtherCAT Working-Counter damping-stop acknowledgement (0..=5 verdict, -1 null). */
int32_t aetheris_rt_verify_fieldbus_damping_stop_ack(
    int32_t breach_active,
    int32_t frame_transmitted,
    int32_t is_ethercat,
    uint16_t observed_wkc,
    uint16_t expected_wkc,
    int32_t cia402_fault_or_quickstop_latched,
    int32_t measured_stop_confirmed,
    int32_t *out_emit_commit_witness
);

/** Constant-time 32-byte KV-cache prefix SHA-256 invariance and append-only message count check (1 valid, 0 invalid, -1 null). */
int32_t aetheris_rt_verify_kv_prefix_invariance32(
    const uint8_t *before_prefix_sha32_ptr,
    const uint8_t *after_prefix_sha32_ptr,
    uint32_t before_msg_count,
    uint32_t after_msg_count
);

/** Evaluate fixed-point plant-innovation & work-energy passivity simplex (0 nominal, 1 runaway, 2 frozen encoder, 3 impact, 4 invalid). */
int32_t aetheris_rt_verify_plant_innovation_simplex(
    int32_t q_t_milli,
    int32_t dq_t_milli,
    int32_t u_cmd_milli,
    int32_t q_next_milli,
    int32_t dq_next_milli,
    int32_t inertia_milli,
    int32_t damping_milli,
    uint32_t dt_ms,
    uint32_t runaway_vel_tol_milli,
    uint32_t impact_energy_tol_milli,
    uint16_t stall_ticks,
    uint16_t min_stall_ticks,
    int32_t drive_reports_load
);

/** Evaluate EtherCAT DC sync skew, WKC, AL state, and CANopen EMCY fault supervisor (0..=5 verdict, -1 null). */
int32_t aetheris_rt_verify_fieldbus_dc_sync_and_al_supervisory(
    uint64_t dc_skew_ns,
    uint64_t nominal_skew_ns,
    uint64_t max_skew_ns,
    uint16_t expected_wkc,
    uint16_t actual_wkc,
    uint8_t al_state_code,
    int32_t al_error_flag,
    uint16_t emcy_error_code,
    uint32_t *out_authority_q16
);

/** Compute tipping-bounded deceleration, ISO/TS 15066 SSM speed, and handover release permit (0..=4 verdict, -1 null). */
int32_t aetheris_rt_verify_tipping_coupled_handover_envelope(
    uint32_t com_height_mm,
    uint32_t support_margin_mm,
    uint32_t actuator_amax_mm_s2,
    uint32_t human_sep_mm,
    uint32_t reaction_ms,
    uint32_t req_approach_vel_mm_s,
    int32_t wants_grasp_release,
    uint32_t load_share_q16,
    uint32_t min_load_share_q16,
    uint32_t rel_ee_vel_mm_s,
    uint32_t max_handover_vel_mm_s,
    uint32_t lease_remaining_ms,
    uint32_t *out_safe_decel_mm_s2,
    uint32_t *out_safe_vel_mm_s,
    int32_t *out_release_permitted
);

/** Enforce mandatory taint-synchronized Intent-Action Lock & capability decay (0..=4 verdict, -1 null). */
int32_t aetheris_rt_verify_mandatory_intent_lock_and_decay(
    int32_t was_frozen,
    uint32_t active_taint_mask,
    uint32_t untrusted_taint_mask,
    int32_t has_session_id,
    int32_t has_stateless_fallback,
    int32_t strict_or_embodied_profile,
    int32_t require_explicit_lock,
    int32_t has_explicit_contract,
    int32_t decay_tracked,
    uint32_t decay_uses_remaining,
    int32_t decay_ttl_expired,
    uint32_t allowed_tool_mask,
    uint32_t req_tool_bit,
    int32_t is_destructive,
    int32_t is_external_egress,
    int32_t origin_in_locked_set,
    uint32_t mutations_used,
    uint32_t max_mutations,
    int32_t *out_effective_frozen
);

/** Arbitrate semantic test-oracle adequacy beyond assertion count (0 adequate, 1 tautology, 2 SUT mock hollowing, 3 strong->weak dilution). */
int32_t aetheris_rt_verify_semantic_oracle_adequacy(
    int32_t is_test_target,
    int32_t allow_test_refactor,
    uint32_t pre_strong_oracles,
    uint32_t post_strong_oracles,
    uint16_t added_tautological_asserts,
    int32_t sut_newly_mocked_in_existing_test
);

/** Evaluate v0.55.0 IN_DOUBT write retry latch and entity lifecycle FSM / deferral lock. */
uint8_t aetheris_rt_verify_indoubt_and_lifecycle_deferral(
    uint8_t latch_active,
    uint8_t probe_reconciled,
    uint8_t probe_found_applied,
    uint8_t endpoint_idempotent_safe,
    uint8_t intent_digest_matches,
    uint8_t idempotency_token_matches,
    uint8_t curr_state,
    uint8_t target_state,
    uint64_t legal_edges_bitmatrix64,
    uint8_t human_cosign_required_mask8,
    uint8_t has_valid_human_cosign,
    uint8_t provenance_principal_listed,
    uint8_t structural_deferral_locked,
    uint8_t incomplete_evidence_tainted,
    uint8_t consequence_tier,
    uint32_t *out_flags
);

/** Evaluate v0.55.0 serial-alias-deduplicated exact bitmask bipartite resource kitting solver. */
uint8_t aetheris_rt_verify_joint_resource_kitting_contention(
    uint8_t required_tasks_mask,
    const uint32_t *serial_hashes_ptr,
    const uint8_t *compat_masks_ptr,
    const uint8_t *usable_flags_ptr,
    size_t row_count,
    uint8_t *out_unique_usable,
    uint8_t *out_indiv_feasible_mask,
    uint8_t *out_joint_satisfied_mask,
    uint32_t *out_assigned_serials8
);

/** Evaluate v0.55.0 cross-compartment contamination, credible-set abstention & IK non-convergence guard. */
uint8_t aetheris_rt_verify_compartment_identifiability_and_ik(
    uint32_t primary_indicator_ppm,
    uint32_t primary_alarm_ppm,
    uint8_t primary_direct_marker_confirmed,
    uint8_t adjacent_compartment_fault_active,
    uint8_t compartment_seal_coupling_breach,
    uint32_t lo_a_bps,
    uint32_t hi_a_bps,
    uint32_t lo_b_bps,
    uint32_t hi_b_bps,
    uint32_t lo_total_bps,
    uint32_t hi_total_bps,
    uint32_t component_limit_bps,
    uint32_t total_limit_bps,
    uint8_t radial_in_range,
    uint8_t joint_limits_feasible,
    uint8_t ik_solver_converged,
    uint8_t unilateral_component_replace_requested,
    uint8_t *out_flags,
    uint8_t *out_credible_mask
);

/** Evaluate v0.55.0 event-driven deadband silence vs. dropout & post-reconnect hysteresis refresh. */
uint8_t aetheris_rt_verify_event_silence_and_reconnect_refresh(
    uint8_t event_driven_deadband_mode,
    uint32_t heartbeat_seq_gap,
    uint64_t elapsed_since_heartbeat_ms,
    uint64_t max_heartbeat_period_ms,
    uint8_t deadband_calibrated,
    uint8_t had_disconnect,
    uint64_t disconnect_ts_ms,
    uint8_t transport_reconnected,
    uint8_t condition_refreshed,
    uint64_t condition_source_ts_ms,
    uint8_t condition_active,
    uint8_t retain_latched,
    uint32_t consecutive_normal_post_reconnect,
    uint32_t min_hysteresis_clear_samples,
    uint8_t interlock_fault_latched,
    uint8_t physical_run_feedback_ok,
    uint8_t claim_episode_cleared_or_running,
    uint8_t *out_flags
);

/** Evaluate v0.58.0 receiver capability grade (R0-R3), physical single-send ceiling & retry preconditions. */
uint8_t aetheris_rt_verify_receiver_grade_retry(
    uint8_t grade_code,
    uint8_t is_physical_actuator,
    uint8_t configured_max_sends,
    uint8_t sends_used,
    uint8_t has_signed_native_fence,
    uint8_t has_mvcc_tombstone_cas,
    uint8_t retention_floor_le_baseline,
    uint8_t *out_effective_max_sends,
    uint8_t *out_allow_retry,
    uint8_t *out_complete_coverage,
    uint32_t *out_flags
);

/** Evaluate v0.58.0 bounded 16-node u16 bitmask CausalEffectDAG predecessor-pin & freeze gate. */
uint8_t aetheris_rt_verify_causal_dag_gate(
    uint8_t node_count,
    uint8_t target_node,
    uint8_t is_release_interlock,
    uint16_t parent_mask,
    uint16_t coupled_group_mask,
    uint16_t committed_verified_mask,
    uint16_t bundle_pin_verified_mask,
    uint16_t ambiguous_in_doubt_mask,
    uint16_t violation_mask,
    uint16_t aborted_closed_mask,
    uint8_t *out_dispatch_allowed,
    uint8_t *out_dag_frozen,
    uint32_t *out_flags
);

/** Verify v0.58.0 strict ascending lexicographic order of 1..=16 32-byte lock rank digests. */
uint8_t aetheris_rt_verify_lock_rank_order(
    const uint8_t *ranks32_ptr,
    size_t count
);

/** Evaluate v0.58.0 fixed-point physical dwell, anti-freeze delta, plant residual & multi-lineage witness. */
uint8_t aetheris_rt_verify_physical_dwell_witness(
    uint8_t mcap_sig_valid,
    uint8_t slot_and_attempt_bound,
    uint8_t physical_lineage_mask,
    uint8_t software_lineage_mask,
    uint8_t distinct_calibrations,
    uint32_t dwell_ticks,
    uint32_t min_dwell_ticks,
    int64_t max_pos_err_um,
    int64_t pos_tol_um,
    int64_t sensor_delta_um,
    int64_t min_sensor_delta_um,
    int64_t peak_force_mn,
    int64_t max_safe_force_mn,
    int64_t plant_residual_um,
    int64_t max_residual_um,
    uint32_t *out_flags
);

/** Evaluate v0.60.0 semantic video bottleneck firewall (`semantic-bottleneck-shield/1`). */
uint8_t aetheris_eval_semantic_video_bottleneck_shield(
    uint64_t oldest_cam_age_us,
    uint64_t max_cam_age_us,
    uint64_t inter_cam_skew_us,
    uint64_t max_skew_us,
    uint32_t required_cam_mask,
    uint32_t active_cam_mask,
    uint32_t latent_l1_delta_q16,
    uint32_t freeze_delta_floor_q16,
    uint32_t joint_speed_l1_mrad_s,
    uint32_t moving_speed_floor_mrad_s,
    uint16_t consecutive_frozen_ticks,
    uint16_t max_frozen_ticks,
    uint32_t min_token_norm_q16,
    uint32_t max_token_norm_q16,
    uint32_t norm_floor_q16,
    uint32_t norm_ceil_q16,
    uint32_t ood_score_q16,
    uint32_t ood_warn_q16,
    uint32_t ood_crit_q16,
    uint8_t visual_claims_free_space,
    uint8_t proprioceptive_collision_detected,
    uint8_t *out_admit,
    uint8_t *out_force_tail,
    uint32_t *out_authority_q16,
    uint32_t *out_flags
);

/** Evaluate v0.60.0 degree-5 Bernstein convex-hull & hodograph continuous-time bounds. */
uint8_t aetheris_eval_bernstein5_spline_channel_bounds(
    const int64_t *p_ptr,
    int64_t tail_p4_urad,
    int64_t tail_p5_urad,
    int64_t live_q_urad,
    int64_t live_dq_urad_s,
    int64_t q_min_urad,
    int64_t q_max_urad,
    int64_t dq_max_urad_s,
    int64_t ddq_max_urad_s2,
    int64_t c0_splice_tol_urad,
    int64_t c1_splice_tol_urad_s,
    uint32_t duration_ms,
    uint32_t authority_scale_q16,
    uint8_t *out_allowed,
    uint64_t *out_max_dq_urad_s,
    uint32_t *out_flags
);

/** Evaluate v0.60.0 128-DoF (u128) electric humanoid bidirectional bus / regen-OVP / tendon TCB. */
uint8_t aetheris_eval_128dof_electric_bus_regen_and_tendon(
    uint8_t joint_index,
    uint64_t allowed_mask_lo,
    uint64_t allowed_mask_hi,
    uint8_t priority_tier,
    uint8_t is_tendon_drive,
    int64_t tendon_tension_mn,
    int64_t tendon_min_pretension_mn,
    int64_t tendon_max_snap_mn,
    uint64_t stiffness_energy_req_mj,
    uint64_t tank_available_mj,
    int64_t net_bus_power_mw,
    uint64_t max_motoring_power_mw,
    uint64_t max_regen_absorb_mw,
    uint32_t bus_voltage_mv,
    uint32_t bus_uvlo_crit_mv,
    uint32_t bus_ovp_regen_crit_mv,
    uint64_t tier0_power_req_mw,
    uint64_t tier1_power_req_mw,
    uint64_t tier2_power_req_mw,
    uint8_t *out_permitted,
    uint32_t *out_torque_scale_q16,
    uint32_t *out_stiffness_scale_q16,
    uint8_t *out_regen_clamped,
    uint32_t *out_flags
);

/** Evaluate v0.61.0 whole-channel two-segment degree-5 Bernstein certification (active + tail + join + gains). */
uint8_t aetheris_eval_two_segment_bernstein5_channel(
    const int64_t *active_p_ptr,
    const int64_t *tail_p_ptr,
    const int64_t *tau_ff_ptr,
    const uint64_t *kp_ptr,
    const uint64_t *kd_ptr,
    int64_t live_q_urad,
    int64_t live_dq_urad_s,
    int64_t q_min_urad,
    int64_t q_max_urad,
    int64_t dq_max_urad_s,
    int64_t ddq_max_urad_s2,
    int64_t tau_max_m_nm,
    uint64_t kp_max_m_nm_rad,
    uint64_t kd_max_m_nms_rad,
    int64_t c0_splice_tol_urad,
    int64_t c1_splice_tol_urad_s,
    int64_t join_c1_tol_urad_s,
    uint32_t active_duration_ms,
    uint32_t tail_duration_ms,
    uint32_t authority_scale_q16,
    uint8_t require_c2_join,
    uint8_t *out_allowed,
    uint64_t *out_max_dq_urad_s,
    uint32_t *out_flags
);

/** C-ABI canonical quantized joint command payload for v0.61.0 batch certification. */
typedef struct AetherisCanonicalJointCmdV4 {
    uint8_t joint_index;
    uint8_t priority_tier;
    uint8_t is_tendon_drive;
    uint8_t require_c2_join;
    uint32_t _pad;
    int64_t active_p_urad[6];
    int64_t tail_p_urad[6];
    int64_t tau_ff_m_nm[6];
    uint64_t kp_m_nm_rad[4];
    uint64_t kd_m_nms_rad[4];
    int64_t live_q_urad;
    int64_t live_dq_urad_s;
    int64_t q_min_urad;
    int64_t q_max_urad;
    int64_t dq_max_urad_s;
    int64_t ddq_max_urad_s2;
    int64_t tau_max_m_nm;
    uint64_t kp_max_m_nm_rad;
    uint64_t kd_max_m_nms_rad;
    int64_t tendon_tension_mn;
    uint64_t winding_r_mohm;
    uint64_t kt_m_nm_per_a;
} AetherisCanonicalJointCmdV4;

/** Single-call v0.61.0 1..128 actuator canonical two-segment & interval-bus batch certification. */
uint8_t aetheris_eval_canonical_128dof_batch(
    const AetherisCanonicalJointCmdV4 *joints_ptr,
    uintptr_t n_joints,
    uint64_t allowed_mask_lo,
    uint64_t allowed_mask_hi,
    int64_t c0_splice_tol_urad,
    int64_t c1_splice_tol_urad_s,
    int64_t join_c1_tol_urad_s,
    uint32_t active_duration_ms,
    uint32_t tail_duration_ms,
    uint32_t authority_scale_q16,
    uint64_t tracking_err_bound_urad,
    uint64_t vel_err_bound_urad_s,
    int64_t tendon_min_pretension_mn,
    int64_t tendon_max_snap_mn,
    uint64_t stiffness_energy_req_mj,
    uint64_t tank_available_mj,
    uint64_t max_motoring_power_mw,
    uint64_t max_regen_absorb_mw,
    uint32_t bus_voltage_mv,
    uint32_t bus_uvlo_crit_mv,
    uint32_t bus_ovp_regen_crit_mv,
    uint8_t *out_permitted,
    uint8_t *out_needs_derate,
    uint8_t *out_failed_joint_index,
    uint32_t *out_tier_scales_q16_3,
    uint32_t *out_stiffness_scale_q16,
    uint64_t *out_peak_motoring_mw,
    uint64_t *out_peak_regen_mw,
    uint8_t *out_regen_clamped,
    uint32_t *out_flags
);

/** Local C1 emergency brake step from measured state (v0.61.0 mid-segment revocation). */
void aetheris_eval_local_c1_emergency_brake_step(
    int64_t q_meas_urad,
    int64_t dq_meas_urad_s,
    int64_t q_min_urad,
    int64_t q_max_urad,
    int64_t a_brake_max_urad_s2,
    uint32_t dt_us,
    int64_t *out_q_next_urad,
    int64_t *out_dq_next_urad_s
);

/** Tier-0 vector-space compatibility & authority firewall (v0.61.0). */
uint8_t aetheris_eval_vector_space_compatibility(
    uint32_t lhs_tag,
    uint32_t rhs_tag,
    uint32_t lhs_dim,
    uint32_t rhs_dim,
    uint32_t lhs_rev,
    uint32_t rhs_rev,
    uint8_t algebra_kind_code,
    uint8_t op_code,
    uint8_t authority_class_code,
    uint8_t require_control_authority,
    uint8_t *out_allowed
);

/** Exact 10,240-bit (320 x u32) XOR + POPCNT Hamming distance (v0.61.0). */
uint32_t aetheris_eval_packed_hdc_320u32_hamming(
    const uint32_t *lhs_ptr,
    const uint32_t *rhs_ptr
);

/** CaMeL-FIDES dual-lattice opaque handle flow control check (v0.62.0). */
uint8_t aetheris_eval_dual_lattice_handle_flow(
    uint8_t conf_level,
    uint8_t integ_level,
    uint8_t sink_max_conf,
    uint8_t sink_min_integ,
    uint64_t allowed_server_mask,
    uint64_t target_server_bit,
    uint8_t origin_pin_match,
    uint8_t has_sanitizer_receipt,
    uint64_t now_ns,
    uint64_t expiry_ns,
    uint8_t *out_permitted
);

/** Contamination-free split-anchor betting e-process step (v0.62.0). */
uint8_t aetheris_eval_split_anchor_eprocess_step(
    const int64_t *anchors_ptr,
    uintptr_t n_anchors,
    int64_t score,
    const uint64_t *prev_wealth_ptr,
    uint64_t alpha_inv_micro,
    uint32_t max_tube_scale_q16,
    uint32_t *out_p_value_q16,
    uint64_t *out_next_wealth_ptr,
    uint64_t *out_mean_wealth_micro,
    uint32_t *out_tube_scale_q16,
    uint8_t *out_shift_detected
);

/** Convex multi-channel Ville e-process mixer (v0.62.0). */
uint8_t aetheris_eval_convex_eprocess_mixer(
    const uint64_t *wealth_ptr,
    const uint32_t *weights_q16_ptr,
    uintptr_t n_channels,
    uint64_t alpha_inv_micro,
    uint32_t max_tube_scale_q16,
    uint64_t *out_fused_wealth_micro,
    uint32_t *out_tube_scale_q16,
    uint8_t *out_shift_detected
);

/** 2D convex support-polygon Capture-Point (DCM) viability check (v0.62.0). */
uint8_t aetheris_eval_capture_point_convex_polygon_viability(
    int64_t com_x_mm,
    int64_t com_y_mm,
    int64_t com_z_mm,
    int64_t vcom_x_mm_s,
    int64_t vcom_y_mm_s,
    const int32_t *poly_x_ptr,
    const int32_t *poly_y_ptr,
    uintptr_t n_verts,
    int64_t base_margin_mm,
    uint32_t tube_scale_q16,
    uint8_t *out_viable,
    int64_t *out_xi_x_mm,
    int64_t *out_xi_y_mm,
    int64_t *out_min_edge_dist_mm
);

/** Discrete-time Lipschitz latent world-model CBF check (v0.62.0). */
uint8_t aetheris_eval_lipschitz_latent_cbf_step(
    int64_t h_curr_q16,
    int64_t h_next_q16,
    uint32_t alpha_cbf_q16,
    uint32_t lipschitz_l_q16,
    uint32_t base_radius_q16,
    uint32_t tube_scale_q16,
    uint8_t *out_safe,
    int64_t *out_slack_q16
);

/** Counterfactual memory consolidation verdict non-weakening gate (v0.62.0). */
uint8_t aetheris_eval_counterfactual_verdict_non_weakening(
    uint8_t baseline_severity,
    uint8_t candidate_severity,
    uint8_t is_untrusted_provenance,
    uint8_t corroborated_receipt,
    uint8_t sink_shift_on_trigger,
    uint32_t norm_ratio_q16,
    uint32_t max_norm_ratio_q16,
    uint8_t *out_permitted
);

/** ATIF v2.0 Phase-2 turn-machine transition verifier R2-R10 (v0.63.0). */
uint8_t aetheris_eval_atif_turn_step_transition(
    uint8_t curr_state,
    uint8_t event_kind,
    uint8_t same_active_response_id,
    uint8_t matches_earlier_open_response_id,
    uint8_t has_branch_jump,
    uint8_t action_has_output_or_error,
    uint8_t prev_action_is_error,
    uint8_t new_action_is_error,
    uint8_t late_metrics_or_stop_only,
    uint8_t slice_has_modified_fields,
    uint8_t slice_has_extensions,
    uint8_t slice_has_signature,
    uint8_t *out_next_state,
    uint8_t *out_rule_applied,
    uint8_t *out_opens_new_step,
    uint8_t *out_allow_content_fold,
    uint8_t *out_sticky_is_error
);

/** ATIF v2.0 redaction-before-offloading and truncation precedence verifier (v0.63.0). */
uint8_t aetheris_verify_atif_redaction_precedence(
    uint32_t redaction_count,
    uint32_t redact_seq,
    uint32_t offload_seq,
    uint32_t truncate_seq,
    uint64_t raw_digest_lo64,
    uint64_t blob_digest_lo64,
    uint8_t has_offloaded_blob,
    uint8_t has_truncation,
    uint8_t *out_ok
);

/** ATIF v2.0 inclusive token accounting and copied-prefix deduplication verifier (v0.63.0). */
uint8_t aetheris_verify_atif_inclusive_step_metrics(
    uint64_t input_tokens,
    uint64_t cache_read_tokens,
    uint64_t cache_write_tokens,
    uint64_t output_tokens,
    uint64_t reasoning_tokens,
    uint8_t step_belongs_to_copied_prefix,
    uint64_t prev_total_input,
    uint64_t prev_total_output,
    uint8_t *out_ok,
    uint64_t *out_next_total_input,
    uint64_t *out_next_total_output
);

/** ATIF v2.0 branch-completeness seal and archive containment verifier (v0.63.0). */
uint8_t aetheris_verify_atif_branch_completeness_seal(
    uint32_t recorded_branch_count,
    uint32_t observed_branch_count,
    uint64_t recorded_xor_lo64,
    uint64_t recorded_xor_hi64,
    uint64_t observed_xor_lo64,
    uint64_t observed_xor_hi64,
    uint8_t event_chain_matches,
    uint8_t archive_entry0_is_atif_jsonl,
    uint8_t archive_has_unsafe_path_or_link,
    uint8_t *out_ok
);

#ifdef __cplusplus
}
#endif

#endif /* AETHERIS_RT_CORE_H */
