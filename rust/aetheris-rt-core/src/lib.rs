//! Pure `#![no_std]` real-time safety core for Aetheris with zero external dependencies.

#![no_std]

#[cfg(test)]
extern crate std;

pub mod atif_v2_conformance_and_attestation_tcb;
pub mod authenticated_shm_bus;
pub mod autonomous_swarm_guard;
pub mod canonical_command_and_vector_tcb;
pub mod cemcs_killchain_and_nonrigid_robotics_tcb;
pub mod chunk_tail_arbiter;
pub mod clawmetry_observability_and_approval_tcb;
pub mod contact_and_passivity;
pub mod cooperative_robotics_and_cua_tcb;
pub mod cross_boundary_finality_and_saga_tcb;
pub mod dds_wire_firewall;
pub mod episode_hysteresis;
pub mod epistemic_science;
pub mod formal_proofs;
pub mod http_ws_and_merkle_tcb;
pub mod indoubt_contention_identifiability_and_silence_tcb;
pub mod internet_egress_tcb;
pub mod iso15066;
pub mod json_desync_and_agent_lineage_tcb;
pub mod kinematic_and_topology;
pub mod math;
pub mod micro_os;
pub mod mode_crossfade;
pub mod momentum_and_fall;
pub mod momentum_contact_reflex;
pub mod motor_pd;
pub mod opaque_handle_eprocess_and_dcm_cbf_tcb;
pub mod os_capability_and_dexterous_fleet_tcb;
pub mod payload_friction_sysid;
pub mod perception_3d;
pub mod physics_residual_and_fieldbus_tcb;
pub mod power_cbf;
pub mod ratcheted_blackbox;
pub mod reflex_sentinel;
pub mod rt_cbf;
pub mod rt_mppi;
pub mod security_tcb;
pub mod seqlock;
pub mod temporal_obligation;
pub mod tether_thermal_and_wave;
pub mod tls_sni_and_der_tcb;
pub mod top3_domains_grid_bio_fintech_tcb;
pub mod trajectory_and_deception;
pub mod trust_os_intent_and_federation_tcb;
pub mod verifiable_engineering_and_fieldbus_tcb;
pub mod viability_and_capsules;
pub mod wave2_sre_iam_clinical_and_mobility_tcb;
pub mod wave3_industrial_sis_cryo_fab_and_env_lockdown_tcb;
pub mod wave4_maritime_civil_water_telecom_and_ui_witness_tcb;
pub mod wave5_complete_tier1_autonomy_sterile_ag_and_governance_tcb;
pub mod world_action_token_and_128dof_tcb;

#[cfg(any(test, kani))]
mod assurance;
