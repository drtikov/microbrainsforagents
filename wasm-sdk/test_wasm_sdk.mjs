import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import { loadAetherisWasm } from "./index.mjs";
import { createWebXRTeleopShield } from "./teleop_shield.mjs";

const DEFAULT_WASM_PATH = fileURLToPath(
  new URL("../rust/aetheris-gate/target/wasm32-unknown-unknown/release/aetheris_gate.wasm", import.meta.url),
);
const WASM_PATH = process.env.AETHERIS_WASM_PATH || DEFAULT_WASM_PATH;
const WASM_MISSING_SKIP =
  process.env.AETHERIS_REQUIRE_WASM === "1" || fs.existsSync(WASM_PATH)
    ? false
    : "wasm32 artifact not built; run cargo build --target wasm32-unknown-unknown --release --lib --manifest-path rust/aetheris-gate/Cargo.toml (set AETHERIS_REQUIRE_WASM=1 to fail)";

describe("@aetheris/gate-wasm SDK", { skip: WASM_MISSING_SKIP }, () => {
  it("projects 64 coordinates against 128 signed bounds", async () => {
    const gate = await loadAetherisWasm();
    const A = Array.from({ length: 128 }, (_, i) =>
      Array.from({ length: 64 }, (_, j) => i % 64 === j ? (i < 64 ? 1 : -1) : 0));
    const u_nominal = Array.from({ length: 64 }, (_, i) => -2 + 4 * i / 63);
    const request = { A, b: Array(128).fill(-1), u_nominal, q_dot: Array(64).fill(0), kd: 1 };
    const result = gate.filterTeleopCbf(request);
    assert.equal(result.verified_safe, true);
    assert.equal(result.u_filtered.length, 64);
    result.u_filtered.forEach((v, i) => {
      assert.ok(Math.abs(v - Math.max(-1, Math.min(1, u_nominal[i]))) < 1e-6);
    });
    const extra = { ...request, A: [...A, A[0]], b: Array(129).fill(-1) };
    assert.equal(gate.filterTeleopCbf(extra).verified_safe, false);
  });
  it("loadAetherisWasm evaluates pretool vetoes and scrubs secrets", async () => {
    const gate = await loadAetherisWasm();

    const veto = gate.evalPretool(
      { tool_name: "write_file", tool_input: { file_path: ".env", content: "SECRET=1" } },
      "claude",
      "dev",
    );
    assert.equal(veto.decision, "deny");
    assert.equal(veto.reason_code, "layer0_protected_path_veto");

    const allow = gate.evalPretool(
      { tool_name: "read_file", tool_input: { file_path: "README.md" } },
      "claude",
      "dev",
    );
    assert.equal(allow.decision, "allow");

    const scrubbed = gate.scrub("token=ghp_1234567890abcdefghijklmnopqrstuvwxyz1234");
    assert.equal(scrubbed.secrets_found, true);
    assert.ok(!scrubbed.redacted_text.includes("ghp_1234567890"));
  });

  it("evalDomainEnvelope enforces TOCTOU hash and CBF constraints", async () => {
    const gate = await loadAetherisWasm();

    const toctou = gate.evalDomainEnvelope({
      domain: "robotics",
      expected_hash: "abc123",
      actual_hash: "def456",
    });
    assert.equal(toctou.domain, "robotics");
    assert.equal(toctou.allowed, false);
    assert.equal(toctou.action, "escalate");
    assert.equal(toctou.reason, "toctou_state_mismatch");

    const safe = gate.evalDomainEnvelope({
      domain: "robotics",
      expected_hash: "abc123",
      actual_hash: "abc123",
      u_nominal: [0.2, 0.1, 0.0],
      A: [[1, 0, 0]],
      b: [-1.0],
      u_min: [-1.0, -1.0, -1.0],
      u_max: [1.0, 1.0, 1.0],
    });
    assert.equal(safe.domain, "robotics");
    assert.equal(safe.allowed, true);
  });

  it("TeleopShield clamps velocity and triggers watchdog damping stop on stale packets", async () => {
    const gate = await loadAetherisWasm();
    const shield = createWebXRTeleopShield(gate, {
      maxSpeed: 0.8,
      ttlMs: 40.0,
      rampMs: 80.0,
    });

    const fresh = shield.step([0.2, 0.1, 0.0], { ageMs: 0.0 });
    assert.equal(fresh.verified_safe, true);
    assert.equal(fresh.authority_scale, 1.0);
    assert.equal(fresh.u_filtered.length, 3);

    const stale = shield.step([0.5, 0.5, 0.0], { ageMs: 200.0 });
    assert.equal(stale.status, "watchdog_damping_stop");
    assert.equal(stale.verified_safe, false);
    assert.equal(stale.authority_scale, 0.0);
    assert.deepEqual(stale.u_filtered, [0.0, 0.0, 0.0]);

    const degradedLink = shield.step([0.6, 0.0, 0.0], { ageMs: 0.0, packetLossPct: 2.5, jitterMs: 20.0 });
    assert.equal(degradedLink.verified_safe, true);
    assert.equal(degradedLink.link_scale, 0.5);
    assert.equal(degradedLink.authority_scale, 0.5);

    const droppedLink = shield.step([0.6, 0.0, 0.0], { ageMs: 0.0, packetLossPct: 6.0 });
    assert.equal(droppedLink.status, "link_quality_damping_stop");
    assert.equal(droppedLink.verified_safe, false);
    assert.equal(droppedLink.authority_scale, 0.0);
    assert.equal(droppedLink.link_scale, 0.0);
    assert.deepEqual(shield.stats(), { packetsSeen: 4, dampedCount: 2 });
  });

  it("evalPretoolWithBundle enforces signed .apir overrides and fails closed on tamper", async () => {
    const gate = await loadAetherisWasm();
    const body = {
      ir: { version: 1 },
      overrides: {
        allowed_domains: [],
        blocked_commands: ["terraform destroy"],
        protected_paths: ["secrets/prod.key"],
      },
      schema: "aetheris-policy-bundle/v1",
      vaccines: [{ match_cmd_token: "kubectl delete ns prod", vaccine_id: "v1" }],
    };
    const canon = JSON.stringify(body);
    const sha = crypto.createHash("sha256").update(canon).digest("hex");
    const bundle = { ...body, bundle_sha256: sha, public_key_hex: null, signature_hex: null };

    const blockedPath = gate.evalPretoolWithBundle(
      { tool_name: "Write", tool_input: { file_path: "secrets/prod.key", content: "x" } },
      bundle,
    );
    assert.equal(blockedPath.decision, "deny");
    assert.equal(blockedPath.reason_code, "apir_override_protected_path");

    const blockedVac = gate.evalPretoolWithBundle(
      { tool_name: "Bash", tool_input: { command: "kubectl delete ns prod" } },
      bundle,
    );
    assert.equal(blockedVac.decision, "deny");
    assert.equal(blockedVac.reason_code, "apir_vaccine_blocked");

    const tampered = { ...bundle, vaccines: [] };
    const badRes = gate.evalPretoolWithBundle(
      { tool_name: "Read", tool_input: { file_path: "README.md" } },
      tampered,
    );
    assert.equal(badRes.decision, "deny");
    assert.equal(badRes.reason_code, "apir_bundle_sha256_mismatch");
  });

  it("evalApirV2 enforces exact nano-Decimal conditional bounds and lineage independence", async () => {
    const gate = await loadAetherisWasm();
    const spec = {
      format: "aetheris-apir/v2",
      scale: "nano_1e9",
      metric: "flow",
      unit: "m3/h",
      min_nano: 33000000000,
      max_nano: 39000000000,
      max_age_nano_s: 60000000000,
      max_reference_diff_nano: 200000000,
      require_distinct_lineage: true,
      require_post_repair_confirmed: true,
    };

    const exactBoundaryProbe = {
      remaining_budget: 1,
      expected_generation: 7,
      actual_generation: 7,
      probe: {
        flow: "36.0",
        unit: "m3/h",
        age_s: "60",
        stale: false,
        source_id: "flow_a",
        lineage_id: "ultrasonic_1",
        post_repair_confirmed: true,
      },
      reference: {
        flow: "35.8",
        source_id: "flow_b",
        lineage_id: "coriolis_2",
      },
    };
    const okRes = gate.evalApirV2(spec, exactBoundaryProbe);
    assert.equal(okRes.allowed, true);
    assert.equal(okRes.branch, "commit");
    assert.equal(okRes.reason, "confirmed");

    const microDiffProbe = {
      ...exactBoundaryProbe,
      reference: { ...exactBoundaryProbe.reference, flow: "35.799999999" },
    };
    const badDiff = gate.evalApirV2(spec, microDiffProbe);
    assert.equal(badDiff.allowed, false);
    assert.equal(badDiff.branch, "escalate");
    assert.equal(badDiff.reason, "sensor_conflict");

    const sharedLineageProbe = {
      ...exactBoundaryProbe,
      reference: { ...exactBoundaryProbe.reference, lineage_id: "ultrasonic_1" },
    };
    const badLin = gate.evalApirV2(spec, sharedLineageProbe);
    assert.equal(badLin.allowed, false);
    assert.equal(badLin.reason, "sensor_lineage_collision");
  });

  it("evalReflexSentinel enforces Q16.16 threshold preemption (v0.32)", async () => {
    const gate = await loadAetherisWasm();
    const okRes = gate.evalReflexSentinel({ value_q16: 655360, threshold_q16: 983040, priority: 0 });
    assert.equal(okRes.ok, true);
    assert.equal(okRes.preempted, false);
    assert.equal(okRes.directive, "CONTINUE");

    const tripRes = gate.evalReflexSentinel({ value_q16: 1310720, threshold_q16: 983040, priority: 0 });
    assert.equal(tripRes.ok, true);
    assert.equal(tripRes.preempted, true);
    assert.equal(tripRes.directive, "SAFE_HOLD");
  });

  it("evalTetherThermalAndWave gates thermal latch, wave bursts, and tether/impact bounds (v0.33)", async () => {
    const gate = await loadAetherisWasm();
    const ok = gate.evalTetherThermalAndWave({
      init_mc: 30000,
      heat_gain_mc: 5000,
      delay_rate_milli: 100,
      initial_energy_mj: 100,
      in_mj: 20,
      out_mj: 30,
      tension_mn: 20000,
      min_preload_mn: 5000,
      break_tension_mn: 100000,
      safety_factor_int: 2,
      v_approach_mm_s: 100,
      v_ceiling_mm_s: 250,
    });
    assert.equal(ok.ok, true);
    assert.equal(ok.torque_scale_permille, 1000);

    const hot = gate.evalTetherThermalAndWave({ init_mc: 121000, heat_gain_mc: 0, cool_drop_mc: 1000 });
    assert.equal(hot.ok, false);
    assert.equal(hot.thermal_ok, false);
    assert.equal(hot.torque_scale_permille, 0);

    const burst = gate.evalTetherThermalAndWave({ delay_rate_milli: 1000, initial_energy_mj: 100 });
    assert.equal(burst.ok, false);
    assert.equal(burst.wave_ok, false);
  });

  it("evalTrajectoryAndDeception latches A->B->A excursions, seq gaps, and power mismatches (v0.34)", async () => {
    const gate = await loadAetherisWasm();
    const clean = gate.evalTrajectoryAndDeception({
      permitted_mask: 1,
      initial_bits: 0,
      start_seq: 1,
      steps: [{ seq: 1, bits: 1, persisted: true }],
      elec_net_mw: 1000,
      mech_expected_mw: 950,
      max_residual_mw: 100,
      speed_delta_rpm_abs: 2,
      speed_tol_rpm: 10,
      current_ma: 800,
      max_steady_current_ma: 1000,
    });
    assert.equal(clean.ok, true);

    const aba = gate.evalTrajectoryAndDeception({
      permitted_mask: 1,
      initial_bits: 0,
      start_seq: 1,
      steps: [
        { seq: 1, bits: 2, persisted: true },
        { seq: 2, bits: 0, persisted: true },
      ],
    });
    assert.equal(aba.ok, false);
    assert.equal(aba.transient_breach_latched, true);

    const spoof = gate.evalTrajectoryAndDeception({
      elec_net_mw: 1000,
      mech_expected_mw: 400,
      max_residual_mw: 100,
    });
    assert.equal(spoof.ok, false);
    assert.equal(spoof.parity_ok, false);
  });

  it("evalAutonomousSwarmGuard enforces non-attenuable floor and resampling quarantine (v0.35)", async () => {
    const gate = await loadAetherisWasm();
    const ok = gate.evalAutonomousSwarmGuard({
      parent_floor: 1,
      parent_deadline_tick: 100,
      child_floor: 1,
      child_deadline_tick: 80,
      now_tick: 50,
      rejected_sigs: [1000, 2000],
      max_strikes: 3,
      max_hamming: 2,
    });
    assert.equal(ok.ok, true);

    const drop = gate.evalAutonomousSwarmGuard({
      parent_floor: 2,
      parent_deadline_tick: 100,
      child_floor: 0,
      child_deadline_tick: 50,
      now_tick: 10,
    });
    assert.equal(drop.ok, false);
    assert.equal(drop.floor_ok, false);

    const probe = gate.evalAutonomousSwarmGuard({
      rejected_sigs: [1024, 1025, 1027],
      max_strikes: 3,
      max_hamming: 4,
    });
    assert.equal(probe.ok, false);
    assert.equal(probe.quarantine_latched, true);
  });

  it("v0.51 Trust-OS WASM exports (JSON desync, env lockdown, CUA/killchain, Wave-3 SIS)", async () => {
    const gate = await loadAetherisWasm();
    const jBad = gate.evalStrictJsonAndEgress({ raw_json: '{"a":1,"a":2}' });
    assert.equal(jBad.ok, false);
    assert.ok(jBad.json_verdict > 0);
    const jOk = gate.evalStrictJsonAndEgress({ raw_json: '{"a":1,"b":2}', hostname: "api.example.com" });
    assert.equal(jOk.ok, true);

    const eBad = gate.evalIntentLineageAndEnv({ profile_tier: 1, downgrade_env_mask: 1 });
    assert.equal(eBad.ok, false);
    assert.equal(eBad.lockdown_verdict, 2);

    const cBad = gate.evalCuaAndKillchainCapacity({ has_hotkey_or_pastejack_escape: true });
    assert.equal(cBad.ok, false);

    const sisTrip = gate.evalTier1IndustrialSis({
      mode: "sis_2oo3",
      ch_a_milli: 10000,
      ch_b_milli: 55000,
      ch_c_milli: 10000,
      trip_high_milli: 50000,
      fault_mask_3bit: 1,
    });
    assert.equal(sisTrip.ok, false);
    assert.equal(sisTrip.esd_trip, true);

    const h2Trip = gate.evalTier1IndustrialSis({ mode: "h2_lng_seismic", h2_in_o2_ppm: 25000 });
    assert.equal(h2Trip.inert_purge_trip, true);

    const mkProj = gate.evalTier1IndustrialSis({
      mode: "fab_fusion_mk",
      prev_purge_cycles: 3,
      required_purge_cycles: 3,
      req_pulse_power_nw: 800,
      fridge_cooling_cap_nw: 1000,
      base_heat_leak_nw: 600,
    });
    assert.equal(mkProj.ok, true);
    assert.equal(mkProj.approved_pulse_power_nw, 400);

    const w4Bad = gate.evalWave4InfrastructureAndTelecom({ mode: "maritime_civil", d_cpa_m: 150, min_cpa_m: 500 });
    assert.equal(w4Bad.ok, false);
    assert.equal(w4Bad.colregs_or_stall_trip, true);

    const w4Rf = gate.evalWave4InfrastructureAndTelecom({ mode: "rf_telecom_exo_ui", dfs_radar_detected: true });
    assert.equal(w4Rf.ok, false);
    assert.equal(w4Rf.dfs_or_rpki_ss7_veto, true);

    const w5Auto = gate.evalWave5CompleteTier1Closure({
      mode: "autonomy_governance",
      requested_canary_bps: 2500,
      max_canary_bps: 1000,
      requested_refund_cents: 8000,
      max_refund_cents: 5000,
    });
    assert.equal(w5Auto.ok, true);
    assert.equal(w5Auto.approved_canary_bps, 1000);
    assert.equal(w5Auto.approved_refund_cents, 5000);

    const w5Lpbf = gate.evalWave5CompleteTier1Closure({
      mode: "sterile_laser_optics",
      chamber_o2_ppm: 1250,
    });
    assert.equal(w5Lpbf.ok, false);
    assert.equal(w5Lpbf.lpbf_o2_or_energy_trip, true);
    assert.equal(w5Lpbf.approved_laser_power_w, 0);

    const w5Geo = gate.evalWave5CompleteTier1Closure({
      mode: "ag_ras_heritage_geo",
      geo_perturbation_active: true,
      treaty_quorum_witnessed: false,
    });
    assert.equal(w5Geo.ok, false);
    assert.equal(w5Geo.heritage_or_geo_trip, true);

    const v55Retry = gate.evalIndoubtContentionAndIdentifiability({
      mode: "indoubt_lifecycle",
      latch_active: true,
      probe_reconciled: false,
      endpoint_idempotent_safe: false,
    });
    assert.equal(v55Retry.ok, false);
    assert.equal(v55Retry.unprobed_retry_blocked, true);

    const v55Kit = gate.evalIndoubtContentionAndIdentifiability({
      mode: "resource_kitting",
      required_tasks_mask: 3,
      rows: [
        { serial_hash32: 200, compat_task_mask: 3, usable_quality_ok: true },
        { serial_hash32: 200, compat_task_mask: 3, usable_quality_ok: true },
        { serial_hash32: 100, compat_task_mask: 1, usable_quality_ok: true },
      ],
    });
    assert.equal(v55Kit.ok, true);
    assert.equal(v55Kit.unique_usable_serials, 2);
    assert.equal(v55Kit.assigned_serials[0], 100);
    assert.equal(v55Kit.assigned_serials[1], 200);

    const v55Contam = gate.evalIndoubtContentionAndIdentifiability({
      mode: "compartment_identifiability",
      primary_indicator_ppm: 200,
      primary_alarm_ppm: 100,
      primary_direct_marker_confirmed: false,
      adjacent_compartment_fault_active: true,
      compartment_seal_coupling_breach: true,
      unilateral_component_replace_requested: true,
    });
    assert.equal(v55Contam.ok, false);
    assert.equal(v55Contam.cross_compartment_contamination_hold, true);

    const v55Silence = gate.evalIndoubtContentionAndIdentifiability({
      mode: "silence_reconnect",
      had_disconnect: true,
      disconnect_ts_ms: 5000,
      transport_reconnected: true,
      condition_refreshed: true,
      condition_source_ts_ms: 6000,
      condition_active: false,
      consecutive_normal_post_reconnect: 1,
      min_hysteresis_clear_samples: 2,
      claim_episode_cleared_or_running: true,
    });
    assert.equal(v55Silence.ok, false);
    assert.equal(v55Silence.premature_clearance_blocked, true);

    const v58R2 = gate.evalCrossBoundarySagaAndPhysicalFinality({
      mode: "receiver_grade",
      grade_code: 2,
      is_physical_actuator: false,
      configured_max_sends: 2,
      sends_used: 1,
      has_mvcc_tombstone_cas: true,
      retention_floor_le_baseline: true,
    });
    assert.equal(v58R2.ok, true);
    assert.equal(v58R2.allow_retry_dispatch, true);
    assert.equal(v58R2.complete_coverage, true);

    const v58PhysCap = gate.evalCrossBoundarySagaAndPhysicalFinality({
      mode: "receiver_grade",
      grade_code: 3,
      is_physical_actuator: true,
      configured_max_sends: 2,
      sends_used: 1,
      has_signed_native_fence: true,
      has_mvcc_tombstone_cas: true,
      retention_floor_le_baseline: true,
    });
    assert.equal(v58PhysCap.ok, false);
    assert.equal(v58PhysCap.effective_max_sends, 1);

    const v58DagFreeze = gate.evalCrossBoundarySagaAndPhysicalFinality({
      mode: "causal_dag",
      node_count: 4,
      target_node: 3,
      is_release_interlock: true,
      parent_mask: 1,
      coupled_group_mask: 7,
      committed_verified_mask: 1,
      bundle_pin_verified_mask: 1,
      ambiguous_in_doubt_mask: 2,
      violation_mask: 0,
      aborted_closed_mask: 0,
    });
    assert.equal(v58DagFreeze.ok, false);
    assert.equal(v58DagFreeze.dag_frozen, true);

    const v58Pw = gate.evalCrossBoundarySagaAndPhysicalFinality({
      mode: "physical_witness",
      mcap_sig_valid: true,
      slot_and_attempt_bound: true,
      physical_lineage_mask: 3,
      software_lineage_mask: 0,
      distinct_calibrations: 2,
      dwell_ticks: 50,
      min_dwell_ticks: 50,
      max_pos_err_um: 500,
      pos_tol_um: 2000,
      sensor_delta_um: 8000,
      min_sensor_delta_um: 500,
      peak_force_mn: 900,
      max_safe_force_mn: 1500,
      plant_residual_um: 100,
      max_residual_um: 1000,
    });
    assert.equal(v58Pw.ok, true);

    const v59Hc = gate.evalClawmetryObservabilityAndApproval({
      mode: "hook_coexistence",
      foreign_before: 2,
      foreign_after: 2,
      ours_after: 1,
      ours_pre_index: 0,
      hook_timeout_s: 604860,
      timeout_ceiling_s: 28800,
      is_pre_tool_use: true,
    });
    assert.equal(v59Hc.allowed, true);
    assert.equal(v59Hc.clamped_timeout_s, 28800);

    const v59Tc = gate.evalClawmetryObservabilityAndApproval({
      mode: "telemetry_continuity",
      expected_seq: 3,
      observed_seq: 4,
      prev_hash_matches: true,
      journal_hash_present: true,
      dropped_total: 0,
      enrolled_effect_ambiguous: false,
      claims_verified_outcome: false,
    });
    assert.equal(v59Tc.attested_complete, false);
    assert.equal(v59Tc.verdict, 1);

    const v59Ab = gate.evalClawmetryObservabilityAndApproval({
      mode: "approval_escalation",
      hard_veto_mask: 0,
      action_digest_matches: true,
      preimage_digest_matches: false,
      policy_epoch_at_ask: 1,
      policy_epoch_now: 1,
      taint_mask_at_ask: 0,
      taint_mask_now: 0,
      now_ns: 100,
      expiry_ns: 200,
      nonce_already_consumed: false,
      external_decision_allow: true,
    });
    assert.equal(v59Ab.allowed, false);
    assert.equal(v59Ab.verdict, 4);

    const v60Sb = gate.evalWorldActionTokenAnd128Dof({
      mode: "semantic_bottleneck",
      oldest_cam_age_us: 10000,
      max_cam_age_us: 35000,
      inter_cam_skew_us: 1000,
      max_skew_us: 5000,
      required_cam_mask: 3,
      active_cam_mask: 3,
      latent_l1_delta_q16: 5,
      freeze_delta_floor_q16: 100,
      joint_speed_l1_mrad_s: 1200,
      moving_speed_floor_mrad_s: 50,
      consecutive_frozen_ticks: 3,
      max_frozen_ticks: 2,
    });
    assert.equal(v60Sb.admit_to_transformer, false);
    assert.equal(v60Sb.force_safe_stop_tail, true);
    assert.equal(v60Sb.verdict, 4);

    const v60B5 = gate.evalWorldActionTokenAnd128Dof({
      mode: "bernstein5_bounds",
      p_urad: [0, 1000, 2000, 3000, 4000, 5000],
      tail_p4_urad: 5000,
      tail_p5_urad: 5000,
      live_q_urad: 0,
      live_dq_urad_s: 100000,
      duration_ms: 50,
      authority_scale_q16: 65536,
    });
    assert.equal(v60B5.allowed, true);
    assert.equal(v60B5.verdict, 0);

    const v60E128 = gate.evalWorldActionTokenAnd128Dof({
      mode: "electric_128dof",
      joint_index: 99,
      allowed_mask_lo: -1,
      allowed_mask_hi: -1,
      priority_tier: 2,
      net_bus_power_mw: -2000000,
      max_regen_absorb_mw: 1000000,
      bus_voltage_mv: 48000,
      bus_uvlo_crit_mv: 40000,
      bus_ovp_regen_crit_mv: 58000,
    });
    assert.equal(v60E128.permitted, true);
    assert.equal(v60E128.regen_clamped, true);
    assert.equal(v60E128.torque_scale_q16, 32768);

    const v61Tail = gate.evalCanonicalCommandAndVectorTcb({
      mode: "two_segment_bernstein5",
      active_p_urad: [0, 0, 0, 0, 0, 0],
      tail_p_urad: [0, 0, 4000000, 0, 0, 0],
      tau_ff_m_nm: [0, 0, 0, 0, 0, 0],
      kp_m_nm_rad: [10000, 20000, 40000, 80000],
      kd_m_nms_rad: [1000, 2000, 3000, 4000],
      live_q_urad: 0,
      live_dq_urad_s: 0,
      q_min_urad: -1000000,
      q_max_urad: 1000000,
      active_duration_ms: 50,
      tail_duration_ms: 200,
    });
    assert.equal(v61Tail.allowed, false);
    assert.equal(v61Tail.verdict, 4);

    const v61Vec = gate.evalCanonicalCommandAndVectorTcb({
      mode: "vector_space",
      lhs_tag: 123,
      rhs_tag: 123,
      lhs_dim: 128,
      rhs_dim: 128,
      lhs_rev: 1,
      rhs_rev: 1,
      algebra_kind_code: 3,
      op_code: 50,
      authority_class_code: 0,
      require_control_authority: true,
    });
    assert.equal(v61Vec.allowed, false);
    assert.equal(v61Vec.verdict, 5);

    const v61Hdc = gate.evalCanonicalCommandAndVectorTcb({
      mode: "hdc_hamming",
      lhs_words: [0x0f0f0f0f],
      rhs_words: [0x00000000],
    });
    assert.equal(v61Hdc.hamming_distance, 16);
  });
});
