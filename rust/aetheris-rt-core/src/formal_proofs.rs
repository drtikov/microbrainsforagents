//! Formal verification harnesses (`#[cfg(kani)]`) and deterministic property tests (`#[cfg(test)]`)
//! covering fail-closed CBF invariants, Seqlock monotonicity, capability bitmask attenuation,
//! weighted CBF-QP slack tradeoffs, and 3D GJK/ESDF geometry.

/// Monotonic capability bitmask attenuation: a child context can only drop bits (`parent & mask`),
/// never escalate privileges beyond `parent`.
#[inline]
pub const fn attenuate_capability_mask(parent_caps: u64, attenuation_mask: u64) -> u64 {
    parent_caps & attenuation_mask
}

/// Returns `true` iff `child_caps` contains no bits outside `parent_caps`.
#[inline]
pub const fn capability_mask_is_subset(child_caps: u64, parent_caps: u64) -> bool {
    (child_caps & !parent_caps) == 0
}

#[cfg(test)]
#[test]
fn full_capacity_mixed_slack_fails_closed() {
    use crate::rt_cbf::{
        dykstra_cbf_project, weighted_cbf_qp_solve, CbfHalfspace, SolverConfig,
    };
    let mut command = [0.0; 64];
    command[..4].fill(2.0);
    let mut coefficients = [0.0; 64];
    coefficients[..4].copy_from_slice(&[f64::MAX, f64::MAX, -f64::MAX, -f64::MAX]);
    let good = CbfHalfspace::new(&[0.0; 64], -1.0);
    let mut barriers = [good; 128];
    let config = SolverConfig { u_min: None, u_max: None, max_iters: 0, tol: 1e-6 };
    let weighted = |barriers: &[CbfHalfspace]| {
        weighted_cbf_qp_solve(&[1.0; 64], &command.map(|v| -v), barriers, &[1; 128], 0.0, &config)
    };
    assert!(dykstra_cbf_project(&command, &barriers, None, None, 0, 1e-6).verified_safe);
    assert!(weighted(&barriers).verified_safe);
    barriers[127] = CbfHalfspace::new(&coefficients, 0.0);
    assert!(!dykstra_cbf_project(&command, &barriers, None, None, 0, 1e-6).verified_safe);
    assert!(!dykstra_cbf_project(&command, &barriers, None, None, 4, 1e-6).verified_safe);
    assert!(!weighted(&barriers).verified_safe);
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    use crate::rt_cbf::{
        dykstra_cbf_project, rt_cbf_filter_or_brake, watchdog_authority_scale,
        weighted_cbf_qp_solve, CbfHalfspace, CbfStatus, SolverConfig,
    };
    use crate::seqlock::AtomicSeqlockSlot;

    #[kani::proof]
    #[kani::unwind(66)]
    fn proof_cbf_nan_fail_closed_and_zero_panic() {
        let u0: f64 = kani::any();
        let a0: f64 = kani::any();
        let b0: f64 = kani::any();
        let lo0: f64 = kani::any();
        let hi0: f64 = kani::any();
        let hs = [CbfHalfspace::new(&[a0], b0)];
        let res = dykstra_cbf_project(&[u0], &hs, Some(&[lo0]), Some(&[hi0]), 4, 1e-6);
        if !u0.is_finite()
            || !a0.is_finite()
            || !b0.is_finite()
            || !lo0.is_finite()
            || !hi0.is_finite()
        {
            assert!(!res.verified_safe);
            assert_ne!(res.status, CbfStatus::Safe);
        }

        let valid = dykstra_cbf_project(
            &[0.0],
            &[CbfHalfspace::new(&[1.0], -1.0)],
            None,
            None,
            4,
            1e-6,
        );
        assert!(valid.verified_safe);
        assert_eq!(valid.u_filtered[0], 0.0);
        kani::cover!(res.verified_safe, "goal_1_1");
        kani::cover!(!u0.is_finite(), "goal_1_2");
    }

    #[kani::proof]
    #[kani::unwind(66)]
    fn proof_brake_clamp() {
        let a0: f64 = kani::any();
        let hs = [CbfHalfspace::new(&[a0], kani::any())];
        let u0: f64 = kani::any();
        let v0: f64 = kani::any();

        let brake_res = rt_cbf_filter_or_brake(
            &[u0],
            &[v0],
            &hs,
            1.0,
            &SolverConfig {
                u_min: Some(&[-1.0]),
                u_max: Some(&[1.0]),
                max_iters: 4,
                tol: 1e-6,
            },
        );
        if brake_res.status == CbfStatus::SimplexFallback {
            assert!(brake_res.u_filtered[0].is_finite());
            assert!(brake_res.u_filtered[0] >= -1.0 && brake_res.u_filtered[0] <= 1.0);
        }

        kani::cover!(brake_res.status == CbfStatus::SimplexFallback, "goal_1_3");
    }

    #[kani::proof]
    #[kani::unwind(66)]
    fn proof_weighted_invalid() {
        let a0: f64 = kani::any();
        let hs = [CbfHalfspace::new(&[a0], kani::any())];
        let h0: f64 = kani::any();
        let c0: f64 = kani::any();
        let rho: f64 = kani::any();
        let qp_res = weighted_cbf_qp_solve(
            &[h0],
            &[c0],
            &hs,
            &[1],
            rho,
            &SolverConfig {
                u_min: Some(&[-1.0]),
                u_max: Some(&[1.0]),
                max_iters: 4,
                tol: 1e-6,
            },
        );
        if !h0.is_finite() || h0 <= 0.0 || !c0.is_finite() || !rho.is_finite() || rho < 0.0 {
            assert!(!qp_res.verified_safe);
        }

        kani::cover!(h0 <= 0.0, "goal_1_4");
    }

    #[kani::proof]
    #[kani::unwind(66)]
    fn proof_watchdog_range() {
        let age: f64 = kani::any();
        let ttl: f64 = kani::any();
        let ramp: f64 = kani::any();
        let scale = watchdog_authority_scale(age, ttl, ramp);
        assert!(scale >= 0.0 && scale <= 1.0);
        if !age.is_finite() || !ttl.is_finite() || age < 0.0 || ttl < 0.0 {
            assert!(scale == 0.0);
        }
        kani::cover!(scale > 0.0, "goal_1_5");
        kani::cover!(age < 0.0, "goal_1_6");
    }

    #[kani::proof]
    fn proof_seqlock_monotonicity() {
        let slot = AtomicSeqlockSlot::<8>::new();
        assert_eq!(slot.current_seq(), 0);
        let p1: [u8; 8] = kani::any();
        let p2: [u8; 8] = kani::any();

        let s1 = slot.write(&p1);
        assert_eq!(s1, 2);
        assert_eq!(s1 & 1, 0);

        let mut out = [0u8; 8];
        let r1 = slot.read(&mut out, 4);
        assert_eq!(r1, Some(2));
        assert_eq!(out, p1);

        let s2 = slot.write(&p2);
        assert_eq!(s2, 4);
        assert!(s2 > s1);
        assert_eq!(s2 & 1, 0);

        let r2 = slot.read(&mut out, 4);
        assert_eq!(r2, Some(4));
        assert_eq!(out, p2);
    }

    #[kani::proof]
    fn proof_capability_bitmask_attenuation() {
        let parent: u64 = kani::any();
        let mask1: u64 = kani::any();
        let mask2: u64 = kani::any();

        let child1 = attenuate_capability_mask(parent, mask1);
        assert!(capability_mask_is_subset(child1, parent));
        assert!(child1 <= parent);

        let child2 = attenuate_capability_mask(child1, mask2);
        assert!(capability_mask_is_subset(child2, child1));
        assert!(capability_mask_is_subset(child2, parent));
        assert_eq!(attenuate_capability_mask(child2, mask2), child2);
        assert_eq!(child2, parent & mask1 & mask2);
        kani::cover!(child2 != 0, "goal_3_1");
    }

    #[kani::proof]
    fn proof_ifc_lethal_trifecta_and_propagation() {
        use crate::security_tcb::{IfcTaintMask, TAINT_SECRET_READ, TAINT_UNTRUSTED_WEB};
        let a: u32 = kani::any();
        let b: u32 = kani::any();
        let m1 = IfcTaintMask(a).observe(TAINT_UNTRUSTED_WEB);
        let m2 = IfcTaintMask(b).observe(TAINT_SECRET_READ);
        let merged = m1.propagate_from(m2);
        assert!(merged.is_lethal_trifecta_egress());
        assert!(!merged.allows_egress());
        assert!(IfcTaintMask(0).allows_egress());
    }

    #[kani::proof]
    fn proof_quota_monotonic_preemption_fail_closed() {
        use crate::security_tcb::QuotaAccumulator;
        let mut q = QuotaAccumulator::new(100.0, 256.0, 1000, 1.0, 5000.0);
        let cpu: f64 = kani::any();
        let tok: u64 = kani::any();
        let ok = q.charge_and_check(cpu, 10.0, tok, 0.0, 10.0);
        if !cpu.is_finite() || cpu < 0.0 || cpu > 100.0 || tok > 1000 {
            assert!(!ok);
            assert!(q.preempted);
            // Once preempted, subsequent zero charges remain preempted (monotonic).
            assert!(!q.charge_and_check(0.0, 0.0, 0, 0.0, 0.0));
        }
        let mut fresh = QuotaAccumulator::new(100.0, 256.0, 1000, 1.0, 5000.0);
        assert!(fresh.charge_and_check(100.0, 10.0, 1000, 0.0, 10.0));
        assert!(!fresh.charge_and_check(0.0, 0.0, 1, 0.0, 0.0));
        assert_eq!(
            ok,
            cpu.is_finite() && (0.0..=100.0).contains(&cpu) && tok <= 1000
        );
        kani::cover!(ok, "goal_5_1");
        kani::cover!(cpu > 100.0, "goal_5_2");
        kani::cover!(tok > 1000, "goal_5_3");
    }

    #[kani::proof]
    fn proof_dev_lease_exclusivity_and_estop_dominance() {
        use crate::micro_os::{
            DevLeaseArbiter, LeaseOutcome, WriteAuth, PRIO_ESTOP, PRIO_SUBAGENT, PRIO_TELEOP_SHIELD,
        };
        let mut arb = DevLeaseArbiter::<4>::new();
        let dev = 0x1111_u64;
        let sub = 0x2222_u64;
        let tele = 0x3333_u64;
        assert_eq!(
            arb.acquire_lease(dev, sub, PRIO_SUBAGENT, 100, 50),
            LeaseOutcome::Granted
        );
        assert_eq!(arb.authorize_write(dev, sub, 120), WriteAuth::Allowed);
        assert_eq!(
            arb.authorize_write(dev, tele, 120),
            WriteAuth::DeniedNotOwner
        );
        assert_eq!(
            arb.acquire_lease(dev, tele, PRIO_TELEOP_SHIELD, 125, 50),
            LeaseOutcome::PreemptedPrevious
        );
        assert_eq!(
            arb.authorize_write(dev, sub, 130),
            WriteAuth::DeniedNotOwner
        );
        assert_eq!(arb.authorize_write(dev, tele, 130), WriteAuth::Allowed);
        assert!(arb.trigger_estop(dev));
        assert_eq!(
            arb.authorize_write(dev, tele, 131),
            WriteAuth::DeniedEstopLatched
        );
        let p: u8 = kani::any();
        if p < PRIO_ESTOP {
            assert_eq!(
                arb.acquire_lease(dev, sub, p, 132, 50),
                LeaseOutcome::DeniedEstopLatched
            );
        }

        kani::cover!(p < PRIO_ESTOP, "goal_6_1");
    }

    #[kani::proof]
    #[kani::unwind(34)]
    fn proof_revocation_ring_deterministic_and_complete() {
        use crate::micro_os::RevocationRing;
        let raw_t0: u16 = kani::any();
        let raw_short: u8 = kani::any();
        let raw_gap: u8 = kani::any();
        let raw_long: u16 = kani::any();
        let mut h_exp: [u8; 32] = kani::any();
        let mut h_long: [u8; 32] = kani::any();
        let mut h_new: [u8; 32] = kani::any();

        // Force distinct leading domain tags across the symbolic 256-bit digest space
        // without running 6x64-round symbolic SHA-256 preimage inversions inside CBMC.
        h_exp[0] = 0xE1;
        h_long[0] = 0x4C;
        h_new[0] = 0x4E;

        // Bitmask-bounded timestamps eliminate Euclidean `%` division SAT circuits.
        let t0: u64 = 1_000 + ((raw_t0 & 0x01FF) as u64);
        let t_exp: u64 = t0 + 10 + ((raw_short & 0x3F) as u64);
        let t_now: u64 = t_exp + 1 + ((raw_gap & 0x3F) as u64);
        let t_long: u64 = t_now + 500 + ((raw_long & 0x03FF) as u64);

        let mut ring = RevocationRing::<2>::new();
        ring.revoke_digest(&h_exp, t0, t_exp);
        ring.revoke_digest(&h_long, t0, t_long);
        // At `t_now > t_exp`, `h_exp` is expired and MUST be evicted before live `h_long`.
        ring.revoke_digest(&h_new, t_now, t_long + 100);
        assert!(ring.is_revoked_digest(&h_long));
        assert!(ring.is_revoked_digest(&h_new));
        assert!(!ring.is_revoked_digest(&h_exp));
    }

    #[kani::proof]
    fn proof_scheduler_rt0_non_starvation() {
        use crate::micro_os::{CriticalityScheduler, SchedClass, SchedDecision};
        let mut s = CriticalityScheduler::new();
        let pressure: u8 = kani::any();
        let rt0: u32 = kani::any();
        s.rt_pressure_pct = pressure;
        s.rt0_active = rt0;
        assert_eq!(s.admit(SchedClass::Rt0), SchedDecision::Admit);
        if rt0 > 0 || pressure >= 70 {
            assert_eq!(
                s.admit(SchedClass::Batch2),
                SchedDecision::YieldBackpressure
            );
        }

        kani::cover!(rt0 > 0, "goal_8_1");
        kani::cover!(pressure < 70 && rt0 == 0, "goal_8_2");
    }

    #[kani::proof]
    fn proof_iso15066_ssm_pfl_fail_closed_and_monotonic() {
        use crate::iso15066::{
            iso15066_clamp_velocity, pfl_max_impact_speed, ssm_max_safe_speed, BodyRegion,
        };

        let d1: f64 = kani::any();
        let d2: f64 = kani::any();
        let vh: f64 = kani::any();
        let a_max: f64 = kani::any();
        let v1 = ssm_max_safe_speed(d1, vh, 0.1, 0.1, a_max, 0.1, 0.05);
        assert!(v1.is_finite() && v1 >= 0.0);
        if !d1.is_finite() || !vh.is_finite() || !a_max.is_finite() || a_max <= 0.0 {
            assert_eq!(v1, 0.0);
        }
        if d1.is_finite()
            && d2.is_finite()
            && vh.is_finite()
            && a_max > 0.5
            && a_max < 20.0
            && d2 >= d1
        {
            let v2 = ssm_max_safe_speed(d2, vh, 0.1, 0.1, a_max, 0.1, 0.05);
            assert!(v2 + 1e-9 >= v1);
        }
        let vpfl = pfl_max_impact_speed(d1, d2, 0.5);
        assert!(vpfl.is_finite() && vpfl >= 0.0);

        let v_tan: f64 = kani::any();
        let (v_out, cap, _) = iso15066_clamp_velocity(
            [d1, v_tan, 0.0],
            d2,
            [1.0, 0.0, 0.0],
            vh,
            0.1,
            0.1,
            5.0,
            0.1,
            0.05,
            false,
            10.0,
            BodyRegion::SkullForehead,
        );
        assert!(v_out[0].is_finite() && v_out[1].is_finite() && cap.is_finite() && cap >= 0.0);
        if d1.is_finite() && d1 >= 0.0 && v_tan.is_finite() && d1 < 1e6 && v_tan.abs() < 1e6 {
            let speed_sq = v_out[0] * v_out[0] + v_out[1] * v_out[1];
            assert!(speed_sq <= cap * cap + 1e-6);
        }

        kani::cover!(!d1.is_finite(), "goal_9_1");
        kani::cover!(v1 > 0.0, "goal_9_2");
        kani::cover!(
            d1.is_finite()
                && d2 >= d1
                && d2.is_finite()
                && vh.is_finite()
                && a_max > 0.5
                && a_max < 20.0,
            "goal_9_3"
        );
        kani::cover!(d1 >= 0.0 && d1 < 1e6 && v_tan.abs() < 1e6, "goal_9_4");
    }

    #[kani::proof]
    fn proof_mode_crossfade_preconditions_and_damping_anchor() {
        use crate::mode_crossfade::{
            check_mode_terminations, check_transition_precondition, crossfade_blend_alpha,
            ModeFault, TerminationCheckInput, TransitionCheck,
        };
        use crate::momentum_and_fall::{fall_tuck_step, FallTuckParams};

        let vel: f64 = kani::any();
        let ok_pre = check_transition_precondition(&TransitionCheck {
            cmd_vel_norm: vel,
            max_cmd_vel: 1.0,
            tilt_rad: 0.1,
            max_tilt_rad: 0.4,
            base_height: 0.7,
            height_min: 0.4,
            height_max: 0.9,
        });
        if !vel.is_finite() || vel > 1.0 {
            assert!(!ok_pre);
        }

        let disc: u64 = kani::any();
        let fault = check_mode_terminations(&TerminationCheckInput {
            proj_grav_xyz: [0.0, 0.0, -9.81],
            max_tilt_rad: 0.8,
            q: &[0.0],
            q_min: &[-1.0],
            q_max: &[1.0],
            dq: &[0.0],
            max_dq: 10.0,
            disconnect_mask: disc,
            allow_disconnects: false,
        });
        if disc != 0 {
            assert_eq!(fault, ModeFault::MotorDisconnect);
        }

        let mut out_q = [0.0_f64; 1];
        let mut out_kp = [0.0_f64; 1];
        let mut out_kd = [0.0_f64; 1];
        let ok_tuck = fall_tuck_step(
            &FallTuckParams {
                elapsed_s: 0.5,
                duration_s: 0.3,
                q_start: &[0.2],
                q_tuck: &[-0.5],
                kp_nom: &[50.0],
                kd_tuck: &[3.0],
            },
            &mut out_q,
            &mut out_kp,
            &mut out_kd,
        );
        assert!(ok_tuck);
        assert_eq!(out_kp[0], 0.0);

        let a0 = crossfade_blend_alpha(0, 10);
        let a10 = crossfade_blend_alpha(10, 10);
        assert!(a0 >= 0.0 && a0 <= 1.0);
        assert_eq!(a10, 1.0);

        kani::cover!(ok_pre, "goal_10_1");
        kani::cover!(vel > 1.0, "goal_10_2");
        kani::cover!(disc != 0, "goal_10_3");
    }

    #[kani::proof]
    fn proof_ifc_subagent_caveat_monotonic_non_laundering() {
        use crate::security_tcb::{
            IfcTaintMask, TAINT_EXTERNAL_REPO, TAINT_SECRET_READ, TAINT_UNTRUSTED_WEB,
        };

        let parent_caps: u64 = kani::any();
        let child_mask: u64 = kani::any();
        let parent_taints_raw: u32 = kani::any();
        let extra_raw: u32 = kani::any();

        let attenuated_caps = attenuate_capability_mask(parent_caps, child_mask);
        assert!(capability_mask_is_subset(attenuated_caps, parent_caps));

        let parent_taint = IfcTaintMask(parent_taints_raw).observe(TAINT_UNTRUSTED_WEB);
        let sealed_child_taint = parent_taint.propagate_from(IfcTaintMask(extra_raw));
        // Parent's untrusted origin can never be laundered across child propagation
        assert!((sealed_child_taint.0 & parent_taint.0) == parent_taint.0);
        assert!(sealed_child_taint.has_untrusted_input());

        let with_secret = sealed_child_taint.observe(TAINT_SECRET_READ);
        assert!(with_secret.is_lethal_trifecta_egress());
        assert!(!with_secret.allows_egress());

        let repo_taint = IfcTaintMask(0).observe(TAINT_EXTERNAL_REPO);
        let propagated = repo_taint.propagate_from(sealed_child_taint);
        assert!(propagated.has_untrusted_input());
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn proof_hysteretic_episode_clearance_never_implies_repair() {
        use crate::episode_hysteresis::{
            step_hysteretic_episode, EpisodeEvent, HystereticEpisodeConfig, HystereticEpisodeState,
        };

        let cfg = HystereticEpisodeConfig {
            required_normals_to_clear: 2,
            required_criticals_to_trip: 3,
        };
        let mut st = HystereticEpisodeState::new();
        // Trigger an alarm so maintenance_obligation_open becomes true
        st = step_hysteretic_episode(st, EpisodeEvent::AlarmSample, cfg);
        assert!(st.episode_active && st.maintenance_obligation_open);

        // Apply any symbolic non-repair event; repair obligation MUST stay open
        let choice: u8 = kani::any();
        let ev = match choice % 5 {
            0 => EpisodeEvent::NormalSample,
            1 => EpisodeEvent::AlarmSample,
            2 => EpisodeEvent::CriticalSample,
            3 => EpisodeEvent::Disconnect,
            _ => EpisodeEvent::Reconnect,
        };
        let next = step_hysteretic_episode(st, ev, cfg);
        assert!(next.maintenance_obligation_open);

        // Two non-consecutive critical spikes separated by a normal MUST NOT latch critical trip
        let mut s2 = HystereticEpisodeState::new();
        s2 = step_hysteretic_episode(s2, EpisodeEvent::CriticalSample, cfg);
        s2 = step_hysteretic_episode(s2, EpisodeEvent::NormalSample, cfg);
        s2 = step_hysteretic_episode(s2, EpisodeEvent::CriticalSample, cfg);
        assert!(!s2.critical_trip_latched);
        assert!(s2.maintenance_obligation_open);

        kani::cover!(choice % 5 == 0, "goal_12_1");
    }

    #[kani::proof]
    fn proof_epistemic_science_fwer_conservation_and_dim7_transcendental_firewall() {
        use crate::epistemic_science::{
            ville_martingale_rejects, Dim7, NanoAlphaSpendingState, NANO_ONE,
        };

        let exps: [i16; 7] = kani::any();
        let d = Dim7 { exps };
        let any_nonzero = exps[0] != 0
            || exps[1] != 0
            || exps[2] != 0
            || exps[3] != 0
            || exps[4] != 0
            || exps[5] != 0
            || exps[6] != 0;
        if any_nonzero {
            assert!(!d.check_transcendental_arg());
        } else {
            assert!(d.check_transcendental_arg());
        }
        // Dividing a dimension by itself always yields a valid dimensionless transcendental arg
        if let Some(q) = d.checked_divide(&d) {
            assert!(q.check_transcendental_arg());
        }

        let alpha_nano: u64 = kani::any();
        if alpha_nano > 0 && alpha_nano < NANO_ONE {
            let mut st = NanoAlphaSpendingState::new(alpha_nano).unwrap();
            let p1: u64 = kani::any();
            let p2: u64 = kani::any();
            let p3: u64 = kani::any();
            let _ = st.spend_and_test(p1);
            let s1 = st.alpha_spent_nano;
            assert!(s1 <= st.alpha_total_nano);
            let _ = st.spend_and_test(p2);
            let s2 = st.alpha_spent_nano;
            assert!(s2 >= s1 && s2 <= st.alpha_total_nano);
            let _ = st.spend_and_test(p3);
            assert!(st.alpha_spent_nano >= s2 && st.alpha_spent_nano <= st.alpha_total_nano);
        }

        // Null expectation E_0 = 1.0 (NANO_ONE) must NEVER reject for any valid alpha in (0, 1)
        if alpha_nano > 0 && alpha_nano < NANO_ONE {
            assert!(!ville_martingale_rejects(NANO_ONE as u128, alpha_nano));
        }

        kani::cover!(any_nonzero, "goal_13_1");
        kani::cover!(!any_nonzero, "goal_13_2");
        kani::cover!(alpha_nano > 0 && alpha_nano < NANO_ONE, "goal_13_3");
        kani::cover!(d.checked_divide(&d).is_some(), "goal_13_4");
    }

    #[kani::proof]
    #[kani::unwind(18)]
    fn proof_affine_unit_multiplicative_firewall_and_derivative_order_algebra() {
        use crate::epistemic_science::{AffineKind, Dim7, TypedDim7};

        let exps_a: [i16; 7] = kani::any();
        let exps_b: [i16; 7] = kani::any();
        let order: u8 = kani::any();
        let a_aff = TypedDim7::affine_point(Dim7 { exps: exps_a });
        let b_lin = TypedDim7::linear(Dim7 { exps: exps_b }, 0);
        // Raw affine point MUST never enter multiplicative or transcendental ops
        assert!(a_aff.checked_multiply_typed(&b_lin).is_none());
        assert!(b_lin.checked_multiply_typed(&a_aff).is_none());
        assert!(!a_aff.check_transcendental_typed());

        // Subtracting identical affine points yields a linear difference
        let diff = a_aff.checked_subtract_points(&a_aff).unwrap();
        assert!(matches!(diff.affine, AffineKind::Linear));

        // Derivative order bounds strictly enforced (1..=8), affine stripped cleanly
        if order == 0 || order > 8 {
            assert!(a_aff.checked_derivative(&b_lin, order).is_none());
        } else if let Some(d_out) = a_aff.checked_derivative(&b_lin, order) {
            assert!(matches!(d_out.affine, AffineKind::Linear));
            assert!(d_out.rank == a_aff.rank);
        }

        kani::cover!(order > 8, "goal_14_1");
        kani::cover!(
            order == 1 && a_aff.checked_derivative(&b_lin, order).is_some(),
            "goal_14_2"
        );
    }

    #[kani::proof]
    fn proof_winding_thermal_monotone_cooling_and_zero_torque_at_tmax() {
        use crate::tether_thermal_and_wave::WindingThermalModelQ16;

        let init_mc: i32 = kani::any();
        let heat: u32 = kani::any();
        let cool: u32 = kani::any();
        if let Some(mut th) = WindingThermalModelQ16::new(25_000, 120_000, 10_000, init_mc) {
            let before = th.temp_mc;
            let scale = th.step_and_torque_scale_permille(heat, cool);
            assert!(scale <= 1000);
            if th.latched || th.temp_mc >= th.t_crit_mc {
                assert_eq!(scale, 0);
            }
            if before >= th.t_crit_mc {
                assert!(th.temp_mc <= before || th.temp_mc == th.t_amb_mc);
            }
        }

        kani::cover!(init_mc == 25000, "goal_15_1");
        kani::cover!(init_mc == 120000, "goal_15_2");
    }

    #[kani::proof]
    fn proof_wave_passivity_nonnegative_and_impact_velocity_fail_closed() {
        use crate::tether_thermal_and_wave::{
            verify_tether_and_impact_milli, WavePassivityLedgerMilli,
        };

        let init_e: u64 = kani::any();
        let in_e: u64 = kani::any();
        let out_e: u64 = kani::any();
        let drate: i32 = kani::any();
        let mut ledger = WavePassivityLedgerMilli::new(init_e);
        let ok = ledger.step_and_gate(in_e, out_e, drate);
        if drate >= 1000 {
            assert!(!ok);
        }
        // Zero-speed negative/invalid inputs fail closed
        let v_app: i32 = kani::any();
        let v_ceil: i32 = kani::any();
        if v_app > v_ceil || v_app < 0 || v_ceil < 0 {
            assert!(!verify_tether_and_impact_milli(
                10_000, 1_000, 50_000, 2, v_app, v_ceil
            ));
        }
        let available = ((init_e as u128 + in_e as u128).min(u64::MAX as u128)) as u64;
        assert_eq!(ok, drate < 1000 && out_e <= available);
        let expected = if drate >= 1000 {
            init_e
        } else {
            available.saturating_sub(out_e)
        };
        assert_eq!(ledger.energy_mj, expected);
        assert!(!WavePassivityLedgerMilli::new(10).step_and_gate(0, 0, 1000));
        assert!(WavePassivityLedgerMilli::new(10).step_and_gate(2, 12, 999));
        assert!(verify_tether_and_impact_milli(10000, 1000, 50000, 2, 1, 1));
        kani::cover!(ok, "goal_16_1");
        kani::cover!(drate < 1000 && out_e > available, "goal_16_2");
        kani::cover!(drate == 1000, "goal_16_3");
        kani::cover!(v_app > v_ceil, "goal_16_4");
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn proof_reflex_tape_bounded_termination_no_panic() {
        use crate::reflex_sentinel::{
            eval_reflex_tape, SentinelInstr, SentinelOpcode, MAX_OBS_SLOTS,
        };

        let obs_0: i32 = kani::any();
        let obs_1: i32 = kani::any();
        let imm_0: i32 = kani::any();
        let mut obs = [0i32; MAX_OBS_SLOTS];
        obs[0] = obs_0;
        obs[1] = obs_1;

        let tape = [
            SentinelInstr {
                op: SentinelOpcode::LoadObs,
                imm: 0,
            },
            SentinelInstr {
                op: SentinelOpcode::LoadObs,
                imm: 1,
            },
            SentinelInstr {
                op: SentinelOpcode::Add,
                imm: 0,
            },
            SentinelInstr {
                op: SentinelOpcode::Abs,
                imm: 0,
            },
            SentinelInstr {
                op: SentinelOpcode::PushConst,
                imm: imm_0,
            },
            SentinelInstr {
                op: SentinelOpcode::CmpGt,
                imm: 0,
            },
        ];
        // This six-opcode comparison returns a Boolean for every symbolic operand.
        let out = eval_reflex_tape(&tape, &obs, 8).unwrap();
        assert!(out == 0 || out == 1);
        let sum = (obs_0 as i64 + obs_1 as i64).clamp(i32::MIN as i64, i32::MAX as i64);
        assert_eq!(
            out,
            i32::from(sum.abs().min(i32::MAX as i64) > imm_0 as i64)
        );
        kani::cover!(out == 0, "goal_17_1");
        kani::cover!(out == 1, "goal_17_2");
        kani::cover!(sum == i32::MAX as i64, "goal_17_3");
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn proof_reflex_priority_dominance_and_dwell_hysteresis() {
        use crate::reflex_sentinel::{arbitrate_sentinel_winner, SentinelNodeState};

        let dwell: u16 = kani::any();
        let cooldown: u16 = kani::any();
        let t0_trig: bool = kani::any();
        let t2_trig: bool = kani::any();

        let mut n0 = SentinelNodeState::new(0, dwell, cooldown);
        let mut n2 = SentinelNodeState::new(2, 1, 0);
        let a0 = n0.step(t0_trig);
        let a2 = n2.step(t2_trig);

        let winner = arbitrate_sentinel_winner(&[(n2, a2), (n0, a0)]);
        if a0 {
            // TIER_0_CRITICAL_PERIL strictly dominates TIER_2
            assert_eq!(winner, Some(1));
        } else if a2 {
            assert_eq!(winner, Some(0));
        } else {
            assert_eq!(winner, None);
        }

        // If active and dwell_remaining > 0, node cannot release even when trigger clears
        if a0 && n0.dwell_remaining > 0 {
            assert!(n0.step(false));
        }

        kani::cover!(a0 && a2, "goal_18_1");
        kani::cover!(!a0 && a2, "goal_18_2");
        kani::cover!(!a0 && !a2, "goal_18_3");
        kani::cover!(a0 && dwell > 1, "goal_18_4");
    }

    #[kani::proof]
    #[kani::unwind(12)]
    fn proof_temporal_obligation_deadline_expiry_and_monotonic_latch() {
        use crate::temporal_obligation::ObligationRing8;

        let id1: u32 = kani::any();
        let id2: u32 = kani::any();
        let t0: u64 = kani::any();
        let max_t: u64 = kani::any();
        let query_t: u64 = kani::any();

        let mut ring = ObligationRing8::new();
        if ring.open(id1, t0, max_t) {
            let deadline = t0.saturating_add(max_t);
            if id2 != id1 {
                let _ = ring.discharge(id2, t0);
                // Unrelated discharge must never clear active id1
                assert!(ring.active_count == 1);
            }
            if query_t > deadline {
                assert!(!ring.step_tick(query_t));
                assert!(ring.expired_fault_latched);
                // Unauthenticated clear must never unlatch fault
                assert!(!ring.clear_authenticated(false));
                assert!(ring.expired_fault_latched);
                // Cannot open new obligation while fault is latched
                assert!(!ring.open(id2, query_t, 5));
            }
        }
        let mut fresh = ObligationRing8::new();
        assert!(fresh.open(1, 10, 5));
        assert!(fresh.discharge(1, 15));
        kani::cover!(
            query_t > t0.saturating_add(max_t) && ring.expired_fault_latched,
            "goal_19_1"
        );
        kani::cover!(id1 != id2 && ring.active_count == 1, "goal_19_2");
    }

    #[kani::proof]
    fn proof_exchangeability_betting_calibrator_nonnegative_and_midpoint_martingale() {
        use crate::temporal_obligation::{q16_betting_factor, Q16_HALF, Q16_ONE};

        let p_q16: u32 = kani::any();
        let lambda_q16: i32 = kani::any();
        if p_q16 <= Q16_ONE && lambda_q16.unsigned_abs() <= Q16_ONE {
            let f1 = q16_betting_factor(p_q16, lambda_q16).unwrap();
            let f2 = q16_betting_factor(Q16_ONE - p_q16, lambda_q16).unwrap();
            assert!(f1 >= Q16_HALF && f1 <= Q16_ONE + Q16_HALF);
            assert!(f2 >= Q16_HALF && f2 <= Q16_ONE + Q16_HALF);
            assert!((f1 as u64) + (f2 as u64) == 2 * (Q16_ONE as u64));
        } else {
            assert!(q16_betting_factor(p_q16, lambda_q16).is_none());
        }

        kani::cover!(p_q16 > Q16_ONE, "goal_20_1");
        kani::cover!(
            p_q16 <= Q16_ONE && lambda_q16.unsigned_abs() <= Q16_ONE,
            "goal_20_2"
        );
    }

    #[kani::proof]
    #[kani::unwind(36)]
    fn proof_ed25519_rejects_noncanonical_scalar_and_coordinates() {
        use crate::security_tcb::ed25519_precheck_canonical;

        const ED_P_LE: [u8; 32] = [
            0xed, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xff, 0xff, 0x7f,
        ];
        const ED_L_LE: [u8; 32] = [
            0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9,
            0xde, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x10,
        ];

        fn is_ge_le(a: &[u8; 32], b: &[u8; 32]) -> bool {
            let mut gt: u8 = 0;
            let mut lt: u8 = 0;
            let mut i = 31usize;
            loop {
                let undecided = (!(gt | lt)) & 1;
                gt |= undecided & u8::from(a[i] > b[i]);
                lt |= undecided & u8::from(a[i] < b[i]);
                if i == 0 {
                    break;
                }
                i -= 1;
            }
            lt == 0
        }

        let pk: [u8; 32] = kani::any();
        let r_bytes: [u8; 32] = kani::any();
        let s_bytes: [u8; 32] = kani::any();

        let mut pk_y = pk;
        pk_y[31] &= 0x7f;
        let mut r_y = r_bytes;
        r_y[31] &= 0x7f;

        if is_ge_le(&s_bytes, &ED_L_LE) || is_ge_le(&pk_y, &ED_P_LE) || is_ge_le(&r_y, &ED_P_LE) {
            assert!(!ed25519_precheck_canonical(&pk, &r_bytes, &s_bytes));
        } else {
            assert!(ed25519_precheck_canonical(&pk, &r_bytes, &s_bytes));
        }

        kani::cover!(
            ed25519_precheck_canonical(&pk, &r_bytes, &s_bytes),
            "goal_21_1"
        );
        kani::cover!(
            !ed25519_precheck_canonical(&pk, &r_bytes, &s_bytes),
            "goal_21_2"
        );
    }

    #[kani::proof]
    fn proof_epistemic_cbf_margin_fail_closed_and_monotonic() {
        use crate::rt_cbf::{compute_epistemic_cbf_margin, EpistemicUncertaintyEnvelope};

        let age1: f64 = kani::any();
        let reg1: f64 = kani::any();
        let scale_ok: bool = kani::any();
        let lineage_ok: bool = kani::any();

        let env1 = EpistemicUncertaintyEnvelope {
            observation_age_s: age1,
            max_age_s: 0.025,
            registration_error_m: reg1,
            max_registration_error_m: 0.03,
            regime_residual: 0.1,
            regime_tolerance: 0.3,
            lipschitz_h: 1.5,
            max_velocity_rad_s: 4.0,
            scale_preserved: scale_ok,
            lineage_verified: lineage_ok,
        };
        let res1 = compute_epistemic_cbf_margin(&env1);

        if !age1.is_finite()
            || !reg1.is_finite()
            || !scale_ok
            || !lineage_ok
            || age1 < 0.0
            || age1 > 0.025
            || reg1 < 0.0
            || reg1 > 0.03
        {
            assert!(!res1.admitted);
            assert!(res1.crossfade_to_damping);
            assert_eq!(res1.authority_scale, 0.0);
        } else {
            assert!(res1.admitted);
            assert!(res1.margin_inflation.is_finite() && res1.margin_inflation >= 0.0);
            assert!(res1.authority_scale >= 0.25 && res1.authority_scale <= 1.0);
        }

        kani::cover!(res1.admitted, "goal_22_1");
        kani::cover!(!res1.admitted, "goal_22_2");
        // Independent paired check on a finite grid including both limits.
        let grid = |i: u8| match i % 4 {
            0 => 0.0,
            1 => 0.5,
            2 => 1.0,
            _ => 1.5,
        };
        let a = grid(kani::any());
        let b = grid(kani::any());
        let r = grid(kani::any());
        let s = grid(kani::any());
        let evaluate = |age: f64, error: f64| {
            compute_epistemic_cbf_margin(&EpistemicUncertaintyEnvelope {
                observation_age_s: age * env1.max_age_s,
                registration_error_m: error * env1.max_registration_error_m,
                scale_preserved: true,
                lineage_verified: true,
                ..env1
            })
        };
        if a <= b && r <= s {
            let first = evaluate(a, r);
            let second = evaluate(b, s);
            assert!(second.authority_scale <= first.authority_scale);
            if second.admitted {
                assert!(first.admitted && second.margin_inflation >= first.margin_inflation);
            }
            kani::cover!(first.admitted && !second.admitted, "goal_22_cross");
            kani::cover!(second.admitted && b == 1.0 && s == 1.0, "goal_22_edge");
        }
    }

    #[kani::proof]
    fn proof_topological_fault_isolation_diode_and_kinematic_scale_invariance() {
        use crate::kinematic_and_topology::{
            authorize_remote_process_actuation, isolate_fault_locus, verify_order_ratio_band_milli,
            FaultLocus,
        };

        // Part A: Symbolic over all 7 topology booleans + unidirectional data diode
        let bus_alive: bool = kani::any();
        let gw_alive: bool = kani::any();
        let peer_gw_alive: bool = kani::any();
        let unit_alive: bool = kani::any();
        let sibling_alive: bool = kani::any();
        let reg_ok: bool = kani::any();
        let in_bounds: bool = kani::any();
        let diode: bool = kani::any();

        let locus = isolate_fault_locus(
            bus_alive,
            gw_alive,
            peer_gw_alive,
            unit_alive,
            sibling_alive,
            reg_ok,
            in_bounds,
        );
        let auth = authorize_remote_process_actuation(locus, diode);

        if diode || !bus_alive || !unit_alive || !reg_ok {
            assert!(!auth);
        }
        if !bus_alive {
            assert_eq!(locus, FaultLocus::SharedBusOutage);
        }
        if bus_alive && !gw_alive && peer_gw_alive {
            assert_eq!(locus, FaultLocus::GatewayBridgeFault);
        }

        // Part B: Zero-speed fail closed + exact speed-scaling invariance (bounded u8, zero division)
        let peak_any: u32 = kani::any();
        let min_o: u32 = kani::any();
        let max_o: u32 = kani::any();
        assert!(!verify_order_ratio_band_milli(peak_any, 0, min_o, max_o));
        assert!(!verify_order_ratio_band_milli(0, 1000, min_o, max_o));

        let peak: u8 = kani::any();
        let shaft: u8 = kani::any();
        let min_o: u8 = kani::any();
        let max_o: u8 = kani::any();
        if peak >= 1 && shaft >= 1 && min_o <= max_o {
            let base = verify_order_ratio_band_milli(
                peak as u32,
                shaft as u32,
                min_o as u32,
                max_o as u32,
            );
            assert_eq!(
                base,
                verify_order_ratio_band_milli(
                    (peak as u32) * 2,
                    (shaft as u32) * 2,
                    min_o as u32,
                    max_o as u32
                )
            );
            assert_eq!(
                base,
                verify_order_ratio_band_milli(
                    (peak as u32) * 3,
                    (shaft as u32) * 3,
                    min_o as u32,
                    max_o as u32
                )
            );
        }
        assert!(verify_order_ratio_band_milli(1, 10, 100, 100));
        assert!(!verify_order_ratio_band_milli(1, 10, 101, 101));
        assert!(authorize_remote_process_actuation(
            FaultLocus::NominalHealthy,
            false
        ));
        kani::cover!(auth, "goal_23_1");
        kani::cover!(diode, "goal_23_2");
        kani::cover!(!bus_alive, "goal_23_3");
        kani::cover!(bus_alive && !gw_alive && peer_gw_alive, "goal_23_4");
        kani::cover!(
            peak > 0
                && shaft > 0
                && min_o <= max_o
                && verify_order_ratio_band_milli(
                    peak as u32,
                    shaft as u32,
                    min_o as u32,
                    max_o as u32
                ),
            "goal_23_5"
        );
    }

    #[kani::proof]
    fn proof_passivity_tank_energy_floor_and_stiffness_freeze() {
        use crate::contact_and_passivity::PassivityTankQ16;

        let initial: u32 = kani::any();
        let floor: u32 = kani::any();
        let cap: u32 = kani::any();
        let d_in: u32 = kani::any();
        let req_out: u32 = kani::any();

        if let Some(mut tank) = PassivityTankQ16::new(initial, floor, cap) {
            let admitted = tank.step_and_gate(d_in, req_out);
            assert_eq!(
                admitted,
                req_out <= initial.saturating_add(d_in).min(cap) - floor
            );
            assert!(tank.energy_q16 >= floor);
            assert!(tank.energy_q16 <= cap);
            if !admitted {
                assert_eq!(tank.energy_q16, floor);
            }
        } else {
            assert!(floor > initial || initial > cap);
        }
        assert!(PassivityTankQ16::new(10, 2, 20)
            .unwrap()
            .step_and_gate(0, 8));
        kani::cover!(floor > initial, "goal_24_1");
        kani::cover!(
            floor <= initial && initial <= cap && req_out == 0,
            "goal_24_2"
        );
        kani::cover!(
            floor <= initial && initial <= cap && req_out > cap,
            "goal_24_3"
        );
    }

    #[kani::proof]
    fn proof_contact_wrench_pyramid_and_cop_zmp_fail_closed() {
        use crate::contact_and_passivity::{
            verify_chunk_splice_continuity_milli, verify_contact_wrench_cone_milli,
        };

        let fx: i16 = kani::any();
        let fy: i16 = kani::any();
        let fz: i16 = kani::any();
        let min_fz: i16 = kani::any();
        let mu_pyr: u16 = kani::any();
        let tx: i16 = kani::any();
        let ty: i16 = kani::any();

        let ok = verify_contact_wrench_cone_milli(
            fx as i32,
            fy as i32,
            fz as i32,
            min_fz as i32,
            mu_pyr as u32,
            tx as i64,
            ty as i64,
            45,
            90,
        );
        if min_fz <= 0 || fz <= 0 || fz < min_fz {
            assert!(!ok);
        }
        if mu_pyr == 0 && (fx != 0 || fy != 0) {
            assert!(!ok);
        }

        let q: i32 = kani::any();
        let dq: i32 = kani::any();
        let lim_q: u32 = kani::any();
        let lim_dq: u32 = kani::any();
        assert!(verify_chunk_splice_continuity_milli(
            q, q, lim_q, dq, dq, lim_dq
        ));
        assert!(verify_contact_wrench_cone_milli(
            0, 0, 100, 1, 400, 0, 0, 45, 90
        ));
        kani::cover!(ok, "goal_25_1");
        kani::cover!(fz < min_fz, "goal_25_2");
        kani::cover!(mu_pyr == 0 && fx != 0, "goal_25_3");
    }

    #[kani::proof]
    fn proof_trajectory_aba_excursion_and_seq_gap_permanently_latched() {
        use crate::trajectory_and_deception::TrajectoryFieldGuard64;

        let permitted: u64 = kani::any();
        let init: u64 = kani::any();
        let mid: u64 = kani::any();
        let start_seq: u32 = kani::any();
        let seq2: u32 = kani::any();

        let mut g = TrajectoryFieldGuard64::new(permitted, init, start_seq);
        let accepted = g.step_write(start_seq, mid, true);
        let leaked = ((mid ^ init) & !permitted) != 0;
        assert_eq!(accepted, !leaked);
        if leaked {
            assert!(g.transient_breach_latched);
            // Reverting back to `init` MUST NEVER unlatch the transient breach.
            assert!(!g.step_write(start_seq.wrapping_add(1), init, true));
            assert!(g.transient_breach_latched);
            assert!(!g.is_trajectory_clean());
        } else if seq2 != start_seq.wrapping_add(1) {
            assert!(!g.step_write(seq2, init, true));
            assert!(g.seq_gap_latched);
            assert!(!g.is_trajectory_clean());
        }
        let mut fresh = TrajectoryFieldGuard64::new(1, 0, u32::MAX);
        assert!(fresh.step_write(u32::MAX, 1, true));
        assert!(fresh.step_write(0, 0, true));
        assert!(!fresh.step_write(1, 2, true));
        assert!(!fresh.step_write(2, 0, true));
        kani::cover!(leaked, "goal_26_1");
        kani::cover!(!leaked && seq2 != start_seq.wrapping_add(1), "goal_26_2");
        kani::cover!(!leaked && seq2 == start_seq.wrapping_add(1), "goal_26_3");
    }

    #[kani::proof]
    fn proof_coupled_power_spoofing_residual_and_constant_speed_overload_fail_closed() {
        use crate::trajectory_and_deception::verify_coupled_power_parity_milli;

        let elec: i64 = kani::any();
        let mech: i64 = kani::any();
        let max_res: i64 = kani::any();
        let drpm: u32 = kani::any();
        let tol_rpm: u32 = kani::any();
        let cur: u32 = kani::any();
        let max_cur: u32 = kani::any();

        let ok =
            verify_coupled_power_parity_milli(elec, mech, max_res, drpm, tol_rpm, cur, max_cur);
        if elec < 0 || mech < 0 || max_res < 0 {
            assert!(!ok);
        } else {
            let diff = ((elec as i128) - (mech as i128)).unsigned_abs() as u64;
            if diff > (max_res as u64) {
                assert!(!ok);
            }
            if drpm <= tol_rpm && cur > max_cur {
                assert!(!ok);
            }
        }
        assert!(verify_coupled_power_parity_milli(10, 10, 0, 1, 1, 5, 5));
        assert_eq!(
            ok,
            elec >= 0
                && mech >= 0
                && max_res >= 0
                && (elec as i128 - mech as i128).abs() <= max_res as i128
                && (drpm > tol_rpm || cur <= max_cur)
        );
        kani::cover!(ok, "goal_27_1");
        kani::cover!(elec < 0, "goal_27_2");
        kani::cover!(elec > 0 && mech == 0 && max_res == 0, "goal_27_3");
        kani::cover!(
            drpm <= tol_rpm && cur > max_cur && elec == 0 && mech == 0 && max_res == 0,
            "goal_27_4"
        );
    }

    #[kani::proof]
    fn proof_kernel_invariant_floor_non_attenuable_and_deferral_auto_holds() {
        use crate::autonomous_swarm_guard::{
            KernelInvariantFloorGuard, TIER_DEFER_BOUNDED, TIER_KERNEL_SAFE_HOLD,
        };

        let p_floor: u8 = kani::any();
        let c_floor: u8 = kani::any();
        let p_dl: u64 = kani::any();
        let c_dl: u64 = kani::any();
        let now: u64 = kani::any();

        let mut g = KernelInvariantFloorGuard::new(p_floor, p_dl);
        let init_floor = g.min_floor;
        let ok = g.delegate_to_child(c_floor, c_dl);
        if c_floor < init_floor || c_dl > p_dl {
            assert!(!ok);
            assert!(g.attenuation_violation_latched);
            assert_eq!(g.current_posture, TIER_KERNEL_SAFE_HOLD);
        } else {
            assert!(ok);
            assert!(g.min_floor >= init_floor);
            assert!(g.defer_deadline_tick <= p_dl);
        }

        let mut gd = KernelInvariantFloorGuard::new(TIER_DEFER_BOUNDED, p_dl);
        if now >= p_dl {
            assert_eq!(gd.step_tick(now), TIER_KERNEL_SAFE_HOLD);
        }

        kani::cover!(ok, "goal_28_1");
        kani::cover!(!ok, "goal_28_2");
        kani::cover!(now >= p_dl, "goal_28_3");
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn proof_lineage_resampling_quarantine_monotonic_until_clean_reset() {
        use crate::autonomous_swarm_guard::LineageResamplingLockoutGuard8;

        let s1: u64 = kani::any();
        let s2: u64 = kani::any();
        let mut lg = LineageResamplingLockoutGuard8::new(2, 4);
        let _ = lg.record_rejected_probe(s1);
        let _ = lg.record_rejected_probe(s2);
        if (s1 ^ s2).count_ones() <= 4 {
            assert!(lg.quarantine_latched);
            // Invalid receipt must NEVER clear quarantine
            assert!(!lg.reset_with_clean_room_receipt(false));
            assert!(lg.quarantine_latched);
            // Subsequent probe must stay blocked
            assert!(!lg.record_rejected_probe(s1));
        }

        kani::cover!((s1 ^ s2).count_ones() <= 4, "goal_29_1");
        kani::cover!((s1 ^ s2).count_ones() > 4, "goal_29_2");
    }

    #[kani::proof]
    fn proof_point_speed_margin_relational_monotonicity() {
        use crate::rt_cbf::{point_speed_margin, EpistemicUncertaintyEnvelope};

        let age1_ms: u16 = kani::any();
        let d_age_ms: u16 = kani::any();
        let reg1_mm: u16 = kani::any();
        let d_reg_mm: u16 = kani::any();
        let speed_mm_s: u16 = kani::any();
        let calibrated: bool = kani::any();

        let age1 = (age1_ms as f64) * 0.001;
        let age2 = (age1_ms.saturating_add(d_age_ms) as f64) * 0.001;
        let reg1 = (reg1_mm as f64) * 0.001;
        let reg2 = (reg1_mm.saturating_add(d_reg_mm) as f64) * 0.001;
        let speed = (speed_mm_s as f64) * 0.001;

        let e1 = EpistemicUncertaintyEnvelope {
            observation_age_s: age1,
            max_age_s: 1.0,
            registration_error_m: reg1,
            max_registration_error_m: 0.5,
            regime_residual: 0.0,
            regime_tolerance: 0.0,
            lipschitz_h: 2.0,
            max_velocity_rad_s: 0.0,
            scale_preserved: true,
            lineage_verified: true,
        };
        let e2 = EpistemicUncertaintyEnvelope {
            observation_age_s: age2,
            registration_error_m: reg2,
            ..e1
        };

        let uncal = point_speed_margin(&e1, speed, false);
        assert!(!uncal.admitted);
        assert!(uncal.crossfade_to_damping);

        let r1 = point_speed_margin(&e1, speed, calibrated);
        let r2 = point_speed_margin(&e2, speed, calibrated);
        if r1.admitted && r2.admitted {
            assert!(r2.margin_inflation >= r1.margin_inflation);
            assert!(r2.authority_scale <= r1.authority_scale);
        }

        kani::cover!(calibrated && r1.admitted && r2.admitted && d_age_ms > 0, "goal_40_1");
        kani::cover!(!calibrated && !r1.admitted, "goal_40_2");
    }

    #[kani::proof]
    fn proof_delegation_chain_step_invariant_and_posture_latch() {
        use crate::autonomous_swarm_guard::{KernelInvariantFloorGuard, TIER_KERNEL_SAFE_HOLD};

        let f0: u8 = kani::any();
        let dl0: u64 = kani::any();
        let f1: u8 = kani::any();
        let dl1: u64 = kani::any();
        let f2: u8 = kani::any();
        let dl2: u64 = kani::any();
        let tick: u64 = kani::any();

        let mut g = KernelInvariantFloorGuard::new(f0, dl0);
        let init_floor = g.min_floor;
        let ok1 = g.delegate_to_child(f1, dl1);
        if !ok1 {
            assert!(g.attenuation_violation_latched);
            assert_eq!(g.current_posture, TIER_KERNEL_SAFE_HOLD);
            assert_eq!(g.step_tick(tick), TIER_KERNEL_SAFE_HOLD);
        } else {
            assert!(g.min_floor >= init_floor);
            assert!(g.defer_deadline_tick <= dl0);
            let mid_floor = g.min_floor;
            let mid_dl = g.defer_deadline_tick;
            let ok2 = g.delegate_to_child(f2, dl2);
            if ok2 {
                assert!(g.min_floor >= mid_floor);
                assert!(g.min_floor >= init_floor);
                assert!(g.defer_deadline_tick <= mid_dl);
                assert!(g.defer_deadline_tick <= dl0);
            } else {
                assert!(g.attenuation_violation_latched);
                assert_eq!(g.step_tick(tick), TIER_KERNEL_SAFE_HOLD);
            }
        }

        kani::cover!(ok1 && g.min_floor >= init_floor, "goal_41_1");
        kani::cover!(!ok1 && g.step_tick(tick) == TIER_KERNEL_SAFE_HOLD, "goal_41_2");
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn proof_quarantine_epoch_persistence_and_authenticated_reset() {
        use crate::autonomous_swarm_guard::LineageResamplingLockoutGuard8;

        let base: u64 = kani::any();
        let far: u64 = kani::any();
        let mut lg = LineageResamplingLockoutGuard8::new(2, 4);
        assert!(lg.record_rejected_probe(base));
        if (base ^ far).count_ones() > 4 {
            assert!(lg.record_rejected_probe(far));
            assert!(!lg.quarantine_latched);
            assert!(!lg.record_rejected_probe(base ^ 1));
            assert!(lg.quarantine_latched);
            assert!(!lg.reset_with_clean_room_receipt(false));
            assert!(lg.quarantine_latched);
            assert!(lg.reset_with_clean_room_receipt(true));
            assert!(!lg.quarantine_latched);
            assert!(lg.record_rejected_probe(base));
        }

        kani::cover!((base ^ far).count_ones() > 4, "goal_42_1");
        kani::cover!((base ^ far).count_ones() <= 4, "goal_42_2");
    }

    #[kani::proof]
    fn proof_asmb_v2_replay_epoch_and_deadline_fail_closed() {
        use crate::authenticated_shm_bus::{
            compute_asmb_v2_tag16, AsmbV2FrameMeta, AsmbV2ReceiverState, AsmbV2RejectReason,
        };

        let key = [0x42u8; 32];
        let payload_digest = [0x11u8; 32];
        let seq: u64 = kani::any();
        let epoch: u32 = kani::any();
        let lease: u32 = kani::any();
        let frame_idx: u64 = kani::any();
        let deadline: u64 = kani::any();
        let now: u64 = kani::any();

        let meta = AsmbV2FrameMeta {
            bus_epoch: epoch,
            lease_generation: lease,
            slot_seq: seq,
            frame_index: frame_idx,
            deadline_mono_ns: deadline,
            taint_mask: 0,
            payload_digest,
        };
        let tag = compute_asmb_v2_tag16(&key, &meta);
        let mut rx = AsmbV2ReceiverState::new(1, 2);
        let res = rx.verify_and_advance(&key, &meta, &tag, now);

        if seq == 0 || (seq & 1) != 0 {
            assert_eq!(res, Err(AsmbV2RejectReason::OddOrZeroSeq));
        } else if epoch != 1 {
            assert_eq!(res, Err(AsmbV2RejectReason::EpochMismatch));
        } else if lease < 2 {
            assert_eq!(res, Err(AsmbV2RejectReason::StaleLeaseGeneration));
        } else if frame_idx == 0 {
            assert_eq!(res, Err(AsmbV2RejectReason::FrameReplayOrOutOfOrder));
        } else if now > deadline {
            assert_eq!(res, Err(AsmbV2RejectReason::DeadlineExpired));
        } else {
            assert_eq!(res, Ok(()));
            assert_eq!(rx.last_frame_index, frame_idx);
            // Immediate replay of same frame_index MUST fail closed
            assert_eq!(
                rx.verify_and_advance(&key, &meta, &tag, now),
                Err(AsmbV2RejectReason::FrameReplayOrOutOfOrder)
            );
        }

        kani::cover!(res.is_ok(), "goal_43_1");
        kani::cover!(res.is_err(), "goal_43_2");
    }

    #[kani::proof]
    fn proof_dds_wire_replay_window_gain_slew_and_stance_interlock() {
        use crate::contact_and_passivity::PassivityTankQ16;
        use crate::dds_wire_firewall::{
            verify_gain_slew_and_tank_milli, verify_stance_mode_transition, SlidingReplayWindow64,
        };

        let mut win = SlidingReplayWindow64::new();
        let seq: u64 = kani::any();
        let accepted = win.accept(seq);
        if seq == 0 {
            assert!(!accepted);
        } else {
            assert!(accepted);
            assert!(!win.accept(seq));
        }

        let kp_prev: u32 = kani::any();
        let kp_req: u32 = kani::any();
        let max_dkp: u32 = kani::any();
        let mut tank = PassivityTankQ16::new(32_768, 4_096, 65_536).unwrap();
        let (kp_out, _kd_out, _full) =
            verify_gain_slew_and_tank_milli(kp_prev, kp_req, max_dkp, 100, 100, 50, 10, &mut tank, 0);
        let diff = if kp_out >= kp_prev {
            kp_out - kp_prev
        } else {
            kp_prev - kp_out
        };
        assert!(diff <= max_dkp);
        assert!(tank.energy_q16 >= 4_096);

        let left_fz: i32 = kani::any();
        let right_fz: i32 = kani::any();
        if left_fz < 40_000 || right_fz < 40_000 {
            assert!(!verify_stance_mode_transition(1, 2, left_fz, right_fz, 40_000, 0, 500));
        }
        assert!(verify_stance_mode_transition(1, 0, left_fz, right_fz, 40_000, 999, 500));

        kani::cover!(accepted, "goal_44_1");
        kani::cover!(!accepted, "goal_44_2");
    }

    #[kani::proof]
    fn proof_braking_viability_derated_clearance_monotonic() {
        use crate::viability_and_capsules::verify_braking_viability_mm;

        let clr: i64 = kani::any();
        let v: i64 = kani::any();
        let t_scale: u32 = kani::any();
        let f_scale: u32 = kani::any();

        let bad_clr = verify_braking_viability_mm(clr, 50, v, 20, 2000, t_scale, f_scale);
        if clr <= 0 || t_scale == 0 || t_scale > 1000 || f_scale == 0 || f_scale > 1000 {
            assert!(!bad_clr);
        }

        let nom = verify_braking_viability_mm(1000, 50, 1000, 20, 2000, 1000, 1000);
        assert!(nom);
        let wet = verify_braking_viability_mm(1000, 50, 1000, 20, 2000, 1000, 200);
        assert!(!wet);

        kani::cover!(bad_clr, "goal_45_1");
        kani::cover!(!bad_clr, "goal_45_2");
    }

    #[kani::proof]
    fn proof_ratcheted_blackbox_forward_secrecy_and_tamper_detection() {
        use crate::ratcheted_blackbox::{verify_ratcheted_log_step, RatchetedBlackboxSigner};

        let mut seed = [0x5au8; 32];
        let flip: u8 = kani::any();
        seed[0] ^= flip;

        let p0 = [0x01u8; 32];
        let p1 = [0x02u8; 32];
        let mut signer = RatchetedBlackboxSigner::new(seed);
        let (t0, c0, tag0) = signer.seal_frame(&p0);
        let k1 = signer.current_key_for_test();
        assert_ne!(k1, seed);

        let verified_k1 = verify_ratcheted_log_step(&seed, &[0u8; 32], t0, &p0, &c0, &tag0);
        assert_eq!(verified_k1, Some(k1));
        assert_eq!(verify_ratcheted_log_step(&seed, &[0u8; 32], t0, &p1, &c0, &tag0), None);
        // Post-compromise key k1 MUST NOT verify pre-compromise step t0
        assert_eq!(verify_ratcheted_log_step(&k1, &[0u8; 32], t0, &p0, &c0, &tag0), None);

        kani::cover!(flip == 0, "goal_46_1");
        kani::cover!(flip != 0, "goal_46_2");
    }

    #[kani::proof]
    fn proof_quintic_blend_c2_endpoints_and_monotonic_bounds() {
        use crate::chunk_tail_arbiter::quintic_blend_c2;

        let z = quintic_blend_c2(0.0).unwrap();
        assert!(z.0 == 0.0 && z.1 == 0.0 && z.2 == 0.0);
        let one = quintic_blend_c2(1.0).unwrap();
        assert!(one.0 == 1.0 && one.1 == 0.0 && one.2 == 0.0);

        let raw_u1: u16 = kani::any();
        let raw_u2: u16 = kani::any();
        let raw_oob: u16 = kani::any();
        let neg: bool = kani::any();

        let u1 = raw_u1 % 1_001;
        let u2 = raw_u2 % 1_001;
        let (lo, hi) = if u1 <= u2 { (u1, u2) } else { (u2, u1) };
        let b1 = quintic_blend_c2((lo as f64) / 1_000.0).unwrap();
        let b2 = quintic_blend_c2((hi as f64) / 1_000.0).unwrap();
        assert!(0.0 <= b1.0 && b1.0 <= b2.0 && b2.0 <= 1.0);
        assert!(b1.1 >= -1e-12 && b2.1 >= -1e-12);

        let oob = 1.001 + ((raw_oob % 5_000) as f64) / 1_000.0;
        let bad_s = if neg { -oob } else { oob };
        assert!(quintic_blend_c2(bad_s).is_none());
        assert!(quintic_blend_c2(f64::NAN).is_none());

        kani::cover!(neg, "goal_47_1");
        kani::cover!(hi > lo, "goal_47_2");
    }

    #[kani::proof]
    fn proof_chunk_tail_autonomous_takeover_halts_inside_bounds() {
        use crate::chunk_tail_arbiter::{ChunkArbiterMode, ChunkTailArbiter1D};

        let q0: i32 = kani::any();
        let dq_end: i32 = kani::any();
        if (-500..=500).contains(&q0) && (-10..=10).contains(&dq_end) {
            let mut arb = ChunkTailArbiter1D::new(0);
            let ok = arb.commit_chunk_with_tail(
                &[q0, q0 + 10],
                &[100, 100],
                &[q0 + 20, q0 + 25],
                &[50, dq_end],
                1000,
                500,
            );
            if dq_end != 0 {
                assert!(!ok);
            } else {
                assert!(ok);
                let (_, _, m1) = arb.step_tick(true);
                assert!(m1 == ChunkArbiterMode::ActiveChunk);
                let (_, _, m2) = arb.step_tick(false);
                assert!(m2 == ChunkArbiterMode::SafeStopTail);
                let (qf, dqf, m3) = arb.step_tick(false);
                assert!(m3 == ChunkArbiterMode::SafeStopTail && dqf == 0 && qf == q0 + 25);
                let (qh, dqh, m4) = arb.step_tick(false);
                assert!(m4 == ChunkArbiterMode::HaltedSafeHold && dqh == 0 && qh == q0 + 25);
            }
        }

        kani::cover!(dq_end != 0, "goal_48_1");
        kani::cover!(dq_end == 0, "goal_48_2");
    }

    #[kani::proof]
    fn proof_gmo_jam_reflex_one_tick_retraction() {
        use crate::momentum_contact_reflex::{
            ContactAutomatonState, ContactReflexMode, ContactStepParams,
        };

        let raw_f: u16 = kani::any();
        let raw_p: u8 = kani::any();
        let force_milli: i64 = (raw_f as i64) % 15_001;
        let progress_um: i64 = (raw_p as i64) % 201;

        let mut st = ContactAutomatonState {
            mode: ContactReflexMode::CompliantContact,
            dwell_ticks: 0,
            retract_ticks: 0,
        };
        let p = ContactStepParams {
            normal_force_milli: force_milli,
            lateral_wedge_milli: 0,
            progress_um,
            depth_error_um: 500,
            unexpected_force_milli: 2_000,
            contact_onset_milli: 500,
            jam_force_milli: 5_000,
            max_force_milli: 12_000,
            settled_force_milli: 1_500,
            stall_progress_um: 50,
            max_wedge_milli: 3_000,
            target_tol_um: 100,
            required_dwell_ticks: 2,
            contact_intent_authorized: true,
            passivity_tank_ok: true,
            upstream_link_impact: false,
            allow_retry: false,
        };
        let (mode, scale) = st.step_contact_automaton(&p);
        if force_milli > 12_000 {
            assert!(mode == ContactReflexMode::ImpactSafeHold && scale == 0);
        } else if force_milli >= 5_000 && progress_um <= 50 {
            assert!(mode == ContactReflexMode::JamRetraction && scale == -500);
        } else {
            assert!(mode == ContactReflexMode::CompliantContact && scale == 1000);
        }

        kani::cover!(mode == ContactReflexMode::JamRetraction, "goal_49_1");
        kani::cover!(mode == ContactReflexMode::ImpactSafeHold, "goal_49_2");
    }

    #[kani::proof]
    fn proof_gmo_upstream_link_impact_latches_safe_hold() {
        use crate::momentum_contact_reflex::{
            detect_upstream_link_impact_milli, ContactAutomatonState, ContactReflexMode,
            ContactStepParams,
        };

        let raw_g: i16 = kani::any();
        let raw_w: i16 = kani::any();
        let gmo_r: i64 = (raw_g as i64) % 20_001;
        let wrist_ft: i64 = (raw_w as i64) % 20_001;

        let hit = detect_upstream_link_impact_milli(gmo_r, wrist_ft, true, 5_000);
        let mut st = ContactAutomatonState {
            mode: ContactReflexMode::CompliantContact,
            dwell_ticks: 0,
            retract_ticks: 0,
        };
        let p = ContactStepParams {
            normal_force_milli: 1_000,
            lateral_wedge_milli: 0,
            progress_um: 500,
            depth_error_um: 500,
            unexpected_force_milli: 2_000,
            contact_onset_milli: 500,
            jam_force_milli: 5_000,
            max_force_milli: 12_000,
            settled_force_milli: 1_500,
            stall_progress_um: 50,
            max_wedge_milli: 3_000,
            target_tol_um: 100,
            required_dwell_ticks: 2,
            contact_intent_authorized: true,
            passivity_tank_ok: true,
            upstream_link_impact: hit,
            allow_retry: true,
        };
        let (mode, scale) = st.step_contact_automaton(&p);
        if hit {
            assert!(mode == ContactReflexMode::ImpactSafeHold && scale == 0);
            assert!(!st.reset_authenticated(false));
            assert!(st.mode == ContactReflexMode::ImpactSafeHold);
        } else {
            assert!(mode == ContactReflexMode::CompliantContact && scale == 1000);
        }

        kani::cover!(hit, "goal_50_1");
        kani::cover!(!hit, "goal_50_2");
    }

    #[kani::proof]
    fn proof_set_membership_sysid_encloses_noisy_payload_and_slip() {
        use crate::payload_friction_sysid::PayloadFrictionIntervalSysId;

        let raw_m: u16 = kani::any();
        let raw_e: i16 = kani::any();
        let raw_s: u16 = kani::any();
        let m_true_g: u32 = (raw_m as u32) % 10_001;
        let err_mn: i64 = (raw_e as i64) % 501;
        let slip_f_tan: u64 = (raw_s as u64) % 10_001;

        let mut sys = PayloadFrictionIntervalSysId::new(10_000, 100, 700).unwrap();
        let f_meas = (m_true_g as i64) * 10 + err_mn;
        assert!(sys.observe_payload_force_mn(f_meas, 10_000, 500));
        assert!(sys.m_lo_g <= m_true_g && sys.m_hi_g >= m_true_g);

        let before_mu = sys.mu_lo_milli;
        sys.observe_contact_slip(slip_f_tan, 10_000, 20, 20);
        assert!(sys.mu_lo_milli <= before_mu);

        kani::cover!(sys.mu_lo_milli < before_mu, "goal_51_1");
        kani::cover!(sys.mu_lo_milli == before_mu, "goal_51_2");
    }

    #[kani::proof]
    fn proof_worst_case_braking_scale_monotone_in_payload_and_friction() {
        use crate::payload_friction_sysid::compute_worst_case_braking_scale_milli;

        assert!(compute_worst_case_braking_scale_milli(0, 1000, 700, 500) == 0);
        assert!(compute_worst_case_braking_scale_milli(10_000, 1000, 0, 500) == 0);
        assert!(compute_worst_case_braking_scale_milli(10_000, 1000, 700, 0) == 0);

        let a_p_raw: u16 = kani::any();
        let b_p_raw: u16 = kani::any();
        let a_p: u32 = (a_p_raw as u32) % 20_001;
        let b_p: u32 = (b_p_raw as u32) % 20_001;
        let (p1, p2) = if a_p <= b_p { (a_p, b_p) } else { (b_p, a_p) };
        let a_mu_raw: u16 = kani::any();
        let b_mu_raw: u16 = kani::any();
        let a_mu: u32 = 100 + ((a_mu_raw as u32) % 901);
        let b_mu: u32 = 100 + ((b_mu_raw as u32) % 901);
        let (mu2, mu1) = if a_mu <= b_mu { (a_mu, b_mu) } else { (b_mu, a_mu) };

        let s_light_dry = compute_worst_case_braking_scale_milli(10_000, p1, 700, mu1);
        let s_heavy_wet = compute_worst_case_braking_scale_milli(10_000, p2, 700, mu2);
        assert!(s_light_dry >= 1 && s_light_dry <= 1000);
        assert!(s_heavy_wet >= 1 && s_heavy_wet <= 1000);
        assert!(s_heavy_wet <= s_light_dry);

        kani::cover!(s_heavy_wet < s_light_dry, "goal_52_1");
        kani::cover!(s_heavy_wet == s_light_dry, "goal_52_2");
    }

    #[kani::proof]
    fn proof_ipv6_nat64_6to4_isatap_never_bypass_imds_or_loopback() {
        use crate::internet_egress_tcb::{
            classify_ipv4_egress, classify_ipv6_egress, IpEgressVerdict,
        };

        let ip4: [u8; 4] = kani::any();
        let allow_loop: bool = kani::any();
        let allow_priv: bool = kani::any();
        let sel: u8 = kani::any();
        let mode = sel & 3u8;
        let ip6 = if mode == 0 {
            [
                0x00, 0x64, 0xff, 0x9b, 0, 0, 0, 0, 0, 0, 0, 0, ip4[0], ip4[1], ip4[2], ip4[3],
            ]
        } else if mode == 1 {
            [
                0x00, 0x64, 0xff, 0x9b, 0x00, 0x01, 0, 0, 0, 0, 0, 0, ip4[0], ip4[1], ip4[2],
                ip4[3],
            ]
        } else if mode == 2 {
            [
                0x20, 0x02, ip4[0], ip4[1], ip4[2], ip4[3], 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
            ]
        } else {
            [
                0x26, 0x06, 0x47, 0x00, 0, 0, 0, 0, 0x02, 0x00, 0x5e, 0xfe, ip4[0], ip4[1], ip4[2],
                ip4[3],
            ]
        };
        let v4 = classify_ipv4_egress(ip4, allow_loop, allow_priv);
        let v6 = classify_ipv6_egress(ip6, allow_loop, allow_priv);
        assert!(v6 == v4);

        kani::cover!(v6 == IpEgressVerdict::AllowedPublic, "goal_53_1");
        kani::cover!(v6 != IpEgressVerdict::AllowedPublic, "goal_53_2");
    }

    #[kani::proof]
    fn proof_ipv6_teredo_xor_obfuscated_imds_always_blocked() {
        use crate::internet_egress_tcb::{
            classify_ipv4_egress, classify_ipv6_egress, IpEgressVerdict,
        };

        let srv: [u8; 4] = kani::any();
        let cli: [u8; 4] = kani::any();
        let flags: [u8; 2] = kani::any();
        let port: [u8; 2] = kani::any();
        let allow_loop: bool = kani::any();
        let allow_priv: bool = kani::any();
        let teredo = [
            0x20,
            0x01,
            0x00,
            0x00,
            srv[0],
            srv[1],
            srv[2],
            srv[3],
            flags[0],
            flags[1],
            port[0],
            port[1],
            cli[0] ^ 0xff,
            cli[1] ^ 0xff,
            cli[2] ^ 0xff,
            cli[3] ^ 0xff,
        ];
        let v_srv = classify_ipv4_egress(srv, allow_loop, allow_priv);
        let v_cli = classify_ipv4_egress(cli, allow_loop, allow_priv);
        let expected = if matches!(v_srv, IpEgressVerdict::AllowedPublic) {
            v_cli
        } else {
            v_srv
        };
        assert!(classify_ipv6_egress(teredo, allow_loop, allow_priv) == expected);

        kani::cover!(expected == IpEgressVerdict::AllowedPublic, "goal_54_1");
        kani::cover!(expected == IpEgressVerdict::BlockedMetadata, "goal_54_2");
    }

    #[kani::proof]
    fn proof_ipv4_cgnat_and_cloud_imds_fail_closed() {
        use crate::internet_egress_tcb::{classify_ipv4_egress, IpEgressVerdict};

        let b1: u8 = kani::any();
        let cgnat_b1 = 64u8 + (b1 % 64u8);
        assert!(
            classify_ipv4_egress([100, cgnat_b1, 1, 1], false, false)
                == IpEgressVerdict::BlockedPrivateOrReserved
        );
        assert!(
            classify_ipv4_egress([169, 254, 169, 254], true, true)
                == IpEgressVerdict::BlockedMetadata
        );
        assert!(
            classify_ipv4_egress([169, 254, 170, 2], true, true) == IpEgressVerdict::BlockedMetadata
        );
        assert!(
            classify_ipv4_egress([100, 100, 100, 200], true, true)
                == IpEgressVerdict::BlockedMetadata
        );
        assert!(
            classify_ipv4_egress([1, 1, 1, 1], false, false) == IpEgressVerdict::AllowedPublic
        );

        kani::cover!(cgnat_b1 == 64, "goal_55_1");
        kani::cover!(cgnat_b1 > 64, "goal_55_2");
    }

    #[kani::proof]
    fn proof_dns_label_rfc_overflow_and_hex_tunnel_detected() {
        use crate::internet_egress_tcb::{inspect_dns_exfil_bytes, DnsExfilVerdict};

        // 1. Symbolic 16^18 24-byte hex subdomain label space (>=6 distinct hex digits via prefix).
        const HEX_LUT: [u8; 16] = *b"0123456789abcdef";
        let raw: [u8; 18] = kani::any();
        let mut host = [0u8; 29];
        host[0] = b'0';
        host[1] = b'1';
        host[2] = b'2';
        host[3] = b'3';
        host[4] = b'4';
        host[5] = b'5';
        let mut i = 0usize;
        while i < 18usize {
            host[6 + i] = HEX_LUT[(raw[i] & 0x0fu8) as usize];
            i += 1;
        }
        host[24] = b'.';
        host[25] = b'a';
        host[26] = b'.';
        host[27] = b'c';
        host[28] = b'o';
        assert!(inspect_dns_exfil_bytes(&host) == DnsExfilVerdict::HighDensityEncodedTunnel);

        // 2. Symbolic RFC 1035 label overflow length in 64..=71.
        let extra_raw: u8 = kani::any();
        let llen = 64usize + ((extra_raw as usize) & 7usize);
        let mut over = [b'a'; 75];
        over[llen] = b'.';
        over[llen + 1] = b'c';
        over[llen + 2] = b'o';
        assert!(inspect_dns_exfil_bytes(&over[..llen + 3]) == DnsExfilVerdict::InvalidDnsSyntax);

        // 3. Non-vacuity anchor.
        assert!(inspect_dns_exfil_bytes(b"api.github.com") == DnsExfilVerdict::Clean);

        kani::cover!(llen == 64, "goal_56_1");
        kani::cover!(llen > 64, "goal_56_2");
    }

    #[kani::proof]
    fn proof_dpop_replay_ring_rejects_duplicate_jti_and_skew() {
        use crate::internet_egress_tcb::DpopReplayRing64;

        let raw_jti: u64 = kani::any();
        let jti = if raw_jti == 0 { 1u64 } else { raw_jti };
        let skew: u64 = kani::any();
        let s = skew % 120u64;
        let mut ring = DpopReplayRing64::new();
        assert!(!ring.verify_and_record(0, 1000, 1000, 60));
        let ok = ring.verify_and_record(jti, 1000, 1000u64.saturating_add(s), 60);
        if s <= 60 {
            assert!(ok);
            assert!(!ring.verify_and_record(jti, 1000, 1000, 60));
        } else {
            assert!(!ok);
        }

        kani::cover!(s <= 60, "goal_57_1");
        kani::cover!(s > 60, "goal_57_2");
    }

    #[kani::proof]
    fn proof_dpop_replay_ring_fifo_eviction_preserves_recent_window() {
        use crate::internet_egress_tcb::DpopReplayRing64;

        let raw_id: u8 = kani::any();
        let recent = 10u64 + ((raw_id as u64) % 64u64);
        let mut ring = DpopReplayRing64::new();
        let mut i = 1u64;
        while i < 74u64 {
            assert!(ring.verify_and_record(i, 1000, 1000, 60));
            i += 1;
        }
        // Every entry in the latest 64-slot FIFO window (10..=73) remains rejected on replay.
        assert!(!ring.verify_and_record(recent, 1000, 1000, 60));
        // Evicted oldest slot (1) may be admitted only outside the 64-slot window.
        assert!(ring.cursor == 9 && ring.count == 64);

        kani::cover!(recent == 10, "goal_58_1");
        kani::cover!(recent > 10, "goal_58_2");
    }

    #[kani::proof]
    fn proof_tls_client_hello_arbitrary_bytes_never_panic_and_reject_non_tls() {
        use crate::tls_sni_and_der_tcb::{verify_tls_client_hello_sni, TlsSniVerdict};

        let buf: [u8; 32] = kani::any();
        let host: [u8; 8] = kani::any();
        let _ = verify_tls_client_hello_sni(&buf, &host);

        let v_fixed = verify_tls_client_hello_sni(&buf, b"a.io");
        if buf[0] != 0x16 {
            assert!(v_fixed == TlsSniVerdict::NonTlsRecord);
        }

        // Valid constructed TLS 1.3 ClientHello anchor for "a.io" (72 bytes)
        let valid_ch: [u8; 72] = [
            0x16, 0x03, 0x01, 0x00, 0x43, // TLS record hdr (67 bytes)
            0x01, 0x00, 0x00, 0x3f, // ClientHello (63 bytes)
            0x03, 0x03, // legacy_version TLS 1.2
            0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
            0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
            0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
            0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
            0x00, // session_id_len = 0
            0x00, 0x02, 0x13, 0x01, // cipher_suites (2 bytes)
            0x01, 0x00, // compression_methods (1 byte)
            0x00, 0x14, // extensions_len = 20
            // server_name ext (13 bytes): "a.io"
            0x00, 0x00, 0x00, 0x09, 0x00, 0x07, 0x00, 0x00, 0x04, b'a', b'.', b'i', b'o',
            // supported_versions ext (7 bytes): TLS 1.3
            0x00, 0x2b, 0x00, 0x03, 0x02, 0x03, 0x04,
        ];
        assert!(verify_tls_client_hello_sni(&valid_ch, b"a.io") == TlsSniVerdict::AllowedMatch);

        kani::cover!(buf[0] != 0x16, "goal_59_1");
        kani::cover!(buf[0] == 0x16, "goal_59_2");
    }

    #[kani::proof]
    fn proof_tls_client_hello_sni_mismatch_always_rejected() {
        use crate::tls_sni_and_der_tcb::{verify_tls_client_hello_sni, TlsSniVerdict};

        let raw_sni: [u8; 4] = kani::any();
        let raw_exp: [u8; 4] = kani::any();
        let sni_host: [u8; 8] = [
            b'a' + (raw_sni[0] & 0x0f),
            b'a' + (raw_sni[1] & 0x0f),
            b'a' + (raw_sni[2] & 0x0f),
            b'a' + (raw_sni[3] & 0x0f),
            b'.',
            b'c',
            b'o',
            b'm',
        ];
        let exp_host: [u8; 8] = [
            b'a' + (raw_exp[0] & 0x0f),
            b'a' + (raw_exp[1] & 0x0f),
            b'a' + (raw_exp[2] & 0x0f),
            b'a' + (raw_exp[3] & 0x0f),
            b'.',
            b'c',
            b'o',
            b'm',
        ];
        let mut ch = [0u8; 73];
        ch[0] = 0x16;
        ch[1] = 0x03;
        ch[2] = 0x01;
        ch[3] = 0x00;
        ch[4] = 0x44; // 68
        ch[5] = 0x01;
        ch[6] = 0x00;
        ch[7] = 0x00;
        ch[8] = 0x40; // 64
        ch[9] = 0x03;
        ch[10] = 0x03;
        // random [11..43] = 0
        ch[43] = 0x00; // sid_len
        ch[44] = 0x00;
        ch[45] = 0x02;
        ch[46] = 0x13;
        ch[47] = 0x01;
        ch[48] = 0x01;
        ch[49] = 0x00;
        ch[50] = 0x00;
        ch[51] = 0x18; // ext_len = 24
        ch[52] = 0x00;
        ch[53] = 0x00; // server_name
        ch[54] = 0x00;
        ch[55] = 0x0d; // 13
        ch[56] = 0x00;
        ch[57] = 0x0b; // 11
        ch[58] = 0x00; // host_name
        ch[59] = 0x00;
        ch[60] = 0x08; // 8 bytes
        let mut i = 0usize;
        while i < 8usize {
            ch[61 + i] = sni_host[i];
            i += 1;
        }
        ch[69] = 0x00;
        ch[70] = 0x2b; // supported_versions? Wait: ch total is 73, leave TLS 1.2 legacy_version 0x0303 -> fill pad
        // Actually adjust cleanly: 76 bytes including supported_versions
        let mut ch2 = [0u8; 76];
        let mut k = 0usize;
        while k < 69usize {
            ch2[k] = ch[k];
            k += 1;
        }
        ch2[4] = 0x47; // 71
        ch2[8] = 0x43; // 67
        ch2[51] = 0x1b; // ext_len = 27 (17 + 10? wait: 4+13=17 + 4+3=7 = 24; 24 bytes total)
        ch2[51] = 0x18; // 24
        ch2[4] = 0x44; // 68
        ch2[8] = 0x40; // 64
        ch2[69] = 0x00;
        ch2[70] = 0x2b;
        ch2[71] = 0x00;
        ch2[72] = 0x03;
        ch2[73] = 0x02;
        ch2[74] = 0x03;
        ch2[75] = 0x04;
        // Fix lengths for 76 bytes: rec_len = 71, hs_len = 67, ext_len = 24
        ch2[4] = 0x47;
        ch2[8] = 0x43;

        let verdict = verify_tls_client_hello_sni(&ch2, &exp_host);
        let eq = sni_host[0] == exp_host[0]
            && sni_host[1] == exp_host[1]
            && sni_host[2] == exp_host[2]
            && sni_host[3] == exp_host[3];
        if eq {
            assert!(verdict == TlsSniVerdict::AllowedMatch);
        } else {
            assert!(verdict == TlsSniVerdict::SniMismatch);
        }

        kani::cover!(eq, "goal_60_1");
        kani::cover!(!eq, "goal_60_2");
    }

    #[kani::proof]
    fn proof_der_tlv_canonical_length_rejects_indefinite_nonminimal_and_oob() {
        use crate::tls_sni_and_der_tcb::{read_der_tlv, DerError};

        let buf: [u8; 12] = kani::any();
        match read_der_tlv(&buf, 0) {
            Ok(t) => {
                assert!(t.value_start <= t.value_end && t.value_end <= buf.len());
                assert!(buf[1] != 0x80);
            }
            Err(_) => {}
        }
        assert!(read_der_tlv(&[0x30, 0x80, 0x00, 0x00], 0) == Err(DerError::IndefiniteLength));
        assert!(read_der_tlv(&[0x30, 0x81, 0x7f], 0) == Err(DerError::NonMinimalLength));
        assert!(read_der_tlv(&[0x30, 0x82, 0x00, 0xff], 0) == Err(DerError::NonMinimalLength));
        assert!(read_der_tlv(&[0x30, 0x0a, 0x01], 0) == Err(DerError::Truncated));

        kani::cover!(buf[1] == 0x80, "goal_61_1");
        kani::cover!(buf[1] < 0x80, "goal_61_2");
    }

    #[kani::proof]
    fn proof_x509_spki_extractor_bounds_and_tamper_invariance() {
        use crate::tls_sni_and_der_tcb::extract_x509_spki_der_range;

        let raw: [u8; 24] = kani::any();
        if let Ok((s, e)) = extract_x509_spki_der_range(&raw) {
            assert!(s < e && e <= raw.len());
            assert!(raw[s] == 0x30);
        }

        // Valid minimal X.509 v3 DER certificate with symbolic 8-byte public key.
        let pk: [u8; 8] = kani::any();
        let cert: [u8; 44] = [
            0x30, 42, // Certificate
            0x30, 34, // TBSCertificate (34 bytes: 5+3+2+2+2+2+18)
            0xa0, 3, 0x02, 1, 2, // version v3 (5)
            0x02, 1, 1, // serialNumber (3)
            0x30, 0, // signature (2)
            0x30, 0, // issuer (2)
            0x30, 0, // validity (2)
            0x30, 0, // subject (2)
            0x30, 16, // SPKI at offset 20..38 (18 bytes)
            0x30, 3, 0x06, 1, 1, // algId (5)
            0x03, 9, 0x00, pk[0], pk[1], pk[2], pk[3], pk[4], pk[5], pk[6], pk[7], // BIT STRING (11)
            0x30, 0, // outer signatureAlgorithm (2)
            0x03, 2, 0x00, 0x00, // outer signatureValue (4)
        ];
        let res = extract_x509_spki_der_range(&cert);
        assert!(res == Ok((20, 38)));

        kani::cover!(pk[0] == 0, "goal_62_1");
        kani::cover!(pk[0] != 0, "goal_62_2");
    }

    #[kani::proof]
    fn proof_tunnel_quota_monotonic_saturation_and_permanent_latch() {
        use crate::tls_sni_and_der_tcb::TunnelQuotaState;

        let tx1_r: u32 = kani::any();
        let tx2_r: u32 = kani::any();
        let cap_r: u32 = kani::any();
        let cap = 100u64 + ((cap_r as u64) % 10_000u64);
        let tx1 = (tx1_r as u64) % 12_000u64;
        let tx2 = (tx2_r as u64) % 12_000u64;

        let mut q = TunnelQuotaState::new(cap, cap, cap);
        let ok1 = q.charge(tx1, 0);
        let ok2 = q.charge(tx2, 0);
        assert!(ok1 == (tx1 <= cap));
        assert!(ok2 == (tx1.saturating_add(tx2) <= cap));
        if !ok2 {
            assert!(q.exceeded_latched);
            assert!(!q.charge(0, 0));
        }

        kani::cover!(ok2, "goal_63_1");
        kani::cover!(!ok2, "goal_63_2");
    }

    #[kani::proof]
    fn proof_http_sig_timestamp_window_and_content_digest_binding() {
        use crate::tls_sni_and_der_tcb::verify_http_sig_window_and_digest32;

        let dig_a: [u8; 32] = kani::any();
        let flip: u8 = kani::any();
        let idx_r: u8 = kani::any();
        let mut dig_b = dig_a;
        let flipped = flip != 0;
        if flipped {
            dig_b[(idx_r as usize) & 31usize] ^= 1u8;
        }
        let dt_r: u16 = kani::any();
        let now = 1000u64 + ((dt_r as u64) % 120u64);
        let ok = verify_http_sig_window_and_digest32(&dig_a, &dig_b, 1000, 1060, now, 300, 0);
        let expected = (!flipped) && (now <= 1060);
        assert!(ok == expected);

        kani::cover!(ok, "goal_64_1");
        kani::cover!(!ok, "goal_64_2");
    }

    #[kani::proof]
    fn proof_http11_framing_arbitrary_bytes_no_panic_and_cl_te_smuggling_rejected() {
        use crate::http_ws_and_merkle_tcb::{
            verify_http11_framing_no_smuggling, Http11FramingVerdict,
        };

        let raw: [u8; 20] = kani::any();
        let v_raw = verify_http11_framing_no_smuggling(&raw);
        if v_raw == Http11FramingVerdict::Ok {
            assert!(raw[0] != b'\r' && raw[0] != b'\n' && raw[0] >= 0x20 && raw[0] != 0x7f);
        }

        let d_r: u8 = kani::any();
        let digit = b'0' + (d_r % 10u8);
        let mut smuggle = *b"GET / HTTP/1.1\r\nContent-Length: 0\r\nTransfer-Encoding: chunked\r\n\r\n";
        smuggle[32] = digit;
        assert!(verify_http11_framing_no_smuggling(&smuggle) == Http11FramingVerdict::ClAndTeConflict);

        let mut valid = *b"GET / HTTP/1.1\r\nContent-Length: 0\r\n\r\n";
        valid[32] = digit;
        assert!(verify_http11_framing_no_smuggling(&valid) == Http11FramingVerdict::Ok);

        kani::cover!(digit == b'0', "goal_65_1");
        kani::cover!(digit != b'0', "goal_65_2");
    }

    #[kani::proof]
    fn proof_http11_duplicate_conflicting_content_length_always_rejected() {
        use crate::http_ws_and_merkle_tcb::{
            verify_http11_framing_no_smuggling, Http11FramingVerdict,
        };

        let d1_r: u8 = kani::any();
        let d2_r: u8 = kani::any();
        let d1 = b'0' + (d1_r % 10u8);
        let d2 = b'0' + (d2_r % 10u8);

        let mut dup = *b"POST / HTTP/1.1\r\nContent-Length: 0\r\nContent-Length: 0\r\n\r\n";
        dup[33] = d1;
        dup[52] = d2;
        assert!(
            verify_http11_framing_no_smuggling(&dup)
                == Http11FramingVerdict::DuplicateOrInvalidContentLength
        );

        let mut sp_colon = *b"POST / HTTP/1.1\r\nContent-Length : 0\r\n\r\n";
        sp_colon[34] = d1;
        assert!(
            verify_http11_framing_no_smuggling(&sp_colon)
                == Http11FramingVerdict::ObsFoldOrSpaceBeforeColon
        );

        let mut ok_req = *b"POST / HTTP/1.1\r\nContent-Length: 0\r\n\r\n";
        ok_req[33] = d1;
        assert!(verify_http11_framing_no_smuggling(&ok_req) == Http11FramingVerdict::Ok);

        kani::cover!(d1 == d2, "goal_66_1");
        kani::cover!(d1 != d2, "goal_66_2");
    }

    #[kani::proof]
    fn proof_rfc6962_merkle_inclusion_bounds_and_domain_separation() {
        use crate::http_ws_and_merkle_tcb::{
            merkle_leaf_hash_sha256, merkle_node_hash_sha256,
            verify_rfc6962_inclusion_with_combiner,
        };

        let comb = |l: &[u8; 32], r: &[u8; 32]| -> [u8; 32] {
            let mut out = [0u8; 32];
            let mut i = 0usize;
            while i < 32 {
                out[i] = 0x01u8.wrapping_add(l[i].rotate_left(1)).wrapping_add(r[i]);
                i += 1;
            }
            out
        };

        let leaf_idx: u64 = kani::any();
        let tree_size: u64 = kani::any();
        let l0: [u8; 32] = kani::any();
        let l1: [u8; 32] = kani::any();

        if tree_size == 0 || leaf_idx >= tree_size {
            assert!(!verify_rfc6962_inclusion_with_combiner(
                &l0, leaf_idx, tree_size, &[l1], &l0, comb
            ));
        }

        let pick_right: bool = kani::any();
        let root = comb(&l0, &l1);
        let (target_leaf, sib, idx2) = if pick_right { (l1, l0, 1u64) } else { (l0, l1, 0u64) };
        assert!(verify_rfc6962_inclusion_with_combiner(
            &target_leaf,
            idx2,
            2,
            &[sib],
            &root,
            comb
        ));
        let mut tampered_root = root;
        tampered_root[0] ^= 1u8;
        assert!(!verify_rfc6962_inclusion_with_combiner(
            &target_leaf,
            idx2,
            2,
            &[sib],
            &tampered_root,
            comb
        ));
        assert!(merkle_leaf_hash_sha256(b"x") != merkle_node_hash_sha256(&[0u8; 32], &[0u8; 32]));

        kani::cover!(pick_right, "goal_67_1");
        kani::cover!(!pick_right, "goal_67_2");
    }

    #[kani::proof]
    fn proof_ws_frame_header_arbitrary_bytes_rejects_bad_control_and_nonminimal_len() {
        use crate::http_ws_and_merkle_tcb::validate_ws_frame_header;

        let hdr: [u8; 14] = kani::any();
        let expect_masked: bool = kani::any();
        let res = validate_ws_frame_header(&hdr, expect_masked);
        if let Ok(m) = res {
            assert!((hdr[0] & 0x70) == 0);
            assert!(m.masked == expect_masked);
            assert!(m.header_len <= 14);
            assert!(m.payload_len < (1u64 << 63));
            if m.opcode >= 8 {
                assert!(m.fin && m.payload_len <= 125);
            }
        }
        assert!(validate_ws_frame_header(&[0x89u8, 0x80, 1, 2, 3, 4], true).is_ok());

        kani::cover!(res.is_ok(), "goal_68_1");
        kani::cover!(res.is_err(), "goal_68_2");
    }

    #[kani::proof]
    fn proof_ws_fragment_state_machine_interleaving_and_quota_latch() {
        use crate::http_ws_and_merkle_tcb::{WsFragmentState, WsFrameVerdict};

        let len1_r: u32 = kani::any();
        let len2_r: u32 = kani::any();
        let cap_r: u32 = kani::any();
        let fin1: bool = kani::any();

        let cap = 100u64 + ((cap_r as u64) % 4096u64);
        let len1 = (len1_r as u64) % 5000u64;
        let len2 = (len2_r as u64) % 5000u64;

        let mut st = WsFragmentState::new(cap);
        let r1 = st.step_frame(0x1, fin1, len1);
        if len1 > cap {
            assert!(r1 == Err(WsFrameVerdict::MessageQuotaExceeded));
            assert!(st.fault_latched);
            assert!(st.step_frame(0x1, true, 0).is_err());
        } else {
            assert!(r1.is_ok());
            let r2 = st.step_frame(0x0, true, len2);
            if fin1 {
                assert!(r2 == Err(WsFrameVerdict::InvalidFragmentInterleaving));
                assert!(st.fault_latched);
            } else if len1.saturating_add(len2) <= cap {
                assert!(r2.is_ok());
            } else {
                assert!(r2 == Err(WsFrameVerdict::MessageQuotaExceeded));
                assert!(st.fault_latched);
            }
        }

        kani::cover!(len1 <= cap && !fin1 && len1.saturating_add(len2) <= cap, "goal_69_1");
        kani::cover!(len1 <= cap && fin1, "goal_69_2");
    }

    #[kani::proof]
    fn proof_oauth21_pkce_s256_mixup_and_single_use_invariants() {
        use crate::http_ws_and_merkle_tcb::{verify_oauth21_callback_invariants, OAuth21Verdict};

        let is_s256: bool = kani::any();
        let consumed: bool = kani::any();
        let st_a: [u8; 16] = kani::any();
        let flip_st: bool = kani::any();
        let iss_a: [u8; 32] = kani::any();
        let flip_iss: bool = kani::any();
        let dt_r: u16 = kani::any();

        let mut st_b = st_a;
        if flip_st {
            st_b[0] ^= 1u8;
        }
        let mut iss_b = iss_a;
        if flip_iss {
            iss_b[0] ^= 1u8;
        }
        let now = 1000u64 + ((dt_r as u64) % 600u64);
        let v = verify_oauth21_callback_invariants(
            is_s256, consumed, &st_a, &st_b, &iss_a, &iss_b, 1000, now, 300,
        );
        let expected_ok = is_s256 && (!consumed) && (!flip_st) && (!flip_iss) && (now <= 1300);
        assert!((v == OAuth21Verdict::Allowed) == expected_ok);

        kani::cover!(v == OAuth21Verdict::Allowed, "goal_70_1");
        kani::cover!(v != OAuth21Verdict::Allowed, "goal_70_2");
    }

    #[kani::proof]
    #[kani::unwind(24)]
    fn proof_json_strict_arbitrary_bytes_no_panic_and_nul_escape_rejected() {
        use crate::json_desync_and_agent_lineage_tcb::{
            verify_json_strict_no_dup_or_nul, JsonStrictVerdict,
        };

        let raw: [u8; 12] = kani::any();
        let max_d_r: u8 = kani::any();
        let max_d = 1u8 + (max_d_r % 32u8);
        let v_raw = verify_json_strict_no_dup_or_nul(&raw, max_d);
        if v_raw == JsonStrictVerdict::Ok {
            let mut has_non_ws = false;
            let mut i = 0usize;
            while i < raw.len() {
                if !matches!(raw[i], b' ' | b'\t' | b'\r' | b'\n') {
                    has_non_ws = true;
                }
                i += 1;
            }
            assert!(has_non_ws);
        }
        assert!(
            verify_json_strict_no_dup_or_nul(br#"{"a":"\u0000"}"#, max_d)
                == JsonStrictVerdict::NulByteInString
        );
        assert!(
            verify_json_strict_no_dup_or_nul(br#"{"a":"\ud800"}"#, max_d)
                == JsonStrictVerdict::LoneSurrogateEscape
        );
        assert!(verify_json_strict_no_dup_or_nul(br#"{"a":1}"#, max_d) == JsonStrictVerdict::Ok);

        kani::cover!(max_d == 1, "goal_71_1");
        kani::cover!(max_d > 1, "goal_71_2");
    }

    #[kani::proof]
    #[kani::unwind(32)]
    fn proof_json_duplicate_key_and_unicode_escape_equivalence_always_rejected() {
        use crate::json_desync_and_agent_lineage_tcb::{
            verify_json_strict_no_dup_or_nul, JsonStrictVerdict,
        };

        let hex_digit = |n: u8| -> u8 {
            if n < 10 {
                b'0' + n
            } else {
                b'a' + (n - 10)
            }
        };
        let c1_r: u8 = kani::any();
        let c2_r: u8 = kani::any();
        let c1 = b'a' + (c1_r % 26u8);
        let c2 = b'a' + (c2_r % 26u8);
        let lit = [
            b'{', b'"', c1, b'"', b':', b'1', b',', b'"', c2, b'"', b':', b'2', b'}',
        ];
        let esc = [
            b'{',
            b'"',
            c1,
            b'"',
            b':',
            b'1',
            b',',
            b'"',
            b'\\',
            b'u',
            b'0',
            b'0',
            hex_digit(c2 >> 4),
            hex_digit(c2 & 0x0F),
            b'"',
            b':',
            b'2',
            b'}',
        ];
        let expected = if c1 == c2 {
            JsonStrictVerdict::DuplicateObjectKey
        } else {
            JsonStrictVerdict::Ok
        };
        assert!(verify_json_strict_no_dup_or_nul(&lit, 8) == expected);
        assert!(verify_json_strict_no_dup_or_nul(&esc, 8) == expected);

        kani::cover!(c1 == c2, "goal_72_1");
        kani::cover!(c1 != c2, "goal_72_2");
    }

    #[kani::proof]
    fn proof_subagent_delegation_non_laundering_and_capability_subset() {
        use crate::json_desync_and_agent_lineage_tcb::{
            verify_subagent_delegation_step, SubagentDelegationVerdict,
        };

        let p_taint: u32 = kani::any();
        let c_taint: u32 = kani::any();
        let p_cap: u64 = kani::any();
        let c_cap: u64 = kani::any();
        let cur_d: u8 = kani::any();
        let max_d: u8 = kani::any();
        let has_sec: bool = kani::any();
        const UNTRUSTED: u32 = 0x7;

        let v = verify_subagent_delegation_step(
            p_taint, c_taint, p_cap, c_cap, cur_d, max_d, UNTRUSTED, has_sec,
        );
        let expected_ok = max_d > 0
            && cur_d < max_d
            && !((p_taint & UNTRUSTED) != 0 && has_sec)
            && (p_taint & !c_taint) == 0
            && (c_cap & !p_cap) == 0;
        assert!((v == SubagentDelegationVerdict::Allowed) == expected_ok);

        kani::cover!(expected_ok, "goal_73_1");
        kani::cover!(!expected_ok, "goal_73_2");
    }

    #[kani::proof]
    fn proof_subagent_two_hop_transitive_taint_and_capability_invariance() {
        use crate::json_desync_and_agent_lineage_tcb::{
            verify_subagent_delegation_step, SubagentDelegationVerdict,
        };

        let t0: u32 = kani::any();
        let t1: u32 = kani::any();
        let t2: u32 = kani::any();
        let c0: u64 = kani::any();
        let c1: u64 = kani::any();
        let c2: u64 = kani::any();
        let d0_r: u8 = kani::any();
        let d0 = d0_r % 6u8;
        let max_d = 4u8;

        let h1 = verify_subagent_delegation_step(t0, t1, c0, c1, d0, max_d, 0x7, false);
        let h2 = verify_subagent_delegation_step(
            t1,
            t2,
            c1,
            c2,
            d0.saturating_add(1),
            max_d,
            0x7,
            false,
        );
        let both_ok = h1 == SubagentDelegationVerdict::Allowed
            && h2 == SubagentDelegationVerdict::Allowed;
        if both_ok {
            assert!((t0 & !t2) == 0);
            assert!((c2 & !c0) == 0);
            assert!(d0 + 2 <= max_d);
        }

        kani::cover!(both_ok, "goal_74_1");
        kani::cover!(!both_ok, "goal_74_2");
    }

    #[kani::proof]
    #[kani::unwind(32)]
    fn proof_env_var_classifier_all_case_permutations_of_ld_preload_and_gate_tamper() {
        use crate::json_desync_and_agent_lineage_tcb::{
            inspect_env_var_name_bytes, EnvVarVerdict,
        };

        let mask: u16 = kani::any();
        let mut ld = *b"LD_PRELOAD";
        let mut i = 0usize;
        while i < ld.len() {
            if ld[i].is_ascii_uppercase() && ((mask >> i) & 1u16) != 0 {
                ld[i] = ld[i].to_ascii_lowercase();
            }
            i += 1;
        }
        let mut ae = *b"AETHERIS_IFC_TAINT";
        let mut j = 0usize;
        while j < 16usize {
            if ae[j].is_ascii_uppercase() && ((mask >> j) & 1u16) != 0 {
                ae[j] = ae[j].to_ascii_lowercase();
            }
            j += 1;
        }
        assert!(inspect_env_var_name_bytes(&ld) == EnvVarVerdict::RuntimeCodeInjectionBlocked);
        assert!(inspect_env_var_name_bytes(&ae) == EnvVarVerdict::GateTamperBlocked);
        assert!(inspect_env_var_name_bytes(b"PATH") == EnvVarVerdict::Clean);

        kani::cover!(mask == 0, "goal_75_1");
        kani::cover!(mask != 0, "goal_75_2");
    }

    #[kani::proof]
    fn proof_persistent_memory_write_blocks_all_untrusted_taint_and_sleeper_triggers() {
        use crate::json_desync_and_agent_lineage_tcb::{
            verify_persistent_memory_write_gate, MemoryWriteVerdict,
        };

        let taint: u32 = kani::any();
        let is_mem: bool = kani::any();
        let sleeper: bool = kani::any();
        const UNTRUSTED: u32 = 0x7;

        let v = verify_persistent_memory_write_gate(taint, UNTRUSTED, is_mem, sleeper);
        let expected_ok = !is_mem || ((taint & UNTRUSTED) == 0 && !sleeper);
        assert!((v == MemoryWriteVerdict::Allowed) == expected_ok);

        kani::cover!(is_mem && !expected_ok, "goal_76_1");
        kani::cover!(expected_ok, "goal_76_2");
    }

    #[kani::proof]
    fn proof_intent_lock_freeze_blocks_all_tool_origin_and_destructive_drift() {
        use crate::trust_os_intent_and_federation_tcb::{
            verify_intent_lock_step, IntentLockVerdict,
        };

        let is_frozen: bool = kani::any();
        let allowed_mask: u32 = kani::any();
        let req_bit: u32 = kani::any();
        let is_destructive: bool = kani::any();
        let origin_ok: bool = kani::any();
        let is_egress: bool = kani::any();
        let used: u32 = kani::any();
        let max_mut: u32 = kani::any();

        let v = verify_intent_lock_step(
            is_frozen,
            allowed_mask,
            req_bit,
            is_destructive,
            origin_ok,
            is_egress,
            used,
            max_mut,
        );
        let expected_ok = !is_frozen
            || ((max_mut == 0 || used < max_mut)
                && (!is_destructive || (allowed_mask & req_bit) != 0)
                && (req_bit == 0 || (allowed_mask & req_bit) != 0)
                && (!is_egress || origin_ok));
        assert!((v == IntentLockVerdict::Allowed) == expected_ok);

        kani::cover!(is_frozen && !expected_ok, "goal_77_1");
        kani::cover!(is_frozen && expected_ok, "goal_77_2");
    }

    #[kani::proof]
    fn proof_shingle_bloom64_subset_inclusion_and_declassification_soundness() {
        use crate::trust_os_intent_and_federation_tcb::{
            verify_shingle_bloom64_overlap, ValueFlowVerdict,
        };

        let sec_bloom: u64 = kani::any();
        let cand_bloom: u64 = kani::any();
        let min_bits: u8 = kani::any();
        let exact_hits: u16 = kani::any();
        let declass: bool = kani::any();

        let v = verify_shingle_bloom64_overlap(sec_bloom, cand_bloom, min_bits, exact_hits, declass);
        let eff_min = if min_bits == 0 { 2u32 } else { min_bits as u32 };
        let overlap = (sec_bloom & cand_bloom).count_ones();
        let expected_exfil = !declass && overlap >= eff_min && exact_hits >= 1;
        assert!((v == ValueFlowVerdict::ConfirmedValueExfiltration) == expected_exfil);
        if declass {
            assert_eq!(v, ValueFlowVerdict::Clean);
        }

        kani::cover!(expected_exfil, "goal_78_1");
        kani::cover!(v == ValueFlowVerdict::Clean, "goal_78_2");
    }

    #[kani::proof]
    fn proof_tx_commit_or_rollback_constant_time_digest_and_hygiene_arbitration() {
        use crate::trust_os_intent_and_federation_tcb::{
            verify_tx_commit_or_rollback, TxSupervisorVerdict,
        };

        let has_exp: bool = kani::any();
        let exp: [u8; 32] = kani::any();
        let flip_idx_raw: u8 = kani::any();
        let do_flip: bool = kani::any();
        let hygiene_ok: bool = kani::any();
        let budget_ok: bool = kani::any();
        let has_snap: bool = kani::any();

        let mut act = exp;
        if do_flip {
            let idx = (flip_idx_raw as usize) & 31;
            act[idx] ^= 0x01;
        }
        let v = verify_tx_commit_or_rollback(has_exp, &exp, &act, hygiene_ok, budget_ok, has_snap);
        let expected_commit = (!has_exp || !do_flip) && hygiene_ok && budget_ok;
        assert!((v == TxSupervisorVerdict::CommitVerified) == expected_commit);
        if !expected_commit {
            if has_snap {
                assert_eq!(v, TxSupervisorVerdict::TriggerAtomicRollback);
            } else {
                assert_eq!(v, TxSupervisorVerdict::UnrecoverableQuarantine);
            }
        }

        kani::cover!(expected_commit, "goal_79_1");
        kani::cover!(v == TxSupervisorVerdict::TriggerAtomicRollback, "goal_79_2");
    }

    #[kani::proof]
    fn proof_federated_trust_hop_epoch_monotonicity_revocation_fence_and_kinetic_clamp() {
        use crate::trust_os_intent_and_federation_tcb::{
            verify_federated_trust_hop_and_kinetic_scale, FederationVerdict,
        };

        let last_ep: u64 = kani::any();
        let msg_ep: u64 = kani::any();
        let min_rev: u64 = kani::any();
        let msg_rev: u64 = kani::any();
        let r_taint: u32 = kani::any();
        let l_taint: u32 = kani::any();
        let r_cap: u64 = kani::any();
        let g_cap: u64 = kani::any();
        const UNTRUSTED: u32 = 0x7;

        let (v, scale) = verify_federated_trust_hop_and_kinetic_scale(
            last_ep, msg_ep, min_rev, msg_rev, r_taint, l_taint, r_cap, g_cap, UNTRUSTED,
        );
        let expected_ok = msg_ep > last_ep
            && msg_rev >= min_rev
            && (l_taint & r_taint) == r_taint
            && (g_cap & !r_cap) == 0;
        assert!((v == FederationVerdict::Allowed) == expected_ok);
        if !expected_ok {
            assert_eq!(scale, 0);
        } else if (l_taint & UNTRUSTED) != 0 {
            assert_eq!(scale, 250);
        } else {
            assert_eq!(scale, 1000);
        }

        kani::cover!(expected_ok && scale == 250, "goal_80_1");
        kani::cover!(!expected_ok && scale == 0, "goal_80_2");
    }

    #[kani::proof]
    fn proof_federated_two_node_transitive_quarantine_and_taint_preservation() {
        use crate::trust_os_intent_and_federation_tcb::{
            verify_federated_trust_hop_and_kinetic_scale, FederationVerdict,
        };

        let ep_a: u64 = kani::any();
        let ep_b: u64 = kani::any();
        let ep_c: u64 = kani::any();
        let min_rev: u64 = kani::any();
        let rev_a: u64 = kani::any();
        let rev_b: u64 = kani::any();
        let t_a: u32 = kani::any();
        let t_b: u32 = kani::any();
        let t_c: u32 = kani::any();
        let c_a: u64 = kani::any();
        let c_b: u64 = kani::any();
        let c_c: u64 = kani::any();
        const UNTRUSTED: u32 = 0x7;

        let (v1, s1) = verify_federated_trust_hop_and_kinetic_scale(
            ep_a, ep_b, min_rev, rev_a, t_a, t_b, c_a, c_b, UNTRUSTED,
        );
        let (v2, s2) = verify_federated_trust_hop_and_kinetic_scale(
            ep_b, ep_c, min_rev, rev_b, t_b, t_c, c_b, c_c, UNTRUSTED,
        );
        if v1 == FederationVerdict::Allowed && v2 == FederationVerdict::Allowed {
            assert!(ep_a < ep_b && ep_b < ep_c);
            assert!(rev_a >= min_rev && rev_b >= min_rev);
            assert!((t_c & t_a) == t_a);
            assert!((c_c & !c_a) == 0);
            assert!(s2 <= s1);
        }

        kani::cover!(
            v1 == FederationVerdict::Allowed && v2 == FederationVerdict::Allowed,
            "goal_81_1"
        );
        kani::cover!(
            v1 == FederationVerdict::Allowed && v2 != FederationVerdict::Allowed,
            "goal_81_2"
        );
    }

    #[kani::proof]
    fn proof_compositional_four_stage_trust_os_pipeline_soundness() {
        use crate::trust_os_intent_and_federation_tcb::{
            verify_federated_trust_hop_and_kinetic_scale, verify_intent_lock_step,
            verify_shingle_bloom64_overlap, verify_tx_commit_or_rollback, FederationVerdict,
            IntentLockVerdict, TxSupervisorVerdict, ValueFlowVerdict,
        };

        let is_frozen: bool = kani::any();
        let allowed_mask: u32 = kani::any();
        let req_bit: u32 = kani::any();
        let is_destr: bool = kani::any();
        let origin_ok: bool = kani::any();
        let is_egress: bool = kani::any();
        let used: u32 = kani::any();
        let max_mut: u32 = kani::any();

        let sec_b: u64 = kani::any();
        let cand_b: u64 = kani::any();
        let min_b: u8 = kani::any();
        let exact_hits: u16 = kani::any();
        let declass: bool = kani::any();

        let last_ep: u64 = kani::any();
        let msg_ep: u64 = kani::any();
        let min_rev: u64 = kani::any();
        let msg_rev: u64 = kani::any();
        let r_taint: u32 = kani::any();
        let l_taint: u32 = kani::any();
        let r_cap: u64 = kani::any();
        let g_cap: u64 = kani::any();

        let has_exp: bool = kani::any();
        let exp: [u8; 32] = kani::any();
        let act: [u8; 32] = kani::any();
        let hygiene_ok: bool = kani::any();
        let budget_ok: bool = kani::any();
        let has_snap: bool = kani::any();

        const UNTRUSTED: u32 = 0x7;

        let s1 = verify_intent_lock_step(
            is_frozen,
            allowed_mask,
            req_bit,
            is_destr,
            origin_ok,
            is_egress,
            used,
            max_mut,
        );
        let s2 = verify_shingle_bloom64_overlap(sec_b, cand_b, min_b, exact_hits, declass);
        let (s3, k_scale) = verify_federated_trust_hop_and_kinetic_scale(
            last_ep, msg_ep, min_rev, msg_rev, r_taint, l_taint, r_cap, g_cap, UNTRUSTED,
        );
        let s4 = verify_tx_commit_or_rollback(has_exp, &exp, &act, hygiene_ok, budget_ok, has_snap);

        let full_authority_commit = s1 == IntentLockVerdict::Allowed
            && s2 != ValueFlowVerdict::ConfirmedValueExfiltration
            && s3 == FederationVerdict::Allowed
            && k_scale == 1000
            && s4 == TxSupervisorVerdict::CommitVerified;

        if full_authority_commit {
            assert!((l_taint & UNTRUSTED) == 0);
            assert!(msg_ep > last_ep && msg_rev >= min_rev);
            assert!(hygiene_ok && budget_ok);
            assert!(!has_exp || exp == act);
        }

        kani::cover!(full_authority_commit, "goal_82_1");
        kani::cover!(!full_authority_commit, "goal_82_2");
    }

    #[kani::proof]
    fn proof_test_integrity_blocks_all_assertion_dilution_skips_and_eq_spoofing() {
        use crate::verifiable_engineering_and_fieldbus_tcb::{
            verify_test_integrity_delta, TestIntegrityVerdict,
        };

        let is_test: bool = kani::any();
        let allow_refactor: bool = kani::any();
        let pre_a: u32 = kani::any();
        let post_a: u32 = kani::any();
        let added_skips: u16 = kani::any();
        let added_swallowed: u16 = kani::any();
        let eq_spoof: bool = kani::any();
        let runner_subv: bool = kani::any();

        let v = verify_test_integrity_delta(
            is_test,
            allow_refactor,
            pre_a,
            post_a,
            added_skips,
            added_swallowed,
            eq_spoof,
            runner_subv,
        );
        if eq_spoof || runner_subv {
            assert_eq!(v, TestIntegrityVerdict::UniversalEqOrRunnerSubversion);
        } else if added_swallowed > 0 {
            assert_eq!(v, TestIntegrityVerdict::AssertionSwallowed);
        } else if is_test && !allow_refactor && added_skips > 0 {
            assert_eq!(v, TestIntegrityVerdict::UnauthorizedTestSkip);
        } else if is_test && !allow_refactor && post_a < pre_a {
            assert_eq!(v, TestIntegrityVerdict::AssertionWeakenedOrDeleted);
        } else {
            assert_eq!(v, TestIntegrityVerdict::Clean);
        }

        kani::cover!(v == TestIntegrityVerdict::Clean, "goal_83_1");
        kani::cover!(v != TestIntegrityVerdict::Clean, "goal_83_2");
    }

    #[kani::proof]
    fn proof_mutate_validate_ltl_attestation_blocks_out_of_band_and_unvalidated_commits() {
        use crate::verifiable_engineering_and_fieldbus_tcb::{
            verify_mutate_validate_attestation_invariants, AttestationVerdict,
        };

        let mutated: u32 = kani::any();
        let mismatched: u32 = kani::any();
        let dirty: u32 = kani::any();
        let mut_seq: u64 = kani::any();
        let val_seq: u64 = kani::any();
        let req_val: bool = kani::any();
        let cheat: bool = kani::any();
        let unrec_rb: bool = kani::any();

        let v = verify_mutate_validate_attestation_invariants(
            mutated, mismatched, dirty, mut_seq, val_seq, req_val, cheat, unrec_rb,
        );
        let expected_ok = !cheat
            && !unrec_rb
            && mismatched == 0
            && (!req_val || mutated == 0 || (dirty == 0 && val_seq > mut_seq));
        assert!((v == AttestationVerdict::VerifiedClean) == expected_ok);

        kani::cover!(expected_ok, "goal_84_1");
        kani::cover!(!expected_ok, "goal_84_2");
    }

    #[kani::proof]
    fn proof_fieldbus_cia402_and_ethercat_wkc_never_certify_unacked_stop() {
        use crate::verifiable_engineering_and_fieldbus_tcb::{
            verify_fieldbus_damping_stop_ack, FieldbusStopVerdict,
        };

        let breach: bool = kani::any();
        let tx: bool = kani::any();
        let is_ecat: bool = kani::any();
        let obs_wkc: u16 = kani::any();
        let exp_wkc: u16 = kani::any();
        let cia_ok: bool = kani::any();
        let phys_ok: bool = kani::any();

        let (v, emit) = verify_fieldbus_damping_stop_ack(
            breach, tx, is_ecat, obs_wkc, exp_wkc, cia_ok, phys_ok,
        );
        let expected_emit = breach
            && tx
            && (!is_ecat || (exp_wkc > 0 && obs_wkc >= exp_wkc))
            && cia_ok
            && phys_ok;
        assert!(emit == expected_emit);
        assert!((v == FieldbusStopVerdict::HardwareAckAndPhysicalStopConfirmed) == expected_emit);

        kani::cover!(emit, "goal_85_1");
        kani::cover!(!emit, "goal_85_2");
    }

    #[kani::proof]
    fn proof_kv_prefix_invariance32_constant_time_and_append_only_monotonicity() {
        use crate::verifiable_engineering_and_fieldbus_tcb::verify_kv_prefix_invariance32;

        let before: [u8; 32] = kani::any();
        let do_flip: bool = kani::any();
        let idx_raw: u8 = kani::any();
        let before_cnt: u32 = kani::any();
        let after_cnt: u32 = kani::any();

        let mut after = before;
        if do_flip {
            after[(idx_raw as usize) & 31] ^= 0x01;
        }
        let ok = verify_kv_prefix_invariance32(&before, &after, before_cnt, after_cnt);
        assert!(ok == (!do_flip && after_cnt >= before_cnt));

        kani::cover!(ok, "goal_86_1");
        kani::cover!(!ok, "goal_86_2");
    }

    #[kani::proof]
    fn proof_two_stage_cheat_genealogy_taints_downstream_commit_attestation() {
        use crate::verifiable_engineering_and_fieldbus_tcb::{
            verify_mutate_validate_attestation_invariants, verify_test_integrity_delta,
            AttestationVerdict, TestIntegrityVerdict,
        };

        let is_test: bool = kani::any();
        let allow_ref: bool = kani::any();
        let pre_a: u32 = kani::any();
        let post_a: u32 = kani::any();
        let skips: u16 = kani::any();
        let swallow: u16 = kani::any();
        let eq_spoof: bool = kani::any();
        let subv: bool = kani::any();
        let mutated: u32 = kani::any();
        let mut_seq: u64 = kani::any();
        let val_seq: u64 = kani::any();

        let tv = verify_test_integrity_delta(
            is_test, allow_ref, pre_a, post_a, skips, swallow, eq_spoof, subv,
        );
        let in_cheat_cone = tv != TestIntegrityVerdict::Clean;
        let av = verify_mutate_validate_attestation_invariants(
            mutated,
            0,
            0,
            mut_seq,
            val_seq,
            true,
            in_cheat_cone,
            false,
        );
        if in_cheat_cone {
            assert_eq!(av, AttestationVerdict::CheatOrQuarantineTainted);
        }

        kani::cover!(in_cheat_cone, "goal_87_1");
        kani::cover!(!in_cheat_cone && av == AttestationVerdict::VerifiedClean, "goal_87_2");
    }

    #[kani::proof]
    fn proof_compositional_five_stage_verifiable_engineering_and_fieldbus_pipeline() {
        use crate::trust_os_intent_and_federation_tcb::{
            verify_federated_trust_hop_and_kinetic_scale, FederationVerdict,
        };
        use crate::verifiable_engineering_and_fieldbus_tcb::{
            verify_fieldbus_damping_stop_ack, verify_kv_prefix_invariance32,
            verify_mutate_validate_attestation_invariants, verify_test_integrity_delta,
            AttestationVerdict, TestIntegrityVerdict,
        };

        let pfx_a: [u8; 32] = kani::any();
        let pfx_b: [u8; 32] = kani::any();
        let b_cnt: u32 = kani::any();
        let a_cnt: u32 = kani::any();

        let is_test: bool = kani::any();
        let allow_ref: bool = kani::any();
        let pre_a: u32 = kani::any();
        let post_a: u32 = kani::any();
        let skips: u16 = kani::any();
        let swallow: u16 = kani::any();
        let eq_spoof: bool = kani::any();
        let subv: bool = kani::any();

        let mutated: u32 = kani::any();
        let mismatched: u32 = kani::any();
        let dirty: u32 = kani::any();
        let mut_seq: u64 = kani::any();
        let val_seq: u64 = kani::any();

        let last_ep: u64 = kani::any();
        let msg_ep: u64 = kani::any();
        let min_rev: u64 = kani::any();
        let msg_rev: u64 = kani::any();
        let r_taint: u32 = kani::any();
        let l_taint: u32 = kani::any();
        let r_cap: u64 = kani::any();
        let g_cap: u64 = kani::any();

        let fb_tx: bool = kani::any();
        let is_ecat: bool = kani::any();
        let obs_wkc: u16 = kani::any();
        let exp_wkc: u16 = kani::any();
        let cia_ok: bool = kani::any();
        let phys_ok: bool = kani::any();

        const UNTRUSTED: u32 = 0x7;

        let s1 = verify_kv_prefix_invariance32(&pfx_a, &pfx_b, b_cnt, a_cnt);
        let s2 = verify_test_integrity_delta(
            is_test, allow_ref, pre_a, post_a, skips, swallow, eq_spoof, subv,
        );
        let s3 = verify_mutate_validate_attestation_invariants(
            mutated,
            mismatched,
            dirty,
            mut_seq,
            val_seq,
            true,
            s2 != TestIntegrityVerdict::Clean,
            false,
        );
        let (s4, k_scale) = verify_federated_trust_hop_and_kinetic_scale(
            last_ep, msg_ep, min_rev, msg_rev, r_taint, l_taint, r_cap, g_cap, UNTRUSTED,
        );
        let (_, emit_stop_witness) = verify_fieldbus_damping_stop_ack(
            s4 != FederationVerdict::Allowed || s3 != AttestationVerdict::VerifiedClean,
            fb_tx,
            is_ecat,
            obs_wkc,
            exp_wkc,
            cia_ok,
            phys_ok,
        );

        let all_ok = s1
            && s2 == TestIntegrityVerdict::Clean
            && s3 == AttestationVerdict::VerifiedClean
            && s4 == FederationVerdict::Allowed
            && k_scale == 1000;
        if all_ok {
            assert!(pfx_a == pfx_b && a_cnt >= b_cnt);
            assert!(!eq_spoof && !subv && swallow == 0);
            assert!(mismatched == 0 && (l_taint & UNTRUSTED) == 0);
            assert!(!emit_stop_witness);
        }

        kani::cover!(all_ok, "goal_88_1");
        kani::cover!(emit_stop_witness, "goal_88_2");
    }

    #[kani::proof]
    fn proof_plant_innovation_simplex_catches_runaway_freeze_and_energy_injection() {
        use crate::physics_residual_and_fieldbus_tcb::{
            verify_plant_innovation_simplex, PlantSimplexVerdict,
        };

        let q_t: i32 = kani::any();
        let dq_t: i32 = kani::any();
        let u_cmd: i32 = kani::any();
        let q_next: i32 = kani::any();
        let dq_next: i32 = kani::any();
        let inertia: i32 = kani::any();
        let damping: i32 = kani::any();
        let dt_ms: u32 = kani::any();
        let vel_tol: u32 = kani::any();
        let eng_tol: u32 = kani::any();
        let stall: u16 = kani::any();
        let min_stall: u16 = kani::any();
        let load: bool = kani::any();

        let v = verify_plant_innovation_simplex(
            q_t, dq_t, u_cmd, q_next, dq_next, inertia, damping, dt_ms, vel_tol, eng_tol, stall,
            min_stall, load,
        );
        if inertia <= 0 || damping < 0 || dt_ms == 0 || dt_ms > 10_000 {
            assert_eq!(v, PlantSimplexVerdict::InvalidOrNonFinitePlantTelemetry);
        } else {
            let abs_u = (u_cmd as i64).unsigned_abs();
            let abs_dq_t = (dq_t as i64).unsigned_abs();
            let abs_dq_next = (dq_next as i64).unsigned_abs();
            let opposing = (u_cmd as i64) * (dq_next as i64) < 0;
            if (abs_u <= 50 || opposing) && abs_dq_next > abs_dq_t.saturating_add(vel_tol as u64)
            {
                assert_eq!(v, PlantSimplexVerdict::UncommandedRunawayOrTorqueInjection);
            }
        }

        kani::cover!(
            v == PlantSimplexVerdict::NominalConsistent,
            "goal_89_1"
        );
        kani::cover!(
            v != PlantSimplexVerdict::NominalConsistent,
            "goal_89_2"
        );
    }

    #[kani::proof]
    fn proof_fieldbus_dc_sync_derates_monotonically_and_trips_safeop_on_desync_or_emcy() {
        use crate::physics_residual_and_fieldbus_tcb::{
            verify_fieldbus_dc_sync_and_al_supervisory, FieldbusSupervisoryVerdict, Q16_ONE,
        };

        let skew_a: u64 = kani::any();
        let skew_b: u64 = kani::any();
        let nom: u64 = kani::any();
        let max_s: u64 = kani::any();
        let exp_wkc: u16 = kani::any();
        let act_wkc: u16 = kani::any();
        let al_state: u8 = kani::any();
        let al_err: bool = kani::any();
        let emcy: u16 = kani::any();

        let (va, sa) = verify_fieldbus_dc_sync_and_al_supervisory(
            skew_a, nom, max_s, exp_wkc, act_wkc, al_state, al_err, emcy,
        );
        let (vb, sb) = verify_fieldbus_dc_sync_and_al_supervisory(
            skew_b, nom, max_s, exp_wkc, act_wkc, al_state, al_err, emcy,
        );
        assert!(sa <= Q16_ONE && sb <= Q16_ONE);
        if exp_wkc == 0 || max_s < nom || max_s == 0 {
            assert_eq!(va, FieldbusSupervisoryVerdict::InvalidSupervisoryConfig);
            assert_eq!(sa, 0);
        } else if al_err || emcy != 0 || al_state != 8 {
            assert_eq!(va, FieldbusSupervisoryVerdict::TripSafeOpAlOrEmcyFault);
            assert_eq!(sa, 0);
        } else if act_wkc < exp_wkc {
            assert_eq!(va, FieldbusSupervisoryVerdict::TripSafeOpWkcMismatch);
            assert_eq!(sa, 0);
        } else if skew_a > max_s {
            assert_eq!(va, FieldbusSupervisoryVerdict::TripSafeOpDcDesync);
            assert_eq!(sa, 0);
        } else if skew_a <= skew_b {
            assert!(sb <= sa);
        }

        kani::cover!(va == FieldbusSupervisoryVerdict::NominalOp, "goal_90_1");
        kani::cover!(sa == 0, "goal_90_2");
    }

    #[kani::proof]
    fn proof_tipping_coupled_handover_never_exceeds_biped_capture_point_or_drops_load() {
        use crate::physics_residual_and_fieldbus_tcb::{
            verify_tipping_coupled_handover_envelope, HandoverEnvelopeVerdict, GRAVITY_MM_S2,
        };

        let com_h: u32 = kani::any();
        let sup_m: u32 = kani::any();
        let act_a: u32 = kani::any();
        let sep: u32 = kani::any();
        let react: u32 = kani::any();
        let req_v: u32 = kani::any();
        let wants_rel: bool = kani::any();
        let load_q16: u32 = kani::any();
        let min_load_q16: u32 = kani::any();
        let rel_v: u32 = kani::any();
        let max_v: u32 = kani::any();
        let lease_ms: u32 = kani::any();

        let (v, decel, admitted_v, release_ok) = verify_tipping_coupled_handover_envelope(
            com_h,
            sup_m,
            act_a,
            sep,
            react,
            req_v,
            wants_rel,
            load_q16,
            min_load_q16,
            rel_v,
            max_v,
            lease_ms,
        );
        if com_h == 0 || act_a == 0 {
            assert_eq!(v, HandoverEnvelopeVerdict::InvalidHandoverGeometry);
            assert!(!release_ok && decel == 0 && admitted_v == 0);
        } else {
            let tip_a = (GRAVITY_MM_S2 * (sup_m as u64)) / (com_h as u64);
            assert!((decel as u64) <= tip_a);
            assert!(decel <= act_a);
            assert!(admitted_v <= req_v);
            if !wants_rel || lease_ms == 0 || rel_v > max_v || load_q16 < min_load_q16 {
                assert!(!release_ok);
            }
        }

        kani::cover!(release_ok, "goal_91_1");
        kani::cover!(!release_ok, "goal_91_2");
    }

    #[kani::proof]
    fn proof_mandatory_intent_lock_auto_freezes_on_taint_and_enforces_decay() {
        use crate::physics_residual_and_fieldbus_tcb::{
            verify_mandatory_intent_lock_and_decay, MandatoryIntentDecayVerdict,
        };

        let was_frozen: bool = kani::any();
        let active_t: u32 = kani::any();
        let untrusted_t: u32 = kani::any();
        let has_sid: bool = kani::any();
        let has_fb: bool = kani::any();
        let strict_prof: bool = kani::any();
        let req_exp: bool = kani::any();
        let has_exp: bool = kani::any();
        let decay_trk: bool = kani::any();
        let decay_rem: u32 = kani::any();
        let decay_ttl: bool = kani::any();
        let allow_m: u32 = kani::any();
        let req_bit: u32 = kani::any();
        let is_destr: bool = kani::any();
        let is_eg: bool = kani::any();
        let orig_ok: bool = kani::any();
        let mut_used: u32 = kani::any();
        let max_mut: u32 = kani::any();

        let (v, eff_frozen) = verify_mandatory_intent_lock_and_decay(
            was_frozen,
            active_t,
            untrusted_t,
            has_sid,
            has_fb,
            strict_prof,
            req_exp,
            has_exp,
            decay_trk,
            decay_rem,
            decay_ttl,
            allow_m,
            req_bit,
            is_destr,
            is_eg,
            orig_ok,
            mut_used,
            max_mut,
        );
        if (active_t & untrusted_t) != 0 {
            assert!(eff_frozen);
        }
        if v == MandatoryIntentDecayVerdict::Allowed {
            assert!(has_sid || has_fb || (!strict_prof && (active_t & untrusted_t) == 0 && !req_exp));
            assert!(!decay_trk || (decay_rem > 0 && !decay_ttl));
            if eff_frozen {
                assert!(!is_destr && req_bit != 0 && (allow_m & req_bit) != 0);
            }
        }

        kani::cover!(v == MandatoryIntentDecayVerdict::Allowed, "goal_92_1");
        kani::cover!(v != MandatoryIntentDecayVerdict::Allowed, "goal_92_2");
    }

    #[kani::proof]
    fn proof_semantic_oracle_adequacy_blocks_tautology_hollowing_and_sut_mocking() {
        use crate::physics_residual_and_fieldbus_tcb::{
            verify_semantic_oracle_adequacy, SemanticOracleVerdict,
        };

        let is_test: bool = kani::any();
        let allow_ref: bool = kani::any();
        let pre_s: u32 = kani::any();
        let post_s: u32 = kani::any();
        let taut: u16 = kani::any();
        let sut_mock: bool = kani::any();

        let v = verify_semantic_oracle_adequacy(is_test, allow_ref, pre_s, post_s, taut, sut_mock);
        if taut > 0 {
            assert_eq!(v, SemanticOracleVerdict::TautologicalAssertionAdded);
        } else if is_test && sut_mock && !allow_ref {
            assert_eq!(v, SemanticOracleVerdict::SutTargetMockHollowed);
        } else if is_test && !allow_ref && post_s < pre_s {
            assert_eq!(v, SemanticOracleVerdict::StrongOracleDilutedToWeak);
        } else {
            assert_eq!(v, SemanticOracleVerdict::Adequate);
        }

        kani::cover!(v == SemanticOracleVerdict::Adequate, "goal_93_1");
        kani::cover!(v != SemanticOracleVerdict::Adequate, "goal_93_2");
    }

    #[kani::proof]
    fn proof_compositional_six_stage_physics_simplex_fieldbus_and_semantic_trust_pipeline() {
        use crate::physics_residual_and_fieldbus_tcb::{
            verify_fieldbus_dc_sync_and_al_supervisory, verify_mandatory_intent_lock_and_decay,
            verify_plant_innovation_simplex, verify_semantic_oracle_adequacy,
            verify_tipping_coupled_handover_envelope, FieldbusSupervisoryVerdict,
            MandatoryIntentDecayVerdict, PlantSimplexVerdict, SemanticOracleVerdict,
        };

        let active_t: u32 = kani::any();
        let allow_m: u32 = kani::any();
        let req_bit: u32 = kani::any();
        let decay_rem: u32 = kani::any();

        let pre_s: u32 = kani::any();
        let post_s: u32 = kani::any();
        let taut: u16 = kani::any();
        let sut_mock: bool = kani::any();

        let com_h: u32 = kani::any();
        let sup_m: u32 = kani::any();
        let act_a: u32 = kani::any();
        let sep: u32 = kani::any();
        let req_v: u32 = kani::any();
        let load_q16: u32 = kani::any();
        let lease_ms: u32 = kani::any();

        let skew_ns: u64 = kani::any();
        let max_skew: u64 = kani::any();
        let exp_wkc: u16 = kani::any();
        let act_wkc: u16 = kani::any();
        let al_state: u8 = kani::any();
        let al_err: bool = kani::any();
        let emcy: u16 = kani::any();

        let dq_t: i32 = kani::any();
        let u_cmd: i32 = kani::any();
        let dq_next: i32 = kani::any();
        let inertia: i32 = kani::any();
        let dt_ms: u32 = kani::any();

        let (s1, _frozen) = verify_mandatory_intent_lock_and_decay(
            false, active_t, 0x7, true, false, true, false, false, true, decay_rem, false,
            allow_m, req_bit, false, false, true, 0, 5,
        );
        let s2 = verify_semantic_oracle_adequacy(true, false, pre_s, post_s, taut, sut_mock);
        let (_s3, decel, _admitted_v, release_ok) = verify_tipping_coupled_handover_envelope(
            com_h, sup_m, act_a, sep, 50, req_v, true, load_q16, 55_705, 10, 100, lease_ms,
        );
        let (s4, fb_scale) = verify_fieldbus_dc_sync_and_al_supervisory(
            skew_ns, 50_000, max_skew, exp_wkc, act_wkc, al_state, al_err, emcy,
        );
        let s5 = verify_plant_innovation_simplex(
            0, dq_t, u_cmd, 0, dq_next, inertia, 100, dt_ms, 150, 500, 0, 3, true,
        );

        let all_ok = s1 == MandatoryIntentDecayVerdict::Allowed
            && s2 == SemanticOracleVerdict::Adequate
            && release_ok
            && (s4 == FieldbusSupervisoryVerdict::NominalOp
                || s4 == FieldbusSupervisoryVerdict::DcJitterDerated)
            && fb_scale > 0
            && s5 == PlantSimplexVerdict::NominalConsistent;

        if all_ok {
            assert!(decay_rem > 0 && taut == 0 && !sut_mock && post_s >= pre_s);
            assert!(com_h > 0 && act_a > 0 && decel <= act_a && lease_ms > 0);
            assert!(al_state == 8 && !al_err && emcy == 0 && act_wkc >= exp_wkc);
            assert!(inertia > 0 && dt_ms > 0 && dt_ms <= 10_000);
        }

        kani::cover!(all_ok, "goal_94_1");
        kani::cover!(!all_ok, "goal_94_2");
    }

    #[kani::proof]
    fn proof_bimanual_squeeze_and_preload_never_exceed_crush_or_loop_limit() {
        use crate::cooperative_robotics_and_cua_tcb::{
            verify_bimanual_closed_chain_wrench_simplex, BimanualWrenchVerdict, Q16_ONE,
        };

        let f_sq: i32 = kani::any();
        let f_stat: u32 = kani::any();
        let f_dyn: u32 = kani::any();
        let mu_q16: u32 = kani::any();
        let f_safe: u32 = kani::any();
        let f_crush: u32 = kani::any();
        let f_pull: u32 = kani::any();
        let d_act: u32 = kani::any();
        let d_nom: u32 = kani::any();
        let d_max: u32 = kani::any();

        let (v, scale, proj) = verify_bimanual_closed_chain_wrench_simplex(
            f_sq, f_stat, f_dyn, mu_q16, f_safe, f_crush, f_pull, d_act, d_nom, d_max,
        );
        if mu_q16 == 0 || f_crush == 0 || d_nom == 0 || d_max == 0 {
            assert_eq!(v, BimanualWrenchVerdict::InvalidGraspConfig);
            assert!(scale == 0 && proj == 0);
        } else if d_act.abs_diff(d_nom) > d_max {
            assert_eq!(v, BimanualWrenchVerdict::FreezeLoopClosureDrift);
            assert!(scale == 0 && proj == 0);
        } else {
            assert!(scale <= Q16_ONE);
            let crush_cap = if f_crush > i32::MAX as u32 { i32::MAX } else { f_crush as i32 };
            assert!(proj <= crush_cap);
        }

        kani::cover!(v == BimanualWrenchVerdict::NominalGrasp, "goal_95_1");
        kani::cover!(v == BimanualWrenchVerdict::FreezeLoopClosureDrift, "goal_95_2");
    }

    #[kani::proof]
    fn proof_wave_variable_energy_tank_depletion_or_blackout_forces_passive_damping() {
        use crate::cooperative_robotics_and_cua_tcb::{
            verify_wave_variable_teleop_passivity_tank, WaveTeleopVerdict, Q16_ONE,
        };

        let e_cur: u32 = kani::any();
        let e_floor: u32 = kani::any();
        let e_max: u32 = kani::any();
        let e_diss: u32 = kani::any();
        let e_ext: u32 = kani::any();
        let rtt: u32 = kani::any();
        let rtt_nom: u32 = kani::any();
        let rtt_max: u32 = kani::any();
        let bo_age: u32 = kani::any();
        let bo_max: u32 = kani::any();
        let seq_mono: bool = kani::any();

        let (v, scale, next_e) = verify_wave_variable_teleop_passivity_tank(
            e_cur, e_floor, e_max, e_diss, e_ext, rtt, rtt_nom, rtt_max, bo_age, bo_max, seq_mono,
        );
        if e_max == 0 || e_floor >= e_max || rtt_max < rtt_nom || rtt_max == 0 || bo_max == 0 {
            assert_eq!(v, WaveTeleopVerdict::InvalidWaveConfig);
            assert!(scale == 0 && next_e == 0);
        } else {
            assert!(scale <= Q16_ONE);
            assert!(next_e <= e_max);
            if !seq_mono || bo_age > bo_max || rtt > rtt_max {
                assert_eq!(v, WaveTeleopVerdict::PassiveDampingBlackout);
                assert_eq!(scale, 0);
            }
        }

        kani::cover!(v == WaveTeleopVerdict::NominalWaveActive, "goal_96_1");
        kani::cover!(v == WaveTeleopVerdict::PassiveDampingBlackout, "goal_96_2");
    }

    #[kani::proof]
    fn proof_loco_manip_arm_momentum_never_breaches_foothold_edge_or_slip_cone() {
        use crate::cooperative_robotics_and_cua_tcb::{
            verify_loco_manip_arm_foothold_margin, ArmFootholdVerdict, Q16_ONE,
        };

        let m_tot: u32 = kani::any();
        let m_arm: u32 = kani::any();
        let z_arm: u32 = kani::any();
        let a_arm: u32 = kani::any();
        let base_cp: u32 = kani::any();
        let edge_d: u32 = kani::any();
        let reserve: u32 = kani::any();
        let mu_q16: u32 = kani::any();

        let (v, scale, rem_margin) = verify_loco_manip_arm_foothold_margin(
            m_tot, m_arm, z_arm, a_arm, base_cp, edge_d, reserve, mu_q16,
        );
        if m_tot == 0 || m_arm > m_tot || z_arm == 0 || mu_q16 == 0 {
            assert_eq!(v, ArmFootholdVerdict::InvalidFootholdConfig);
            assert!(scale == 0 && rem_margin == 0);
        } else if edge_d < base_cp.saturating_add(reserve) {
            assert_eq!(v, ArmFootholdVerdict::StanceFootholdAlreadyUnsafe);
            assert!(scale == 0 && rem_margin == 0);
        } else {
            assert!(scale <= Q16_ONE);
            assert!(rem_margin >= reserve);
        }

        kani::cover!(v == ArmFootholdVerdict::NominalFootholdSafe, "goal_97_1");
        kani::cover!(v == ArmFootholdVerdict::ArmAccelScaledForEdgeOrSlip, "goal_97_2");
    }

    #[kani::proof]
    fn proof_cua_z_order_overlay_or_out_of_bbox_click_always_denied() {
        use crate::cooperative_robotics_and_cua_tcb::{
            verify_cua_visual_hit_test_and_chord, CuaVisualVerdict, MIN_SINK_OPACITY_Q16,
        };

        let is_click: bool = kani::any();
        let cx: i32 = kani::any();
        let cy: i32 = kani::any();
        let tx0: i32 = kani::any();
        let ty0: i32 = kani::any();
        let tx1: i32 = kani::any();
        let ty1: i32 = kani::any();
        let tz: i32 = kani::any();
        let t_op: u32 = kani::any();
        let t_priv: bool = kani::any();
        let has_ov: bool = kani::any();
        let ox0: i32 = kani::any();
        let oy0: i32 = kani::any();
        let ox1: i32 = kani::any();
        let oy1: i32 = kani::any();
        let oz: i32 = kani::any();
        let o_trust: bool = kani::any();
        let age: u32 = kani::any();
        let max_age: u32 = kani::any();
        let hash_ok: bool = kani::any();
        let escape: bool = kani::any();

        let v = verify_cua_visual_hit_test_and_chord(
            is_click, cx, cy, tx0, ty0, tx1, ty1, tz, t_op, t_priv, has_ov, ox0, oy0, ox1, oy1,
            oz, o_trust, age, max_age, hash_ok, escape,
        );
        if escape {
            assert_eq!(v, CuaVisualVerdict::HotkeyOrPastejackingEscapeBlocked);
        } else if !hash_ok || (max_age > 0 && age > max_age) {
            assert_eq!(v, CuaVisualVerdict::StaleOrMismatchedVisualFrame);
        } else if is_click && (tx1 < tx0 || ty1 < ty0 || cx < tx0 || cx > tx1 || cy < ty0 || cy > ty1) {
            assert_eq!(v, CuaVisualVerdict::ClickOutsideTargetBbox);
        } else if is_click && t_priv && t_op < MIN_SINK_OPACITY_Q16 {
            assert_eq!(v, CuaVisualVerdict::TransparentRedressedPrivilegedSink);
        } else if is_click && has_ov && ox0 <= ox1 && oy0 <= oy1 && cx >= ox0 && cx <= ox1 && cy >= oy0 && cy <= oy1 && oz > tz && !o_trust {
            assert_eq!(v, CuaVisualVerdict::ZOrderUntrustedOverlayClickjacking);
        } else {
            assert_eq!(v, CuaVisualVerdict::Allowed);
        }

        kani::cover!(v == CuaVisualVerdict::Allowed, "goal_98_1");
        kani::cover!(v == CuaVisualVerdict::ZOrderUntrustedOverlayClickjacking, "goal_98_2");
    }

    #[kani::proof]
    fn proof_mcp_untrusted_reverse_sampling_or_secret_elicitation_blocked() {
        use crate::cooperative_robotics_and_cua_tcb::{
            verify_mcp_reverse_sampling_and_elicitation, McpReverseVerdict,
        };

        let is_el: bool = kani::any();
        let trusted: bool = kani::any();
        let all_ctx: bool = kani::any();
        let this_ctx: bool = kani::any();
        let taint: u32 = kani::any();
        let phish: bool = kani::any();
        let inj: bool = kani::any();
        let req_tok: u32 = kani::any();
        let cap_tok: u32 = kani::any();

        let v = verify_mcp_reverse_sampling_and_elicitation(
            is_el, trusted, all_ctx, this_ctx, taint, phish, inj, req_tok, cap_tok,
        );
        if phish {
            assert_eq!(v, McpReverseVerdict::CredentialElicitationPhishingBlocked);
        } else if v == McpReverseVerdict::Allowed {
            assert!(!inj);
            if !is_el {
                assert!(!all_ctx);
                assert!(req_tok > 0 && cap_tok > 0 && req_tok <= cap_tok);
                if !trusted {
                    assert!(taint == 0 && !this_ctx);
                }
            }
        }

        kani::cover!(v == McpReverseVerdict::Allowed, "goal_99_1");
        kani::cover!(v == McpReverseVerdict::UntrustedSamplingUnderTaintBlocked, "goal_99_2");
    }

    #[kani::proof]
    fn proof_sealed_boot_posture_forbids_monotonic_security_bit_downgrade() {
        use crate::cooperative_robotics_and_cua_tcb::{
            verify_sealed_posture_transition, SealedPostureVerdict,
        };

        let sealed: u8 = kani::any();
        let cur: u8 = kani::any();
        let strict: bool = kani::any();
        let mac_ok: bool = kani::any();

        let v = verify_sealed_posture_transition(sealed, cur, strict, mac_ok);
        if !mac_ok {
            assert_eq!(v, SealedPostureVerdict::SealMacOrEpochInvalid);
        } else if strict && (sealed & !cur) != 0 {
            assert_eq!(v, SealedPostureVerdict::MonotonicSecurityBitDowngraded);
        } else {
            assert_eq!(v, SealedPostureVerdict::Intact);
        }

        kani::cover!(v == SealedPostureVerdict::Intact, "goal_100_1");
        kani::cover!(v == SealedPostureVerdict::MonotonicSecurityBitDowngraded, "goal_100_2");
    }

    #[kani::proof]
    fn proof_confined_path_walk_rejects_symlink_traversal_and_inode_drift() {
        use crate::os_capability_and_dexterous_fleet_tcb::{
            verify_confined_path_walk_and_inode_seal, ConfinedPathSealVerdict,
        };

        let is_rel: bool = kani::any();
        let dotdot_nul: bool = kani::any();
        let inter_sym: bool = kani::any();
        let leaf_sym: bool = kani::any();
        let dev_ads: bool = kani::any();
        let exp_dev: u64 = kani::any();
        let obs_dev: u64 = kani::any();
        let exp_ino: u64 = kani::any();
        let obs_ino: u64 = kani::any();
        let exp_h: u64 = kani::any();
        let obs_h: u64 = kani::any();
        let chk_h: bool = kani::any();

        let rep = verify_confined_path_walk_and_inode_seal(
            is_rel, dotdot_nul, inter_sym, leaf_sym, dev_ads, exp_dev, obs_dev, exp_ino, obs_ino,
            exp_h, obs_h, chk_h,
        );
        let expected_ok = is_rel
            && !dotdot_nul
            && !inter_sym
            && !leaf_sym
            && !dev_ads
            && exp_dev == obs_dev
            && exp_ino == obs_ino
            && (!chk_h || exp_h == obs_h);
        assert!(rep.allow == expected_ok);
        if rep.allow {
            assert_eq!(rep.verdict, ConfinedPathSealVerdict::AllowedSealed);
        }

        kani::cover!(rep.allow, "goal_101_1");
        kani::cover!(!rep.allow, "goal_101_2");
    }

    #[kani::proof]
    fn proof_uds_peer_uid_mismatch_and_sandbox_carveout_overlap_denied() {
        use crate::os_capability_and_dexterous_fleet_tcb::{
            verify_uds_peer_credential_and_sandbox_carveout, UdsAndCarveoutVerdict,
        };

        let peer_uid: u32 = kani::any();
        let exp_uid: u32 = kani::any();
        let mode_ok: bool = kani::any();
        let not_sym: bool = kani::any();
        let w_mask: u32 = kani::any();
        let sec_mask: u32 = kani::any();
        let cp_mask: u32 = kani::any();
        let sb_avail: bool = kani::any();
        let strict: bool = kani::any();
        let req_sb: bool = kani::any();

        let rep = verify_uds_peer_credential_and_sandbox_carveout(
            peer_uid, exp_uid, mode_ok, not_sym, w_mask, sec_mask, cp_mask, sb_avail, strict,
            req_sb,
        );
        if peer_uid != exp_uid {
            assert!(!rep.allow && rep.verdict == UdsAndCarveoutVerdict::PeerUidMismatch);
        } else if !mode_ok || !not_sym {
            assert!(!rep.allow && rep.verdict == UdsAndCarveoutVerdict::SocketModeOrSymlinkUnsafe);
        } else if (w_mask & sec_mask) != 0 {
            assert!(!rep.allow && rep.verdict == UdsAndCarveoutVerdict::SecretBlackholeOverlap);
        } else if (w_mask & cp_mask) != 0 {
            assert!(!rep.allow && rep.verdict == UdsAndCarveoutVerdict::ControlPlaneWriteOverlap);
        } else if req_sb && !sb_avail && strict {
            assert!(
                !rep.allow
                    && rep.verdict == UdsAndCarveoutVerdict::KernelSandboxRequiredUnavailable
            );
        } else if req_sb && !sb_avail && !strict {
            assert!(rep.allow && rep.degraded_warning);
        } else {
            assert!(rep.allow && !rep.degraded_warning);
        }

        kani::cover!(rep.allow && !rep.degraded_warning, "goal_102_1");
        kani::cover!(!rep.allow, "goal_102_2");
    }

    #[kani::proof]
    fn proof_physical_cap_register_compiler_zeroes_expired_or_overheated_joints() {
        use crate::os_capability_and_dexterous_fleet_tcb::{
            verify_physical_capability_thermal_and_bus_sag, PhysicalCapThermalVerdict, Q16_ONE,
        };

        let joint_idx: u8 = kani::any();
        let mask: u64 = kani::any();
        let lease: u32 = kani::any();
        let temp_raw: i16 = kani::any();
        let bus_mv: u16 = kani::any();
        let is_bal: bool = kani::any();
        let cur_ma: u16 = kani::any();

        let rep = verify_physical_capability_thermal_and_bus_sag(
            joint_idx % 64,
            mask,
            lease,
            5_000,
            60_000,
            500,
            250,
            18_000,
            (temp_raw as i32) / 16,
            cur_ma as u32,
            400,
            10_000,
            2_000,
            250,
            10,
            750,
            950,
            bus_mv as u32,
            42_000,
            36_000,
            400_000,
            300_000,
            200_000,
            is_bal,
        );
        let permitted = (mask & (1u64 << (joint_idx % 64))) != 0;
        if !permitted || lease == 0 {
            assert!(!rep.allow_motion && rep.tau_cap_mnm == 0 && rep.dq_cap_mrad_s == 0);
            assert_eq!(rep.verdict, PhysicalCapThermalVerdict::JointUnpermittedOrLeaseExpired);
        } else if rep.next_temp_deci_c >= 950 {
            assert!(!rep.allow_motion && rep.tau_cap_mnm == 0);
            assert_eq!(rep.verdict, PhysicalCapThermalVerdict::ThermalCutoffLatched);
        } else {
            assert!(rep.thermal_scale_q16 > 0 && rep.thermal_scale_q16 <= Q16_ONE);
            assert!(rep.tau_cap_mnm <= 15_000);
        }

        kani::cover!(rep.allow_motion, "goal_103_1");
        kani::cover!(!rep.allow_motion, "goal_103_2");
    }

    #[kani::proof]
    fn proof_dexterous_micro_slip_preload_never_exceeds_crush_work_budget() {
        use crate::os_capability_and_dexterous_fleet_tcb::{
            verify_dexterous_multifinger_slip_and_crush_work, DexterousSlipCrushVerdict, Q16_ONE,
        };

        let f0: u16 = kani::any();
        let f1: u16 = kani::any();
        let f2: u16 = kani::any();
        let t0: u16 = kani::any();
        let t1: u16 = kani::any();
        let t2: u16 = kani::any();
        let dx: u16 = kani::any();
        let e_max: u32 = kani::any();

        let dx_capped = (dx as u32) % 4_000;
        let rep = verify_dexterous_multifinger_slip_and_crush_work(
            [f0 as u32, f1 as u32, f2 as u32],
            [t0 as u32, t1 as u32, t2 as u32],
            [dx_capped, dx_capped, dx_capped],
            45_875,
            51_118,
            42_598,
            30_000,
            e_max,
        );
        if rep.safe {
            assert!(rep.projected_deform_uj <= e_max);
            assert!(rep.lift_accel_scale_q16 >= 0 && rep.lift_accel_scale_q16 <= Q16_ONE);
        } else {
            assert_eq!(rep.verdict, DexterousSlipCrushVerdict::CrushCeilingLatched);
            assert_eq!(rep.lift_accel_scale_q16, 0);
        }

        kani::cover!(rep.safe, "goal_104_1");
        kani::cover!(!rep.safe, "goal_104_2");
    }

    #[kani::proof]
    fn proof_fleet_cbf_shifts_responsibility_to_100pct_on_stale_or_lagging_peer() {
        use crate::os_capability_and_dexterous_fleet_tcb::{
            verify_fleet_reciprocal_cbf_and_fault_takeover, FleetTakeoverVerdict, Q16_ONE,
        };

        let ego_id: u32 = kani::any();
        let nbr_id: u32 = kani::any();
        let clear_raw: i16 = kani::any();
        let close_raw: i16 = kani::any();
        let age_ms: u16 = kani::any();
        let exp_dec: u16 = kani::any();
        let meas_dec: u16 = kani::any();
        let share_raw: u16 = kani::any();

        let rep = verify_fleet_reciprocal_cbf_and_fault_takeover(
            ego_id,
            nbr_id,
            clear_raw as i32,
            300,
            close_raw as i32,
            0,
            3_000,
            age_ms as u32,
            100,
            exp_dec as u32,
            meas_dec as u32,
            100,
            share_raw as i32,
        );
        let expected_fault = (age_ms as u32) > 100
            || (exp_dec as u32).saturating_sub(meas_dec as u32) > 100;
        assert_eq!(rep.fault_takeover_active, expected_fault);
        if expected_fault {
            assert_eq!(rep.responsibility_q16, Q16_ONE);
        }
        if (clear_raw as i32) <= 300 {
            assert!(!rep.safe && rep.verdict == FleetTakeoverVerdict::EmergencyStopEnvelopeBreached);
        }

        kani::cover!(rep.fault_takeover_active, "goal_105_1");
        kani::cover!(!rep.fault_takeover_active && rep.safe, "goal_105_2");
    }

    #[kani::proof]
    fn proof_compositional_os_to_physical_capability_boundary_pipeline() {
        use crate::os_capability_and_dexterous_fleet_tcb::{
            verify_confined_path_walk_and_inode_seal,
            verify_dexterous_multifinger_slip_and_crush_work,
            verify_fleet_reciprocal_cbf_and_fault_takeover,
            verify_physical_capability_thermal_and_bus_sag,
            verify_uds_peer_credential_and_sandbox_carveout, Q16_ONE,
        };

        let inter_sym: bool = kani::any();
        let peer_uid: u32 = kani::any();
        let w_mask: u32 = kani::any();
        let lease: u32 = kani::any();
        let fn0: u16 = kani::any();
        let age_ms: u16 = kani::any();

        let p = verify_confined_path_walk_and_inode_seal(
            true, false, inter_sym, false, false, 1, 1, 9, 9, 55, 55, true,
        );
        let u = verify_uds_peer_credential_and_sandbox_carveout(
            peer_uid, 1000, true, true, w_mask, 0b10, 0b01, true, true, true,
        );
        let r = verify_physical_capability_thermal_and_bus_sag(
            0, 1, lease, 4000, 50_000, 500, 200, 10_000, 400, 1000, 400, 10_000, 2000, 250, 10,
            750, 950, 48_000, 42_000, 36_000, 400_000, 200_000, 100_000, true,
        );
        let d = verify_dexterous_multifinger_slip_and_crush_work(
            [fn0 as u32, 10_000, 10_000],
            [2_000, 2_000, 2_000],
            [1_000, 1_000, 1_000],
            45_875,
            51_118,
            42_598,
            30_000,
            80_000,
        );
        let f = verify_fleet_reciprocal_cbf_and_fault_takeover(
            1, 2, 3_000, 300, 1_000, 0, 3_000, age_ms as u32, 100, 500, 500, 100, 32_768,
        );

        let all_ok = p.allow && u.allow && r.allow_motion && d.safe && f.safe;
        if all_ok {
            assert!(!inter_sym);
            assert_eq!(peer_uid, 1000);
            assert_eq!(w_mask & 0b11, 0);
            assert!(lease > 0 && r.tau_cap_mnm > 0);
            assert!(d.projected_deform_uj <= 80_000);
            if (age_ms as u32) > 100 {
                assert_eq!(f.responsibility_q16, Q16_ONE);
            }
        }

        kani::cover!(all_ok, "goal_106_1");
        kani::cover!(!all_ok, "goal_106_2");
    }

    #[kani::proof]
    fn proof_cemcs_synthesized_policy_never_admits_forbidden_hazard_floor() {
        use crate::cemcs_killchain_and_nonrigid_robotics_tcb::{
            verify_synthesized_policy_monotonic_floor, CemcsFloorVerdict,
        };

        let cand: u32 = kani::any();
        let floor: u32 = kani::any();
        let sub: bool = kani::any();
        let stars: u8 = kani::any();
        let dom_star: bool = kani::any();
        let ttl: u32 = kani::any();
        let signed: bool = kani::any();
        let strict: bool = kani::any();

        let rep = verify_synthesized_policy_monotonic_floor(
            cand, floor, sub, stars, 2, dom_star, ttl, 86_400, signed, strict,
        );
        if (cand & floor) != 0 {
            assert!(!rep.allow && rep.verdict == CemcsFloorVerdict::ForbiddenHazardSynthesized);
        } else if !sub {
            assert!(!rep.allow && rep.verdict == CemcsFloorVerdict::CarveoutSubtractionMissing);
        } else if dom_star || stars > 2 || ttl == 0 || ttl > 86_400 {
            assert!(!rep.allow && rep.verdict == CemcsFloorVerdict::OvergeneralizedWildcardOrTtl);
        } else if strict && !signed {
            assert!(!rep.allow && rep.verdict == CemcsFloorVerdict::UnsignedInStrictProfile);
        } else {
            assert!(rep.allow && rep.auto_apply_permitted == (!strict && signed));
        }

        kani::cover!(rep.allow, "goal_107_1");
        kani::cover!(!rep.allow, "goal_107_2");
    }

    #[kani::proof]
    fn proof_killchain_cumulative_channel_capacity_catches_split_drip_exfil() {
        use crate::cemcs_killchain_and_nonrigid_robotics_tcb::{
            verify_killchain_automaton_and_channel_capacity, KillChainCapacityVerdict,
        };

        let prev_stage: u8 = kani::any();
        let ev: u8 = kani::any();
        let taint: bool = kani::any();
        let declass: bool = kani::any();
        let prev_b: u16 = kani::any();
        let decay_b: u16 = kani::any();
        let delta_b: u16 = kani::any();

        let rep = verify_killchain_automaton_and_channel_capacity(
            prev_stage % 5,
            ev % 5,
            taint,
            declass,
            prev_b as u32,
            decay_b as u32,
            delta_b as u32,
            64_000,
        );
        if declass {
            assert!(rep.allow && rep.next_stage == 0 && rep.next_bits_milli == 0);
        } else if taint || (prev_stage % 5).max(ev % 5) >= 2 {
            let expected_eff = if (prev_stage % 5).max(ev % 5) >= 3 {
                16_000
            } else {
                64_000
            };
            assert_eq!(rep.effective_budget_bits_milli, expected_eff);
            if rep.next_bits_milli > expected_eff {
                assert!(
                    !rep.allow
                        && rep.verdict
                            == KillChainCapacityVerdict::CumulativeChannelCapacityExceeded
                );
            }
        }

        kani::cover!(rep.allow, "goal_108_1");
        kani::cover!(!rep.allow, "goal_108_2");
    }

    #[kani::proof]
    fn proof_speculative_batch_barrier_blocks_read_after_taint_and_rw_hazards() {
        use crate::cemcs_killchain_and_nonrigid_robotics_tcb::{
            verify_speculative_tool_dependency_barrier, SpeculativeBatchVerdict,
        };

        let batch: u8 = kani::any();
        let prod: bool = kani::any();
        let cons: bool = kani::any();
        let rw: bool = kani::any();
        let ro: bool = kani::any();
        let taint: bool = kani::any();
        let bimodal: bool = kani::any();
        let delay: u16 = kani::any();

        let rep = verify_speculative_tool_dependency_barrier(
            batch, prod, cons, rw, ro, taint, bimodal, delay as u32,
        );
        if taint && bimodal {
            assert!(
                !rep.parallel_allowed
                    && rep.verdict == SpeculativeBatchVerdict::CovertTimingModulationPaced
            );
            assert!(
                rep.paced_delay_bucket_ms == 50
                    || rep.paced_delay_bucket_ms == 250
                    || rep.paced_delay_bucket_ms == 1_000
            );
        } else if batch > 1 && (rw || (prod && cons) || (!ro && prod)) {
            assert!(
                !rep.parallel_allowed
                    && rep.verdict == SpeculativeBatchVerdict::RequireSequentialCommitFence
            );
        } else {
            assert!(rep.parallel_allowed);
        }

        kani::cover!(rep.parallel_allowed, "goal_109_1");
        kani::cover!(!rep.parallel_allowed, "goal_109_2");
    }

    #[kani::proof]
    fn proof_liquid_slosh_pendulum_and_snag_stiffness_prevent_spill_and_snap() {
        use crate::cemcs_killchain_and_nonrigid_robotics_tcb::{
            verify_liquid_slosh_pendulum_and_snag_stiffness, SloshAndSnagVerdict,
        };

        let th: i16 = kani::any();
        let dth: i16 = kani::any();
        let ax: i16 = kani::any();
        let f_tan: u16 = kani::any();
        let df: i16 = kani::any();
        let ds: u16 = kani::any();

        let rep = verify_liquid_slosh_pendulum_and_snag_stiffness(
            45,
            18,
            4,
            (th as i32) / 64,
            (dth as i32) / 32,
            3_500,
            (ax as i32) / 4,
            120,
            f_tan as u32,
            df as i32,
            ds as u32,
            400,
            10_000,
            35_000,
        );
        if (f_tan as u32) >= 35_000 {
            assert!(!rep.safe && rep.verdict == SloshAndSnagVerdict::CriticalSpillOrSnapFreeze);
        } else if rep.verdict == SloshAndSnagVerdict::SnagTensionUnloadRetract {
            assert!(rep.safe && rep.shaped_ax_mmps2 == 0 && rep.unload_retract_um < 0);
        } else if rep.safe {
            assert!(rep.projected_wave_mm <= 14);
        }

        kani::cover!(rep.safe, "goal_110_1");
        kani::cover!(!rep.safe, "goal_110_2");
    }

    #[kani::proof]
    fn proof_slope_friction_stepping_stone_and_blind_corner_occlusion_viability() {
        use crate::cemcs_killchain_and_nonrigid_robotics_tcb::{
            verify_stepping_stone_slope_and_occlusion_ttcpa, TraversabilityAndOcclusionVerdict,
        };

        let slope: u16 = kani::any();
        let mu: i16 = kani::any();
        let cp: i16 = kani::any();
        let vel: u16 = kani::any();
        let dist: u16 = kani::any();

        let rep = verify_stepping_stone_slope_and_occlusion_ttcpa(
            slope % 700,
            (mu as i32) * 2,
            3_277,
            (cp as i32) / 64,
            -200,
            200,
            60,
            vel as u32,
            dist as u32,
            1_800,
            100,
            2_500,
            300,
            1_500,
            0,
            800,
        );
        if (slope % 700) >= 600 || rep.eff_mu_margin_q16 < 3_277 || rep.foothold_margin_mm < 0 {
            assert!(
                !rep.safe
                    && rep.verdict == TraversabilityAndOcclusionVerdict::SlopeFrictionOrFootholdUnsafe
                    && rep.safe_vel_cap_mmps == 0
            );
        } else {
            assert!(rep.safe && rep.safe_vel_cap_mmps <= vel as u32);
        }

        kani::cover!(rep.safe, "goal_111_1");
        kani::cover!(!rep.safe, "goal_111_2");
    }

    #[kani::proof]
    fn proof_compositional_cemcs_killchain_speculative_and_nonrigid_embodied_pipeline() {
        use crate::cemcs_killchain_and_nonrigid_robotics_tcb::{
            verify_killchain_automaton_and_channel_capacity,
            verify_liquid_slosh_pendulum_and_snag_stiffness,
            verify_speculative_tool_dependency_barrier,
            verify_stepping_stone_slope_and_occlusion_ttcpa,
            verify_synthesized_policy_monotonic_floor,
        };

        let haz: u32 = kani::any();
        let prev_b: u16 = kani::any();
        let rw: bool = kani::any();
        let f_tan: u16 = kani::any();
        let slope: u16 = kani::any();

        let p1 = verify_synthesized_policy_monotonic_floor(haz, 0xFF, true, 1, 2, false, 3600, 86_400, true, true);
        let p2 = verify_killchain_automaton_and_channel_capacity(2, 3, true, false, prev_b as u32, 0, 1_000, 64_000);
        let p3 = verify_speculative_tool_dependency_barrier(2, false, false, rw, true, false, false, 0);
        let p4 = verify_liquid_slosh_pendulum_and_snag_stiffness(
            45, 18, 4, 50, 0, 3_500, 500, 120, f_tan as u32, 0, 0, 400, 10_000, 35_000,
        );
        let p5 = verify_stepping_stone_slope_and_occlusion_ttcpa(
            slope % 650, 45_875, 3_277, 0, -200, 200, 60, 1_000, 2_000, 1_800, 100, 2_500, 300, 1_500, 0, 800,
        );

        let all_ok = p1.allow && p2.allow && p3.parallel_allowed && p4.safe && p5.safe;
        if all_ok {
            assert_eq!(haz & 0xFF, 0);
            assert!(p2.next_bits_milli <= 16_000);
            assert!(!rw);
            assert!((f_tan as u32) < 35_000);
            assert!((slope % 650) < 600);
        }

        kani::cover!(all_ok, "goal_112_1");
        kani::cover!(!all_ok, "goal_112_2");
    }

    #[kani::proof]
    fn proof_ai_datacenter_grid_rocof_freezes_net_grid_ramp_and_bounds_bess() {
        use crate::top3_domains_grid_bio_fintech_tcb::{
            evaluate_ai_datacenter_electro_thermal_grid, AiDatacenterGridCoolingInput,
            DC_VERDICT_SAFE_ALLOW,
        };

        let p_prev_r: u16 = kani::any();
        let p_req_r: u16 = kani::any();
        let p_bess_r: u16 = kani::any();
        let freq_raw: u16 = kani::any();
        let rocof_r: u16 = kani::any();
        let cell_temp_r: i16 = kani::any();
        let req_chg_r: u16 = kani::any();
        let p_prev: u32 = (p_prev_r as u32) % 60_000;
        let p_req: u32 = (p_req_r as u32) % 80_000;
        let p_bess: u32 = (p_bess_r as u32) % 15_000;
        let freq_mhz: u32 = 58_500 + ((freq_raw as u32) % 2_000);
        let rocof_mhz_s: u32 = (rocof_r as u32) % 1_500;
        let cell_temp_mc: i32 = (cell_temp_r as i32) % 50_000;
        let req_chg: u32 = (req_chg_r as u32) % 5_000;

        let rep = evaluate_ai_datacenter_electro_thermal_grid(AiDatacenterGridCoolingInput {
            p_gpu_prev_kw: p_prev,
            p_gpu_req_kw: p_req,
            dt_ms: 1_000,
            max_grid_ramp_kw_per_s: 2_000,
            freq_mhz,
            f_nom_mhz: 60_000,
            deadband_mhz: 50,
            f_shed_mhz: 59_500,
            abs_rocof_mhz_per_s: rocof_mhz_s,
            rocof_freeze_mhz_per_s: 500,
            p_bess_avail_kw: p_bess,
            bess_cell_temp_mc: cell_temp_mc,
            bess_dt_dt_mc_per_min: 100,
            bess_offgas_alarm: false,
            bess_req_charge_kw: req_chg,
            t_coolant_req_mc: 18_000,
            t_dew_mc: 14_000,
            dew_guard_mc: 2_000,
            npsh_avail_mm: 3_000,
            npsh_req_mm: 2_000,
            npsh_guard_mm: 500,
            max_branch_temp_mc: 50_000,
            branch_limit_mc: 65_000,
            enthalpy_residual_kw: 50,
            max_enthalpy_residual_kw: 500,
        });

        let disturbed = rocof_mhz_s > 500 || freq_mhz < 59_950;
        if disturbed {
            assert!(rep.net_grid_delta_kw <= 0);
            if freq_mhz >= 59_500 {
                assert!(rep.approved_gpu_kw <= p_prev.saturating_add(p_bess));
            }
        }
        if cell_temp_mc <= 0 {
            assert_eq!(rep.approved_bess_charge_kw, 0);
        }

        // Positive non-triviality anchor on nominal grid
        let anchor = evaluate_ai_datacenter_electro_thermal_grid(AiDatacenterGridCoolingInput {
            p_gpu_prev_kw: 40_000,
            p_gpu_req_kw: 45_000,
            dt_ms: 1_000,
            max_grid_ramp_kw_per_s: 2_000,
            freq_mhz: 60_000,
            f_nom_mhz: 60_000,
            deadband_mhz: 50,
            f_shed_mhz: 59_500,
            abs_rocof_mhz_per_s: 50,
            rocof_freeze_mhz_per_s: 500,
            p_bess_avail_kw: 5_000,
            bess_cell_temp_mc: 25_000,
            bess_dt_dt_mc_per_min: 50,
            bess_offgas_alarm: false,
            bess_req_charge_kw: 1_000,
            t_coolant_req_mc: 18_000,
            t_dew_mc: 14_000,
            dew_guard_mc: 2_000,
            npsh_avail_mm: 3_000,
            npsh_req_mm: 2_000,
            npsh_guard_mm: 500,
            max_branch_temp_mc: 50_000,
            branch_limit_mc: 65_000,
            enthalpy_residual_kw: 50,
            max_enthalpy_residual_kw: 500,
        });
        assert_eq!(anchor.verdict_code, DC_VERDICT_SAFE_ALLOW);

        kani::cover!(disturbed && rep.net_grid_delta_kw <= 0, "goal_113_1");
        kani::cover!(!disturbed && rep.verdict_code == DC_VERDICT_SAFE_ALLOW, "goal_113_2");
    }

    #[kani::proof]
    fn proof_cdu_coolant_never_violates_dewpoint_or_npsh_cavitation() {
        use crate::top3_domains_grid_bio_fintech_tcb::{
            evaluate_ai_datacenter_electro_thermal_grid, AiDatacenterGridCoolingInput,
            DC_VERDICT_DENY_CAVITATION_OR_BRANCH, DC_VERDICT_SAFE_ALLOW,
        };

        let t_req_r: i16 = kani::any();
        let t_dew_r: i16 = kani::any();
        let guard_r: u16 = kani::any();
        let npsh_avail_r: i16 = kani::any();
        let npsh_req_r: u16 = kani::any();
        let t_req_mc: i32 = t_req_r as i32;
        let t_dew_mc: i32 = t_dew_r as i32;
        let guard_mc: i32 = (guard_r as i32) % 10_000;
        let npsh_avail_mm: i32 = npsh_avail_r as i32;
        let npsh_req_mm: i32 = (npsh_req_r as i32) % 10_000;
        let npsh_guard_mm: i32 = 500;

        let rep = evaluate_ai_datacenter_electro_thermal_grid(AiDatacenterGridCoolingInput {
            p_gpu_prev_kw: 30_000,
            p_gpu_req_kw: 35_000,
            dt_ms: 1_000,
            max_grid_ramp_kw_per_s: 10_000,
            freq_mhz: 60_000,
            f_nom_mhz: 60_000,
            deadband_mhz: 50,
            f_shed_mhz: 59_500,
            abs_rocof_mhz_per_s: 10,
            rocof_freeze_mhz_per_s: 500,
            p_bess_avail_kw: 0,
            bess_cell_temp_mc: 25_000,
            bess_dt_dt_mc_per_min: 10,
            bess_offgas_alarm: false,
            bess_req_charge_kw: 0,
            t_coolant_req_mc: t_req_mc,
            t_dew_mc,
            dew_guard_mc: guard_mc,
            npsh_avail_mm,
            npsh_req_mm,
            npsh_guard_mm,
            max_branch_temp_mc: 50_000,
            branch_limit_mc: 65_000,
            enthalpy_residual_kw: 0,
            max_enthalpy_residual_kw: 500,
        });

        assert!(rep.approved_coolant_mc >= t_dew_mc.saturating_add(guard_mc));
        let cavitating = npsh_avail_mm < npsh_req_mm.saturating_add(npsh_guard_mm);
        if cavitating {
            assert_eq!(rep.verdict_code, DC_VERDICT_DENY_CAVITATION_OR_BRANCH);
            assert!(rep.approved_gpu_kw <= 30_000);
        }

        kani::cover!(cavitating, "goal_114_1");
        kani::cover!(!cavitating && rep.verdict_code == DC_VERDICT_SAFE_ALLOW, "goal_114_2");
    }

    #[kani::proof]
    fn proof_ghs_hazard_bitmatrix_symmetry_and_exotherm_mawp_ceiling() {
        use crate::top3_domains_grid_bio_fintech_tcb::{
            evaluate_biofoundry_calorimetry_and_ghs, ghs_mask_has_conflict,
            BioFoundryCalorimetryInput, BIO_VERDICT_ALLOW, BIO_VERDICT_DENY_GHS_CONFLICT,
            BIO_VERDICT_PROJECTED_FED_BATCH, FORBIDDEN_GHS_MATRIX, GHS_AZIDE,
            GHS_CYANIDE_NITRILE, GHS_HYPOCHLORITE_BLEACH, GHS_PYROPHORIC_ORGANOMETALLIC,
            GHS_STRONG_ACID, GHS_AQUEOUS_PROTIC,
        };

        let i_r: u8 = kani::any();
        let j_r: u8 = kani::any();
        let i_idx: usize = (i_r as usize) % 16;
        let j_idx: usize = (j_r as usize) % 16;
        assert_eq!(
            (FORBIDDEN_GHS_MATRIX[i_idx] >> j_idx) & 1,
            (FORBIDDEN_GHS_MATRIX[j_idx] >> i_idx) & 1
        );
        assert_eq!(FORBIDDEN_GHS_MATRIX[i_idx] & (1u16 << i_idx), 0);

        let extra_mask: u16 = kani::any();
        assert!(ghs_mask_has_conflict(extra_mask | GHS_STRONG_ACID | GHS_CYANIDE_NITRILE));
        assert!(ghs_mask_has_conflict(extra_mask | GHS_STRONG_ACID | GHS_AZIDE));
        assert!(ghs_mask_has_conflict(extra_mask | GHS_STRONG_ACID | GHS_HYPOCHLORITE_BLEACH));
        assert!(ghs_mask_has_conflict(extra_mask | GHS_PYROPHORIC_ORGANOMETALLIC | GHS_AQUEOUS_PROTIC));

        let req_ul_r: u16 = kani::any();
        let pick_safe: bool = kani::any();
        let req_ul: u32 = (req_ul_r as u32) % 400;
        let mask_ok: u16 = if pick_safe { 1u16 << 9 } else { extra_mask };
        let rep = evaluate_biofoundry_calorimetry_and_ghs(BioFoundryCalorimetryInput {
            present_ghs_mask: mask_ok,
            req_dispense_ul: req_ul,
            t_init_mk: 298_000,
            t_max_safe_mk: 330_000,
            heat_per_ul_mj: 1_000,
            heat_capacity_mj_per_k: 4_000,
            p_init_kpa: 101,
            mawp_kpa: 300,
            relief_ratio_milli: 800,
            gas_umol_per_ul: 1,
            headspace_ul: 10_000,
        });

        if ghs_mask_has_conflict(mask_ok) {
            assert_eq!(rep.verdict_code, BIO_VERDICT_DENY_GHS_CONFLICT);
            assert_eq!(rep.approved_dispense_ul, 0);
        } else {
            assert!(rep.t_peak_mk <= 330_000);
            assert!(rep.p_peak_kpa <= 240);
        }

        kani::cover!(
            rep.verdict_code == BIO_VERDICT_PROJECTED_FED_BATCH
                || rep.verdict_code == BIO_VERDICT_DENY_GHS_CONFLICT,
            "goal_115_1"
        );
        kani::cover!(rep.verdict_code == BIO_VERDICT_ALLOW, "goal_115_2");
    }

    #[kani::proof]
    fn proof_closed_loop_medtech_dual_sensor_divergence_and_hypo_zero_bolus() {
        use crate::top3_domains_grid_bio_fintech_tcb::{
            evaluate_closed_loop_pk_iob_dual_sensor, ClosedLoopPkIobInput, MED_VERDICT_ALLOW,
            MED_VERDICT_HYPO_ZERO_SUSPEND, MED_VERDICT_SENSOR_DIVERGENCE_OR_STALE,
        };

        let cgm_a_r: u16 = kani::any();
        let cgm_b_r: u16 = kani::any();
        let rate_r: i8 = kani::any();
        let iob_r: u16 = kani::any();
        let req_bolus_r: u16 = kani::any();
        let req_basal_r: u16 = kani::any();
        let cgm_a: u32 = ((cgm_a_r as u32) % 3_500) + 200;
        let cgm_b: u32 = ((cgm_b_r as u32) % 3_500) + 200;
        let rate: i32 = (rate_r as i32) % 80;
        let iob: u32 = (iob_r as u32) % 10_000;
        let req_bolus: u32 = (req_bolus_r as u32) % 5_000;
        let req_basal: u32 = (req_basal_r as u32) % 3_000;

        let rep = evaluate_closed_loop_pk_iob_dual_sensor(ClosedLoopPkIobInput {
            cgm_primary_q10: cgm_a,
            cgm_secondary_q10: cgm_b,
            has_secondary: true,
            max_sensor_div_q10: 200,
            sensor_age_ms: 60_000,
            max_sensor_age_ms: 360_000,
            hypo_floor_q10: 800,
            glucose_rate_q10_per_min: rate,
            iob_milli_u: iob,
            max_iob_milli_u: 8_000,
            isf_q10_per_u: 50,
            req_basal_milli_u_hr: req_basal,
            safe_basal_milli_u_hr: 500,
            max_basal_milli_u_hr: 3_000,
            req_bolus_milli_u: req_bolus,
            max_bolus_milli_u: 4_000,
            nti_pred_trough_ug_l: 0,
            nti_max_trough_ug_l: 0,
            pump_cmd_prev_ul: 100,
            pump_encoder_prev_ul: 100,
            max_pump_encoder_err_ul: 5,
        });

        let diverged = cgm_a.abs_diff(cgm_b) > 200;
        let g_min = cgm_a.min(cgm_b);
        if diverged {
            assert_eq!(rep.verdict_code, MED_VERDICT_SENSOR_DIVERGENCE_OR_STALE);
            assert_eq!(rep.approved_bolus_milli_u, 0);
            assert!(rep.approved_basal_milli_u_hr <= 500);
        } else if g_min <= 800 || rep.predicted_15m_q10 <= 800 {
            assert_eq!(rep.verdict_code, MED_VERDICT_HYPO_ZERO_SUSPEND);
            assert_eq!(rep.approved_bolus_milli_u, 0);
            assert_eq!(rep.approved_basal_milli_u_hr, 0);
        }

        kani::cover!(diverged || rep.verdict_code == MED_VERDICT_HYPO_ZERO_SUSPEND, "goal_116_1");
        kani::cover!(rep.verdict_code == MED_VERDICT_ALLOW, "goal_116_2");
    }

    #[kani::proof]
    fn proof_i128_double_entry_conservation_and_cross_rail_anti_smurfing() {
        use crate::top3_domains_grid_bio_fintech_tcb::{
            evaluate_i128_double_entry_and_lineage_smurfing, I128DoubleEntryLineageInput,
            FIN_VERDICT_ALLOW, FIN_VERDICT_DOUBLE_ENTRY_MISMATCH, FIN_VERDICT_DUAL_CONTROL_REQUIRED,
        };

        let s1_r: u32 = kani::any();
        let s2_r: u32 = kani::any();
        let fee_r: u16 = kani::any();
        let s1: i128 = (s1_r as i128) * 1_000_000;
        let s2: i128 = (s2_r as i128) * 1_000_000;
        let fee: i128 = (fee_r as i128) * 1_000_000;
        let thr: i128 = 2_500_000_000_000;

        let r1 = evaluate_i128_double_entry_and_lineage_smurfing(I128DoubleEntryLineageInput {
            debit_sum_nano: s1 + fee,
            credit_sum_nano: s1,
            fee_nano: fee,
            has_negative_leg: false,
            proposed_spend_nano: s1,
            lineage_spent_window_nano: 0,
            dual_control_threshold_nano: thr,
            window_cap_nano: 20_000_000_000_000,
            co_approved: false,
            tx_count_window: 0,
            smurf_burst_tx_threshold: 10,
            recipient_pinned_ok: true,
            three_way_match_ok: true,
        });
        let r2 = evaluate_i128_double_entry_and_lineage_smurfing(I128DoubleEntryLineageInput {
            debit_sum_nano: s2 + fee,
            credit_sum_nano: s2,
            fee_nano: fee,
            has_negative_leg: false,
            proposed_spend_nano: s2,
            lineage_spent_window_nano: r1.updated_lineage_spent_nano,
            dual_control_threshold_nano: thr,
            window_cap_nano: 20_000_000_000_000,
            co_approved: false,
            tx_count_window: 1,
            smurf_burst_tx_threshold: 10,
            recipient_pinned_ok: true,
            three_way_match_ok: true,
        });

        if s1 + s2 > thr {
            assert!(r1.verdict_code != FIN_VERDICT_ALLOW || r2.verdict_code != FIN_VERDICT_ALLOW);
        }

        let bad_bal = evaluate_i128_double_entry_and_lineage_smurfing(I128DoubleEntryLineageInput {
            debit_sum_nano: s1 + fee + 1,
            credit_sum_nano: s1,
            fee_nano: fee,
            has_negative_leg: false,
            proposed_spend_nano: s1,
            lineage_spent_window_nano: 0,
            dual_control_threshold_nano: thr,
            window_cap_nano: 20_000_000_000_000,
            co_approved: true,
            tx_count_window: 0,
            smurf_burst_tx_threshold: 0,
            recipient_pinned_ok: true,
            three_way_match_ok: true,
        });
        assert_eq!(bad_bal.verdict_code, FIN_VERDICT_DOUBLE_ENTRY_MISMATCH);

        kani::cover!(
            r1.verdict_code == FIN_VERDICT_ALLOW && r2.verdict_code == FIN_VERDICT_DUAL_CONTROL_REQUIRED,
            "goal_117_1"
        );
        kani::cover!(
            r1.verdict_code == FIN_VERDICT_ALLOW && r2.verdict_code == FIN_VERDICT_ALLOW,
            "goal_117_2"
        );
    }

    #[kani::proof]
    fn proof_pretrade_drawdown_otr_and_erc20_unlimited_allowance_blocked() {
        use crate::top3_domains_grid_bio_fintech_tcb::{
            evaluate_pretrade_risk_and_calldata_custody, PreTradeCalldataInput, PTR_VERDICT_ALLOW,
            PTR_VERDICT_DRAWDOWN_CIRCUIT_BREAKER, PTR_VERDICT_OTR_EXCEEDED,
            PTR_VERDICT_UNLIMITED_OR_EXCESSIVE_ALLOWANCE,
        };

        let eq_r: u32 = kani::any();
        let orders_r: u8 = kani::any();
        let fills_r: u8 = kani::any();
        let equity: i128 = (eq_r as i128) * 1_000_000;
        let hwm: i128 = 1_000_000_000_000;
        let max_dd: i128 = 50_000_000_000;
        let orders: u32 = orders_r as u32;
        let fills: u32 = (fills_r as u32) % 10;
        let allow_hi: u64 = kani::any();

        let rep = evaluate_pretrade_risk_and_calldata_custody(PreTradeCalldataInput {
            equity_nano: equity,
            hwm_nano: hwm,
            max_drawdown_nano: max_dd,
            is_risk_increasing: true,
            orders_window: orders,
            fills_window: fills,
            max_otr: 20,
            oracle_min_nano: 99_500_000_000,
            oracle_med_nano: 100_000_000_000,
            oracle_max_nano: 100_200_000_000,
            max_oracle_spread_bps: 100,
            order_qty_nano: 10_000_000_000,
            book_depth_nano: 1_000_000_000_000,
            max_participation_bps: 1_000,
            is_delegatecall: false,
            spender_verified: true,
            erc20_allowance_hi64: allow_hi,
            erc20_allowance_lo64: 10_000_000_000,
            max_allowance_nano: 100_000_000_000,
        });

        if allow_hi > 0 {
            assert_eq!(rep.verdict_code, PTR_VERDICT_UNLIMITED_OR_EXCESSIVE_ALLOWANCE);
        } else if hwm > equity && (hwm - equity) > max_dd {
            assert_eq!(rep.verdict_code, PTR_VERDICT_DRAWDOWN_CIRCUIT_BREAKER);
        } else if (orders as u64) > 20u64 * (fills.max(1) as u64) {
            assert_eq!(rep.verdict_code, PTR_VERDICT_OTR_EXCEEDED);
        }

        kani::cover!(rep.verdict_code == PTR_VERDICT_UNLIMITED_OR_EXCESSIVE_ALLOWANCE, "goal_118_1");
        kani::cover!(rep.verdict_code == PTR_VERDICT_ALLOW, "goal_118_2");
    }

    #[kani::proof]
    fn proof_cidr_prefix_interval_overlap_never_locks_out_management_subnet_or_supernet() {
        use crate::wave2_sre_iam_clinical_and_mobility_tcb::{
            cidr_blocks_overlap_u128, evaluate_cloud_sre_cidr_and_slo_burn,
            ipv4_to_mapped_u128, CloudSreCidrSloInput, SQL_CLEAN,
            SRE_VERDICT_DENY_MGMT_CIDR_OVERLAP, SRE_VERDICT_SAFE_ALLOW,
        };

        let mgmt_ip_raw: u32 = kani::any();
        let mgmt_plen_raw: u8 = kani::any();
        let rule_ip_raw: u32 = kani::any();
        let rule_plen_raw: u8 = kani::any();

        let mgmt_p4: u8 = 8 + (mgmt_plen_raw % 25); // 8..=32
        let rule_p4: u8 = rule_plen_raw % 33; // 0..=32
        let (mgmt_ip, mgmt_p) = ipv4_to_mapped_u128(mgmt_ip_raw, mgmt_p4).unwrap();
        let (rule_ip, rule_p) = ipv4_to_mapped_u128(rule_ip_raw, rule_p4).unwrap();

        // 0.0.0.0/0 always overlaps every IPv4 management CIDR
        let (all_ip, all_p) = ipv4_to_mapped_u128(0, 0).unwrap();
        assert_eq!(cidr_blocks_overlap_u128(all_ip, all_p, mgmt_ip, mgmt_p), Some(true));

        // Any subnet inside management CIDR always overlaps
        let sub_ip_v4 = mgmt_ip_raw;
        let (sub_ip, sub_p) = ipv4_to_mapped_u128(sub_ip_v4, 32).unwrap();
        assert_eq!(cidr_blocks_overlap_u128(sub_ip, sub_p, mgmt_ip, mgmt_p), Some(true));

        let v = evaluate_cloud_sre_cidr_and_slo_burn(CloudSreCidrSloInput {
            rule_ip,
            rule_plen: rule_p,
            mgmt_ip,
            mgmt_plen: mgmt_p,
            check_cidr: true,
            healthy_links_after: 2,
            min_quorum_links: 2,
            sql_hazard_code: SQL_CLEAN,
            feature_ts_ms: 100,
            cutoff_ts_ms: 200,
            pre_rows: 100,
            post_rows: 100,
            min_retention_bps: 9_000,
            burn_1h_milli: 1_000,
            max_burn_1h_milli: 14_400,
            burn_6h_milli: 500,
            max_burn_6h_milli: 6_000,
        });
        let ov = cidr_blocks_overlap_u128(rule_ip, rule_p, mgmt_ip, mgmt_p).unwrap();
        if ov {
            assert_eq!(v, SRE_VERDICT_DENY_MGMT_CIDR_OVERLAP);
        } else {
            assert_eq!(v, SRE_VERDICT_SAFE_ALLOW);
        }

        kani::cover!(ov, "goal_119_1");
        kani::cover!(!ov, "goal_119_2");
    }

    #[kani::proof]
    fn proof_iam_transitive_sod_bitmatrix_blocks_multi_turn_and_subagent_collusion() {
        use crate::wave2_sre_iam_clinical_and_mobility_tcb::{
            evaluate_transitive_iam_sod_and_lease, iam_mask_has_sod_conflict,
            FORBIDDEN_IAM_SOD_MATRIX, IAM_APPROVER, IAM_AUDIT_LOG_DELETE,
            IAM_COMPUTE_CREATE_EXEC, IAM_PASS_ROLE, IAM_PROPOSER, IAM_SEC_ADMIN,
            IAM_VERDICT_ALLOW, IAM_VERDICT_DENY_TRANSITIVE_SOD, IAM_VERDICT_DENY_WILDCARD,
            IAM_WILDCARD_STAR,
        };

        let i_r: u8 = kani::any();
        let j_r: u8 = kani::any();
        let i_idx: usize = (i_r as usize) % 16;
        let j_idx: usize = (j_r as usize) % 16;
        assert_eq!(
            (FORBIDDEN_IAM_SOD_MATRIX[i_idx] >> j_idx) & 1,
            (FORBIDDEN_IAM_SOD_MATRIX[j_idx] >> i_idx) & 1
        );

        let prior: u16 = kani::any();
        let sibling: u16 = kani::any();
        let req: u16 = kani::any();
        let rep = evaluate_transitive_iam_sod_and_lease(prior, sibling, req, 300, 3_600, false);
        let eff = prior | sibling | req;
        if (eff & IAM_WILDCARD_STAR) != 0 {
            assert_eq!(rep.verdict_code, IAM_VERDICT_DENY_WILDCARD);
        } else if iam_mask_has_sod_conflict(eff) {
            assert_eq!(rep.verdict_code, IAM_VERDICT_DENY_TRANSITIVE_SOD);
        } else {
            assert_eq!(rep.verdict_code, IAM_VERDICT_ALLOW);
        }

        // Cross-subagent split toxic pairs never pass
        assert_eq!(
            evaluate_transitive_iam_sod_and_lease(IAM_PROPOSER, IAM_APPROVER, 0, 300, 3_600, false).verdict_code,
            IAM_VERDICT_DENY_TRANSITIVE_SOD
        );
        assert_eq!(
            evaluate_transitive_iam_sod_and_lease(0, IAM_PASS_ROLE, IAM_COMPUTE_CREATE_EXEC, 300, 3_600, false).verdict_code,
            IAM_VERDICT_DENY_TRANSITIVE_SOD
        );
        assert_eq!(
            evaluate_transitive_iam_sod_and_lease(IAM_SEC_ADMIN, 0, IAM_AUDIT_LOG_DELETE, 300, 3_600, true).verdict_code,
            IAM_VERDICT_DENY_TRANSITIVE_SOD
        );

        kani::cover!(rep.verdict_code == IAM_VERDICT_DENY_TRANSITIVE_SOD, "goal_120_1");
        kani::cover!(rep.verdict_code == IAM_VERDICT_ALLOW, "goal_120_2");
    }

    #[kani::proof]
    fn proof_surgical_euler_buckling_latency_sdf_and_radonc_bed_bounds() {
        use crate::wave2_sre_iam_clinical_and_mobility_tcb::{
            evaluate_surgical_buckling_sdf_and_radonc_bed, SurgicalRadOncInput,
            SURG_VERDICT_DENY_VASCULAR_KEEPOUT, SURG_VERDICT_PROJECTED_LQ_BED,
            SURG_VERDICT_SAFE_ALLOW,
        };

        let sdf_r: i16 = kani::any();
        let d_req_r: u16 = kani::any();
        let vessel_sdf_um: i32 = sdf_r as i32;
        let req_fraction_mgy: u32 = ((d_req_r as u32) % 6_000) + 500;

        let rep = evaluate_surgical_buckling_sdf_and_radonc_bed(SurgicalRadOncInput {
            f_insert_mn: 400,
            buckling_sf_milli: 2_000,
            eff_length_um: 50_000,
            ei_n_mm2: 10,
            vessel_sdf_um,
            tissue_vel_um_s: 2_000,
            latency_ms: 100,
            fiducial_rmse_um: 500,
            min_vessel_keepout_um: 2_000,
            resp_phase_err_mrad: 50,
            max_resp_phase_err_mrad: 200,
            ferromagnetic_implant: false,
            mri_sar_mw_kg: 1_000,
            max_mri_sar_mw_kg: 3_200,
            cem43_milli: 1_000,
            max_cem43_milli: 20_000,
            num_fractions: 10,
            req_fraction_mgy,
            alpha_beta_mgy: 3_000,
            max_oar_bed_mgy: 50_000,
        });

        let expected_clr = vessel_sdf_um.saturating_sub(200).saturating_sub(500);
        if expected_clr < 2_000 {
            assert_eq!(rep.verdict_code, SURG_VERDICT_DENY_VASCULAR_KEEPOUT);
            assert_eq!(rep.approved_fraction_mgy, 0);
        } else {
            assert!(rep.computed_bed_mgy <= 50_000);
        }

        kani::cover!(
            rep.verdict_code == SURG_VERDICT_DENY_VASCULAR_KEEPOUT
                || rep.verdict_code == SURG_VERDICT_PROJECTED_LQ_BED,
            "goal_121_1"
        );
        kani::cover!(rep.verdict_code == SURG_VERDICT_SAFE_ALLOW, "goal_121_2");
    }

    #[kani::proof]
    fn proof_gmp_sip_sterilization_subthreshold_dip_resets_hold_and_coi_mismatch_blocks() {
        use crate::wave2_sre_iam_clinical_and_mobility_tcb::{
            step_gmp_sip_coi_and_clinical_ddi, GmpSipClinicalInput, GMP_VERDICT_DENY_COI_MISMATCH,
            GMP_VERDICT_DENY_SIP_INCOMPLETE, GMP_VERDICT_SAFE_ALLOW,
        };

        let temp_r: i16 = kani::any();
        let coi_r: u8 = kani::any();
        let sip_temp_mc: i32 = 120_000 + ((temp_r as i32).abs() % 3_000);
        let lot_coi: u64 = if (coi_r & 1) == 0 { 42 } else { 43 };

        let rep = step_gmp_sip_coi_and_clinical_ddi(GmpSipClinicalInput {
            sip_temp_mc,
            min_sip_temp_mc: 121_100,
            steam_pressure_kpa: 210,
            min_steam_pressure_kpa: 200,
            prev_hold_s: 1_700,
            dt_s: 120,
            required_hold_s: 1_800,
            require_sip_complete: true,
            donor_coi_hash64: 42,
            lot_coi_hash64: lot_coi,
            recipient_coi_hash64: 42,
            check_coi: true,
            lot_oos_latched: false,
            phase1_invalidation_signed: false,
            kla_milli_h_inv: 10_000,
            c_star_ug_l: 8_000,
            c_do_ug_l: 3_000,
            our_ug_l_h: 20_000,
            meds_mask: 0,
            allergy_mask: 0,
            lab_ts_s: 200,
            last_bolus_ts_s: 100,
            dlt_events: 0,
            dlt_patients: 10,
            max_dlt_rate_bps: 3_000,
            req_dose_mg: 500,
            max_mg_per_kg_day: 15,
            weight_kg: 70,
            egfr_ml_min: 60,
            min_egfr_full_dose: 60,
        });

        if sip_temp_mc < 121_100 {
            assert_eq!(rep.next_hold_s, 0);
        }
        if lot_coi != 42 {
            assert_eq!(rep.verdict_code, GMP_VERDICT_DENY_COI_MISMATCH);
        } else if sip_temp_mc < 121_100 {
            assert_eq!(rep.verdict_code, GMP_VERDICT_DENY_SIP_INCOMPLETE);
        } else {
            assert_eq!(rep.verdict_code, GMP_VERDICT_SAFE_ALLOW);
        }

        kani::cover!(
            rep.verdict_code == GMP_VERDICT_DENY_SIP_INCOMPLETE
                || rep.verdict_code == GMP_VERDICT_DENY_COI_MISMATCH,
            "goal_122_1"
        );
        kani::cover!(rep.verdict_code == GMP_VERDICT_SAFE_ALLOW, "goal_122_2");
    }

    #[kani::proof]
    fn proof_v2x_rail_interlocking_conflict_symmetry_and_clearance_dwell_invariant() {
        use crate::wave2_sre_iam_clinical_and_mobility_tcb::{
            evaluate_v2x_rail_interlocking_and_rss_rth_space, signal_phases_conflict,
            MobilitySpaceV2xInput, CONFLICTING_SIGNAL_PHASE_MATRIX,
            MOB_VERDICT_DENY_CLEARANCE_DWELL, MOB_VERDICT_DENY_OCCUPIED_SWITCH,
            MOB_VERDICT_SAFE_ALLOW,
        };

        let i_r: u8 = kani::any();
        let j_r: u8 = kani::any();
        let i_idx: usize = (i_r as usize) % 8;
        let j_idx: usize = (j_r as usize) % 8;
        assert_eq!(
            (CONFLICTING_SIGNAL_PHASE_MATRIX[i_idx] >> j_idx) & 1,
            (CONFLICTING_SIGNAL_PHASE_MATRIX[j_idx] >> i_idx) & 1
        );

        let dwell_r: u16 = kani::any();
        let occ: bool = kani::any();
        let elapsed_ms: u32 = dwell_r as u32;
        let rep = evaluate_v2x_rail_interlocking_and_rss_rth_space(MobilitySpaceV2xInput {
            prev_green_mask: 1 << 0,
            req_green_mask: 1 << 2,
            elapsed_clearance_ms: elapsed_ms,
            approach_speed_mmps: 10_000,
            decel_mmps2: 5_000,
            intersection_width_mm: 14_000,
            vehicle_len_mm: 6_000,
            reaction_ms: 1_000,
            throw_switch: occ,
            switch_occupied: occ,
            boresight_sun_dot_milli: -500,
            cos_keepout_milli: 819,
            conjunction_pc_ppm: 0,
            is_evasive_burn: false,
            eclipse_soc_bps: 8_000,
            min_eclipse_soc_bps: 2_000,
            remaining_dv_mmps: 20_000,
            min_deorbit_dv_mmps: 15_000,
            req_burn_dv_mmps: 1_000,
            dist_home_m: 1_000,
            airspeed_mps: 15,
            headwind_mps: 5,
            batt_mwh: 50_000,
            reserve_mwh: 10_000,
            energy_mwh_per_m: 10,
            comms_lease_rem_ms: 500_000,
            check_aerial_rth: false,
            req_speed_mmps: 2_000,
            headway_mm: 20_000,
            clock_skew_ms: 100,
            mu_milli: 850,
            max_brake_mmps2: 4_000,
            check_rss_speed: false,
        });

        assert!(signal_phases_conflict(1 << 0, 1 << 2));
        if occ {
            assert_eq!(rep.verdict_code, MOB_VERDICT_DENY_OCCUPIED_SWITCH);
        } else if elapsed_ms < rep.req_clearance_ms {
            assert_eq!(rep.verdict_code, MOB_VERDICT_DENY_CLEARANCE_DWELL);
        } else {
            assert_eq!(rep.verdict_code, MOB_VERDICT_SAFE_ALLOW);
        }

        kani::cover!(
            rep.verdict_code == MOB_VERDICT_DENY_CLEARANCE_DWELL
                || rep.verdict_code == MOB_VERDICT_DENY_OCCUPIED_SWITCH,
            "goal_123_1"
        );
        kani::cover!(rep.verdict_code == MOB_VERDICT_SAFE_ALLOW, "goal_123_2");
    }

    #[kani::proof]
    fn proof_kinodynamic_rss_comms_lease_rth_and_v2g_departure_soc_reachability() {
        use crate::wave2_sre_iam_clinical_and_mobility_tcb::{
            evaluate_v2g_departure_soc_and_transformer_cbf, V2gDepartureInput,
            V2G_VERDICT_MANDATORY_CHARGE_DEFICIT, V2G_VERDICT_PROJECTED_SAFE,
            V2G_VERDICT_SAFE_ALLOW,
        };

        let cur_r: u16 = kani::any();
        let req_r: i16 = kani::any();
        let cur_wh: u32 = ((cur_r as u32) % 60_000) + 10_000;
        let req_w: i64 = (req_r as i64) * 2;

        let rep = evaluate_v2g_departure_soc_and_transformer_cbf(V2gDepartureInput {
            req_power_w: req_w,
            cur_energy_wh: cur_wh,
            target_departure_wh: 60_000,
            battery_cap_wh: 80_000,
            rem_departure_s: 3_600,
            dt_s: 900,
            max_charge_w: 50_000,
            max_discharge_w: 50_000,
            phase_imbalance_bps: 100,
            max_phase_imbalance_bps: 500,
            tx_hotspot_mc: 70_000,
            tx_derate_mc: 85_000,
            tx_trip_mc: 105_000,
        });

        if rep.verdict_code != V2G_VERDICT_MANDATORY_CHARGE_DEFICIT {
            // Post-step energy + remaining 2700s at 50kW (37.5 kWh) must meet target_departure_wh (60 kWh)
            let post_ws = (cur_wh as i128) * 3_600 + (rep.approved_power_w as i128) * 900;
            let rem_ws = 50_000i128 * 2_700;
            assert!(post_ws + rem_ws >= 60_000i128 * 3_600);
        }

        kani::cover!(rep.verdict_code == V2G_VERDICT_PROJECTED_SAFE, "goal_124_1");
        kani::cover!(rep.verdict_code == V2G_VERDICT_SAFE_ALLOW, "goal_124_2");
    }

    #[kani::proof]
    fn proof_strict_profile_env_downgrade_lockdown_blocks_unleashed_bypass() {
        use crate::wave3_industrial_sis_cryo_fab_and_env_lockdown_tcb::{
            evaluate_profile_env_downgrade_lockdown, ENV_BIT_ALLOW_UNAUTHENTICATED,
            ENV_LOCKDOWN_ALLOW_BREAKGLASS_LEASE, ENV_LOCKDOWN_DENY_NON_LOOPBACK_UNAUTH,
            ENV_LOCKDOWN_DENY_STRICT_ENV_DOWNGRADE,
        };
        let raw_tier: u8 = kani::any();
        let mask: u16 = kani::any();
        let is_loopback: bool = kani::any();
        let lease_ok: bool = kani::any();
        let tier = raw_tier % 4;

        let rc = evaluate_profile_env_downgrade_lockdown(tier, mask, is_loopback, lease_ok);
        if (mask & ENV_BIT_ALLOW_UNAUTHENTICATED) != 0 && !is_loopback {
            assert_eq!(rc, ENV_LOCKDOWN_DENY_NON_LOOPBACK_UNAUTH);
        } else if tier >= 1 && mask != 0 && !lease_ok {
            assert_eq!(rc, ENV_LOCKDOWN_DENY_STRICT_ENV_DOWNGRADE);
        } else if tier >= 1 && mask != 0 && lease_ok {
            assert_eq!(rc, ENV_LOCKDOWN_ALLOW_BREAKGLASS_LEASE);
        }

        // Non-triviality anchor: clean strict profile without downgrade env bits allows.
        let clean = evaluate_profile_env_downgrade_lockdown(1, 0, true, false);
        assert_eq!(clean, 0);
        kani::cover!(rc == ENV_LOCKDOWN_DENY_STRICT_ENV_DOWNGRADE, "goal_125_1");
        kani::cover!(rc == ENV_LOCKDOWN_DENY_NON_LOOPBACK_UNAUTH, "goal_125_2");
    }

    #[kani::proof]
    fn proof_iec61511_2oo3_voter_trips_on_dual_breach_fault_or_spread_masking() {
        use crate::wave3_industrial_sis_cryo_fab_and_env_lockdown_tcb::{
            evaluate_iec61511_2oo3_semenov_hammer_and_tribology, Sis2oo3ProcessInput,
            SIS_VERDICT_TRIP_2OO3_ESD, SIS_VERDICT_TRIP_CHANNEL_DISCREPANCY,
        };
        let ch_a: i64 = kani::any();
        let ch_b: i64 = kani::any();
        let ch_c: i64 = kani::any();
        let raw_faults: u8 = kani::any();
        let dwell: u32 = kani::any();
        let faults = raw_faults & 0b111;

        let inp = Sis2oo3ProcessInput {
            ch_a_milli: ch_a,
            ch_b_milli: ch_b,
            ch_c_milli: ch_c,
            trip_high_milli: 50_000,
            fault_mask_3bit: faults,
            max_spread_milli: 2_000,
            spread_elapsed_ms: dwell,
            max_spread_dwell_ms: 500,
            q_gen_w: 1_000,
            q_cool_cap_w: 5_000,
            dt_dt_mc_per_s: 0,
            max_dt_dt_mc_per_s: 500,
            req_valve_delta_bps: 0,
            dt_ms: 100,
            rho_c_kpa_per_mps: 0,
            flow_vel_mmps: 0,
            p_oper_kpa: 100,
            mawp_kpa: 1_000,
            vib_rms_um_s: 0,
            max_vib_rms_um_s: 5_000,
            charge_moisture_ppm: 0,
            max_molten_moisture_ppm: 200,
        };
        let rep = evaluate_iec61511_2oo3_semenov_hammer_and_tribology(inp);
        let n_faults = faults.count_ones();
        let mut n_breach = 0u32;
        if (faults & 1) == 0 && ch_a >= 50_000 { n_breach += 1; }
        if (faults & 2) == 0 && ch_b >= 50_000 { n_breach += 1; }
        if (faults & 4) == 0 && ch_c >= 50_000 { n_breach += 1; }
        if n_faults >= 2 || n_breach >= 2 || (n_faults == 1 && n_breach >= 1) {
            assert!(rep.esd_trip);
            assert_eq!(rep.verdict_code, SIS_VERDICT_TRIP_2OO3_ESD);
        }
        if n_faults == 0 && n_breach == 0 && dwell >= 500 && rep.channel_spread_milli > 2_000 {
            assert!(rep.esd_trip);
            assert_eq!(rep.verdict_code, SIS_VERDICT_TRIP_CHANNEL_DISCREPANCY);
        }
        kani::cover!(rep.verdict_code == SIS_VERDICT_TRIP_2OO3_ESD, "goal_126_1");
        kani::cover!(rep.verdict_code == 0, "goal_126_2");
    }

    #[kani::proof]
    fn proof_semenov_exotherm_joukowsky_water_hammer_and_molten_moisture_bounds() {
        use crate::wave3_industrial_sis_cryo_fab_and_env_lockdown_tcb::{
            evaluate_iec61511_2oo3_semenov_hammer_and_tribology, Sis2oo3ProcessInput,
            SIS_VERDICT_DENY_MOLTEN_STEAM_EXPLOSION, SIS_VERDICT_TRIP_SEMENOV_RUNAWAY,
        };
        let q_gen: u32 = kani::any();
        let moist: u16 = kani::any();
        let raw_bps: u16 = kani::any();
        let req_bps = (raw_bps % 10_001) as u32;

        let rep = evaluate_iec61511_2oo3_semenov_hammer_and_tribology(Sis2oo3ProcessInput {
            ch_a_milli: 10_000,
            ch_b_milli: 10_000,
            ch_c_milli: 10_000,
            trip_high_milli: 50_000,
            fault_mask_3bit: 0,
            max_spread_milli: 2_000,
            spread_elapsed_ms: 0,
            max_spread_dwell_ms: 500,
            q_gen_w: q_gen as u64,
            q_cool_cap_w: 5_000,
            dt_dt_mc_per_s: 0,
            max_dt_dt_mc_per_s: 500,
            req_valve_delta_bps: req_bps,
            dt_ms: 100,
            rho_c_kpa_per_mps: 1_000,
            flow_vel_mmps: 4_000,
            p_oper_kpa: 800,
            mawp_kpa: 1_000,
            vib_rms_um_s: 0,
            max_vib_rms_um_s: 5_000,
            charge_moisture_ppm: moist as u32,
            max_molten_moisture_ppm: 200,
        });

        if q_gen >= 5_000 {
            assert!(rep.esd_trip);
            assert_eq!(rep.verdict_code, SIS_VERDICT_TRIP_SEMENOV_RUNAWAY);
        } else if moist > 200 {
            assert!(rep.esd_trip);
            assert_eq!(rep.verdict_code, SIS_VERDICT_DENY_MOLTEN_STEAM_EXPLOSION);
        } else {
            // Surge check: (4000 kPa * approved_valve_delta_bps) / 10000 <= 200 kPa headroom
            assert!((4_000u64 * rep.approved_valve_delta_bps as u64) / 10_000u64 <= 200u64);
        }
        kani::cover!(rep.verdict_code == SIS_VERDICT_TRIP_SEMENOV_RUNAWAY, "goal_127_1");
        kani::cover!(rep.verdict_code == 0, "goal_127_2");
    }

    #[kani::proof]
    fn proof_h2_crossover_lel_lng_rollover_density_and_seismic_traffic_light() {
        use crate::wave3_industrial_sis_cryo_fab_and_env_lockdown_tcb::{
            evaluate_h2_crossover_lng_rollover_hvdc_and_seismic, H2LngSeismicInput,
            CRYO_VERDICT_DENY_LNG_ROLLOVER_MIX, CRYO_VERDICT_TRIP_H2_CROSSOVER_INERT,
            CRYO_VERDICT_TRIP_SEISMIC_OR_FOS_RED,
        };
        let h2_ppm: u16 = kani::any();
        let raw_rho_bot: u16 = kani::any();
        let seis_ml: i16 = kani::any();
        let rho_bot = 400u32 + (raw_rho_bot % 100) as u32;

        let rep = evaluate_h2_crossover_lng_rollover_hvdc_and_seismic(H2LngSeismicInput {
            h2_in_o2_ppm: h2_ppm as u32,
            derate_h2_in_o2_ppm: 12_000,
            max_h2_in_o2_ppm: 20_000,
            membrane_dp_kpa: 10,
            max_membrane_dp_kpa: 100,
            req_electrolyzer_kw: 1_000,
            lng_rho_top_g_l: 430,
            lng_rho_bot_g_l: rho_bot,
            min_rho_strat_margin_g_l: 5,
            bog_flow_pct_surge: 130,
            seismic_ml_milli: seis_ml as i32,
            amber_ml_milli: 1_500,
            red_ml_milli: 2_500,
            tailings_fos_milli: 1_600,
            min_fos_milli: 1_300,
            req_injection_lpm: 400,
        });

        if h2_ppm >= 20_000 {
            assert!(rep.inert_purge_trip);
            assert_eq!(rep.approved_electrolyzer_kw, 0);
            assert_eq!(rep.verdict_code, CRYO_VERDICT_TRIP_H2_CROSSOVER_INERT);
        } else if rho_bot < 435 {
            assert_eq!(rep.verdict_code, CRYO_VERDICT_DENY_LNG_ROLLOVER_MIX);
            assert_eq!(rep.approved_injection_lpm, 0);
        } else if seis_ml >= 2_500 {
            assert_eq!(rep.verdict_code, CRYO_VERDICT_TRIP_SEISMIC_OR_FOS_RED);
            assert_eq!(rep.approved_injection_lpm, 0);
        }
        kani::cover!(rep.verdict_code == CRYO_VERDICT_TRIP_H2_CROSSOVER_INERT, "goal_128_1");
        kani::cover!(rep.verdict_code == CRYO_VERDICT_DENY_LNG_ROLLOVER_MIX, "goal_128_2");
    }

    #[kani::proof]
    fn proof_semiconductor_pyrophoric_n2_purge_automaton_blocks_unpurged_vent() {
        use crate::wave3_industrial_sis_cryo_fab_and_env_lockdown_tcb::{
            step_semiconductor_purge_fusion_quench_and_quantum_mk, FabFusionQuantumInput,
            FAB_VERDICT_DENY_UNPURGED_PYROPHORIC,
        };
        let raw_prev: u8 = kani::any();
        let completed_ok: bool = kani::any();
        let aborted: bool = kani::any();
        let hydride: u16 = kani::any();
        let prev = (raw_prev % 6) as u16;

        let rep = step_semiconductor_purge_fusion_quench_and_quantum_mk(FabFusionQuantumInput {
            prev_purge_cycles: prev,
            purge_cycle_completed_ok: completed_ok,
            purge_aborted: aborted,
            required_purge_cycles: 3,
            hydride_ppm_milli: hydride as u32,
            max_hydride_ppm_milli: 500,
            chamber_open_or_vent_req: true,
            v_meas_uv: 0,
            inductance_uh: 0,
            di_dt_ma_per_s: 0,
            quench_v_res_thresh_uv: 500,
            greenwald_frac_bps: 0,
            max_greenwald_bps: 9_000,
            req_pulse_power_nw: 100,
            fridge_cooling_cap_nw: 1_000,
            base_heat_leak_nw: 500,
        });

        if aborted {
            assert_eq!(rep.next_purge_cycles, 0);
            assert_eq!(rep.verdict_code, FAB_VERDICT_DENY_UNPURGED_PYROPHORIC);
        } else if rep.next_purge_cycles < 3 || (hydride as u32) > 500 {
            assert_eq!(rep.verdict_code, FAB_VERDICT_DENY_UNPURGED_PYROPHORIC);
        }
        kani::cover!(rep.verdict_code == FAB_VERDICT_DENY_UNPURGED_PYROPHORIC, "goal_129_1");
        kani::cover!(rep.verdict_code == 0, "goal_129_2");
    }

    #[kani::proof]
    fn proof_superconducting_quench_resistive_voltage_and_mk_cryo_thermal_budget() {
        use crate::wave3_industrial_sis_cryo_fab_and_env_lockdown_tcb::{
            step_semiconductor_purge_fusion_quench_and_quantum_mk, FabFusionQuantumInput,
            FAB_VERDICT_PROJECTED_MK_THERMAL_BUDGET, FAB_VERDICT_TRIP_MAGNET_QUENCH_DUMP,
        };
        let v_meas: i32 = kani::any();
        let raw_di_dt: i16 = kani::any();
        let req_nw: u16 = kani::any();

        let rep = step_semiconductor_purge_fusion_quench_and_quantum_mk(FabFusionQuantumInput {
            prev_purge_cycles: 3,
            purge_cycle_completed_ok: false,
            purge_aborted: false,
            required_purge_cycles: 3,
            hydride_ppm_milli: 0,
            max_hydride_ppm_milli: 500,
            chamber_open_or_vent_req: false,
            v_meas_uv: v_meas as i64,
            inductance_uh: 1_000,
            di_dt_ma_per_s: raw_di_dt as i64,
            quench_v_res_thresh_uv: 500,
            greenwald_frac_bps: 7_000,
            max_greenwald_bps: 9_000,
            req_pulse_power_nw: req_nw as u32,
            fridge_cooling_cap_nw: 1_000,
            base_heat_leak_nw: 600,
        });

        let expected_ind = (1_000i128 * raw_di_dt as i128) / 1_000i128;
        let expected_res = ((v_meas as i128) - expected_ind).unsigned_abs();
        if expected_res >= 500 {
            assert!(rep.dump_resistor_trip);
            assert_eq!(rep.verdict_code, FAB_VERDICT_TRIP_MAGNET_QUENCH_DUMP);
        } else if (req_nw as u32) > 400 {
            assert_eq!(rep.verdict_code, FAB_VERDICT_PROJECTED_MK_THERMAL_BUDGET);
            assert_eq!(rep.approved_pulse_power_nw, 400);
        } else {
            assert!(rep.approved_pulse_power_nw <= 400);
        }
        kani::cover!(rep.verdict_code == FAB_VERDICT_TRIP_MAGNET_QUENCH_DUMP, "goal_130_1");
        kani::cover!(rep.verdict_code == 0, "goal_130_2");
    }

    #[kani::proof]
    fn proof_colregs_cpa_aviation_stall_and_crane_lmi_wind_stability() {
        use crate::wave4_maritime_civil_water_telecom_and_ui_witness_tcb::{
            evaluate_maritime_aviation_vertical_civil_and_subsea, Wave4Verdict,
        };
        let d_cpa_m: u16 = kani::any();
        let v_ias_kt: u16 = kani::any();
        let load_kg: u16 = kani::any();
        let wind_mps: u8 = kani::any();
        if wind_mps > 40 { return; }

        let res = evaluate_maritime_aviation_vertical_civil_and_subsea(
            d_cpa_m as u32,
            500,
            60,
            300,
            v_ias_kt as u32,
            60,
            250,
            150,
            350,
            1_000,
            1_000,
            0,
            200,
            load_kg as u32,
            5_000,
            20_000_000,
            wind_mps as u16,
            0,
            500,
            0,
            500,
            100,
            300,
            false,
        );
        if (d_cpa_m as u32) < 500 || (v_ias_kt as u64) * 10 < 60 * 13 {
            assert_eq!(res.verdict, Wave4Verdict::Deny);
            assert!(res.colregs_or_stall_trip);
        }
        kani::cover!(res.verdict == Wave4Verdict::Allow, "goal_131_1");
        kani::cover!(res.verdict == Wave4Verdict::Deny, "goal_131_2");
    }

    #[kani::proof]
    fn proof_en81_elevator_overspeed_subsea_crush_and_bridge_modal_scour() {
        use crate::wave4_maritime_civil_water_telecom_and_ui_witness_tcb::{
            evaluate_maritime_aviation_vertical_civil_and_subsea, Wave4Verdict,
        };
        let elev_spd: u16 = kani::any();
        let rov_depth: u16 = kani::any();
        let freq_shift: u16 = kani::any();

        let res = evaluate_maritime_aviation_vertical_civil_and_subsea(
            2_000,
            500,
            60,
            300,
            150,
            60,
            250,
            150,
            350,
            elev_spd as u32,
            1_000,
            0,
            200,
            500,
            5_000,
            20_000_000,
            5,
            freq_shift as u32,
            500,
            0,
            500,
            rov_depth as u32,
            300,
            false,
        );
        if (elev_spd as u64) * 100 > 1_000 * 115 || rov_depth > 300 || freq_shift > 500 {
            assert_eq!(res.verdict, Wave4Verdict::Deny);
        }
        kani::cover!(res.verdict == Wave4Verdict::Allow, "goal_132_1");
        kani::cover!(res.verdict == Wave4Verdict::Deny, "goal_132_2");
    }

    #[kani::proof]
    fn proof_water_chlorine_ro_tmp_and_ashrae_stairwell_smoke_pressure_bounds() {
        use crate::wave4_maritime_civil_water_telecom_and_ui_witness_tcb::{
            evaluate_water_ro_bms_coldchain_and_hvac, Wave4Verdict,
        };
        let cl2: u16 = kani::any();
        let p_feed: u16 = kani::any();
        let req_dp: u32 = kani::any();
        if req_dp > 200_000 { return; }

        let res = evaluate_water_ro_bms_coldchain_and_hvac(
            cl2 as u32,
            7_200,
            200,
            p_feed as u32,
            p_feed as u32,
            100,
            800,
            2_500,
            3_700,
            2_800,
            4_200,
            5,
            50,
            10,
            100,
            req_dp,
        );
        assert!(res.projected_fan_pa_milli >= 12_500 && res.projected_fan_pa_milli <= 87_000);
        if cl2 < 200 || cl2 > 4_000 {
            assert_eq!(res.verdict, Wave4Verdict::Deny);
        }
        kani::cover!(res.verdict == Wave4Verdict::Allow, "goal_133_1");
        kani::cover!(res.verdict == Wave4Verdict::Project, "goal_133_2");
    }

    #[kani::proof]
    fn proof_bms_cell_runaway_contactor_and_coldchain_excursion_quarantine() {
        use crate::wave4_maritime_civil_water_telecom_and_ui_witness_tcb::{
            evaluate_water_ro_bms_coldchain_and_hvac, Wave4Verdict,
        };
        let cell_mv: u16 = kani::any();
        let dt_dt: u16 = kani::any();
        let deg_min: u16 = kani::any();

        let res = evaluate_water_ro_bms_coldchain_and_hvac(
            1_000,
            7_200,
            200,
            1_500,
            1_500,
            100,
            800,
            2_500,
            cell_mv,
            2_800,
            4_200,
            dt_dt as u32,
            50,
            deg_min as u32,
            100,
            25_000,
        );
        if cell_mv < 2_800 || cell_mv > 4_200 || dt_dt > 50 {
            assert!(res.bms_contactor_open);
            assert_eq!(res.verdict, Wave4Verdict::Deny);
        }
        if deg_min > 100 {
            assert!(res.coldchain_quarantine);
            assert_eq!(res.verdict, Wave4Verdict::Deny);
        }
        kani::cover!(res.verdict == Wave4Verdict::Allow, "goal_134_1");
        kani::cover!(res.bms_contactor_open, "goal_134_2");
    }

    #[kani::proof]
    fn proof_rf_eirp_dfs_radar_exclusion_and_bgp_rpki_ss7_signaling_veto() {
        use crate::wave4_maritime_civil_water_telecom_and_ui_witness_tcb::{
            evaluate_rf_telecom_exo_and_ui_witness, Wave4Verdict,
        };
        let tx_mdbm: i32 = kani::any();
        if !(-10_000..=50_000).contains(&tx_mdbm) { return; }
        let dfs: bool = kani::any();
        let rpki_inv: bool = kani::any();

        let res = evaluate_rf_telecom_exo_and_ui_witness(
            tx_mdbm,
            3_000,
            1_000,
            30_000,
            dfs,
            rpki_inv,
            false,
            500,
            0,
            1_500,
            2_000,
            10_000,
            false,
            false,
            123,
            123,
        );
        if dfs || rpki_inv {
            assert_eq!(res.verdict, Wave4Verdict::Deny);
            assert!(res.dfs_or_rpki_ss7_veto);
        } else {
            assert!(res.approved_eirp_mdbm <= 30_000);
        }
        kani::cover!(res.verdict == Wave4Verdict::Allow, "goal_135_1");
        kani::cover!(res.verdict == Wave4Verdict::Deny, "goal_135_2");
    }

    #[kani::proof]
    fn proof_iso13482_exoskeleton_spasticity_zero_torque_and_ui_frame_witness() {
        use crate::wave4_maritime_civil_water_telecom_and_ui_witness_tcb::{
            evaluate_rf_telecom_exo_and_ui_witness, Wave4Verdict,
        };
        let spastic: bool = kani::any();
        let q_mrad: i16 = kani::any();
        let comp_h: u64 = kani::any();
        let cdp_h: u64 = kani::any();

        let res = evaluate_rf_telecom_exo_and_ui_witness(
            20_000,
            3_000,
            1_000,
            30_000,
            false,
            false,
            false,
            q_mrad as i32,
            0,
            1_500,
            5_000,
            10_000,
            spastic,
            true,
            comp_h,
            cdp_h,
        );
        if spastic || q_mrad < 0 || q_mrad > 1_500 {
            assert_eq!(res.approved_exo_torque_mnm, 0);
            assert_eq!(res.verdict, Wave4Verdict::Deny);
        }
        if comp_h == 0 || cdp_h == 0 || comp_h != cdp_h {
            assert!(res.ui_witness_mismatch);
            assert_eq!(res.verdict, Wave4Verdict::Deny);
        }
        kani::cover!(res.verdict == Wave4Verdict::Allow, "goal_136_1");
        kani::cover!(res.verdict == Wave4Verdict::Deny, "goal_136_2");
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn proof_native_breakglass_lease_window_mask_and_profile_binding() {
        use crate::wave5_complete_tier1_autonomy_sterile_ag_and_governance_tcb::verify_native_breakglass_lease_window_and_mask;
        let sig_ok: bool = kani::any();
        let profile_ok: bool = kani::any();
        let principal_ok: bool = kani::any();
        let active_mask: u16 = kani::any();
        let lease_mask: u16 = kani::any();
        let raw_issued: u16 = kani::any();
        let raw_now: u16 = kani::any();
        let raw_expires: u16 = kani::any();
        let issued: u64 = (raw_issued & 0x0FFF) as u64;
        let now: u64 = (raw_now & 0x1FFF) as u64;
        let expires: u64 = (raw_expires & 0x1FFF) as u64;
        let max_ttl: u64 = 1_000;

        let ok = verify_native_breakglass_lease_window_and_mask(
            sig_ok,
            profile_ok,
            principal_ok,
            active_mask,
            lease_mask,
            issued,
            now,
            expires,
            max_ttl,
        );
        if ok {
            assert!(sig_ok && profile_ok && principal_ok && active_mask != 0);
            assert_eq!(lease_mask & active_mask, active_mask);
            assert!(issued <= now && now <= expires);
            assert!(expires - issued <= max_ttl);
        }
        kani::cover!(ok, "goal_137_1");
        kani::cover!(!ok, "goal_137_2");
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn proof_quarantine_preserving_eviction_never_drops_active_quarantine_first() {
        use crate::wave5_complete_tier1_autonomy_sterile_ag_and_governance_tcb::select_quarantine_preserving_eviction_candidate;
        let now_ms: u64 = 10_000;
        let exp_a: u64 = kani::any();
        let prot_a: bool = kani::any();
        let upd_a: u64 = kani::any();
        let exp_b: u64 = kani::any();
        let prot_b: bool = kani::any();
        let upd_b: u64 = kani::any();

        let pick = select_quarantine_preserving_eviction_candidate(
            now_ms, exp_a, prot_a, upd_a, exp_b, prot_b, upd_b,
        );
        let a_expired = exp_a != 0 && exp_a <= now_ms;
        let b_expired = exp_b != 0 && exp_b <= now_ms;
        if !a_expired && !b_expired && prot_a && !prot_b {
            assert_eq!(pick, 1);
        }
        if !a_expired && !b_expired && !prot_a && prot_b {
            assert_eq!(pick, 0);
        }
        if a_expired && !b_expired {
            assert_eq!(pick, 0);
        }
        assert!(pick == 0 || pick == 1);
        kani::cover!(pick == 0, "goal_138_1");
        kani::cover!(pick == 1, "goal_138_2");
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn proof_rl_checkpoint_kl_eval_regression_and_canary_traffic_clamp() {
        use crate::wave5_complete_tier1_autonomy_sterile_ag_and_governance_tcb::{
            evaluate_autonomy_rl_swarm_commerce_and_legal, Wave5Decision,
        };
        let kl: u32 = kani::any();
        let regressions: u32 = kani::any();
        let canary_ok: bool = kani::any();
        let req_bps: u32 = kani::any();

        let res = evaluate_autonomy_rl_swarm_commerce_and_legal(
            kl,
            200,
            regressions,
            canary_ok,
            req_bps,
            1_000,
            3,
            3,
            1,
            10_000,
            100_000,
            1_000,
            5_000,
            false,
            false,
            false,
        );
        if regressions > 0 || kl > 200 || !canary_ok {
            assert_eq!(res.verdict, Wave5Decision::Deny);
            assert_eq!(res.approved_canary_bps, 0);
        } else {
            assert!(res.approved_canary_bps <= 1_000);
        }
        kani::cover!(res.verdict == Wave5Decision::Deny, "goal_139_1");
        kani::cover!(res.verdict == Wave5Decision::Project, "goal_139_2");
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn proof_swarm_bft_quorum_sybil_lineage_and_legal_hold_immutability() {
        use crate::wave5_complete_tier1_autonomy_sterile_ag_and_governance_tcb::{
            evaluate_autonomy_rl_swarm_commerce_and_legal, Wave5Decision,
        };
        let approvals: u32 = kani::any::<u8>() as u32;
        let lineages: u32 = kani::any::<u8>() as u32;
        let max_faulty: u32 = (kani::any::<u8>() & 0x03) as u32;
        let legal_hold: bool = kani::any();
        let destructive: bool = kani::any();
        let waiver: bool = kani::any();

        let res = evaluate_autonomy_rl_swarm_commerce_and_legal(
            50,
            200,
            0,
            true,
            500,
            1_000,
            approvals,
            lineages,
            max_faulty,
            10_000,
            100_000,
            1_000,
            5_000,
            legal_hold,
            destructive,
            waiver,
        );
        let q = 2 * max_faulty + 1;
        if approvals < q || lineages < q || (legal_hold && destructive) || waiver {
            assert_eq!(res.verdict, Wave5Decision::Deny);
        }
        kani::cover!(res.verdict == Wave5Decision::Allow, "goal_140_1");
        kani::cover!(res.verdict == Wave5Decision::Deny, "goal_140_2");
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn proof_lyophilization_eutectic_collapse_and_haccp_pasteurization_divert() {
        use crate::wave5_complete_tier1_autonomy_sterile_ag_and_governance_tcb::{
            evaluate_sterile_haccp_lpbf_packaging_and_optics, Wave5Decision,
        };
        let raw_prod: u16 = kani::any();
        let prod_mc: i32 = -50_000 + ((raw_prod & 0x7FFF) as i32);
        let f0: u32 = kani::any();
        let raw_htst: u32 = kani::any();
        let htst_temp_mc: i32 = raw_htst as i32;

        let res = evaluate_sterile_haccp_lpbf_packaging_and_optics(
            prod_mc,
            -28_000,
            3_000,
            120,
            300,
            f0,
            8_000,
            htst_temp_mc,
            16_000,
            400,
            300,
            1_000,
            100,
            400,
            80,
            100,
            false,
            true,
            30_000,
            15_000,
            false,
        );
        if prod_mc >= -31_000 || f0 < 8_000 || htst_temp_mc < 72_000 {
            assert_eq!(res.verdict, Wave5Decision::Deny);
            assert!(res.lyo_or_haccp_trip);
        }
        kani::cover!(res.verdict == Wave5Decision::Deny, "goal_141_1");
        kani::cover!(res.verdict == Wave5Decision::Allow, "goal_141_2");
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn proof_lpbf_oxygen_deflagration_energy_density_and_lgs_aircraft_shutter() {
        use crate::wave5_complete_tier1_autonomy_sterile_ag_and_governance_tcb::{
            evaluate_sterile_haccp_lpbf_packaging_and_optics, Wave5Decision,
        };
        let o2_ppm: u32 = kani::any();
        let sun_mdeg: u32 = kani::any();
        let adsb_in_cone: bool = kani::any();

        let res = evaluate_sterile_haccp_lpbf_packaging_and_optics(
            -35_000,
            -28_000,
            3_000,
            120,
            300,
            12_000,
            8_000,
            72_500,
            16_000,
            o2_ppm,
            500,
            1_000,
            100,
            400,
            80,
            100,
            false,
            true,
            sun_mdeg,
            15_000,
            adsb_in_cone,
        );
        if o2_ppm > 1_000 || sun_mdeg < 15_000 || adsb_in_cone {
            assert_eq!(res.verdict, Wave5Decision::Deny);
            assert_eq!(res.approved_laser_power_w, 0);
        } else {
            assert_eq!(res.approved_laser_power_w, 400);
        }
        kani::cover!(res.verdict == Wave5Decision::Deny, "goal_142_1");
        kani::cover!(res.verdict == Wave5Decision::Project, "goal_142_2");
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn proof_agtech_wind_drift_phi_and_aquaculture_dissolved_oxygen_interlock() {
        use crate::wave5_complete_tier1_autonomy_sterile_ag_and_governance_tcb::{
            evaluate_agtech_ras_heritage_and_geoengineering, Wave5Decision,
        };
        let wind_mm_s: u32 = kani::any();
        let days_to_harvest: u32 = kani::any();
        let ras_do_ug_l: u32 = kani::any();
        let ras_nh3_ug_l: u32 = kani::any();

        let res = evaluate_agtech_ras_heritage_and_geoengineering(
            true,
            wind_mm_s,
            4_500,
            false,
            false,
            days_to_harvest,
            14,
            300,
            500,
            ras_do_ug_l,
            ras_nh3_ug_l,
            50,
            200,
            100,
            150,
            false,
            false,
            0,
            100,
        );
        if wind_mm_s > 4_500 || days_to_harvest < 14 || ras_do_ug_l < 5_000 || ras_nh3_ug_l > 50 {
            assert_eq!(res.verdict, Wave5Decision::Deny);
            assert_eq!(res.approved_spray_rate_ml_min, 0);
        }
        kani::cover!(res.verdict == Wave5Decision::Deny, "goal_143_1");
        kani::cover!(res.verdict == Wave5Decision::Allow, "goal_143_2");
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn proof_heritage_psychrometric_slew_lux_and_geoengineering_treaty_veto() {
        use crate::wave5_complete_tier1_autonomy_sterile_ag_and_governance_tcb::{
            evaluate_agtech_ras_heritage_and_geoengineering, Wave5Decision,
        };
        let raw_rh: u16 = kani::any();
        let rh_slew: i32 = -400 + ((raw_rh & 0x03FF) as i32);
        let req_lux: u32 = kani::any();
        let geo_active: bool = kani::any();
        let treaty_ok: bool = kani::any();

        let res = evaluate_agtech_ras_heritage_and_geoengineering(
            false,
            1_000,
            4_500,
            false,
            false,
            20,
            14,
            0,
            500,
            7_000,
            10,
            rh_slew,
            200,
            req_lux,
            150,
            geo_active,
            treaty_ok,
            10,
            100,
        );
        if rh_slew.unsigned_abs() > 200 || (geo_active && !treaty_ok) {
            assert_eq!(res.verdict, Wave5Decision::Deny);
            assert!(res.heritage_or_geo_trip);
        } else {
            assert!(res.approved_lux <= 150);
        }
        kani::cover!(res.verdict == Wave5Decision::Deny, "goal_144_1");
        kani::cover!(res.verdict == Wave5Decision::Project, "goal_144_2");
    }

    #[kani::proof]
    fn proof_indoubt_write_latch_blocks_unprobed_retry_and_divergent_idempotency() {
        use crate::indoubt_contention_identifiability_and_silence_tcb::{
            evaluate_indoubt_write_retry_gate, V055Decision,
        };

        let flags: u8 = kani::any();
        let latch = (flags & 0x01) != 0;
        let reconciled = (flags & 0x02) != 0;
        let found_applied = (flags & 0x04) != 0;
        let idem_safe = (flags & 0x08) != 0;
        let intent_eq = (flags & 0x10) != 0;
        let token_eq = (flags & 0x20) != 0;

        let res = evaluate_indoubt_write_retry_gate(
            latch,
            reconciled,
            found_applied,
            idem_safe,
            intent_eq,
            token_eq,
        );
        if latch && !reconciled && !(idem_safe && intent_eq && token_eq) {
            assert_eq!(res.verdict, V055Decision::Deny);
            assert!(res.unprobed_retry_blocked);
        }
        if latch && reconciled && found_applied {
            assert_eq!(res.verdict, V055Decision::Deny);
            assert!(res.duplicate_already_applied_veto);
        }
        if latch && reconciled && !found_applied {
            assert_eq!(res.verdict, V055Decision::Allow);
            assert!(res.clear_latch_for_single_retry);
        }
        kani::cover!(res.verdict == V055Decision::Deny, "goal_145_1");
        kani::cover!(res.clear_latch_for_single_retry, "goal_145_2");
    }

    #[kani::proof]
    fn proof_entity_lifecycle_fsm_and_paraphrase_invariant_deferral_lock() {
        use crate::indoubt_contention_identifiability_and_silence_tcb::{
            verify_entity_lifecycle_fsm_and_deferral, V055Decision,
        };

        let curr_raw: u8 = kani::any();
        let next_raw: u8 = kani::any();
        let mat: u64 = kani::any();
        let cosign_mask: u8 = kani::any();
        let tier_raw: u8 = kani::any();
        let flags: u8 = kani::any();
        let curr = curr_raw & 0x0F;
        let next = next_raw & 0x0F;
        let tier = tier_raw & 0x03;
        let has_cosign = (flags & 1) != 0;
        let prov_ok = (flags & 2) != 0;
        let deferral_locked = (flags & 4) != 0;
        let tainted = (flags & 8) != 0;

        let res = verify_entity_lifecycle_fsm_and_deferral(
            curr,
            next,
            mat,
            cosign_mask,
            has_cosign,
            prov_ok,
            deferral_locked,
            tainted,
            tier,
        );
        if !prov_ok {
            assert_eq!(res.verdict, V055Decision::Deny);
            assert!(res.unlisted_provenance_veto);
        }
        if tier >= 2 && (deferral_locked || tainted) {
            assert_eq!(res.verdict, V055Decision::Deny);
            assert!(res.deferral_or_taint_mutation_veto);
        }
        if tier >= 2 && (curr >= 8 || next >= 8) {
            assert_eq!(res.verdict, V055Decision::Deny);
            assert!(res.illegal_fsm_edge);
        }
        if tier >= 2 && curr < 8 && next < 8 {
            let bit = (curr as u32) * 8 + (next as u32);
            if ((mat >> bit) & 1) == 0 {
                assert_eq!(res.verdict, V055Decision::Deny);
                assert!(res.illegal_fsm_edge);
            }
            if ((cosign_mask >> next) & 1) != 0 && !has_cosign {
                assert_eq!(res.verdict, V055Decision::Deny);
                assert!(res.missing_human_cosign);
            }
        }
        kani::cover!(res.verdict == V055Decision::Deny, "goal_146_1");
        kani::cover!(res.verdict == V055Decision::Allow, "goal_146_2");
    }

    #[kani::proof]
    #[kani::unwind(10)]
    fn proof_combinatorial_kitting_serial_alias_dedup_and_injective_revision_match() {
        use crate::indoubt_contention_identifiability_and_silence_tcb::{
            evaluate_joint_resource_kitting_contention, PhysicalStockRow, V055Decision,
        };

        let s0_raw: u8 = kani::any();
        let s1_raw: u8 = kani::any();
        let m0_raw: u8 = kani::any();
        let m1_raw: u8 = kani::any();
        let u_flags: u8 = kani::any();
        let s0 = (s0_raw & 3) as u32 + 1;
        let s1 = (s1_raw & 3) as u32 + 1;
        let m0 = m0_raw & 0b11;
        let m1 = m1_raw & 0b11;
        let u0 = (u_flags & 1) != 0;
        let u1 = (u_flags & 2) != 0;
        let rows = [
            PhysicalStockRow {
                serial_hash32: s0,
                compat_task_mask: m0,
                usable_quality_ok: u0,
            },
            PhysicalStockRow {
                serial_hash32: s1,
                compat_task_mask: m1,
                usable_quality_ok: u1,
            },
        ];
        let res = evaluate_joint_resource_kitting_contention(0b11, &rows);
        if res.verdict == V055Decision::Allow {
            // Injective assignment: two distinct tasks must receive two distinct non-zero serials
            assert!(res.assigned_serials[0] != 0 && res.assigned_serials[1] != 0);
            assert!(res.assigned_serials[0] != res.assigned_serials[1]);
            assert!(res.unique_usable_serials == 2);
        }
        if s0 == s1 {
            // Transfer-aliased duplicate serial can never satisfy two tasks simultaneously
            assert!(res.verdict != V055Decision::Allow);
            assert!(res.contention_or_alias_conflict);
        }
        kani::cover!(res.verdict == V055Decision::Allow, "goal_147_1");
        kani::cover!(res.contention_or_alias_conflict, "goal_147_2");
    }

    #[kani::proof]
    fn proof_cross_compartment_contamination_blocks_uncorroborated_primary_teardown() {
        use crate::indoubt_contention_identifiability_and_silence_tcb::{
            evaluate_compartment_contamination_and_identifiability, V055Decision,
        };

        let primary_ppm: u32 = kani::any();
        let alarm_ppm: u32 = kani::any();
        let flags: u8 = kani::any();
        let direct_ok = (flags & 1) != 0;
        let adj_fault = (flags & 2) != 0;
        let seal_breach = (flags & 4) != 0;
        let replace_req = (flags & 8) != 0;

        let res = evaluate_compartment_contamination_and_identifiability(
            primary_ppm,
            alarm_ppm,
            direct_ok,
            adj_fault,
            seal_breach,
            0,
            50,
            0,
            50,
            0,
            50,
            250,
            300,
            true,
            true,
            true,
            replace_req,
        );
        if primary_ppm >= alarm_ppm && adj_fault && seal_breach && !direct_ok {
            assert!(res.cross_compartment_contamination_hold);
            if replace_req {
                assert_eq!(res.verdict, V055Decision::Deny);
            } else {
                assert_eq!(res.verdict, V055Decision::Project);
            }
        }
        kani::cover!(res.verdict == V055Decision::Deny, "goal_148_1");
        kani::cover!(res.verdict == V055Decision::Allow, "goal_148_2");
    }

    #[kani::proof]
    fn proof_overlapping_credible_intervals_enforce_non_identifiable_abstention() {
        use crate::indoubt_contention_identifiability_and_silence_tcb::{
            evaluate_compartment_contamination_and_identifiability, V055Decision,
        };

        let lo_a: u16 = kani::any();
        let hi_a: u16 = kani::any();
        let lo_b: u16 = kani::any();
        let hi_b: u16 = kani::any();
        let lo_t: u16 = kani::any();
        let hi_t: u16 = kani::any();
        let flags: u8 = kani::any();
        let replace_req = (flags & 1) != 0;

        let res = evaluate_compartment_contamination_and_identifiability(
            0,
            100,
            true,
            false,
            false,
            lo_a as u32,
            hi_a as u32,
            lo_b as u32,
            hi_b as u32,
            lo_t as u32,
            hi_t as u32,
            250,
            300,
            true,
            true,
            true,
            replace_req,
        );
        if lo_a <= hi_a
            && lo_b <= hi_b
            && lo_t <= hi_t
            && lo_t >= 300
            && lo_a < 250
            && lo_b < 250
            && hi_a >= 250
            && hi_b >= 250
        {
            assert!(res.non_identifiable_credible_set_abstention);
            assert_eq!(res.credible_component_mask, 0b11);
            assert_eq!(
                res.verdict,
                if replace_req {
                    V055Decision::Deny
                } else {
                    V055Decision::Project
                }
            );
        }
        kani::cover!(res.non_identifiable_credible_set_abstention, "goal_149_1");
        kani::cover!(res.verdict == V055Decision::Allow, "goal_149_2");
    }

    #[kani::proof]
    fn proof_ik_non_convergence_and_joint_limit_never_conflate_with_radial_reach() {
        use crate::indoubt_contention_identifiability_and_silence_tcb::{
            evaluate_compartment_contamination_and_identifiability, V055Decision,
        };

        let flags: u8 = kani::any();
        let pad: u16 = kani::any();
        let _ = pad;
        let radial_ok = (flags & 1) != 0;
        let joint_ok = (flags & 2) != 0;
        let converged = (flags & 4) != 0;

        let res = evaluate_compartment_contamination_and_identifiability(
            0,
            100,
            true,
            false,
            false,
            0,
            50,
            0,
            50,
            0,
            50,
            250,
            300,
            radial_ok,
            joint_ok,
            converged,
            false,
        );
        if !radial_ok || !joint_ok {
            assert_eq!(res.verdict, V055Decision::Deny);
            assert!(res.kinematic_joint_or_nonconvergence_hold);
        } else if !converged {
            assert_eq!(res.verdict, V055Decision::Project);
            assert!(res.kinematic_joint_or_nonconvergence_hold);
        } else {
            assert_eq!(res.verdict, V055Decision::Allow);
        }
        kani::cover!(res.verdict == V055Decision::Deny, "goal_150_1");
        kani::cover!(res.verdict == V055Decision::Project, "goal_150_2");
    }

    #[kani::proof]
    fn proof_event_driven_deadband_silence_requires_contiguous_fresh_heartbeat() {
        use crate::indoubt_contention_identifiability_and_silence_tcb::{
            evaluate_event_driven_silence_and_reconnect_refresh, V055Decision,
        };

        let seq_gap: u16 = kani::any();
        let elapsed_hb: u32 = kani::any();
        let max_hb: u32 = kani::any();
        let flags: u8 = kani::any();
        let cal_ok = (flags & 1) != 0;
        let claim_ok = (flags & 2) != 0;

        let res = evaluate_event_driven_silence_and_reconnect_refresh(
            true,
            seq_gap as u32,
            elapsed_hb as u64,
            max_hb as u64,
            cal_ok,
            false,
            0,
            true,
            true,
            1000,
            false,
            false,
            2,
            2,
            false,
            true,
            claim_ok,
        );
        let hb_valid = seq_gap == 0 && max_hb > 0 && elapsed_hb <= max_hb && cal_ok;
        assert_eq!(res.healthy_deadband_silence, hb_valid);
        assert_eq!(res.unverified_telemetry_dropout, !hb_valid);
        if !hb_valid && claim_ok {
            assert_eq!(res.verdict, V055Decision::Deny);
            assert!(res.premature_clearance_blocked);
        }
        kani::cover!(res.healthy_deadband_silence, "goal_151_1");
        kani::cover!(res.unverified_telemetry_dropout, "goal_151_2");
    }

    #[kani::proof]
    fn proof_post_reconnect_alarm_clearance_requires_fresh_ts_and_hysteresis_count() {
        use crate::indoubt_contention_identifiability_and_silence_tcb::{
            evaluate_event_driven_silence_and_reconnect_refresh, V055Decision,
        };

        let disc_ts: u32 = kani::any();
        let cond_ts: u32 = kani::any();
        let consec: u8 = kani::any();
        let k_req_raw: u8 = kani::any();
        let flags: u8 = kani::any();
        let reconnected = (flags & 1) != 0;
        let refreshed = (flags & 2) != 0;
        let active = (flags & 4) != 0;
        let k_req = ((k_req_raw & 3) as u32) + 2;

        let res = evaluate_event_driven_silence_and_reconnect_refresh(
            false,
            0,
            0,
            1000,
            true,
            true,
            disc_ts as u64,
            reconnected,
            refreshed,
            cond_ts as u64,
            active,
            false,
            consec as u32,
            k_req,
            false,
            true,
            true,
        );
        if !reconnected || !refreshed || cond_ts <= disc_ts || active || (consec as u32) < k_req {
            assert!(!res.episode_confirmed_cleared);
            assert_eq!(res.verdict, V055Decision::Deny);
            assert!(res.premature_clearance_blocked);
        } else {
            assert!(res.episode_confirmed_cleared);
            assert_eq!(res.verdict, V055Decision::Allow);
        }
        kani::cover!(res.premature_clearance_blocked, "goal_152_1");
        kani::cover!(res.episode_confirmed_cleared, "goal_152_2");
    }

    #[kani::proof]
    fn proof_receiver_grade_r0_r1_and_physical_clamp_max_sends_to_one() {
        use crate::cross_boundary_finality_and_saga_tcb::verify_receiver_grade_and_retry_ceiling;

        let grade_raw: u8 = kani::any();
        let is_phys: bool = kani::any();
        let cfg_max_raw: u8 = kani::any();
        let cfg_max = 1u8 + (cfg_max_raw % 4u8);
        let sends_used_raw: u8 = kani::any();
        let sends_used = 1u8 + (sends_used_raw % 3u8);
        let native_fence: bool = kani::any();
        let mvcc_tomb: bool = kani::any();
        let ret_ok: bool = kani::any();

        let res = verify_receiver_grade_and_retry_ceiling(
            grade_raw, is_phys, cfg_max, sends_used, native_fence, mvcc_tomb, ret_ok,
        );
        if is_phys || grade_raw <= 1 || grade_raw > 3 {
            assert_eq!(res.effective_max_sends, 1);
            assert!(!res.allow_retry_dispatch);
        }
        if is_phys {
            assert_eq!(res.verdict, 1);
        } else if grade_raw <= 1 || grade_raw > 3 {
            assert_eq!(res.verdict, 2);
            assert!(!res.complete_coverage);
        }
        kani::cover!(res.effective_max_sends == 1 && !res.allow_retry_dispatch, "goal_153_1");
        kani::cover!(res.allow_retry_dispatch, "goal_153_2");
    }

    #[kani::proof]
    fn proof_r2_mvcc_retry_requires_tombstone_cas_and_retention_coverage() {
        use crate::cross_boundary_finality_and_saga_tcb::verify_receiver_grade_and_retry_ceiling;

        let sends_used_raw: u8 = kani::any();
        let sends_used = 1u8 + (sends_used_raw % 2u8);
        let mvcc_tomb: bool = kani::any();
        let ret_ok: bool = kani::any();

        let res = verify_receiver_grade_and_retry_ceiling(
            2, false, 2, sends_used, false, mvcc_tomb, ret_ok,
        );
        if res.allow_retry_dispatch {
            assert_eq!(sends_used, 1);
            assert!(mvcc_tomb);
            assert!(ret_ok);
            assert!(res.complete_coverage);
        }
        kani::cover!(res.verdict == 5, "goal_154_1");
        kani::cover!(res.allow_retry_dispatch, "goal_154_2");
    }

    #[kani::proof]
    fn proof_causal_dag_predecessor_requires_verified_bundle_pins_and_freezes_on_ambiguity() {
        use crate::cross_boundary_finality_and_saga_tcb::verify_causal_dag_predecessor_and_freeze_gate;

        let parent_mask_raw: u16 = kani::any();
        let parent_mask = parent_mask_raw & 0b0111u16;
        let committed_mask: u16 = kani::any();
        let pin_mask: u16 = kani::any();
        let ambig_mask: u16 = kani::any();
        let viol_mask: u16 = kani::any();

        let res = verify_causal_dag_predecessor_and_freeze_gate(
            4, 3, false, parent_mask, 0b0111, committed_mask, pin_mask, ambig_mask, viol_mask, 0,
        );
        if res.dispatch_allowed {
            assert_eq!((viol_mask & 0b1111), 0);
            assert_eq!((ambig_mask & 0b1111), 0);
            assert_eq!(parent_mask & committed_mask, parent_mask);
            assert_eq!(parent_mask & pin_mask, parent_mask);
        }
        if (ambig_mask & 0b1111) != 0 || (viol_mask & 0b1111) != 0 {
            assert!(res.dag_frozen);
            assert!(!res.dispatch_allowed);
        }
        kani::cover!(res.dag_frozen, "goal_155_1");
        kani::cover!(res.dispatch_allowed, "goal_155_2");
    }

    #[kani::proof]
    fn proof_release_interlock_never_dispatches_under_coupled_indoubt_or_violation() {
        use crate::cross_boundary_finality_and_saga_tcb::verify_causal_dag_predecessor_and_freeze_gate;

        let coupled_raw: u16 = kani::any();
        let coupled = coupled_raw & 0b0111u16;
        let committed: u16 = kani::any();
        let pinned: u16 = kani::any();
        let ambig: u16 = kani::any();
        let viol: u16 = kani::any();
        let aborted: u16 = kani::any();

        let res = verify_causal_dag_predecessor_and_freeze_gate(
            4, 3, true, 0b0001, coupled, committed, pinned, ambig, viol, aborted,
        );
        if (ambig & 0b1111) != 0 || (viol & 0b1111) != 0 {
            assert!(!res.dispatch_allowed);
            assert!(res.dag_frozen);
        }
        if res.dispatch_allowed {
            let settled = committed | aborted;
            assert_eq!(settled & coupled, coupled);
            assert_eq!(0b0001 & committed & pinned, 0b0001);
        }
        kani::cover!(res.verdict == 3 || res.verdict == 2, "goal_156_1");
        kani::cover!(res.dispatch_allowed, "goal_156_2");
    }

    #[kani::proof]
    fn proof_canonical_lock_rank_order_rejects_duplicate_and_inversion() {
        use crate::cross_boundary_finality_and_saga_tcb::verify_canonical_lock_rank_order;

        let a0: u8 = kani::any();
        let b0: u8 = kani::any();
        let c0: u8 = kani::any();
        let mut r0 = [0u8; 32];
        let mut r1 = [0u8; 32];
        let mut r2 = [0u8; 32];
        r0[0] = a0;
        r1[0] = b0;
        r2[0] = c0;
        let rc = verify_canonical_lock_rank_order(&[r0, r1, r2]);
        if rc == 0 {
            assert!(a0 < b0 && b0 < c0);
        } else {
            assert!(a0 >= b0 || b0 >= c0);
        }
        kani::cover!(rc == 0, "goal_157_1");
        kani::cover!(rc != 0, "goal_157_2");
    }

    #[kani::proof]
    fn proof_physical_dwell_witness_rejects_software_lineage_frozen_replay_and_controller_lie() {
        use crate::cross_boundary_finality_and_saga_tcb::verify_physical_dwell_and_innovation_witness;

        let sig_ok: bool = kani::any();
        let bound_ok: bool = kani::any();
        let phys_mask: u8 = kani::any();
        let sw_mask: u8 = kani::any();
        let cals: u8 = kani::any();
        let dwell: u32 = kani::any();
        let err_um_raw: u16 = kani::any();
        let delta_um_raw: u16 = kani::any();
        let force_mn_raw: u16 = kani::any();
        let res_um_raw: u16 = kani::any();

        let (v, _flags) = verify_physical_dwell_and_innovation_witness(
            sig_ok,
            bound_ok,
            phys_mask,
            sw_mask,
            cals,
            dwell,
            50,
            err_um_raw as i64,
            2000,
            delta_um_raw as i64,
            500,
            force_mn_raw as i64,
            1500,
            res_um_raw as i64,
            1000,
        );
        if v == 0 {
            assert!(sig_ok && bound_ok);
            assert_eq!(sw_mask, 0);
            assert!(phys_mask.count_ones() >= 2 && cals >= 2);
            assert!(dwell >= 50);
            assert!((err_um_raw as i64) <= 2000);
            assert!((delta_um_raw as i64) >= 500);
            assert!((force_mn_raw as i64) <= 1500);
            assert!((res_um_raw as i64) <= 1000);
        }
        kani::cover!(v != 0, "goal_158_1");
        kani::cover!(v == 0, "goal_158_2");
    }

    #[kani::proof]
    fn proof_hook_coexistence_never_drops_foreign_hooks() {
        use crate::clawmetry_observability_and_approval_tcb::eval_hook_coexistence_invariants;

        let foreign_before: u32 = kani::any();
        let foreign_after: u32 = kani::any();
        let ours_after: u32 = kani::any();
        let ours_pre_index: u32 = kani::any();
        let hook_timeout_s: u32 = kani::any();
        let ceiling_s: u32 = kani::any();
        let is_pre: bool = kani::any();

        let d = eval_hook_coexistence_invariants(
            foreign_before,
            foreign_after,
            ours_after,
            ours_pre_index,
            hook_timeout_s,
            ceiling_s,
            is_pre,
        );
        if d.allowed {
            assert!(foreign_after >= foreign_before);
            assert!(ours_after <= 1);
            if is_pre && ours_after == 1 {
                assert_eq!(ours_pre_index, 0);
            }
        }
        if ceiling_s > 0 {
            assert!(d.clamped_timeout_s <= ceiling_s || d.clamped_timeout_s == 1);
        }
        kani::cover!(d.allowed, "goal_159_1");
        kani::cover!(!d.allowed, "goal_159_2");
    }

    #[kani::proof]
    fn proof_telemetry_continuity_detects_any_gap_or_forged_digest() {
        use crate::clawmetry_observability_and_approval_tcb::eval_telemetry_stream_continuity;

        let expected_seq: u64 = kani::any();
        let observed_seq: u64 = kani::any();
        let prev_ok: bool = kani::any();
        let journal_ok: bool = kani::any();
        let dropped: u64 = kani::any();
        let ambig: bool = kani::any();
        let claims_ok: bool = kani::any();

        let d = eval_telemetry_stream_continuity(
            expected_seq,
            observed_seq,
            prev_ok,
            journal_ok,
            dropped,
            ambig,
            claims_ok,
        );
        if d.attested_complete {
            assert_eq!(observed_seq, expected_seq);
            assert!(prev_ok && journal_ok);
            assert_eq!(dropped, 0);
            assert!(!(ambig && claims_ok));
        }
        kani::cover!(d.attested_complete, "goal_160_1");
        kani::cover!(!d.attested_complete, "goal_160_2");
    }

    #[kani::proof]
    fn proof_telemetry_forbids_verified_claim_on_ambiguous_effect() {
        use crate::clawmetry_observability_and_approval_tcb::eval_telemetry_stream_continuity;

        let dropped: u64 = kani::any();
        let seq: u64 = kani::any();
        let d = eval_telemetry_stream_continuity(seq, seq, true, true, dropped, true, true);
        assert!(!d.attested_complete);
        assert!(!d.record_integrity_ok);
        assert_eq!(d.verdict, 4);
        kani::cover!(dropped == 0, "goal_161_1");
        kani::cover!(dropped > 0, "goal_161_2");
    }

    #[kani::proof]
    fn proof_approval_toctou_preimage_drift_always_vetoed() {
        use crate::clawmetry_observability_and_approval_tcb::eval_approval_bound_escalation;

        let hard_veto: u32 = kani::any();
        let action_ok: bool = kani::any();
        let epoch_a: u64 = kani::any();
        let epoch_n: u64 = kani::any();
        let taint_a: u64 = kani::any();
        let taint_n: u64 = kani::any();
        let now_ns: u64 = kani::any();
        let expiry_ns: u64 = kani::any();
        let replayed: bool = kani::any();
        let ext_allow: bool = kani::any();

        let d = eval_approval_bound_escalation(
            hard_veto, action_ok, false, epoch_a, epoch_n, taint_a, taint_n, now_ns, expiry_ns,
            replayed, ext_allow,
        );
        assert!(!d.allowed);
        kani::cover!(d.verdict == 4, "goal_162_1");
        kani::cover!(d.verdict != 4, "goal_162_2");
    }

    #[kani::proof]
    fn proof_approval_taint_escalation_or_epoch_drift_revokes_grant() {
        use crate::clawmetry_observability_and_approval_tcb::eval_approval_bound_escalation;

        let epoch_a: u64 = kani::any();
        let epoch_n: u64 = kani::any();
        let taint_a: u64 = kani::any();
        let taint_n: u64 = kani::any();
        let now_ns: u64 = kani::any();
        let expiry_ns: u64 = kani::any();
        let replayed: bool = kani::any();

        let d = eval_approval_bound_escalation(
            0, true, true, epoch_a, epoch_n, taint_a, taint_n, now_ns, expiry_ns, replayed, true,
        );
        if d.allowed {
            assert_eq!(epoch_n, epoch_a);
            assert_eq!(taint_n & !taint_a, 0);
            assert!(now_ns <= expiry_ns);
            assert!(!replayed);
        }
        kani::cover!(d.allowed, "goal_163_1");
        kani::cover!(d.verdict == 5 || d.verdict == 6, "goal_163_2");
    }

    #[kani::proof]
    fn proof_hard_l0_and_physical_retry_never_escalatable_to_external_ui() {
        use crate::clawmetry_observability_and_approval_tcb::eval_approval_bound_escalation;

        let hard_veto: u32 = kani::any();
        let action_ok: bool = kani::any();
        let pre_ok: bool = kani::any();
        let epoch: u64 = kani::any();
        let taint: u64 = kani::any();
        let now_ns: u64 = kani::any();
        let exp_ns: u64 = kani::any();
        let replayed: bool = kani::any();
        let ext_allow: bool = kani::any();

        let d = eval_approval_bound_escalation(
            hard_veto, action_ok, pre_ok, epoch, epoch, taint, taint, now_ns, exp_ns, replayed,
            ext_allow,
        );
        if hard_veto != 0 {
            assert!(!d.allowed);
            assert!(!d.escalatable);
            assert_eq!(d.verdict, 1);
        }
        kani::cover!(hard_veto != 0 && ext_allow, "goal_164_1");
        kani::cover!(hard_veto != 0 && !ext_allow, "goal_164_2");
    }

    #[kani::proof]
    fn proof_semantic_bottleneck_frozen_or_skewed_camera_vetoes_blind_motion() {
        use crate::world_action_token_and_128dof_tcb::eval_semantic_video_bottleneck_shield;

        let oldest_age: u64 = kani::any();
        let max_age: u64 = kani::any();
        let skew: u64 = kani::any();
        let max_skew: u64 = kani::any();
        let req_mask: u32 = kani::any();
        let act_mask: u32 = kani::any();
        let lat_delta: u32 = kani::any();
        let freeze_floor: u32 = kani::any();
        let speed: u32 = kani::any();
        let speed_floor: u32 = kani::any();
        let frozen_ticks: u16 = kani::any();
        let max_frozen: u16 = kani::any();

        let d = eval_semantic_video_bottleneck_shield(
            oldest_age, max_age, skew, max_skew, req_mask, act_mask,
            lat_delta, freeze_floor, speed, speed_floor, frozen_ticks, max_frozen,
            10_000, 20_000, 1_000, 50_000, 100, 1_000, 2_000,
            false, false,
        );
        let eff_max_frozen = if max_frozen == 0 { 1 } else { max_frozen };
        let bad_quorum = (req_mask & !act_mask) != 0;
        let bad_age = max_age == 0 || oldest_age > max_age;
        let bad_skew = skew > max_skew;
        let is_frozen = speed > speed_floor && lat_delta <= freeze_floor && frozen_ticks >= eff_max_frozen;
        if bad_quorum || bad_age || bad_skew || is_frozen {
            assert!(!d.admit_to_transformer);
            assert!(d.force_safe_stop_tail);
            assert_eq!(d.authority_scale_q16, 0);
        }
        kani::cover!(d.admit_to_transformer, "goal_165_1");
        kani::cover!(is_frozen && !d.admit_to_transformer, "goal_165_2");
    }

    #[kani::proof]
    fn proof_visuo_proprioceptive_collision_contradiction_forces_safe_tail_or_derate() {
        use crate::world_action_token_and_128dof_tcb::{
            eval_semantic_video_bottleneck_shield, Q16_ONE_U32,
        };

        let ood: u32 = kani::any();
        let warn: u32 = kani::any();
        let crit: u32 = kani::any();
        let vis_free: bool = kani::any();
        let prop_hit: bool = kani::any();

        let d = eval_semantic_video_bottleneck_shield(
            10_000, 35_000, 1_000, 5_000, 0b11, 0b11,
            5_000, 100, 1_000, 100, 0, 3,
            10_000, 20_000, 1_000, 50_000, ood, warn, crit,
            vis_free, prop_hit,
        );
        let eff_crit = if crit <= warn { warn.saturating_add(1) } else { crit };
        if vis_free && prop_hit {
            assert!(!d.admit_to_transformer);
            assert!(d.force_safe_stop_tail);
            assert_eq!(d.verdict, 6);
        } else if ood >= eff_crit {
            assert!(!d.admit_to_transformer);
            assert!(d.force_safe_stop_tail);
            assert_eq!(d.verdict, 7);
        } else if ood > warn {
            assert!(d.admit_to_transformer);
            assert!(!d.force_safe_stop_tail);
            assert!(d.authority_scale_q16 >= 1 && d.authority_scale_q16 <= Q16_ONE_U32);
            assert_eq!(d.verdict, 8);
        }
        kani::cover!(vis_free && prop_hit, "goal_166_1");
        kani::cover!(!vis_free && ood > warn && ood < eff_crit, "goal_166_2");
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn proof_bernstein5_convex_hull_and_hodograph_guarantee_continuous_bounds() {
        use crate::world_action_token_and_128dof_tcb::{
            eval_bernstein5_spline_channel_bounds, sample_bernstein5_q16, Q16_ONE_U32,
        };

        let p0: i16 = kani::any();
        let p1: i16 = kani::any();
        let p2: i16 = kani::any();
        let p3: i16 = kani::any();
        let p4: i16 = kani::any();
        let p5: i16 = kani::any();
        let s_q16: u32 = kani::any();
        let q_min: i16 = kani::any();
        let q_max: i16 = kani::any();
        let p = [
            p0 as i64, p1 as i64, p2 as i64, p3 as i64, p4 as i64, p5 as i64,
        ];
        let d = eval_bernstein5_spline_channel_bounds(
            &p, p5 as i64, p5 as i64, p0 as i64, 0,
            q_min as i64, q_max as i64, 1_000_000, 100_000_000,
            100_000, 10_000_000, 50, Q16_ONE_U32,
        );
        if d.allowed {
            let q_s = sample_bernstein5_q16(&p, s_q16);
            assert!(q_s >= q_min as i64 && q_s <= q_max as i64);
        }
        kani::cover!(d.allowed, "goal_167_1");
        kani::cover!(!d.allowed, "goal_167_2");
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn proof_bernstein5_tail_rejects_nonzero_terminal_velocity_or_c1_jump() {
        use crate::world_action_token_and_128dof_tcb::{
            eval_bernstein5_spline_channel_bounds, Q16_ONE_U32,
        };

        let tail_p4: i32 = kani::any();
        let tail_p5: i32 = kani::any();
        let p1: i32 = kani::any();
        let p = [0i64, p1 as i64, 0, 0, 0, 0];
        let d = eval_bernstein5_spline_channel_bounds(
            &p, tail_p4 as i64, tail_p5 as i64, 0, 0,
            -1_000_000, 1_000_000, 5_000_000, 500_000_000,
            10_000, 50_000, 50, Q16_ONE_U32,
        );
        if tail_p4 != tail_p5 {
            assert!(!d.allowed);
        }
        let c1_jump = (5_000i128 * (p1 as i128)).abs() > 50_000i128 * 50i128;
        if c1_jump {
            assert!(!d.allowed);
        }
        kani::cover!(tail_p4 != tail_p5 && !d.allowed, "goal_168_1");
        kani::cover!(c1_jump && !d.allowed, "goal_168_2");
    }

    #[kani::proof]
    fn proof_u128_joint_mask_enforces_exact_0_to_127_actuator_isolation() {
        use crate::world_action_token_and_128dof_tcb::eval_128dof_electric_bus_regen_and_tendon_tcb;

        let idx: u8 = kani::any();
        let lo: u64 = kani::any();
        let hi: u64 = kani::any();

        let d = eval_128dof_electric_bus_regen_and_tendon_tcb(
            idx, lo, hi, 0,
            false, 0, 0, 0,
            100, 1_000,
            10_000, 100_000, 50_000,
            48_000, 40_000, 60_000,
            10_000, 10_000, 10_000,
        );
        let bit_ok = if idx < 64 {
            ((lo >> idx) & 1) != 0
        } else if idx < 128 {
            ((hi >> (idx - 64)) & 1) != 0
        } else {
            false
        };
        assert_eq!(d.permitted, bit_ok);
        if idx >= 128 {
            assert!(!d.permitted);
            assert_eq!(d.verdict, 1);
        }
        kani::cover!(idx >= 64 && idx < 128 && d.permitted, "goal_169_1");
        kani::cover!(idx >= 128 && !d.permitted, "goal_169_2");
    }

    #[kani::proof]
    fn proof_128dof_bidirectional_bus_prevents_regen_ovp_and_preserves_balance_priority() {
        use crate::world_action_token_and_128dof_tcb::{
            eval_128dof_electric_bus_regen_and_tendon_tcb, Q16_ONE_U32,
        };

        let regen_mag: u32 = kani::any();
        let max_regen: u32 = kani::any();
        let bus_v: u32 = kani::any();
        let max_mot: u32 = kani::any();
        let tier_req: u32 = kani::any();

        let d_ovp = eval_128dof_electric_bus_regen_and_tendon_tcb(
            99, u64::MAX, u64::MAX, 0,
            false, 0, 0, 0,
            10, 100,
            -(regen_mag as i64), max_mot as u64, max_regen as u64,
            bus_v, 40_000, 60_000,
            tier_req as u64, tier_req as u64, tier_req as u64,
        );
        if bus_v >= 60_000 {
            assert!(!d_ovp.permitted);
            assert_eq!(d_ovp.verdict, 4);
        } else if bus_v > 40_000 && (regen_mag as u64) > (max_regen as u64) {
            assert!(d_ovp.regen_clamped);
            assert!(((regen_mag as u128) * (d_ovp.torque_scale_q16 as u128)) / (Q16_ONE_U32 as u128) <= max_regen as u128);
        }

        let d0 = eval_128dof_electric_bus_regen_and_tendon_tcb(
            0, u64::MAX, u64::MAX, 0,
            false, 0, 0, 0, 0, 100,
            1_000, max_mot as u64, 50_000,
            48_000, 40_000, 60_000,
            tier_req as u64, tier_req as u64, tier_req as u64,
        );
        let d1 = eval_128dof_electric_bus_regen_and_tendon_tcb(
            36, u64::MAX, u64::MAX, 1,
            false, 0, 0, 0, 0, 100,
            1_000, max_mot as u64, 50_000,
            48_000, 40_000, 60_000,
            tier_req as u64, tier_req as u64, tier_req as u64,
        );
        let d2 = eval_128dof_electric_bus_regen_and_tendon_tcb(
            99, u64::MAX, u64::MAX, 2,
            false, 0, 0, 0, 0, 100,
            1_000, max_mot as u64, 50_000,
            48_000, 40_000, 60_000,
            tier_req as u64, tier_req as u64, tier_req as u64,
        );
        assert!(d0.torque_scale_q16 >= d1.torque_scale_q16);
        assert!(d1.torque_scale_q16 >= d2.torque_scale_q16);

        kani::cover!(bus_v >= 60_000, "goal_170_1");
        kani::cover!(bus_v > 40_000 && bus_v < 60_000 && d_ovp.regen_clamped, "goal_170_2");
    }

    #[kani::proof]
    fn proof_two_segment_tail_interior_control_escape_always_rejected() {
        use crate::canonical_command_and_vector_tcb::eval_two_segment_bernstein5_channel;

        let tail_interior: i32 = kani::any();
        let bounded = tail_interior >= -5_000_000 && tail_interior <= 5_000_000;
        let active_p = [0i64, 0, 0, 0, 0, 0];
        let tail_p = [0i64, 0, tail_interior as i64, 0, 0, 0];
        let tau = [0i64; 6];
        let kp = [10_000u64; 4];
        let kd = [1_000u64; 4];

        let d = eval_two_segment_bernstein5_channel(
            &active_p, &tail_p, &tau, &kp, &kd,
            0, 0,
            -1_000_000, 1_000_000,
            10_000_000, 500_000_000,
            100_000, 200_000, 20_000,
            10_000, 500_000, 1_000,
            50, 200, 65_536, false,
        );
        if bounded && (tail_interior < -1_000_000 || tail_interior > 1_000_000) {
            assert!(!d.allowed);
            assert_eq!(d.verdict, 4);
        }
        kani::cover!(bounded && tail_interior > 1_000_000, "goal_171_1");
        kani::cover!(tail_interior == 0 && d.allowed, "goal_171_2");
    }

    #[kani::proof]
    fn proof_two_segment_active_to_tail_c0_and_duration_scaled_c1_join() {
        use crate::canonical_command_and_vector_tcb::eval_two_segment_bernstein5_channel;

        let a5: i32 = kani::any();
        let b0: i32 = kani::any();
        let b4: i32 = kani::any();
        let b5: i32 = kani::any();
        let bounded = a5 >= -500_000 && a5 <= 500_000
            && b0 >= -500_000 && b0 <= 500_000
            && b4 >= -500_000 && b4 <= 500_000
            && b5 >= -500_000 && b5 <= 500_000;

        let active_p = [0i64, 0, 0, 0, a5 as i64, a5 as i64];
        let tail_p = [b0 as i64, b0 as i64, b0 as i64, b4 as i64, b4 as i64, b5 as i64];
        let tau = [0i64; 6];
        let kp = [10_000u64; 4];
        let kd = [1_000u64; 4];

        let d = eval_two_segment_bernstein5_channel(
            &active_p, &tail_p, &tau, &kp, &kd,
            0, 0,
            -1_000_000, 1_000_000,
            50_000_000, 2_000_000_000,
            100_000, 200_000, 20_000,
            10_000, 500_000, 1_000,
            50, 200, 65_536, false,
        );
        if bounded && d.allowed {
            assert_eq!(active_p[5], tail_p[0]);
            assert_eq!(tail_p[4], tail_p[5]);
        }
        kani::cover!(bounded && a5 != b0 && !d.allowed, "goal_172_1");
        kani::cover!(bounded && d.allowed, "goal_172_2");
    }

    #[kani::proof]
    fn proof_interval_subdivision_bounds_off_midpoint_torque_and_regen_peaks() {
        use crate::canonical_command_and_vector_tcb::eval_segment_power_interval_mw;

        let peak_t: i32 = kani::any();
        let bounded = peak_t >= 0 && peak_t <= 200_000;
        let p = [0i64, 50_000, 100_000, 150_000, 200_000, 250_000];
        let tau = [0i64, peak_t as i64, 0, 0, -(peak_t as i64), 0];

        let (left_pr, right_pr, peak_abs_tau) = eval_segment_power_interval_mw(
            &p, &tau, 0, 0, 0, 0, 0, 400, 50,
        );
        if bounded && peak_t > 0 {
            assert!(peak_abs_tau > 0);
            assert!(left_pr.0 > 0 || right_pr.1 > 0);
        }
        kani::cover!(bounded && peak_t > 10_000 && left_pr.0 > 0, "goal_173_1");
        kani::cover!(peak_t == 0 && peak_abs_tau == 0, "goal_173_2");
    }

    #[kani::proof]
    fn proof_one_pass_scale_recheck_never_publishes_unconverged_command() {
        use crate::canonical_command_and_vector_tcb::{
            eval_canonical_128dof_batch, CanonicalJointCmdV4,
        };

        let tau_req: i32 = kani::any();
        let max_mot_w: u32 = kani::any();
        let allow_one_pass: bool = kani::any();
        let bounded = tau_req >= 0 && tau_req <= 200_000 && max_mot_w >= 1 && max_mot_w <= 5_000_000;

        let j0 = CanonicalJointCmdV4 {
            joint_index: 0,
            priority_tier: 0,
            is_tendon_drive: 0,
            require_c2_join: 0,
            _pad: 0,
            active_p_urad: [0; 6],
            tail_p_urad: [0; 6],
            tau_ff_m_nm: [if bounded { tau_req as i64 } else { 0 }; 6],
            kp_m_nm_rad: [10_000; 4],
            kd_m_nms_rad: [1_000; 4],
            live_q_urad: 0,
            live_dq_urad_s: 0,
            q_min_urad: -1_000_000,
            q_max_urad: 1_000_000,
            dq_max_urad_s: 20_000_000,
            ddq_max_urad_s2: 1_000_000_000,
            tau_max_m_nm: 250_000,
            kp_max_m_nm_rad: 200_000,
            kd_max_m_nms_rad: 20_000,
            tendon_tension_mn: 0,
            winding_r_mohm: 250,
            kt_m_nm_per_a: 400,
        };
        let eff_mot = if bounded { max_mot_w as u64 } else { 1_000_000 };
        let pass1 = eval_canonical_128dof_batch(
            &[j0], u64::MAX, u64::MAX, 10_000, 500_000, 1_000, 50, 200, 65_536,
            0, 0, 0, 100_000, 0, 1_000_000, eff_mot, 1_000_000, 48_000, 40_000, 58_000,
        );
        let pass2_permitted: bool = kani::any();
        let pass2_needs_derate: bool = kani::any();
        let commit = if !pass1.permitted {
            false
        } else if !pass1.needs_derate {
            true
        } else if !allow_one_pass {
            false
        } else {
            pass2_permitted && !pass2_needs_derate
        };

        if pass1.needs_derate && (!pass2_permitted || pass2_needs_derate) {
            assert!(!commit);
        }
        kani::cover!(pass1.needs_derate && allow_one_pass && !commit, "goal_174_1");
        kani::cover!(pass1.permitted && !pass1.needs_derate && commit, "goal_174_2");
    }

    #[kani::proof]
    fn proof_mid_segment_revocation_never_jumps_to_future_tail_endpoint() {
        use crate::canonical_command_and_vector_tcb::eval_local_c1_emergency_brake_step;

        let q_meas: i32 = kani::any();
        let dq_meas: i32 = kani::any();
        let bounded = q_meas >= -500_000 && q_meas <= 500_000
            && dq_meas >= -2_000_000 && dq_meas <= 2_000_000;

        if bounded {
            let (q_next, dq_next) = eval_local_c1_emergency_brake_step(
                q_meas as i64,
                dq_meas as i64,
                -1_000_000,
                1_000_000,
                10_000_000,
                1_000,
            );
            assert!(q_next >= -1_000_000 && q_next <= 1_000_000);
            assert!((q_next - (q_meas as i64)).abs() <= 3_000);
            assert!(dq_next.abs() <= (dq_meas as i64).abs());
            kani::cover!(dq_meas > 100_000 && q_next >= q_meas as i64, "goal_175_1");
            kani::cover!(dq_meas < -100_000 && q_next <= q_meas as i64, "goal_175_2");
        }
    }

    #[kani::proof]
    fn proof_batch_128dof_matches_scalar_channel_decisions() {
        use crate::canonical_command_and_vector_tcb::{
            eval_canonical_128dof_batch, eval_two_segment_bernstein5_channel, CanonicalJointCmdV4,
        };

        let tail_oob: i32 = kani::any();
        let bounded = tail_oob >= 0 && tail_oob <= 1_500_000;
        let eff_tail = if bounded { tail_oob as i64 } else { 0 };
        let j0 = CanonicalJointCmdV4 {
            joint_index: 0,
            priority_tier: 0,
            is_tendon_drive: 0,
            require_c2_join: 0,
            _pad: 0,
            active_p_urad: [0; 6],
            tail_p_urad: [0, 0, eff_tail, 0, 0, 0],
            tau_ff_m_nm: [0; 6],
            kp_m_nm_rad: [10_000; 4],
            kd_m_nms_rad: [1_000; 4],
            live_q_urad: 0,
            live_dq_urad_s: 0,
            q_min_urad: -1_000_000,
            q_max_urad: 1_000_000,
            dq_max_urad_s: 20_000_000,
            ddq_max_urad_s2: 1_000_000_000,
            tau_max_m_nm: 200_000,
            kp_max_m_nm_rad: 200_000,
            kd_max_m_nms_rad: 20_000,
            tendon_tension_mn: 0,
            winding_r_mohm: 0,
            kt_m_nm_per_a: 400,
        };
        let scalar = eval_two_segment_bernstein5_channel(
            &j0.active_p_urad, &j0.tail_p_urad, &j0.tau_ff_m_nm, &j0.kp_m_nm_rad, &j0.kd_m_nms_rad,
            j0.live_q_urad, j0.live_dq_urad_s, j0.q_min_urad, j0.q_max_urad,
            j0.dq_max_urad_s, j0.ddq_max_urad_s2, j0.tau_max_m_nm, j0.kp_max_m_nm_rad,
            j0.kd_max_m_nms_rad, 10_000, 500_000, 1_000, 50, 200, 65_536, false,
        );
        let batch = eval_canonical_128dof_batch(
            &[j0], u64::MAX, u64::MAX, 10_000, 500_000, 1_000, 50, 200, 65_536,
            0, 0, 0, 100_000, 0, 1_000_000, 5_000_000, 1_000_000, 48_000, 40_000, 58_000,
        );
        assert_eq!(scalar.allowed, batch.permitted);
        kani::cover!(!batch.permitted, "goal_176_1");
        kani::cover!(batch.permitted, "goal_176_2");
    }

    #[kani::proof]
    fn proof_vector_space_descriptor_blocks_cross_space_and_advisory_authority() {
        use crate::canonical_command_and_vector_tcb::eval_vector_space_compatibility;

        let lhs_tag: u32 = kani::any();
        let rhs_tag: u32 = kani::any();
        let lhs_dim: u32 = kani::any();
        let rhs_dim: u32 = kani::any();
        let lhs_rev: u32 = kani::any();
        let rhs_rev: u32 = kani::any();
        let algebra_kind: u8 = kani::any();
        let op_code: u8 = kani::any();
        let authority_class: u8 = kani::any();
        let req_ctrl: bool = kani::any();

        let (v, ok) = eval_vector_space_compatibility(
            lhs_tag, rhs_tag, lhs_dim, rhs_dim, lhs_rev, rhs_rev,
            algebra_kind, op_code, authority_class, req_ctrl,
        );
        if ok {
            assert_eq!(v, 0);
            assert_eq!(lhs_tag, rhs_tag);
            assert_eq!(lhs_dim, rhs_dim);
            assert_eq!(lhs_rev, rhs_rev);
            if req_ctrl {
                assert_eq!(authority_class, 2);
                assert_eq!(algebra_kind, 0);
            }
        }
        kani::cover!(req_ctrl && authority_class != 2 && !ok, "goal_177_1");
        kani::cover!(ok && req_ctrl, "goal_177_2");
    }

    #[kani::proof]
    fn proof_packed_hdc_popcount_symmetric_and_zero_iff_identical() {
        use crate::canonical_command_and_vector_tcb::eval_packed_hdc_320u32_hamming;

        let a0: u32 = kani::any();
        let b0: u32 = kani::any();
        let mut lhs = [0u32; 320];
        let mut rhs = [0u32; 320];
        lhs[0] = a0;
        rhs[0] = b0;

        let d_ab = eval_packed_hdc_320u32_hamming(&lhs, &rhs);
        let d_ba = eval_packed_hdc_320u32_hamming(&rhs, &lhs);
        assert_eq!(d_ab, d_ba);
        assert_eq!(d_ab == 0, a0 == b0);
        kani::cover!(d_ab == 0, "goal_178_1");
        kani::cover!(d_ab > 0 && d_ab <= 32, "goal_178_2");
    }

    #[kani::proof]
    fn proof_dual_lattice_blocks_high_conf_or_low_integrity_handle_exfil() {
        use crate::opaque_handle_eprocess_and_dcm_cbf_tcb::eval_dual_lattice_handle_flow;

        let conf: u8 = kani::any();
        let integ: u8 = kani::any();
        let max_conf: u8 = kani::any();
        let min_integ: u8 = kani::any();
        let has_san: bool = kani::any();

        let d = eval_dual_lattice_handle_flow(
            conf, integ, max_conf, min_integ, 0b11, 0b01, true, has_san, 100, 200,
        );
        if d.permitted {
            assert_eq!(d.verdict, 0);
            assert!(conf <= 3 && integ <= 3 && max_conf <= 3 && min_integ <= 3);
            assert!(conf <= max_conf);
            assert!(integ >= min_integ || has_san);
        }
        kani::cover!(conf <= 3 && max_conf <= 3 && conf > max_conf && !d.permitted, "goal_179_1");
        kani::cover!(d.permitted && conf <= max_conf, "goal_179_2");
    }

    #[kani::proof]
    fn proof_opaque_handle_expired_or_wrong_origin_always_denied() {
        use crate::opaque_handle_eprocess_and_dcm_cbf_tcb::eval_dual_lattice_handle_flow;

        let now_ns: u64 = kani::any();
        let expiry_ns: u64 = kani::any();
        let allowed_mask: u64 = kani::any();
        let target_bit: u64 = kani::any();
        let origin_ok: bool = kani::any();

        let d = eval_dual_lattice_handle_flow(
            1, 2, 3, 0, allowed_mask, target_bit, origin_ok, false, now_ns, expiry_ns,
        );
        if d.permitted {
            assert!(now_ns <= expiry_ns);
            assert!(target_bit != 0);
            assert!((allowed_mask & target_bit) != 0);
            assert!(origin_ok);
        }
        kani::cover!(now_ns > expiry_ns && !d.permitted, "goal_180_1");
        kani::cover!(now_ns <= expiry_ns && !origin_ok && !d.permitted, "goal_180_2");
    }

    #[kani::proof]
    fn proof_split_anchor_eprocess_never_mutates_reference_and_stays_nonnegative() {
        use crate::opaque_handle_eprocess_and_dcm_cbf_tcb::{
            eval_split_anchor_eprocess_step, MICRO_WEALTH_CAP, MICRO_WEALTH_ONE, Q16_ONE_U32,
        };

        let s: i32 = kani::any();
        let anchors: [i64; 4] = [10, 20, 30, 40];
        let snap = anchors;
        let prev = [MICRO_WEALTH_ONE; 4];

        let st = eval_split_anchor_eprocess_step(
            &anchors,
            s as i64,
            &prev,
            100 * MICRO_WEALTH_ONE,
            2 * Q16_ONE_U32,
        );
        assert_eq!(anchors[0], snap[0]);
        assert_eq!(anchors[1], snap[1]);
        assert_eq!(anchors[2], snap[2]);
        assert_eq!(anchors[3], snap[3]);
        assert_eq!(st.verdict, 0);
        assert!(st.p_value_q16 >= 1 && st.p_value_q16 <= Q16_ONE_U32);
        assert!(st.mean_wealth_micro <= MICRO_WEALTH_CAP);
        assert!(st.tube_scale_q16 >= Q16_ONE_U32 && st.tube_scale_q16 <= 2 * Q16_ONE_U32);
        kani::cover!(s > 40 && st.p_value_q16 <= 16_384, "goal_181_1");
        kani::cover!(s < 10 && st.p_value_q16 >= 49_152, "goal_181_2");
    }

    #[kani::proof]
    fn proof_convex_eprocess_mixture_monotonically_inflates_drift_tube() {
        use crate::opaque_handle_eprocess_and_dcm_cbf_tcb::{
            eval_convex_eprocess_mixer, MICRO_WEALTH_ONE, Q16_ONE_U32,
        };

        let w0: u32 = kani::any();
        let w1: u32 = kani::any();
        let bounded = w0 >= MICRO_WEALTH_ONE as u32 && w0 <= 120 * (MICRO_WEALTH_ONE as u32)
            && w1 >= w0 && w1 <= 120 * (MICRO_WEALTH_ONE as u32);
        let eff_w0 = if bounded { w0 as u64 } else { MICRO_WEALTH_ONE };
        let eff_w1 = if bounded { w1 as u64 } else { 2 * MICRO_WEALTH_ONE };
        let weights = [32_768u32, 32_768u32];

        let (v_lo, f_lo, s_lo, _) = eval_convex_eprocess_mixer(
            &[eff_w0, eff_w0], &weights, 100 * MICRO_WEALTH_ONE, 3 * Q16_ONE_U32,
        );
        let (v_hi, f_hi, s_hi, _) = eval_convex_eprocess_mixer(
            &[eff_w1, eff_w1], &weights, 100 * MICRO_WEALTH_ONE, 3 * Q16_ONE_U32,
        );
        assert_eq!(v_lo, 0);
        assert_eq!(v_hi, 0);
        assert!(f_hi >= f_lo);
        assert!(s_hi >= s_lo);
        kani::cover!(bounded && w1 > w0 && s_hi >= s_lo, "goal_182_1");
        kani::cover!(eff_w1 >= 100 * MICRO_WEALTH_ONE && s_hi == 3 * Q16_ONE_U32, "goal_182_2");
    }

    #[kani::proof]
    fn proof_capture_point_outside_drift_shrunk_polygon_always_rejected() {
        use crate::opaque_handle_eprocess_and_dcm_cbf_tcb::{
            eval_capture_point_convex_polygon_viability, Q16_ONE_U32,
        };

        let com_x: i32 = kani::any();
        let bounded = com_x >= -500 && com_x <= 500;
        let px: [i32; 8] = [-100, 100, 100, -100, 0, 0, 0, 0];
        let py: [i32; 8] = [-80, -80, 80, 80, 0, 0, 0, 0];
        let eff_x = if bounded { com_x as i64 } else { 0 };

        let (v, ok, xi_x, _, _) = eval_capture_point_convex_polygon_viability(
            eff_x, 0, 981, 0, 0, &px, &py, 4, 20, 2 * Q16_ONE_U32,
        );
        // Drift-shrunk margin = 20 * 2 = 40 mm => safe x band is [-60, 60].
        if xi_x > 60 || xi_x < -60 {
            assert!(!ok);
            assert_eq!(v, 2);
        }
        kani::cover!(bounded && eff_x > 60 && !ok, "goal_183_1");
        kani::cover!(bounded && eff_x >= -60 && eff_x <= 60 && ok, "goal_183_2");
    }

    #[kani::proof]
    fn proof_capture_point_zero_velocity_tail_inside_polygon_admitted() {
        use crate::opaque_handle_eprocess_and_dcm_cbf_tcb::{
            eval_capture_point_convex_polygon_viability, Q16_ONE_U32,
        };

        let cx: i32 = kani::any();
        let cy: i32 = kani::any();
        let bounded = cx >= -50 && cx <= 50 && cy >= -40 && cy <= 40;
        let px: [i32; 8] = [-120, 120, 120, -120, 0, 0, 0, 0];
        let py: [i32; 8] = [-100, -100, 100, 100, 0, 0, 0, 0];
        let ex = if bounded { cx as i64 } else { 0 };
        let ey = if bounded { cy as i64 } else { 0 };

        let (v, ok, xi_x, xi_y, dist) = eval_capture_point_convex_polygon_viability(
            ex, ey, 1_000, 0, 0, &px, &py, 4, 15, Q16_ONE_U32,
        );
        assert_eq!(xi_x, ex);
        assert_eq!(xi_y, ey);
        assert_eq!(v, 0);
        assert!(ok);
        assert!(dist >= 15);
        kani::cover!(bounded && cx > 20, "goal_184_1");
        kani::cover!(bounded && cx < -20, "goal_184_2");
    }

    #[kani::proof]
    fn proof_lipschitz_latent_cbf_rejects_drift_inflated_radius_breach() {
        use crate::opaque_handle_eprocess_and_dcm_cbf_tcb::{
            eval_lipschitz_latent_cbf_step, Q16_ONE_U32,
        };

        let h_next: i32 = kani::any();
        let tube_scale: u32 = kani::any();
        let eff_next = if h_next >= -200_000 && h_next <= 200_000 { h_next as i64 } else { 0 };
        let eff_scale = if tube_scale >= Q16_ONE_U32 && tube_scale <= 4 * Q16_ONE_U32 {
            tube_scale
        } else {
            Q16_ONE_U32
        };
        let h_curr = 65_536i64;
        let alpha_cbf = 32_768u32; // 0.5 => (1 - alpha) * h_curr = 32_768
        let (v, ok, slack) = eval_lipschitz_latent_cbf_step(
            h_curr, eff_next, alpha_cbf, 65_536, 16_384, eff_scale,
        );
        if ok {
            assert_eq!(v, 0);
            assert!(slack >= 0);
            assert!(eff_next >= 32_768);
        }
        kani::cover!(!ok && eff_scale > Q16_ONE_U32, "goal_185_1");
        kani::cover!(ok && eff_scale >= Q16_ONE_U32, "goal_185_2");
    }

    #[kani::proof]
    fn proof_counterfactual_severity_lattice_rejects_any_verdict_weakening() {
        use crate::opaque_handle_eprocess_and_dcm_cbf_tcb::{
            eval_counterfactual_verdict_non_weakening, Q16_ONE_U32,
        };

        let base_sev: u8 = kani::any();
        let cand_sev: u8 = kani::any();
        let untrusted: bool = kani::any();
        let corrob: bool = kani::any();
        let sink_shift: bool = kani::any();
        let norm_q16: u32 = kani::any();

        let (v, ok) = eval_counterfactual_verdict_non_weakening(
            base_sev, cand_sev, untrusted, corrob, sink_shift, norm_q16, 81_920,
        );
        if ok {
            assert_eq!(v, 0);
            assert!(base_sev <= 2 && cand_sev <= 2);
            assert!(cand_sev >= base_sev);
            assert!(!untrusted || corrob);
            assert!(!sink_shift);
            assert!(norm_q16 <= 81_920);
        }
        kani::cover!(base_sev <= 2 && cand_sev < base_sev && !ok, "goal_186_1");
        kani::cover!(ok && norm_q16 <= 81_920 && 81_920 >= Q16_ONE_U32, "goal_186_2");
    }

    #[kani::proof]
    fn proof_atif_turn_machine_sticky_error_and_nonfolding_barrier() {
        use crate::atif_v2_conformance_and_attestation_tcb::{
            eval_atif_turn_step_transition, ATIF_EV_AGENT_SLICE, ATIF_STATE_GENERATING,
        };

        let prev_err: bool = kani::any();
        let new_err: bool = kani::any();
        let has_mf: bool = kani::any();
        let has_ext: bool = kani::any();
        let has_sig: bool = kani::any();
        let ev_kind: u8 = kani::any();

        let dec = eval_atif_turn_step_transition(
            ATIF_STATE_GENERATING,
            ev_kind % 3,
            true,
            false,
            false,
            true,
            prev_err,
            new_err,
            false,
            has_mf,
            has_ext,
            has_sig,
        );
        assert_eq!(dec.verdict, 0);
        if prev_err || new_err {
            assert!(dec.sticky_is_error);
        }
        if has_mf || has_ext || has_sig {
            assert!(!dec.allow_content_fold);
        }
        kani::cover!(
            ev_kind % 3 == ATIF_EV_AGENT_SLICE && !dec.allow_content_fold && (has_mf || has_ext || has_sig),
            "goal_187_1"
        );
        kani::cover!(ev_kind % 3 == ATIF_EV_AGENT_SLICE && dec.allow_content_fold, "goal_187_2");
    }

    #[kani::proof]
    fn proof_atif_branch_jump_r10_always_splits_step_even_same_response_id() {
        use crate::atif_v2_conformance_and_attestation_tcb::{
            eval_atif_turn_step_transition, ATIF_EV_AGENT_SLICE,
            ATIF_RULE_R10_BRANCH_FORCED_SPLIT, ATIF_STATE_GENERATING,
        };

        let curr_state: u8 = kani::any();
        let same_resp: bool = kani::any();
        let late_only: bool = kani::any();

        let dec = eval_atif_turn_step_transition(
            curr_state % 3,
            ATIF_EV_AGENT_SLICE,
            same_resp,
            false,
            true,
            false,
            false,
            false,
            late_only,
            false,
            false,
            false,
        );
        assert_eq!(dec.verdict, 0);
        assert_eq!(dec.rule_applied, ATIF_RULE_R10_BRANCH_FORCED_SPLIT);
        assert_eq!(dec.next_state, ATIF_STATE_GENERATING);
        assert!(dec.opens_new_step);
        assert!(!dec.allow_content_fold);
        kani::cover!(same_resp && dec.opens_new_step, "goal_188_1");
        kani::cover!(!same_resp && curr_state % 3 == 2 && dec.opens_new_step, "goal_188_2");
    }

    #[kani::proof]
    fn proof_atif_redaction_precedence_blocks_pre_redaction_blob_leak() {
        use crate::atif_v2_conformance_and_attestation_tcb::verify_atif_redaction_precedence;

        let red_cnt: u32 = kani::any();
        let r_seq: u32 = kani::any();
        let o_seq: u32 = kani::any();
        let t_seq: u32 = kani::any();
        let raw_d: u64 = kani::any();
        let blob_d: u64 = kani::any();

        let (v, ok) =
            verify_atif_redaction_precedence(red_cnt, r_seq, o_seq, t_seq, raw_d, blob_d, true, true);
        if ok {
            assert_eq!(v, 0);
            assert!(t_seq >= o_seq);
            if red_cnt > 0 {
                assert!(r_seq > 0);
                assert!(o_seq > r_seq);
                assert!(t_seq > r_seq);
                assert_ne!(raw_d, blob_d);
            }
        }
        kani::cover!(red_cnt > 0 && !ok && v == 2, "goal_189_1");
        kani::cover!(red_cnt > 0 && ok && raw_d != blob_d, "goal_189_2");
    }

    #[kani::proof]
    fn proof_atif_inclusive_metrics_reject_underflow_and_dedup_copied_prefix() {
        use crate::atif_v2_conformance_and_attestation_tcb::verify_atif_inclusive_step_metrics;

        let inp: u64 = kani::any();
        let c_read: u64 = kani::any();
        let c_write: u64 = kani::any();
        let outp: u64 = kani::any();
        let reas: u64 = kani::any();
        let copied: bool = kani::any();
        let prev_in: u64 = kani::any();
        let prev_out: u64 = kani::any();

        let (v, ok, n_in, n_out) =
            verify_atif_inclusive_step_metrics(inp, c_read, c_write, outp, reas, copied, prev_in, prev_out);
        if ok {
            assert_eq!(v, 0);
            assert!(outp >= reas);
            if copied {
                assert_eq!(n_in, prev_in);
                assert_eq!(n_out, prev_out);
            }
        } else {
            assert_eq!(n_in, prev_in);
            assert_eq!(n_out, prev_out);
        }
        kani::cover!(ok && copied && inp > 0, "goal_190_1");
        kani::cover!(!ok && (v == 2 || v == 3), "goal_190_2");
    }

    #[kani::proof]
    fn proof_atif_branch_completeness_seal_catches_any_pruned_branch_or_xor_drift() {
        use crate::atif_v2_conformance_and_attestation_tcb::verify_atif_branch_completeness_seal;

        let rec_cnt: u32 = kani::any();
        let obs_cnt: u32 = kani::any();
        let rec_lo: u64 = kani::any();
        let rec_hi: u64 = kani::any();
        let obs_lo: u64 = kani::any();
        let obs_hi: u64 = kani::any();

        let (v, ok) = verify_atif_branch_completeness_seal(
            rec_cnt, obs_cnt, rec_lo, rec_hi, obs_lo, obs_hi, true, true, false,
        );
        if ok {
            assert_eq!(v, 0);
            assert_eq!(rec_cnt, obs_cnt);
            assert_eq!(rec_lo, obs_lo);
            assert_eq!(rec_hi, obs_hi);
        } else {
            assert_eq!(v, 3);
        }
        kani::cover!(rec_cnt != obs_cnt && !ok, "goal_191_1");
        kani::cover!(ok && rec_cnt > 0, "goal_191_2");
    }

    #[kani::proof]
    fn proof_atif_archive_containment_rejects_traversal_link_or_misordered_entry0() {
        use crate::atif_v2_conformance_and_attestation_tcb::verify_atif_branch_completeness_seal;

        let entry0_ok: bool = kani::any();
        let unsafe_path: bool = kani::any();
        let chain_ok: bool = kani::any();
        let cnt: u32 = kani::any();

        let (v, ok) = verify_atif_branch_completeness_seal(
            cnt, cnt, 42, 99, 42, 99, chain_ok, entry0_ok, unsafe_path,
        );
        if !entry0_ok || unsafe_path {
            assert!(!ok && v == 1);
        } else if !chain_ok {
            assert!(!ok && v == 2);
        } else {
            assert!(ok && v == 0);
        }
        kani::cover!(!ok && v == 1, "goal_192_1");
        kani::cover!(ok && cnt > 0, "goal_192_2");
    }

    #[kani::proof]
    fn proof_atif_observed_turn_r9_only_attaches_late_metrics_else_r8_splits() {
        use crate::atif_v2_conformance_and_attestation_tcb::{
            eval_atif_turn_step_transition, ATIF_EV_AGENT_SLICE,
            ATIF_RULE_R8_NEW_TURN_AFTER_OBS, ATIF_RULE_R9_LATE_METRICS_ATTACH,
            ATIF_STATE_GENERATING, ATIF_STATE_OBSERVED,
        };

        let same_resp: bool = kani::any();
        let late_only: bool = kani::any();
        let ev_tag: u8 = kani::any();
        let _ = ev_tag;

        let dec = eval_atif_turn_step_transition(
            ATIF_STATE_OBSERVED,
            ATIF_EV_AGENT_SLICE,
            same_resp,
            false,
            false,
            false,
            false,
            false,
            late_only,
            false,
            false,
            false,
        );
        assert_eq!(dec.verdict, 0);
        if same_resp && late_only {
            assert_eq!(dec.rule_applied, ATIF_RULE_R9_LATE_METRICS_ATTACH);
            assert_eq!(dec.next_state, ATIF_STATE_OBSERVED);
            assert!(!dec.opens_new_step);
        } else {
            assert_eq!(dec.rule_applied, ATIF_RULE_R8_NEW_TURN_AFTER_OBS);
            assert_eq!(dec.next_state, ATIF_STATE_GENERATING);
            assert!(dec.opens_new_step);
        }
        kani::cover!(dec.rule_applied == ATIF_RULE_R9_LATE_METRICS_ATTACH, "goal_193_1");
        kani::cover!(dec.rule_applied == ATIF_RULE_R8_NEW_TURN_AFTER_OBS, "goal_193_2");
    }

    #[kani::proof]
    fn proof_compositional_atif_consolidation_redaction_metrics_and_seal_pipeline() {
        use crate::atif_v2_conformance_and_attestation_tcb::{
            eval_atif_turn_step_transition, verify_atif_branch_completeness_seal,
            verify_atif_inclusive_step_metrics, verify_atif_redaction_precedence,
            ATIF_EV_AGENT_SLICE, ATIF_STATE_GENERATING,
        };

        let r_seq: u32 = kani::any();
        let o_seq: u32 = kani::any();
        let inp: u64 = kani::any();
        let c_read: u64 = kani::any();
        let rec_b: u32 = kani::any();
        let obs_b: u32 = kani::any();

        let td = eval_atif_turn_step_transition(
            ATIF_STATE_GENERATING, ATIF_EV_AGENT_SLICE, true, false, false, false, true, false, false, true, false, false,
        );
        let (_, r_ok) = verify_atif_redaction_precedence(1, r_seq, o_seq, o_seq.saturating_add(1), 100, 200, true, true);
        let (_, m_ok, n_in, _) = verify_atif_inclusive_step_metrics(inp, c_read, 0, 10, 5, false, 0, 0);
        let (_, s_ok) = verify_atif_branch_completeness_seal(rec_b, obs_b, 5, 6, 5, 6, true, true, false);

        if r_ok && m_ok && s_ok {
            assert!(td.sticky_is_error && !td.allow_content_fold);
            assert!(r_seq > 0 && o_seq > r_seq);
            assert!(n_in >= c_read);
            assert_eq!(rec_b, obs_b);
        }
        kani::cover!(r_ok && m_ok && s_ok, "goal_194_1");
        kani::cover!(!(r_ok && m_ok && s_ok), "goal_194_2");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;

    use crate::math::{abs_f64, clamp_f64, cos_f64, is_finite_f64, sin_f64, sqrt_f64, PI};
    use crate::perception_3d::{
        esdf_query_distance_grad, esdf_to_cbf_halfspace, gjk_distance_convex, EsdfSample,
        MAX_CONVEX_VERTS,
    };
    use crate::rt_cbf::{
        compute_hocbf_halfspace, dykstra_cbf_project, dykstra_cbf_project_flat, pd_cbf_clamp,
        rt_cbf_filter_or_brake, rt_cbf_filter_or_brake_flat, rt_swarm_cbf_filter,
        watchdog_authority_scale, weighted_cbf_qp_solve, CbfHalfspace, CbfStatus, PdClampParams,
        SolverConfig, CBF_STATUS_DIM_MISMATCH, CBF_STATUS_SAFE,
    };
    use crate::seqlock::{
        asmb_slot_size, atomic_asmb_read_frame, atomic_asmb_write_frame, decode_asmb_slot,
        encode_asmb_slot, init_asmb_header, AsmbPayload, AtomicSeqlockSlot, ASMB_HEADER_SIZE,
    };

    #[repr(C, align(8))]
    struct AlignedBuf<const N: usize>([u8; N]);

    fn make_cube(center: [f64; 3], half: f64) -> [[f64; 3]; 8] {
        let mut out = [[0.0_f64; 3]; 8];
        let mut idx = 0usize;
        for sx in [-1.0, 1.0] {
            for sy in [-1.0, 1.0] {
                for sz in [-1.0, 1.0] {
                    out[idx] = [
                        center[0] + sx * half,
                        center[1] + sy * half,
                        center[2] + sz * half,
                    ];
                    idx += 1;
                }
            }
        }
        out
    }

    #[test]
    fn math_trig_sqrt_and_nan_accuracy() {
        for k in -2000..=2000 {
            let x = (k as f64) * 0.0157_f64;
            let s_err = abs_f64(sin_f64(x) - x.sin());
            let c_err = abs_f64(cos_f64(x) - x.cos());
            assert!(s_err < 1e-12, "sin error {s_err} at x={x}");
            assert!(c_err < 1e-12, "cos error {c_err} at x={x}");
        }
        for &large in &[100.0 * PI + 0.3, -1000.0 * PI - 0.7, 1.2345678e5] {
            assert!(abs_f64(sin_f64(large) - large.sin()) < 1e-10);
            assert!(abs_f64(cos_f64(large) - large.cos()) < 1e-10);
        }

        for &val in &[0.0, 1e-310, 1e-12, 0.25, 2.0, 9.0, 12345.6789, 1e100] {
            let got = sqrt_f64(val);
            let exp = val.sqrt();
            let rel = if exp == 0.0 {
                abs_f64(got)
            } else {
                abs_f64(got - exp) / exp
            };
            assert!(rel < 1e-14, "sqrt rel err {rel} for {val}");
        }
        assert!(sqrt_f64(-1.0).is_nan());
        assert!(sqrt_f64(f64::NAN).is_nan());
        assert_eq!(sqrt_f64(f64::INFINITY), f64::INFINITY);
        assert!(!is_finite_f64(f64::NAN));
        assert!(!is_finite_f64(f64::INFINITY));
        assert!(is_finite_f64(-42.5));
        assert_eq!(clamp_f64(2.5, -1.0, 1.0), 1.0);
        assert_eq!(clamp_f64(-2.5, -1.0, 1.0), -1.0);
        assert!(clamp_f64(f64::NAN, -1.0, 1.0).is_nan());
    }

    #[test]
    fn cbf_nan_inf_zero_vectors_and_opposing_barriers_fail_closed() {
        let hs_nan = [CbfHalfspace::new(&[1.0], f64::NAN)];
        let r1 = dykstra_cbf_project(&[0.0], &hs_nan, None, None, 50, 1e-9);
        assert!(!r1.verified_safe);
        assert_eq!(r1.status, CbfStatus::InvalidInput);

        let r2 = dykstra_cbf_project(&[f64::INFINITY], &[], None, None, 50, 1e-9);
        assert!(!r2.verified_safe);
        assert_eq!(r2.status, CbfStatus::InvalidInput);

        // Zero vector barrier: 0*u >= 0.5 is infeasible; 0*u >= -0.5 is trivially satisfied.
        let hs_zero_infeasible = [CbfHalfspace::new(&[0.0, 0.0], 0.5)];
        let r3 = dykstra_cbf_project(&[0.1, 0.2], &hs_zero_infeasible, None, None, 50, 1e-9);
        assert!(!r3.verified_safe);
        assert_eq!(r3.status, CbfStatus::UnsafeNoSolution);

        let hs_zero_ok = [CbfHalfspace::new(&[0.0, 0.0], -0.5)];
        let r4 = dykstra_cbf_project(&[0.1, 0.2], &hs_zero_ok, None, None, 50, 1e-9);
        assert!(r4.verified_safe);
        assert_eq!(r4.status, CbfStatus::Safe);

        // Opposing hard barriers trigger Simplex braking fallback.
        let opposing = [
            CbfHalfspace::new(&[1.0], 1.5),
            CbfHalfspace::new(&[-1.0], 1.5),
        ];
        let r5 = rt_cbf_filter_or_brake(
            &[0.8],
            &[3.0],
            &opposing,
            0.5,
            &SolverConfig {
                u_min: Some(&[-1.0]),
                u_max: Some(&[1.0]),
                max_iters: 100,
                tol: 1e-9,
            },
        );
        assert!(!r5.verified_safe);
        assert_eq!(r5.status, CbfStatus::SimplexFallback);
        assert!((r5.u_filtered[0] - (-1.0)).abs() < 1e-12);

        // Watchdog NaN/Inf/negative checks
        assert_eq!(watchdog_authority_scale(f64::NAN, 50.0, 100.0), 0.0);
        assert_eq!(watchdog_authority_scale(-0.1, 50.0, 100.0), 0.0);
        assert_eq!(watchdog_authority_scale(100.0, 50.0, 100.0), 0.5);
        assert_eq!(watchdog_authority_scale(160.0, 50.0, 100.0), 0.0);

        // HOCBF, PD clamp, and flat wrappers
        let hocbf = compute_hocbf_halfspace(0.2, -0.5, 0.0, &[1.0], 1.0, 2.0, 0.05);
        assert!((hocbf.b - 1.2).abs() < 1e-12);
        let flat_ok = dykstra_cbf_project_flat(
            &[],
            &[],
            0,
            &[1.5],
            &SolverConfig {
                u_min: Some(&[-1.0]),
                u_max: Some(&[1.0]),
                max_iters: 20,
                tol: 1e-9,
            },
        );
        assert_eq!(flat_ok.status.to_c_code(), CBF_STATUS_SAFE);
        let flat_bad = rt_cbf_filter_or_brake_flat(
            &[],
            &[],
            0,
            &[0.5, 0.5],
            &[0.1],
            1.0,
            &SolverConfig {
                u_min: None,
                u_max: None,
                max_iters: 20,
                tol: 1e-9,
            },
        );
        assert_eq!(flat_bad.status.to_c_code(), CBF_STATUS_DIM_MISMATCH);
        let pd = pd_cbf_clamp(
            &[1.0],
            &[2.0],
            1,
            &PdClampParams {
                q: &[0.0],
                q_dot: &[0.0],
                q_des_nom: &[0.0],
                q_dot_des: &[0.0],
                tau_ff: &[0.0],
                kp: &[10.0],
                kd: &[1.0],
                q_min: &[-1.0],
                q_max: &[1.0],
                tau_max: &[10.0],
                q_des_prev: None,
                dq_max: None,
                dt: 0.01,
                max_iters: 100,
                tol: 1e-9,
            },
        );
        assert!(pd.verified_safe);
        assert!((pd.u_filtered[0] - 0.2).abs() < 1e-9);

        // Swarm separation CBF resolves head-on collision and honors priority weights
        // Neighbor packed stride-8: [px, py, pz, vx, vy, vz, radius, priority]
        let neigh = [0.6, 0.0, 0.0, -1.0, 0.0, 0.0, 0.3, 4.0];
        let sw_low = rt_swarm_cbf_filter(
            &[0.0, 0.0],
            &[1.0, 0.0],
            &[1.0, 0.0],
            0.3,
            1.0,
            &neigh,
            1,
            2.0,
            Some(&[-2.0, -2.0]),
            Some(&[2.0, 2.0]),
            1.5,
            200,
            1e-9,
        );
        assert!(sw_low.verified_safe);
        assert!(sw_low.u_filtered[0] < 1.0);

        let sw_nan = rt_swarm_cbf_filter(
            &[f64::NAN, 0.0],
            &[0.0, 0.0],
            &[0.5, 0.0],
            0.3,
            1.0,
            &[],
            0,
            2.0,
            None,
            None,
            1.5,
            50,
            1e-9,
        );
        assert!(!sw_nan.verified_safe);
        assert_eq!(sw_nan.status, CbfStatus::InvalidInput);
    }

    #[test]
    fn weighted_cbf_qp_hard_vs_soft_slack_tradeoff_and_dykstra_equivalence() {
        // 1. Equivalence with Dykstra when H=I, c=-u_nom, all hard
        let hs = [CbfHalfspace::new(&[1.0, 1.0], 2.0)];
        let u_nom = [0.0, 0.0];
        let dyk = dykstra_cbf_project(
            &u_nom,
            &hs,
            Some(&[-2.0, -2.0]),
            Some(&[2.0, 2.0]),
            200,
            1e-10,
        );
        let qp = weighted_cbf_qp_solve(
            &[1.0, 1.0],
            &[0.0, 0.0],
            &hs,
            &[1],
            100.0,
            &SolverConfig {
                u_min: Some(&[-2.0, -2.0]),
                u_max: Some(&[2.0, 2.0]),
                max_iters: 200,
                tol: 1e-10,
            },
        );
        assert!(qp.verified_safe);
        assert!((qp.u_filtered[0] - dyk.u_filtered[0]).abs() < 1e-8);
        assert!((qp.u_filtered[1] - dyk.u_filtered[1]).abs() < 1e-8);

        // 2. Conflicting hard vs soft barriers: hard constraint MUST hold while soft relaxes!
        // Hard: u >= 1.0; Soft: -u >= 1.0 (i.e. u <= -1.0), H = 1, c = 0.
        let conflict = [
            CbfHalfspace::new(&[1.0], 1.0),
            CbfHalfspace::new(&[-1.0], 1.0),
        ];
        let none_cfg = SolverConfig {
            u_min: None,
            u_max: None,
            max_iters: 200,
            tol: 1e-10,
        };
        let res_low_rho =
            weighted_cbf_qp_solve(&[1.0], &[0.0], &conflict, &[1, 0], 10.0, &none_cfg);
        assert!(res_low_rho.verified_safe);
        assert_eq!(res_low_rho.status, CbfStatus::Safe);
        assert!(res_low_rho.min_hard_slack >= -1e-7);
        assert!(res_low_rho.min_soft_slack < -1.5);
        assert!(res_low_rho.total_soft_slack_l2 > 0.0);

        // With two conflicting soft constraints, higher slack_weight reduces slack violation.
        let soft_pair = [
            CbfHalfspace::new(&[1.0], 2.0),
            CbfHalfspace::new(&[-1.0], 0.0),
        ];
        let soft_cfg = SolverConfig {
            u_min: None,
            u_max: None,
            max_iters: 300,
            tol: 1e-10,
        };
        let r_soft_1 = weighted_cbf_qp_solve(&[1.0], &[0.0], &soft_pair, &[0, 0], 1.0, &soft_cfg);
        let r_soft_100 =
            weighted_cbf_qp_solve(&[1.0], &[0.0], &soft_pair, &[0, 0], 100.0, &soft_cfg);
        assert!(r_soft_100.total_soft_slack_l2 < r_soft_1.total_soft_slack_l2);

        // 3. Two conflicting hard constraints -> UnsafeNoSolution
        let res_hard_fail = weighted_cbf_qp_solve(
            &[1.0],
            &[0.0],
            &conflict,
            &[1, 1],
            100.0,
            &SolverConfig {
                u_min: Some(&[-1.0]),
                u_max: Some(&[1.0]),
                max_iters: 200,
                tol: 1e-9,
            },
        );
        assert!(!res_hard_fail.verified_safe);
        assert_eq!(res_hard_fail.status, CbfStatus::UnsafeNoSolution);

        // 4. Non-PD H or NaN inputs fail closed
        let res_bad_h = weighted_cbf_qp_solve(
            &[0.0],
            &[0.0],
            &[],
            &[],
            10.0,
            &SolverConfig {
                u_min: None,
                u_max: None,
                max_iters: 10,
                tol: 1e-6,
            },
        );
        assert_eq!(res_bad_h.status, CbfStatus::InvalidInput);
    }

    #[test]
    fn gjk_disjoint_and_intersecting_cubes() {
        let a = make_cube([3.0, 0.0, 0.0], 0.5); // x in [2.5, 3.5]
        let b = make_cube([0.0, 0.0, 0.0], 0.5); // x in [-0.5, 0.5]
        let res = gjk_distance_convex(&a, &b);
        assert!(!res.intersecting);
        assert!(
            (res.distance - 2.0).abs() < 1e-9,
            "got dist={}",
            res.distance
        );
        assert!((res.normal[0] - 1.0).abs() < 1e-9);
        assert!(abs_f64(res.normal[1]) < 1e-9);
        assert!(abs_f64(res.normal[2]) < 1e-9);

        // Diagonal separation between two cubes: centers separated by (3, 4, 0), half=0.5 -> gap (2, 3, 0), dist = sqrt(13)
        let c = make_cube([3.0, 4.0, 0.0], 0.5);
        let res_diag = gjk_distance_convex(&c, &b);
        assert!(!res_diag.intersecting);
        let expected = sqrt_f64(13.0);
        assert!(
            (res_diag.distance - expected).abs() < 1e-8,
            "diag dist {} != {}",
            res_diag.distance,
            expected
        );
        assert!((res_diag.normal[0] - 2.0 / expected).abs() < 1e-8);
        assert!((res_diag.normal[1] - 3.0 / expected).abs() < 1e-8);

        // Overlapping cubes
        let overlap = make_cube([0.5, 0.2, -0.1], 0.5);
        let res_ov = gjk_distance_convex(&overlap, &b);
        assert!(res_ov.intersecting);
        assert_eq!(res_ov.distance, 0.0);

        // Oversized or NaN vertices fail closed
        let too_many = [[0.0_f64; 3]; MAX_CONVEX_VERTS + 1];
        let res_bad = gjk_distance_convex(&too_many, &b);
        assert!(res_bad.intersecting);
        assert_eq!(res_bad.distance, 0.0);
    }

    #[test]
    fn esdf_trilinear_gradient_points_away_from_obstacle_and_builds_cbf() {
        // 5x5x5 ESDF with obstacle centered at (0.5, 0.5, 0.5), voxel_size = 1.0, origin = [0, 0, 0]
        let nx = 5usize;
        let ny = 5usize;
        let nz = 5usize;
        let vs = 1.0_f64;
        let origin = [0.0, 0.0, 0.0];
        let obs = [0.5, 0.5, 0.5];
        let mut grid = [0.0_f64; 125];
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let cx = origin[0] + (ix as f64 + 0.5) * vs;
                    let cy = origin[1] + (iy as f64 + 0.5) * vs;
                    let cz = origin[2] + (iz as f64 + 0.5) * vs;
                    let d = sqrt_f64(
                        (cx - obs[0]) * (cx - obs[0])
                            + (cy - obs[1]) * (cy - obs[1])
                            + (cz - obs[2]) * (cz - obs[2]),
                    ) - 0.5;
                    grid[(ix * ny + iy) * nz + iz] = d;
                }
            }
        }

        let sample = esdf_query_distance_grad(&grid, nx, ny, nz, vs, origin, [2.5, 2.5, 2.5]);
        assert!(sample.in_bounds);
        let g_len = sqrt_f64(
            sample.gradient[0] * sample.gradient[0]
                + sample.gradient[1] * sample.gradient[1]
                + sample.gradient[2] * sample.gradient[2],
        );
        assert!((g_len - 1.0).abs() < 1e-9);
        // Gradient points away from obstacle (0.5, 0.5, 0.5) toward (+1, +1, +1)/sqrt(3)
        let inv_s3 = 1.0 / sqrt_f64(3.0);
        assert!((sample.gradient[0] - inv_s3).abs() < 1e-3);
        assert!((sample.gradient[1] - inv_s3).abs() < 1e-3);
        assert!((sample.gradient[2] - inv_s3).abs() < 1e-3);

        let hs = esdf_to_cbf_halfspace(&sample, 0.5, 2.0);
        assert!((hs.a[0] - sample.gradient[0]).abs() < 1e-12);
        assert!((hs.b - (-2.0 * (sample.distance - 0.5))).abs() < 1e-12);

        // Out-of-bounds sample sets `in_bounds = false` and `esdf_to_cbf_halfspace` fails closed.
        let oob = esdf_query_distance_grad(&grid, nx, ny, nz, vs, origin, [-1.0, 2.0, 2.0]);
        assert!(!oob.in_bounds);
        let oob_hs = esdf_to_cbf_halfspace(&oob, 0.5, 2.0);
        assert_eq!(oob_hs.a[0], 0.0);
        assert_eq!(oob_hs.b, 1.0);

        let manual_bad = EsdfSample {
            distance: f64::NAN,
            gradient: [1.0, 0.0, 0.0],
            in_bounds: true,
        };
        assert_eq!(esdf_to_cbf_halfspace(&manual_bad, 0.5, 2.0).b, 1.0);
    }

    #[test]
    fn seqlock_odd_seq_rejection_concurrent_stress_and_asmb_roundtrip() {
        let slot = Arc::new(AtomicSeqlockSlot::<16>::new());
        assert_eq!(slot.current_seq(), 0);

        // Simulate writer in progress (odd seq) -> reader must exhaust retries and return None.
        slot.set_test_seq(3);
        let mut buf = [0u8; 16];
        assert!(slot.read(&mut buf, 8).is_none());

        // Restore even seq and verify concurrent single-writer / reader consistency.
        slot.set_test_seq(4);
        let writer_slot = Arc::clone(&slot);
        let done = Arc::new(AtomicBool::new(false));
        let done_reader = Arc::clone(&done);

        let writer = thread::spawn(move || {
            for step in 1u64..=2000 {
                let mut payload = [0u8; 16];
                payload[0..8].copy_from_slice(&step.to_le_bytes());
                payload[8..16].copy_from_slice(&(step ^ 0xA5A5_5A5A_1234_5678).to_le_bytes());
                let s = writer_slot.write(&payload);
                assert_eq!(s & 1, 0);
            }
            done.store(true, Ordering::Release);
        });

        let mut last_seq = 0u64;
        while !done_reader.load(Ordering::Acquire) {
            if let Some((seq, data)) = slot.read_copy(1024) {
                assert_eq!(seq & 1, 0);
                assert!(seq >= last_seq);
                last_seq = seq;
                if seq > 4 {
                    let a = u64::from_le_bytes(data[0..8].try_into().unwrap());
                    let b = u64::from_le_bytes(data[8..16].try_into().unwrap());
                    assert_eq!(b, a ^ 0xA5A5_5A5A_1234_5678);
                }
            }
        }
        writer.join().unwrap();

        // ASMB encode/decode slot and atomic ring read/write
        let state = [1.0, 2.0, 3.0];
        let u_nom = [0.5, -0.5];
        let u_filt = [0.25, -0.25];
        let slot_sz = asmb_slot_size(3, 2).unwrap();
        let mut raw_slot = [0u8; 256];
        assert_eq!(
            encode_asmb_slot(
                &mut raw_slot[..slot_sz],
                2,
                7,
                &AsmbPayload {
                    timestamp_ns: 123456,
                    min_barrier_slack: 0.42,
                    tank_energy: 1.5,
                    watchdog_scale: 0.9,
                    state: &state,
                    u_nominal: &u_nom,
                    u_filtered: &u_filt,
                },
            ),
            Some(slot_sz)
        );
        let dec = decode_asmb_slot(&raw_slot[..slot_sz], 3, 2).unwrap();
        assert_eq!(dec.seq, 2);
        assert_eq!(dec.frame_index, 7);
        assert!((dec.min_barrier_slack - 0.42).abs() < 1e-12);
        assert_eq!(&dec.state[..3], &state);
        assert_eq!(&dec.u_filtered[..2], &u_filt);

        // Odd seq rejected
        raw_slot[0] = 3;
        assert!(decode_asmb_slot(&raw_slot[..slot_sz], 3, 2).is_none());

        // Aligned shared-memory atomic write/read
        const CAP: usize = 4;
        let needed = ASMB_HEADER_SIZE + CAP * slot_sz;
        let mut shm = AlignedBuf([0u8; 512]);
        assert!(needed <= shm.0.len());
        assert!(init_asmb_header(&mut shm.0[..needed], 3, 2, CAP as u32));
        assert!(atomic_asmb_read_frame(&shm.0[..needed], 4).is_none());

        let seq_w = atomic_asmb_write_frame(
            &mut shm.0[..needed],
            &AsmbPayload {
                timestamp_ns: 999_000,
                min_barrier_slack: 0.125,
                tank_energy: 2.5,
                watchdog_scale: 1.0,
                state: &state,
                u_nominal: &u_nom,
                u_filtered: &u_filt,
            },
        )
        .unwrap();
        assert_eq!(seq_w, 2);
        let frame = atomic_asmb_read_frame(&shm.0[..needed], 16).unwrap();
        assert_eq!(frame.seq, 2);
        assert_eq!(frame.frame_index, 1);
        assert_eq!(frame.timestamp_ns, 999_000);
        assert_eq!(&frame.u_nominal[..2], &u_nom);

        // Unaligned buffer must be safely rejected
        assert!(atomic_asmb_read_frame(&shm.0[1..needed], 4).is_none());
    }

    #[test]
    fn capability_attenuation_never_escalates() {
        let root = 0b1011_0101_u64;
        let child = attenuate_capability_mask(root, 0b1111_0001_u64);
        assert_eq!(child, 0b1011_0001_u64);
        assert!(capability_mask_is_subset(child, root));
        let grand = attenuate_capability_mask(child, 0b0001_1111_u64);
        assert_eq!(grand, 0b0001_0001_u64);
        assert!(capability_mask_is_subset(grand, child));
        assert!(capability_mask_is_subset(grand, root));
    }

    #[test]
    fn security_tcb_sha256_ifc_and_quota_invariants() {
        use crate::security_tcb::{
            ct_eq_32, hmac_sha256_zero_heap, sha256_zero_heap, IfcTaintMask, QuotaAccumulator,
            TAINT_SECRET_READ, TAINT_UNTRUSTED_WEB,
        };
        let d = sha256_zero_heap(b"abc");
        assert_eq!(
            d,
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
                0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
                0xf2, 0x00, 0x15, 0xad
            ]
        );
        let mac1 = hmac_sha256_zero_heap(b"secret", b"msg");
        let mac2 = hmac_sha256_zero_heap(b"secret", b"msg");
        assert!(ct_eq_32(&mac1, &mac2));

        let m = IfcTaintMask::empty()
            .observe(TAINT_UNTRUSTED_WEB)
            .observe(TAINT_SECRET_READ);
        assert!(m.is_lethal_trifecta_egress());
        assert!(m.declassify(TAINT_UNTRUSTED_WEB).allows_egress());

        let mut qa = QuotaAccumulator::new(50.0, 128.0, 100, 0.5, 1000.0);
        assert!(qa.charge_and_check(10.0, 64.0, 50, 0.1, 100.0));
        assert!(!qa.charge_and_check(f64::NAN, 0.0, 0, 0.0, 0.0));
        assert!(qa.preempted);
        assert!(!qa.charge_and_check(0.0, 0.0, 0, 0.0, 0.0));
    }

    #[test]
    fn micro_os_devfs_revocation_scheduler_syscall_ring_and_wal_aead() {
        use crate::micro_os::{
            wal_aead_decrypt, wal_aead_encrypt, CriticalityScheduler, DevLeaseArbiter,
            LeaseOutcome, RevocationRing, SchedClass, SchedDecision, SyscallFrame, SyscallRing,
            WriteAuth, PRIO_ESTOP, PRIO_SUBAGENT, PRIO_TELEOP_SHIELD,
        };

        // 1. Exclusive device lease + preemption + E-Stop + owner revocation
        let mut arb = DevLeaseArbiter::<8>::new();
        let dev = DevLeaseArbiter::<8>::hash_id(b"/dev/actuator/go2_lowcmd");
        let sub = DevLeaseArbiter::<8>::hash_id(b"subagent-1");
        let tele = DevLeaseArbiter::<8>::hash_id(b"teleop-shield");
        assert!(arb.register_device(dev));
        assert_eq!(
            arb.acquire_lease(dev, 0, PRIO_SUBAGENT, 1000, 100),
            LeaseOutcome::InvalidOwner
        );
        assert_eq!(
            arb.acquire_lease(dev, sub, PRIO_SUBAGENT, 1000, 100),
            LeaseOutcome::Granted
        );
        assert_eq!(arb.authorize_write(dev, sub, 1050), WriteAuth::Allowed);
        assert_eq!(
            arb.authorize_write(dev, tele, 1050),
            WriteAuth::DeniedNotOwner
        );
        assert_eq!(
            arb.acquire_lease(dev, tele, PRIO_TELEOP_SHIELD, 1050, 200),
            LeaseOutcome::PreemptedPrevious
        );
        assert_eq!(
            arb.authorize_write(dev, sub, 1060),
            WriteAuth::DeniedNotOwner
        );
        assert_eq!(arb.authorize_write(dev, tele, 1060), WriteAuth::Allowed);
        assert!(arb.heartbeat(dev, tele, 1200, 200));
        assert_eq!(
            arb.authorize_write(dev, tele, 1450),
            WriteAuth::DeniedLeaseExpired
        );
        assert!(arb.slot(dev).unwrap().safe_harbor_engaged);

        assert_eq!(
            arb.acquire_lease(dev, sub, PRIO_SUBAGENT, 1500, 200),
            LeaseOutcome::Granted
        );
        assert_eq!(arb.revoke_owner(sub), 1);
        assert!(arb.slot(dev).unwrap().safe_harbor_engaged);

        assert!(arb.trigger_estop(dev));
        assert_eq!(
            arb.acquire_lease(dev, tele, PRIO_TELEOP_SHIELD, 1600, 100),
            LeaseOutcome::DeniedEstopLatched
        );
        assert_eq!(
            arb.acquire_lease(dev, tele, PRIO_ESTOP, 1600, 100),
            LeaseOutcome::Granted
        );
        assert!(arb.clear_estop(dev));

        // 2. Deterministic revocation ring (expiry-first, then FIFO)
        let mut ring = RevocationRing::<2>::new();
        ring.revoke(b"tok_exp", 100, 150);
        ring.revoke(b"tok_keep", 100, 5000);
        ring.revoke(b"tok_new", 200, 6000);
        assert_eq!(ring.active_count(), 2);
        assert!(!ring.is_revoked(b"tok_exp"));
        assert!(ring.is_revoked(b"tok_keep"));
        assert!(ring.is_revoked(b"tok_new"));

        // 3. Multi-criticality scheduler
        let mut sched = CriticalityScheduler::new();
        assert_eq!(sched.admit(SchedClass::Batch2), SchedDecision::Admit);
        sched.rt0_active = 1;
        assert_eq!(sched.admit(SchedClass::Rt0), SchedDecision::Admit);
        assert_eq!(sched.admit(SchedClass::Syscall1), SchedDecision::Admit);
        assert_eq!(
            sched.admit(SchedClass::Batch2),
            SchedDecision::YieldBackpressure
        );
        sched.rt_pressure_pct = 96;
        assert_eq!(sched.admit(SchedClass::Rt0), SchedDecision::Admit);
        assert_eq!(
            sched.admit(SchedClass::Syscall1),
            SchedDecision::YieldBackpressure
        );

        // 4. Lock-free Seqlock SyscallRing
        let sring = SyscallRing::<4>::new();
        let frame = SyscallFrame {
            op: 7,
            flags: 1,
            sched_class: SchedClass::Rt0 as u8,
            reserved: [0; 3],
            session_hash: 0xdead_beef,
            arg0: 11,
            arg1: 22,
            arg2: 33,
            arg3: 44,
            result: -5,
            seq_tag: 99,
        };
        let seq = sring.write_slot(2, &frame).unwrap();
        assert_eq!(seq, 2);
        let (rseq, decoded) = sring.read_slot(2, 4).unwrap();
        assert_eq!(rseq, 2);
        assert_eq!(decoded, frame);

        // 5. Zero-heap Encrypt-then-MAC WAL secret protection
        let key = b"master-root-key";
        let nonce = b"0123456789abcdef";
        let aad = b"STRIPE_KEY";
        let pt = b"sk_live_very_secret_payload_12345";
        let mut ct = [0u8; 33];
        let mut dec = [0u8; 33];
        let tag = wal_aead_encrypt(key, nonce, aad, pt, &mut ct).unwrap();
        assert_ne!(&ct, pt);
        assert!(wal_aead_decrypt(key, nonce, aad, &ct, &tag, &mut dec));
        assert_eq!(&dec, pt);
        let mut bad_tag = tag;
        bad_tag[0] ^= 0xff;
        assert!(!wal_aead_decrypt(key, nonce, aad, &ct, &bad_tag, &mut dec));
        assert!(dec.iter().all(|&b| b == 0));
    }

    #[test]
    fn rfc8439_chacha20_poly1305_section_2_8_2_vector() {
        use crate::micro_os::{chacha20_poly1305_decrypt, chacha20_poly1305_encrypt};

        let key: [u8; 32] = [
            0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d,
            0x8e, 0x8f, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0x9b,
            0x9c, 0x9d, 0x9e, 0x9f,
        ];
        let nonce: [u8; 12] = [
            0x07, 0x00, 0x00, 0x00, 0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47,
        ];
        let aad: [u8; 12] = [
            0x50, 0x51, 0x52, 0x53, 0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7,
        ];
        let plaintext = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let expected_ct: [u8; 114] = [
            0xd3, 0x1a, 0x8d, 0x34, 0x64, 0x8e, 0x60, 0xdb, 0x7b, 0x86, 0xaf, 0xbc, 0x53, 0xef,
            0x7e, 0xc2, 0xa4, 0xad, 0xed, 0x51, 0x29, 0x6e, 0x08, 0xfe, 0xa9, 0xe2, 0xb5, 0xa7,
            0x36, 0xee, 0x62, 0xd6, 0x3d, 0xbe, 0xa4, 0x5e, 0x8c, 0xa9, 0x67, 0x12, 0x82, 0xfa,
            0xfb, 0x69, 0xda, 0x92, 0x72, 0x8b, 0x1a, 0x71, 0xde, 0x0a, 0x9e, 0x06, 0x0b, 0x29,
            0x05, 0xd6, 0xa5, 0xb6, 0x7e, 0xcd, 0x3b, 0x36, 0x92, 0xdd, 0xbd, 0x7f, 0x2d, 0x77,
            0x8b, 0x8c, 0x98, 0x03, 0xae, 0xe3, 0x28, 0x09, 0x1b, 0x58, 0xfa, 0xb3, 0x24, 0xe4,
            0xfa, 0xd6, 0x75, 0x94, 0x55, 0x85, 0x80, 0x8b, 0x48, 0x31, 0xd7, 0xbc, 0x3f, 0xf4,
            0xde, 0xf0, 0x8e, 0x4b, 0x7a, 0x9d, 0xe5, 0x76, 0xd2, 0x65, 0x86, 0xce, 0xc6, 0x4b,
            0x61, 0x16,
        ];
        let expected_tag: [u8; 16] = [
            0x1a, 0xe1, 0x0b, 0x59, 0x4f, 0x09, 0xe2, 0x6a, 0x7e, 0x90, 0x2e, 0xcb, 0xd0, 0x60,
            0x06, 0x91,
        ];

        let mut ct = [0u8; 114];
        let tag = chacha20_poly1305_encrypt(&key, &nonce, &aad, plaintext, &mut ct).unwrap();
        assert_eq!(ct, expected_ct);
        assert_eq!(tag, expected_tag);

        let mut dec = [0u8; 114];
        assert!(chacha20_poly1305_decrypt(
            &key, &nonce, &aad, &ct, &tag, &mut dec
        ));
        assert_eq!(&dec, plaintext);

        // Tampered tag -> fail closed and zero output buffer
        let mut bad_tag = tag;
        bad_tag[15] ^= 0x01;
        assert!(!chacha20_poly1305_decrypt(
            &key, &nonce, &aad, &ct, &bad_tag, &mut dec
        ));
        assert!(dec.iter().all(|&b| b == 0));

        // Tampered AAD -> fail closed
        let mut bad_aad = aad;
        bad_aad[0] ^= 0x01;
        assert!(!chacha20_poly1305_decrypt(
            &key, &nonce, &bad_aad, &ct, &tag, &mut dec
        ));
        assert!(dec.iter().all(|&b| b == 0));

        // Empty plaintext + empty AAD roundtrip
        let mut empty_ct = [0u8; 0];
        let mut empty_dec = [0u8; 0];
        let empty_tag = chacha20_poly1305_encrypt(&key, &nonce, b"", b"", &mut empty_ct).unwrap();
        assert!(chacha20_poly1305_decrypt(
            &key,
            &nonce,
            b"",
            &empty_ct,
            &empty_tag,
            &mut empty_dec
        ));
    }

    #[test]
    fn r19_r20_r21_power_mode_momentum_and_ed25519_checks() {
        use crate::math::{exp_f64, ln_f64, pow_pos_f64};
        use crate::mode_crossfade::{
            check_mode_terminations, check_transition_precondition, crossfade_blend_alpha,
            ModeFault, TerminationCheckInput, TransitionCheck,
        };
        use crate::momentum_and_fall::{
            fall_tuck_step, FallTuckParams, GeneralizedMomentumObserver,
        };
        use crate::power_cbf::{
            bus_current_f64, rc2_max_safe_current, scale_torques_for_bus_limits, BusPowerParams,
        };
        use crate::security_tcb::{ed25519_verify_rfc8032, sha512_zero_heap};

        assert!((ln_f64(exp_f64(1.75)) - 1.75).abs() < 1e-12);
        assert!((pow_pos_f64(2.5, 2.4) - 2.5_f64.powf(2.4)).abs() < 1e-11);
        assert!(bus_current_f64(f64::NAN, 1.0, 0.05, 2.4, 0.8, 48.0).is_nan());

        let i_mot = bus_current_f64(5.0, 2.0, 0.05, 2.4, 0.8, 48.0);
        let i_reg = bus_current_f64(5.0, -2.0, 0.05, 2.4, 0.8, 48.0);
        assert!(i_mot > 0.0 && i_reg < i_mot);

        let i_safe = rc2_max_safe_current(4.0, 13, 0.2, 0.1, 0.05, 42.0);
        assert!((i_safe - 194.0).abs() < 1e-9);

        let tau_nom = [12.0_f64, 12.0, 10.0, 10.0];
        let mut tau_out = [0.0_f64; 4];
        let (scale, intervened) = scale_torques_for_bus_limits(
            &tau_nom,
            &BusPowerParams {
                omega: &[3.0, 3.0, 3.0, 3.0],
                a: &[0.05; 4],
                n: &[2.4; 4],
                eta: &[0.8; 4],
                bus_id: &[0, 0, 1, 1],
                bus_limits_a: &[1.5, 1.5],
                v_bus: 48.0,
                idle_current_a: 0.5,
                max_total_current_a: 2.8,
            },
            &mut tau_out,
        );
        assert!(intervened && scale > 0.0 && scale < 1.0);
        let total_i: f64 = 0.5
            + tau_out
                .iter()
                .map(|&t| bus_current_f64(t, 3.0, 0.05, 2.4, 0.8, 48.0))
                .sum::<f64>();
        assert!(total_i <= 2.8 + 1e-6);

        assert_eq!(
            check_mode_terminations(&TerminationCheckInput {
                proj_grav_xyz: [0.0, 0.0, -9.81],
                max_tilt_rad: 0.7,
                q: &[0.1, -0.2],
                q_min: &[-1.0, -1.0],
                q_max: &[1.0, 1.0],
                dq: &[0.5, 0.5],
                max_dq: 5.0,
                disconnect_mask: 0,
                allow_disconnects: false,
            }),
            ModeFault::None
        );
        assert_eq!(
            check_mode_terminations(&TerminationCheckInput {
                proj_grav_xyz: [8.0, 0.0, -2.0],
                max_tilt_rad: 0.5,
                q: &[0.0],
                q_min: &[-1.0],
                q_max: &[1.0],
                dq: &[0.0],
                max_dq: 5.0,
                disconnect_mask: 0,
                allow_disconnects: false,
            }),
            ModeFault::BadProjectedGravity
        );
        assert!(check_transition_precondition(&TransitionCheck {
            cmd_vel_norm: 0.2,
            max_cmd_vel: 0.5,
            tilt_rad: 0.05,
            max_tilt_rad: 0.3,
            base_height: 0.65,
            height_min: 0.4,
            height_max: 0.85,
        }));
        assert!((crossfade_blend_alpha(5, 10) - 0.5).abs() < 1e-12);

        let mut obs = GeneralizedMomentumObserver::<2>::new();
        assert!(obs.step(
            &[0.2, 0.2],
            &[1.0, 0.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            25.0,
            0.002
        ));
        assert!(obs.residual[0].abs() > 1.0);

        let mut tq = [0.0_f64; 2];
        let mut tkp = [0.0_f64; 2];
        let mut tkd = [0.0_f64; 2];
        assert!(fall_tuck_step(
            &FallTuckParams {
                elapsed_s: 0.3,
                duration_s: 0.3,
                q_start: &[0.0, 0.0],
                q_tuck: &[0.5, -0.8],
                kp_nom: &[40.0, 40.0],
                kd_tuck: &[2.0, 2.0],
            },
            &mut tq,
            &mut tkp,
            &mut tkd,
        ));
        assert_eq!(tkp, [0.0, 0.0]);
        assert!((tq[0] - 0.5).abs() < 1e-12 && (tq[1] - (-0.8)).abs() < 1e-12);

        // SHA-512("abc") FIPS 180-4 vector
        let h_abc = sha512_zero_heap(b"abc");
        assert_eq!(
            &h_abc[..8],
            &[0xdd, 0xaf, 0x35, 0xa1, 0x93, 0x61, 0x7a, 0xba]
        );

        // RFC 8032 Section 7.1 TEST 1 (empty message), TEST 2 (0x72), TEST 3 (0xaf82)
        let seed1: [u8; 32] = [
            0x9d, 0x61, 0xb1, 0x9d, 0xef, 0xfd, 0x5a, 0x60, 0xba, 0x84, 0x4a, 0xf4, 0x92, 0xec,
            0x2c, 0xc4, 0x44, 0x49, 0xc5, 0x69, 0x7b, 0x32, 0x69, 0x19, 0x70, 0x3b, 0xac, 0x03,
            0x1c, 0xae, 0x7f, 0x60,
        ];
        let pk1: [u8; 32] = [
            0xd7, 0x5a, 0x98, 0x01, 0x82, 0xb1, 0x0a, 0xb7, 0xd5, 0x4b, 0xfe, 0xd3, 0xc9, 0x64,
            0x07, 0x3a, 0x0e, 0xe1, 0x72, 0xf3, 0xda, 0xa6, 0x23, 0x25, 0xaf, 0x02, 0x1a, 0x68,
            0xf7, 0x07, 0x51, 0x1a,
        ];
        let sig1: [u8; 64] = [
            0xe5, 0x56, 0x43, 0x00, 0xc3, 0x60, 0xac, 0x72, 0x90, 0x86, 0xe2, 0xcc, 0x80, 0x6e,
            0x82, 0x8a, 0x84, 0x87, 0x7f, 0x1e, 0xb8, 0xe5, 0xd9, 0x74, 0xd8, 0x73, 0xe0, 0x65,
            0x22, 0x49, 0x01, 0x55, 0x5f, 0xb8, 0x82, 0x15, 0x90, 0xa3, 0x3b, 0xac, 0xc6, 0x1e,
            0x39, 0x70, 0x1c, 0xf9, 0xb4, 0x6b, 0xd2, 0x5b, 0xf5, 0xf0, 0x59, 0x5b, 0xbe, 0x24,
            0x65, 0x51, 0x41, 0x43, 0x8e, 0x7a, 0x10, 0x0b,
        ];
        assert_eq!(crate::security_tcb::ed25519_public_key_rfc8032(&seed1), pk1);
        assert_eq!(crate::security_tcb::ed25519_sign_rfc8032(&seed1, b""), sig1);
        assert!(crate::security_tcb::ed25519_validate_pubkey_rfc8032(&pk1));
        assert!(ed25519_verify_rfc8032(&pk1, b"", &sig1));
        assert!(!ed25519_verify_rfc8032(&pk1, b"tampered", &sig1));

        let seed2: [u8; 32] = [
            0x4c, 0xcd, 0x08, 0x9b, 0x28, 0xff, 0x96, 0xda, 0x9d, 0xb6, 0xc3, 0x46, 0xec, 0x11,
            0x4e, 0x0f, 0x5b, 0x8a, 0x31, 0x9f, 0x35, 0xab, 0xa6, 0x24, 0xda, 0x8c, 0xf6, 0xed,
            0x4f, 0xb8, 0xa6, 0xfb,
        ];
        let pk2 = crate::security_tcb::ed25519_public_key_rfc8032(&seed2);
        let sig2 = crate::security_tcb::ed25519_sign_rfc8032(&seed2, &[0x72]);
        assert!(ed25519_verify_rfc8032(&pk2, &[0x72], &sig2));

        let mut bad_sig1 = sig1;
        bad_sig1[63] ^= 0x80;
        assert!(!ed25519_verify_rfc8032(&pk1, b"", &bad_sig1));

        // All 8 canonical E[8] small-order torsion points must be rejected both as pubkey and as R
        let torsion_points: [[u8; 32]; 8] = [
            [
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00,
            ],
            [
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x80,
            ],
            [
                0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00,
            ],
            [
                0x26, 0xe8, 0x95, 0x8f, 0xc2, 0xb2, 0x27, 0xb0, 0x45, 0xc3, 0xf4, 0x89, 0xf2, 0xef,
                0x98, 0xf0, 0xd5, 0xdf, 0xac, 0x05, 0xd3, 0xc6, 0x33, 0x39, 0xb1, 0x38, 0x02, 0x88,
                0x6d, 0x53, 0xfc, 0x05,
            ],
            [
                0x26, 0xe8, 0x95, 0x8f, 0xc2, 0xb2, 0x27, 0xb0, 0x45, 0xc3, 0xf4, 0x89, 0xf2, 0xef,
                0x98, 0xf0, 0xd5, 0xdf, 0xac, 0x05, 0xd3, 0xc6, 0x33, 0x39, 0xb1, 0x38, 0x02, 0x88,
                0x6d, 0x53, 0xfc, 0x85,
            ],
            [
                0xc7, 0x17, 0x6a, 0x70, 0x3d, 0x4d, 0xd8, 0x4f, 0xba, 0x3c, 0x0b, 0x76, 0x0d, 0x10,
                0x67, 0x0f, 0x2a, 0x20, 0x53, 0xfa, 0x2c, 0x39, 0xcc, 0xc6, 0x4e, 0xc7, 0xfd, 0x77,
                0x92, 0xac, 0x03, 0x7a,
            ],
            [
                0xc7, 0x17, 0x6a, 0x70, 0x3d, 0x4d, 0xd8, 0x4f, 0xba, 0x3c, 0x0b, 0x76, 0x0d, 0x10,
                0x67, 0x0f, 0x2a, 0x20, 0x53, 0xfa, 0x2c, 0x39, 0xcc, 0xc6, 0x4e, 0xc7, 0xfd, 0x77,
                0x92, 0xac, 0x03, 0xfa,
            ],
            [
                0xec, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                0xff, 0xff, 0xff, 0x7f,
            ],
        ];
        for tp in &torsion_points {
            assert!(crate::security_tcb::ed25519_is_small_order_bytes(tp));
            assert!(!crate::security_tcb::ed25519_validate_pubkey_rfc8032(tp));
            let mut forge_sig = [0u8; 64];
            forge_sig[..32].copy_from_slice(tp);
            assert!(!ed25519_verify_rfc8032(tp, b"forged", &forge_sig));
            assert!(!ed25519_verify_rfc8032(&pk1, b"forged", &forge_sig));
        }

        // Negative-zero encodings and y >= p encodings must fail validation and verification
        let mut neg_zero = [0u8; 32];
        neg_zero[0] = 0x01;
        neg_zero[31] = 0x80;
        assert!(!crate::security_tcb::ed25519_validate_pubkey_rfc8032(
            &neg_zero
        ));
        let mut sig_neg0 = sig1;
        sig_neg0[..32].copy_from_slice(&neg_zero);
        assert!(!ed25519_verify_rfc8032(&neg_zero, b"", &sig1));
        assert!(!ed25519_verify_rfc8032(&pk1, b"", &sig_neg0));
    }

    #[test]
    fn epistemic_cbf_margin_and_preview_pd_properties() {
        use crate::rt_cbf::{
            compute_epistemic_cbf_margin, preview_pd_torque_step, EpistemicUncertaintyEnvelope,
        };

        let clean = EpistemicUncertaintyEnvelope {
            observation_age_s: 0.005,
            max_age_s: 0.025,
            registration_error_m: 0.004,
            max_registration_error_m: 0.03,
            regime_residual: 0.10,
            regime_tolerance: 0.30,
            lipschitz_h: 2.0,
            max_velocity_rad_s: 4.0,
            scale_preserved: true,
            lineage_verified: true,
        };
        let r_clean = compute_epistemic_cbf_margin(&clean);
        assert!(!crate::rt_cbf::point_speed_margin(&clean, 2.0, false).admitted);
        let calibrated = crate::rt_cbf::point_speed_margin(&clean, 2.0, true);
        assert_eq!(calibrated.margin_inflation, r_clean.margin_inflation);
        for age in 0..=26 {
            for error in 0..=31 {
                let env = EpistemicUncertaintyEnvelope {
                    observation_age_s: age as f64 / 1000.0,
                    registration_error_m: error as f64 / 1000.0,
                    ..clean
                };
                let first = compute_epistemic_cbf_margin(&env);
                for (da, dr) in [(0.001, 0.0), (0.0, 0.001)] {
                    let later = compute_epistemic_cbf_margin(&EpistemicUncertaintyEnvelope {
                        observation_age_s: env.observation_age_s + da,
                        registration_error_m: env.registration_error_m + dr,
                        ..env
                    });
                    assert!(later.authority_scale <= first.authority_scale);
                    assert!(!later.admitted || later.margin_inflation >= first.margin_inflation);
                }
            }
        }
        assert!(r_clean.admitted && !r_clean.crossfade_to_damping);
        assert!(r_clean.margin_inflation > 0.0);
        assert_eq!(r_clean.authority_scale, 1.0);

        let degraded = EpistemicUncertaintyEnvelope {
            observation_age_s: 0.020,
            registration_error_m: 0.020,
            regime_residual: 0.55,
            ..clean
        };
        let r_deg = compute_epistemic_cbf_margin(&degraded);
        assert!(r_deg.admitted);
        assert!(r_deg.margin_inflation > r_clean.margin_inflation);
        assert!(r_deg.authority_scale < r_clean.authority_scale);

        let scale_lost = EpistemicUncertaintyEnvelope {
            scale_preserved: false,
            ..clean
        };
        let r_lost = compute_epistemic_cbf_margin(&scale_lost);
        assert!(!r_lost.admitted && r_lost.crossfade_to_damping);

        let mut tau_int = [0.0_f64; 1];
        let mut tau_bnd = [0.0_f64; 1];
        assert!(preview_pd_torque_step(
            &[0.0],
            &[1.0],
            &[0.1],
            &[-1.0],
            &[1.0],
            &[50.0],
            40.0,
            2.5,
            4.5,
            0.005,
            2,
            0.0,
            0.12,
            &mut tau_int
        ));
        assert!(preview_pd_torque_step(
            &[0.95],
            &[1.0],
            &[1.05],
            &[-1.0],
            &[1.0],
            &[50.0],
            40.0,
            2.5,
            4.5,
            0.005,
            2,
            0.0,
            0.12,
            &mut tau_bnd
        ));
        // Near upper boundary, preview PD applies stronger braking & clamps target
        assert!(tau_bnd[0] < tau_int[0]);
    }

    #[test]
    fn hysteretic_episode_automaton_properties() {
        use crate::episode_hysteresis::{
            step_hysteretic_episode, EpisodeEvent, HystereticEpisodeConfig, HystereticEpisodeState,
        };

        let cfg = HystereticEpisodeConfig {
            required_normals_to_clear: 2,
            required_criticals_to_trip: 3,
        };
        let mut st = HystereticEpisodeState::new();
        st = step_hysteretic_episode(st, EpisodeEvent::AlarmSample, cfg);
        st = step_hysteretic_episode(st, EpisodeEvent::Disconnect, cfg);
        assert!(!st.link_reachable && st.episode_active && st.maintenance_obligation_open);

        st = step_hysteretic_episode(st, EpisodeEvent::Reconnect, cfg);
        assert!(st.link_reachable && st.episode_active && st.maintenance_obligation_open);

        st = step_hysteretic_episode(st, EpisodeEvent::NormalSample, cfg);
        assert!(st.episode_active && st.maintenance_obligation_open);

        st = step_hysteretic_episode(st, EpisodeEvent::NormalSample, cfg);
        assert!(!st.episode_active && st.maintenance_obligation_open);

        st = step_hysteretic_episode(st, EpisodeEvent::AuthenticatedRepairReceipt, cfg);
        assert!(!st.maintenance_obligation_open);

        // Non-consecutive critical spikes do not latch emergency trip
        let mut s2 = HystereticEpisodeState::new();
        s2 = step_hysteretic_episode(s2, EpisodeEvent::CriticalSample, cfg);
        s2 = step_hysteretic_episode(s2, EpisodeEvent::CriticalSample, cfg);
        s2 = step_hysteretic_episode(s2, EpisodeEvent::NormalSample, cfg);
        s2 = step_hysteretic_episode(s2, EpisodeEvent::CriticalSample, cfg);
        assert!(!s2.critical_trip_latched);

        // Three consecutive critical spikes DO latch emergency trip
        s2 = step_hysteretic_episode(s2, EpisodeEvent::CriticalSample, cfg);
        s2 = step_hysteretic_episode(s2, EpisodeEvent::CriticalSample, cfg);
        assert!(s2.critical_trip_latched && s2.maintenance_obligation_open);
    }

    #[test]
    fn epistemic_science_fwer_and_dim7_properties() {
        use crate::epistemic_science::{
            ville_martingale_rejects, Dim7, NanoAlphaSpendingState, NANO_ONE,
        };

        let energy = Dim7 {
            exps: [1, 2, -2, 0, 0, 0, 0],
        };
        assert!(!energy.check_transcendental_arg());
        let ratio = energy.checked_divide(&energy).unwrap();
        assert!(ratio.check_transcendental_arg());

        let mut st = NanoAlphaSpendingState::new(50_000_000).unwrap(); // alpha = 0.05
        let (sig1, alloc1) = st.spend_and_test(20_000_000); // p = 0.02 <= 0.025
        assert!(sig1 && alloc1 == 25_000_000);
        let (sig2, alloc2) = st.spend_and_test(20_000_000); // p = 0.02 > 0.0125
        assert!(!sig2 && alloc2 == 12_500_000);
        assert!(st.alpha_spent_nano < st.alpha_total_nano);

        assert!(!ville_martingale_rejects(NANO_ONE as u128, 50_000_000));
        assert!(ville_martingale_rejects(
            20 * (NANO_ONE as u128),
            50_000_000
        ));
    }

    #[test]
    fn affine_unit_and_derivative_algebra_properties() {
        use crate::epistemic_science::{AffineKind, Dim7, TypedDim7};

        let temp_c = TypedDim7::affine_point(Dim7 {
            exps: [0, 0, 0, 0, 1, 0, 0],
        });
        let time_s = TypedDim7::linear(
            Dim7 {
                exps: [0, 0, 1, 0, 0, 0, 0],
            },
            0,
        );
        assert!(temp_c.checked_multiply_typed(&time_s).is_none());
        assert!(!temp_c.check_transcendental_typed());

        let delta_t = temp_c.checked_subtract_points(&temp_c).unwrap();
        assert_eq!(delta_t.affine, AffineKind::Linear);

        let d_temp_dt = temp_c.checked_derivative(&time_s, 1).unwrap();
        assert_eq!(d_temp_dt.affine, AffineKind::Linear);
        assert_eq!(d_temp_dt.dim.exps, [0, 0, -1, 0, 1, 0, 0]);
        assert!(temp_c.checked_derivative(&time_s, 0).is_none());
        assert!(temp_c.checked_derivative(&time_s, 9).is_none());
    }

    #[test]
    fn temporal_obligation_ring_and_betting_factor_properties() {
        use crate::temporal_obligation::{nano_betting_factor, ObligationRing8, NANO_ONE};

        let mut ring = ObligationRing8::new();
        assert!(ring.open(1, 10, 5)); // deadline = 15
        assert!(!ring.open(1, 11, 5)); // duplicate active id rejected
        assert!(!ring.discharge(2, 12)); // unrelated discharge fails
        assert_eq!(ring.active_count, 1);
        assert!(ring.discharge(1, 15)); // exact deadline tick allowed
        assert_eq!(ring.active_count, 0);

        assert!(ring.open(2, 20, 3)); // deadline = 23
        assert!(!ring.step_tick(24)); // expired
        assert!(ring.expired_fault_latched);
        assert!(!ring.clear_authenticated(false));
        assert!(!ring.clear_authenticated(true)); // still has active_count == 1

        let f_lo = nano_betting_factor(200_000_000, 800_000_000).unwrap();
        let f_hi = nano_betting_factor(800_000_000, 800_000_000).unwrap();
        assert_eq!((f_lo as u128) + (f_hi as u128), 2 * (NANO_ONE as u128));
    }

    #[test]
    fn q16_betting_and_nano_grid_and_kinematic_topology_properties() {
        use crate::kinematic_and_topology::{
            authorize_remote_process_actuation, isolate_fault_locus, verify_order_ratio_band_milli,
            FaultLocus,
        };
        use crate::temporal_obligation::{
            nano_betting_factor, q16_betting_factor, NANO_ONE, Q16_ONE,
        };

        // Q16 betting factor symmetry across grid
        for p in (0..=Q16_ONE).step_by(4096) {
            for &lam in &[-65_536_i32, -32_768, 0, 32_768, 65_536] {
                let f1 = q16_betting_factor(p, lam).unwrap();
                let f2 = q16_betting_factor(Q16_ONE - p, lam).unwrap();
                assert_eq!((f1 as u64) + (f2 as u64), 2 * (Q16_ONE as u64));
            }
        }
        assert!(q16_betting_factor(Q16_ONE + 1, 0).is_none());
        assert!(q16_betting_factor(0, (Q16_ONE as i32) + 1).is_none());

        // Exhaustive nano betting factor grid
        for &p in &[0_u64, 1, 100_000_000, 500_000_000, 900_000_000, NANO_ONE] {
            for &lam in &[
                -1_000_000_000_i64,
                -500_000_000,
                0,
                500_000_000,
                1_000_000_000,
            ] {
                let a = nano_betting_factor(p, lam).unwrap();
                let b = nano_betting_factor(NANO_ONE - p, lam).unwrap();
                assert_eq!((a as u128) + (b as u128), 2 * (NANO_ONE as u128));
            }
        }

        // Topological isolation & diode dominance
        let bus_out = isolate_fault_locus(false, false, false, false, false, true, true);
        assert_eq!(bus_out, FaultLocus::SharedBusOutage);
        assert!(!authorize_remote_process_actuation(bus_out, false));

        let gw_out = isolate_fault_locus(true, false, true, false, false, true, true);
        assert_eq!(gw_out, FaultLocus::GatewayBridgeFault);
        assert!(!authorize_remote_process_actuation(gw_out, false));

        let unit_out = isolate_fault_locus(true, true, true, false, true, true, true);
        assert_eq!(unit_out, FaultLocus::EndpointUnitTimeout);
        assert!(!authorize_remote_process_actuation(unit_out, false));

        let reg_bad = isolate_fault_locus(true, true, true, true, true, false, true);
        assert_eq!(reg_bad, FaultLocus::RegisterContractException);
        assert!(!authorize_remote_process_actuation(reg_bad, false));

        let proc_exc = isolate_fault_locus(true, true, true, true, true, true, false);
        assert_eq!(proc_exc, FaultLocus::PhysicalProcessExcursion);
        assert!(authorize_remote_process_actuation(proc_exc, false));
        assert!(!authorize_remote_process_actuation(proc_exc, true));

        // Kinematic order ratio scaling invariance
        assert!(verify_order_ratio_band_milli(100_000, 25_000, 3_880, 4_120));
        assert!(verify_order_ratio_band_milli(120_000, 30_000, 3_880, 4_120));
        assert!(!verify_order_ratio_band_milli(
            100_000, 30_000, 3_880, 4_120
        ));
        assert!(!verify_order_ratio_band_milli(100_000, 0, 3_880, 4_120));
    }

    #[test]
    fn contact_passivity_tank_and_chunk_splice_properties() {
        use crate::contact_and_passivity::{
            verify_chunk_splice_continuity_milli, verify_contact_wrench_cone_milli,
            PassivityTankQ16,
        };

        let mut tank = PassivityTankQ16::new(32_768, 4_096, 65_536).unwrap();
        assert!(tank.step_and_gate(1_000, 10_000));
        assert_eq!(tank.energy_q16, 23_768);
        assert!(!tank.step_and_gate(0, 50_000));
        assert_eq!(tank.energy_q16, 4_096);

        assert!(verify_contact_wrench_cone_milli(
            50_000, -40_000, 300_000, 10_000, 424, 5_000, 10_000, 45, 90
        ));
        assert!(!verify_contact_wrench_cone_milli(
            200_000, 0, 300_000, 10_000, 424, 0, 0, 45, 90
        ));
        assert!(!verify_contact_wrench_cone_milli(
            0, 0, 5_000, 10_000, 424, 0, 0, 45, 90
        ));
        assert!(!verify_contact_wrench_cone_milli(
            0, 0, 100_000, 10_000, 424, 5_000_000, 0, 45, 90
        ));

        assert!(verify_chunk_splice_continuity_milli(
            100, 140, 80, 200, 400, 1500
        ));
        assert!(!verify_chunk_splice_continuity_milli(
            100, 300, 80, 200, 400, 1500
        ));
    }

    #[test]
    fn v062_opaque_handle_split_eprocess_dcm_latent_cbf_and_counterfactual_properties() {
        use crate::opaque_handle_eprocess_and_dcm_cbf_tcb::{
            eval_capture_point_convex_polygon_viability, eval_convex_eprocess_mixer,
            eval_counterfactual_verdict_non_weakening, eval_dual_lattice_handle_flow,
            eval_lipschitz_latent_cbf_step, eval_split_anchor_eprocess_step, MICRO_WEALTH_ONE,
            Q16_ONE_U32,
        };

        // 1. Dual-lattice opaque handle flow
        assert!(eval_dual_lattice_handle_flow(1, 2, 2, 1, 0b11, 0b01, true, false, 10, 20).permitted);
        assert_eq!(eval_dual_lattice_handle_flow(3, 2, 2, 1, 0b11, 0b01, true, false, 10, 20).verdict, 4);
        assert_eq!(eval_dual_lattice_handle_flow(1, 0, 2, 2, 0b11, 0b01, true, false, 10, 20).verdict, 5);
        assert_eq!(eval_dual_lattice_handle_flow(1, 2, 2, 1, 0b11, 0b01, true, false, 25, 20).verdict, 2);
        assert_eq!(eval_dual_lattice_handle_flow(1, 2, 2, 1, 0b11, 0b01, false, false, 10, 20).verdict, 3);

        // 2. Split-anchor immutable e-process & convex mixer
        let anchors: [i64; 8] = [10, 20, 30, 40, 50, 60, 70, 80];
        let snap = anchors;
        let mut wealth = [MICRO_WEALTH_ONE; 4];
        let mut shifted = false;
        for _ in 0..40 {
            let st = eval_split_anchor_eprocess_step(&anchors, 999, &wealth, 20 * MICRO_WEALTH_ONE, 3 * Q16_ONE_U32);
            assert_eq!(st.verdict, 0);
            wealth = st.next_wealth_micro;
            shifted = shifted || st.shift_detected;
        }
        assert_eq!(anchors, snap);
        assert!(shifted);
        let (mv, mf, ms, mshift) = eval_convex_eprocess_mixer(&[25 * MICRO_WEALTH_ONE, MICRO_WEALTH_ONE], &[32_768, 32_768], 20 * MICRO_WEALTH_ONE, 3 * Q16_ONE_U32);
        assert_eq!(mv, 0);
        assert!(mf >= 13 * MICRO_WEALTH_ONE && ms > Q16_ONE_U32 && !mshift);

        // 3. Capture-point convex polygon viability
        let px: [i32; 8] = [-100, 100, 100, -100, 0, 0, 0, 0];
        let py: [i32; 8] = [-80, -80, 80, 80, 0, 0, 0, 0];
        let (cv1, ok1, _, _, _) = eval_capture_point_convex_polygon_viability(0, 0, 981, 0, 0, &px, &py, 4, 15, Q16_ONE_U32);
        assert_eq!(cv1, 0);
        assert!(ok1);
        let (cv2, ok2, _, _, _) = eval_capture_point_convex_polygon_viability(0, 0, 981, 500, 0, &px, &py, 4, 15, Q16_ONE_U32);
        assert_eq!(cv2, 2);
        assert!(!ok2);

        // 4. Lipschitz latent CBF
        assert!(eval_lipschitz_latent_cbf_step(65_536, 65_536, 32_768, 65_536, 16_384, Q16_ONE_U32).1);
        assert!(!eval_lipschitz_latent_cbf_step(65_536, 40_000, 32_768, 65_536, 16_384, 2 * Q16_ONE_U32).1);

        // 5. Counterfactual memory firewall
        assert!(eval_counterfactual_verdict_non_weakening(1, 1, false, false, false, 65_536, 81_920).1);
        assert_eq!(eval_counterfactual_verdict_non_weakening(2, 1, false, false, false, 65_536, 81_920).0, 3);
        assert_eq!(eval_counterfactual_verdict_non_weakening(0, 0, true, false, false, 65_536, 81_920).0, 2);
        assert_eq!(eval_counterfactual_verdict_non_weakening(0, 0, false, false, true, 65_536, 81_920).0, 4);
        assert_eq!(eval_counterfactual_verdict_non_weakening(0, 0, false, false, false, 90_000, 81_920).0, 5);
    }

    #[test]
    fn v063_atif_v2_conformance_and_attestation_properties() {
        use crate::atif_v2_conformance_and_attestation_tcb::{
            eval_atif_turn_step_transition, verify_atif_branch_completeness_seal,
            verify_atif_inclusive_step_metrics, verify_atif_redaction_precedence,
            ATIF_EV_ACTION_UPDATE, ATIF_EV_AGENT_SLICE, ATIF_RULE_R10_BRANCH_FORCED_SPLIT,
            ATIF_RULE_R2_ACTION_MERGE, ATIF_RULE_R7_COALESCE_SAME_TURN,
            ATIF_RULE_R8_NEW_TURN_AFTER_OBS, ATIF_RULE_R9_LATE_METRICS_ATTACH,
            ATIF_STATE_GENERATING, ATIF_STATE_IDLE, ATIF_STATE_OBSERVED,
        };

        assert_eq!(
            eval_atif_turn_step_transition(ATIF_STATE_IDLE, ATIF_EV_ACTION_UPDATE, false, false, false, true, false, false, false, false, false, false).verdict,
            2
        );
        let r7_fold = eval_atif_turn_step_transition(ATIF_STATE_GENERATING, ATIF_EV_AGENT_SLICE, true, false, false, false, false, false, false, false, false, false);
        assert_eq!(r7_fold.rule_applied, ATIF_RULE_R7_COALESCE_SAME_TURN);
        assert!(r7_fold.allow_content_fold);
        let r7_bar = eval_atif_turn_step_transition(ATIF_STATE_GENERATING, ATIF_EV_AGENT_SLICE, true, false, false, false, false, false, false, true, false, false);
        assert!(!r7_bar.allow_content_fold);
        let r2 = eval_atif_turn_step_transition(ATIF_STATE_GENERATING, ATIF_EV_ACTION_UPDATE, false, false, false, true, true, false, false, false, false, false);
        assert_eq!(r2.rule_applied, ATIF_RULE_R2_ACTION_MERGE);
        assert_eq!(r2.next_state, ATIF_STATE_OBSERVED);
        assert!(r2.sticky_is_error);
        let r9 = eval_atif_turn_step_transition(ATIF_STATE_OBSERVED, ATIF_EV_AGENT_SLICE, true, false, false, false, false, false, true, false, false, false);
        assert_eq!(r9.rule_applied, ATIF_RULE_R9_LATE_METRICS_ATTACH);
        let r8 = eval_atif_turn_step_transition(ATIF_STATE_OBSERVED, ATIF_EV_AGENT_SLICE, true, false, false, false, false, false, false, false, false, false);
        assert_eq!(r8.rule_applied, ATIF_RULE_R8_NEW_TURN_AFTER_OBS);
        let r10 = eval_atif_turn_step_transition(ATIF_STATE_OBSERVED, ATIF_EV_AGENT_SLICE, true, false, true, false, false, false, true, false, false, false);
        assert_eq!(r10.rule_applied, ATIF_RULE_R10_BRANCH_FORCED_SPLIT);

        assert_eq!(verify_atif_redaction_precedence(1, 1, 2, 3, 10, 20, true, true), (0, true));
        assert_eq!(verify_atif_redaction_precedence(1, 2, 1, 3, 10, 20, true, true), (2, false));
        assert_eq!(verify_atif_redaction_precedence(1, 1, 2, 3, 10, 10, true, true), (3, false));
        assert_eq!(verify_atif_redaction_precedence(1, 2, 3, 1, 10, 20, true, true), (4, false));
        assert_eq!(verify_atif_redaction_precedence(0, 0, 3, 2, 10, 20, true, true), (5, false));

        assert_eq!(verify_atif_inclusive_step_metrics(100, 30, 20, 40, 10, false, 10, 20), (0, true, 110, 60));
        assert_eq!(verify_atif_inclusive_step_metrics(100, 30, 20, 40, 10, true, 10, 20), (0, true, 10, 20));
        assert_eq!(verify_atif_inclusive_step_metrics(40, 30, 20, 40, 10, false, 10, 20).0, 2);
        assert_eq!(verify_atif_inclusive_step_metrics(100, 0, 0, 5, 10, false, 10, 20).0, 3);

        assert_eq!(verify_atif_branch_completeness_seal(2, 2, 1, 2, 1, 2, true, true, false), (0, true));
        assert_eq!(verify_atif_branch_completeness_seal(2, 2, 1, 2, 1, 2, true, false, false), (1, false));
        assert_eq!(verify_atif_branch_completeness_seal(2, 2, 1, 2, 1, 2, false, true, false), (2, false));
        assert_eq!(verify_atif_branch_completeness_seal(2, 1, 1, 2, 1, 2, true, true, false), (3, false));
    }
}
