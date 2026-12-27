use crate::reflex_sentinel::{eval_reflex_tape, SentinelInstr, SentinelOpcode::*, MAX_OBS_SLOTS};
#[cfg(test)]
use crate::rt_cbf::CbfStatus;
use crate::rt_cbf::{dykstra_cbf_project_flat, SolverConfig};

fn cfg() -> SolverConfig<'static> {
    SolverConfig {
        u_min: None,
        u_max: None,
        max_iters: 4,
        tol: 1e-6,
    }
}

fn capacity(axis: usize) {
    let mut a = [0.0; 64 * 128];
    for i in 0..64 {
        a[i * 64 + i] = 1.0;
        a[(64 + i) * 64 + i] = -1.0;
    }
    let mut u = [0.0; 64];
    u[axis] = 2.0;
    let r = dykstra_cbf_project_flat(&a, &[-1.0; 128], 128, &u, &cfg());
    assert!(r.verified_safe);
    for (i, value) in r.u_filtered.iter().enumerate() {
        assert_eq!(*value, if i == axis { 1.0 } else { 0.0 });
    }
}

fn projection(x: f64, y: f64) {
    let r = dykstra_cbf_project_flat(&[1., 0., 1., 1.], &[0., 0.], 2, &[x, y], &cfg());
    if r.verified_safe {
        let [a, b] = [r.u_filtered[0], r.u_filtered[1]];
        assert!(a.is_finite() && b.is_finite() && a >= -1e-6 && a + b >= -1e-6);
    }
    if x >= 0. && x + y >= 0. {
        assert!(r.verified_safe);
    }
}

fn ring32(i: u8) {
    let mut ring = crate::micro_os::RevocationRing::<32>::new();
    for j in 0u8..32 {
        ring.revoke(&[j], 1, if j == 31 { 4 } else { 100 });
    }
    assert!(ring.is_revoked(&[i]));
    assert_eq!(ring.revoke(&[i], 2, 100), u64::from(i) + 1);
    ring.revoke(&[32], 3, 100);
    assert!(!ring.is_revoked(&[0]));
    assert!(ring.is_revoked(&[32]));
    if i != 0 {
        assert!(ring.is_revoked(&[i]));
    }
    ring.revoke(&[33], 4, 100);
    assert!(ring.is_revoked(&[1]) && ring.is_revoked(&[33]));
    assert!(!ring.is_revoked(&[31]));
    assert_eq!(ring.active_count(), 32);
}

#[cfg(test)]
#[test]
fn capacity_and_faults() {
    for i in [0, 31, 63] {
        capacity(i);
    }
    for i in [0, 15, 31] {
        ring32(i);
    }
    for x in [-1., 0., 1.] {
        for y in [-1., 0., 1.] {
            projection(x, y);
        }
    }
    for (n, m) in [(65, 1), (64, 129), (0, 1), (64, 128)] {
        let r = dykstra_cbf_project_flat(&[], &[], m, &[0.; 65][..n], &cfg());
        assert_eq!(r.status, CbfStatus::DimMismatch);
    }
    let obs = [0; MAX_OBS_SLOTS];
    let instr = |op, imm| SentinelInstr { op, imm };
    let mut tape = [instr(Nop, 0); 128];
    tape[0] = instr(PushConst, 7);
    assert_eq!(eval_reflex_tape(&tape, &obs, 128), Some(7));
    assert_eq!(eval_reflex_tape(&tape, &obs, 127), None);
    for fault in [instr(LoadObs, 16), instr(Add, 0)] {
        assert_eq!(eval_reflex_tape(&[fault], &obs, 1), None);
    }
    assert_eq!(eval_reflex_tape(&[instr(PushConst, 0); 17], &obs, 17), None);
    assert_eq!(
        eval_reflex_tape(
            &[instr(PushConst, 1), instr(PushConst, 0), instr(DivQ16, 0)],
            &obs,
            3
        ),
        None
    );
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;
    #[kani::proof]
    fn proof_lease_actions() {
        use crate::micro_os::{DevLeaseArbiter, WriteAuth};
        let mut arb = DevLeaseArbiter::<4>::new();
        assert!(arb.register_device(1));
        let actions: [u8; 4] = kani::any();
        for (t, action) in actions.iter().enumerate() {
            let now = t as u64;
            match action % 6 {
                0 => {
                    arb.acquire_lease(1, 1, 1, now, 1);
                }
                1 => {
                    arb.acquire_lease(1, 2, 2, now, 1);
                }
                2 => {
                    arb.trigger_estop(1);
                }
                3 => {
                    arb.clear_estop(1);
                }
                4 => {
                    arb.revoke_owner(2);
                }
                _ => {}
            }
            let a = arb.authorize_write(1, 1, now) == WriteAuth::Allowed;
            let b = arb.authorize_write(1, 2, now) == WriteAuth::Allowed;
            assert!(!(a && b));
            if t == 0 {
                assert_eq!(a, action % 6 == 0);
                assert_eq!(b, action % 6 == 1);
            }
        }
        let a = arb.authorize_write(1, 1, 3) == WriteAuth::Allowed;
        let b = arb.authorize_write(1, 2, 3) == WriteAuth::Allowed;
        kani::cover!(a, "first_owner");
        kani::cover!(b, "second_owner");
        kani::cover!(!a && !b, "neither_owner");
        assert_ne!(arb.authorize_write(1, 1, 5), WriteAuth::Allowed);
        assert_ne!(arb.authorize_write(1, 2, 5), WriteAuth::Allowed);
    }

    #[kani::proof]
    fn proof_matrix_bounds() {
        let (d, m, i, j): (usize, usize, usize, usize) = kani::any();
        let size = crate::rt_cbf::checked_matrix_len(d, m);
        assert_eq!(size.is_some(), d > 0 && d <= 64 && m <= 128);
        kani::cover!(d == 64 && m == 128 && i == 127 && j == 63, "matrix_last");
        if let Some(len) = size {
            assert!(len <= 8192);
            if i < m && j < d {
                assert!(i * d + j < len);
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(130)]
    fn proof_structured_capacity() {
        let i: u8 = kani::any();
        capacity((i % 64) as usize);
    }

    #[kani::proof]
    #[kani::unwind(66)]
    fn proof_ring_capacity() {
        let i: u8 = kani::any();
        kani::cover!(i % 32 == 31, "ring_last");
        ring32(i % 32);
    }

    #[kani::proof]
    #[kani::unwind(66)]
    fn proof_two_constraints() {
        let x: i8 = kani::any();
        let y: i8 = kani::any();
        kani::cover!(x > 0 && y > 0, "feasible_pair");
        projection(x as f64, y as f64);
    }

    #[kani::proof]
    #[kani::unwind(18)]
    fn proof_short_tapes() {
        let ops = [
            Nop, PushConst, LoadObs, Add, Sub, MulQ16, DivQ16, Abs, CmpGt, CmpLt, CmpGe, CmpLe,
            And, Or, Not,
        ];
        let mut tape = [SentinelInstr { op: Nop, imm: 0 }; 4];
        for ins in &mut tape {
            let code: u8 = kani::any();
            ins.op = ops[code as usize % ops.len()];
            ins.imm = kani::any();
        }
        let len = kani::any::<u8>() as usize % 5;
        let obs: [i32; MAX_OBS_SLOTS] = kani::any();
        let result = eval_reflex_tape(&tape[..len], &obs, 4);
        kani::cover!(result.is_none(), "tape_fault");
        kani::cover!(result == Some(7), "integer_result");
        if len > 0 {
            assert_eq!(eval_reflex_tape(&tape[..len], &obs, len - 1), None);
            if matches!(
                tape[len - 1].op,
                CmpGt | CmpLt | CmpGe | CmpLe | And | Or | Not
            ) {
                kani::cover!(result.is_some(), "boolean_result");
                assert!(matches!(result, None | Some(0) | Some(1)));
            }
        }
    }
}
