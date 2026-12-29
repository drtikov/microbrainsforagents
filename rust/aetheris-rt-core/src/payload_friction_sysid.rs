//! `#![no_std]` certified set-membership payload mass & surface friction interval
//! identifier with worst-case braking-scale derating.

/// Guaranteed interval bounds for unknown payload mass `[m_lo_g, m_hi_g]` and
/// contact friction `[mu_lo_milli, mu_hi_milli]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PayloadFrictionIntervalSysId {
    pub m_lo_g: u32,
    pub m_hi_g: u32,
    pub m_cap_g: u32,
    pub mu_lo_milli: u32,
    pub mu_hi_milli: u32,
}

impl PayloadFrictionIntervalSysId {
    pub const fn new(
        m_cap_g: u32,
        mu_min_floor_milli: u32,
        mu_init_hi_milli: u32,
    ) -> Option<Self> {
        if m_cap_g == 0
            || mu_min_floor_milli == 0
            || mu_init_hi_milli < mu_min_floor_milli
            || mu_init_hi_milli > 1500
        {
            return None;
        }
        Some(Self {
            m_lo_g: 0,
            m_hi_g: m_cap_g,
            m_cap_g,
            mu_lo_milli: mu_init_hi_milli,
            mu_hi_milli: mu_init_hi_milli,
        })
    }

    /// Update payload mass interval from vertical force measurement and bounded noise.
    ///
    /// Returns `false` when vertical excitation `accel_plus_g_mm_s2 <= 500` is insufficient.
    pub fn observe_payload_force_mn(
        &mut self,
        net_payload_force_mn: i64,
        accel_plus_g_mm_s2: i64,
        force_noise_mn: u32,
    ) -> bool {
        if accel_plus_g_mm_s2 <= 500 {
            return false;
        }
        let a = accel_plus_g_mm_s2 as i128;
        let f = net_payload_force_mn as i128;
        let n = force_noise_mn as i128;
        let f_lo = f.saturating_sub(n);
        let f_hi = f.saturating_add(n);
        // Floor division for lower bound, ceil division for upper bound so true mass stays enclosed.
        let obs_lo_raw = f_lo.saturating_mul(1000).div_euclid(a);
        let obs_hi_num = f_hi.saturating_mul(1000);
        let obs_hi_raw = if obs_hi_num >= 0 {
            (obs_hi_num.saturating_add(a - 1)) / a
        } else {
            obs_hi_num / a
        };
        let cap = self.m_cap_g as i128;
        let obs_lo = obs_lo_raw.clamp(0, cap) as u32;
        let obs_hi = obs_hi_raw.clamp(obs_lo as i128, cap) as u32;

        let inter_lo = self.m_lo_g.max(obs_lo);
        let inter_hi = self.m_hi_g.min(obs_hi);
        if inter_lo <= inter_hi {
            self.m_lo_g = inter_lo;
            self.m_hi_g = inter_hi;
        } else if obs_hi > self.m_hi_g {
            // Sudden pickup / load increase changepoint: widen conservatively to enclose new mass.
            self.m_lo_g = obs_lo;
            self.m_hi_g = obs_hi.max(self.m_hi_g).min(self.m_cap_g);
        } else {
            // Payload release / drop changepoint: reset directly to the new consistent interval.
            self.m_lo_g = obs_lo;
            self.m_hi_g = obs_hi;
        }
        true
    }

    /// Monotonically drop lower friction bound when tangential slip is observed.
    pub fn observe_contact_slip(
        &mut self,
        f_tan_mn: u64,
        f_norm_mn: u64,
        slip_speed_mm_s: u32,
        ratio_margin_milli: u32,
    ) {
        if slip_speed_mm_s < 5 || f_norm_mn < 1000 {
            return;
        }
        let obs_mu_milli = ((f_tan_mn as u128).saturating_mul(1000) / (f_norm_mn as u128))
            .min(u32::MAX as u128) as u32;
        let conservative = obs_mu_milli.saturating_sub(ratio_margin_milli).max(50);
        if conservative < self.mu_lo_milli {
            self.mu_lo_milli = conservative;
        }
    }
}

/// Pure division-safe worst-case braking acceleration scale in `1..=1000` (or `0` on invalid input).
pub const fn compute_worst_case_braking_scale_milli(
    robot_base_mass_g: u32,
    payload_hi_g: u32,
    nominal_mu_milli: u32,
    mu_lo_milli: u32,
) -> u32 {
    if robot_base_mass_g == 0 || nominal_mu_milli == 0 || mu_lo_milli == 0 {
        return 0;
    }
    let total_mass = (robot_base_mass_g as u128).saturating_add(payload_hi_g as u128);
    let mut mass_scale = ((robot_base_mass_g as u128).saturating_mul(1000)) / total_mass;
    if mass_scale == 0 {
        mass_scale = 1;
    } else if mass_scale > 1000 {
        mass_scale = 1000;
    }
    let mut mu_scale = ((mu_lo_milli as u128).saturating_mul(1000)) / (nominal_mu_milli as u128);
    if mu_scale == 0 {
        mu_scale = 1;
    } else if mu_scale > 1000 {
        mu_scale = 1000;
    }
    let mut combined = (mass_scale.saturating_mul(mu_scale)) / 1000;
    if combined == 0 {
        combined = 1;
    } else if combined > 1000 {
        combined = 1000;
    }
    combined as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encloses_payload_and_derates_on_slip() {
        let mut sys = PayloadFrictionIntervalSysId::new(10_000, 100, 700).unwrap();
        // 4.5 kg under 9.81 m/s^2 -> 44_145 mN with +/- 500 mN sensor noise.
        assert!(sys.observe_payload_force_mn(44_300, 9_810, 500));
        assert!(sys.m_lo_g <= 4_500 && sys.m_hi_g >= 4_500);
        // Low excitation fails closed.
        assert!(!sys.observe_payload_force_mn(100, 200, 50));
        // Slip event drops mu_lo from 0.70 to <= 0.22 - 0.02 = 0.20.
        sys.observe_contact_slip(2_200, 10_000, 20, 20);
        assert_eq!(sys.mu_lo_milli, 200);
        let scale = compute_worst_case_braking_scale_milli(10_000, sys.m_hi_g, 700, sys.mu_lo_milli);
        assert!(scale > 0 && scale < 300);
        assert_eq!(compute_worst_case_braking_scale_milli(0, 1000, 700, 500), 0);
    }
}
