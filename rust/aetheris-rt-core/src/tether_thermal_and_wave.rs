//! Zero-heap `#![no_std]` winding thermal derater, wave-variable passivity ledger,
//! and integer tether/pre-impact envelope (`v0.33`).

/// Fixed-point copper winding thermal model with `SAFE_HOLD` latching at `t_crit_mc`.
/// Temperatures are in milli-Celsius (`mc`), e.g. `120_000` = `120.0 C`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindingThermalModelQ16 {
    pub temp_mc: i32,
    pub t_amb_mc: i32,
    pub t_crit_mc: i32,
    pub hysteresis_mc: i32,
    pub latched: bool,
}

impl WindingThermalModelQ16 {
    pub const fn new(t_amb_mc: i32, t_crit_mc: i32, hysteresis_mc: i32, init_mc: i32) -> Option<Self> {
        if t_crit_mc <= t_amb_mc || hysteresis_mc < 0 {
            return None;
        }
        Some(Self {
            temp_mc: init_mc,
            t_amb_mc,
            t_crit_mc,
            hysteresis_mc,
            latched: init_mc >= t_crit_mc,
        })
    }

    /// Advance thermal state by `heat_gain_mc` minus `cool_drop_mc` (clamped at `t_amb_mc`).
    /// Returns maximum allowed torque scale in permille `[0, 1000]`.
    pub fn step_and_torque_scale_permille(&mut self, heat_gain_mc: u32, cool_drop_mc: u32) -> u16 {
        if self.latched || self.temp_mc >= self.t_crit_mc {
            self.latched = true;
            let cooled = self.temp_mc.saturating_sub(cool_drop_mc as i32);
            self.temp_mc = if cooled < self.t_amb_mc {
                self.t_amb_mc
            } else {
                cooled
            };
            if self.temp_mc <= self.t_crit_mc.saturating_sub(self.hysteresis_mc) {
                self.latched = false;
            }
            return 0;
        }

        let next = self
            .temp_mc
            .saturating_add(heat_gain_mc as i32)
            .saturating_sub(cool_drop_mc as i32);
        self.temp_mc = if next < self.t_amb_mc {
            self.t_amb_mc
        } else {
            next
        };

        if self.temp_mc >= self.t_crit_mc {
            self.latched = true;
            return 0;
        }

        let margin = (self.t_crit_mc - self.t_amb_mc) as i64;
        if margin <= 0 {
            return 0;
        }
        let warn_mc = self.t_amb_mc as i64 + (margin * 85) / 100;
        if (self.temp_mc as i64) >= warn_mc {
            let rem = (self.t_crit_mc as i64).saturating_sub(self.temp_mc as i64);
            let band = (self.t_crit_mc as i64).saturating_sub(warn_mc);
            if band <= 0 {
                return 0;
            }
            let scale = ((rem * 1000) / band).clamp(0, 1000);
            return scale as u16;
        }
        1000
    }
}

/// Discrete two-port wave-variable passivity energy ledger in milli-joules (`mJ`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WavePassivityLedgerMilli {
    pub energy_mj: u64,
}

impl WavePassivityLedgerMilli {
    pub const fn new(initial_mj: u64) -> Self {
        Self {
            energy_mj: initial_mj,
        }
    }

    /// Gate a wave step with incoming energy `in_mj`, reflected energy `out_mj`, and
    /// `delay_rate_milli` (`>= 1000` means `dT_d/dt >= 1.0`, bursting/reordering).
    /// Returns `true` if nominal, `false` if clamped/zeroed to preserve passivity.
    pub fn step_and_gate(&mut self, in_mj: u64, out_mj: u64, delay_rate_milli: i32) -> bool {
        if delay_rate_milli >= 1000 {
            return false;
        }
        let after_in = self.energy_mj.saturating_add(in_mj);
        if out_mj > after_in {
            self.energy_mj = 0;
            return false;
        }
        self.energy_mj = after_in - out_mj;
        true
    }
}

/// Division-free integer check for tether tension bounds and pre-impact velocity limit.
/// `v_approach_mm_s <= v_ceiling_mm_s`, `min_preload_mn <= tension_mn`, and
/// `tension_mn * safety_factor <= break_tension_mn`.
pub const fn verify_tether_and_impact_milli(
    tension_mn: i32,
    min_preload_mn: i32,
    break_tension_mn: i32,
    safety_factor_int: u32,
    v_approach_mm_s: i32,
    v_ceiling_mm_s: i32,
) -> bool {
    if tension_mn < 0 || min_preload_mn < 0 || break_tension_mn <= 0 || safety_factor_int == 0 {
        return false;
    }
    if v_approach_mm_s < 0 || v_ceiling_mm_s < 0 {
        return false;
    }
    if tension_mn < min_preload_mn {
        return false;
    }
    let scaled_t = (tension_mn as u64).saturating_mul(safety_factor_int as u64);
    if scaled_t > break_tension_mn as u64 {
        return false;
    }
    v_approach_mm_s <= v_ceiling_mm_s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_winding_thermal_derating_and_latch() {
        let mut th = WindingThermalModelQ16::new(25_000, 120_000, 10_000, 25_000).unwrap();
        assert_eq!(th.step_and_torque_scale_permille(10_000, 0), 1000);
        // Enter warning band (> 105_750 mC)
        let warn_scale = th.step_and_torque_scale_permille(80_000, 0);
        assert!(warn_scale > 0 && warn_scale < 1000);
        // Exceed T_crit -> latches 0 torque
        assert_eq!(th.step_and_torque_scale_permille(20_000, 0), 0);
        assert!(th.latched);
        // Small cool does not release latch (hysteresis 10 C -> need <= 110 C)
        assert_eq!(th.step_and_torque_scale_permille(0, 10_000), 0);
        assert!(th.latched);
        // Cool below 110 C releases latch
        let _ = th.step_and_torque_scale_permille(0, 30_000);
        assert!(!th.latched);
    }

    #[test]
    fn test_wave_passivity_and_tether_impact() {
        let mut ledger = WavePassivityLedgerMilli::new(100);
        assert!(!ledger.step_and_gate(50, 10, 1000)); // burst zeroed
        assert!(ledger.step_and_gate(50, 80, 200));
        assert_eq!(ledger.energy_mj, 70);
        assert!(!ledger.step_and_gate(10, 200, 0));
        assert_eq!(ledger.energy_mj, 0);

        assert!(verify_tether_and_impact_milli(20_000, 5_000, 100_000, 2, 100, 250));
        assert!(!verify_tether_and_impact_milli(2_000, 5_000, 100_000, 2, 100, 250)); // slack
        assert!(!verify_tether_and_impact_milli(60_000, 5_000, 100_000, 2, 100, 250)); // break SF
        assert!(!verify_tether_and_impact_milli(20_000, 5_000, 100_000, 2, 300, 250)); // impact
    }
}
