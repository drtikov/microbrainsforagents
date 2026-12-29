//! `#![no_std]` Generalized Momentum Observer (GMO), upstream link-impact detector,
//! and 6-state Hybrid Contact-Mode Reflex Automaton.

/// Operating mode of the 6-state hybrid contact-mode reflex automaton.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContactReflexMode {
    FreeSpace = 0,
    GuardedApproach = 1,
    CompliantContact = 2,
    SeatedDwell = 3,
    JamRetraction = 4,
    ImpactSafeHold = 5,
}

/// Zero-heap discrete De Luca Generalized Momentum Observer (milli-Nm units).
#[derive(Debug, Clone, Copy)]
pub struct GmoObserver1D {
    pub initialized: bool,
    pub p0_milli: i64,
    pub integral_milli: i64,
    pub residual_milli: i64,
}

impl Default for GmoObserver1D {
    fn default() -> Self {
        Self::new()
    }
}

impl GmoObserver1D {
    pub const fn new() -> Self {
        Self {
            initialized: false,
            p0_milli: 0,
            integral_milli: 0,
            residual_milli: 0,
        }
    }

    /// Update external disturbance torque estimate without differentiating acceleration.
    pub fn step(
        &mut self,
        momentum_milli: i64,
        tau_motor_milli: i64,
        dynamic_bias_milli: i64,
        dt_ms: u32,
        gain_milli_per_s: u32,
    ) -> Option<i64> {
        if dt_ms == 0 || dt_ms > 100 || gain_milli_per_s == 0 || gain_milli_per_s > 200_000 {
            return None;
        }
        if !self.initialized {
            self.initialized = true;
            self.p0_milli = momentum_milli;
            self.integral_milli = 0;
            self.residual_milli = 0;
            return Some(0);
        }
        let integrand = (tau_motor_milli as i128)
            .saturating_add(dynamic_bias_milli as i128)
            .saturating_add(self.residual_milli as i128);
        let delta_i = integrand.saturating_mul(dt_ms as i128) / 1000i128;
        let integral_next = (self.integral_milli as i128).saturating_add(delta_i);
        let diff = (momentum_milli as i128)
            .saturating_sub(self.p0_milli as i128)
            .saturating_sub(integral_next);
        let r_next = diff.saturating_mul(gain_milli_per_s as i128) / 1000i128;
        self.integral_milli = integral_next.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        self.residual_milli = r_next.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        Some(self.residual_milli)
    }
}

/// Detect collision on robot body links upstream of wrist F/T sensor (or sensorless when absent).
pub const fn detect_upstream_link_impact_milli(
    gmo_residual_milli: i64,
    wrist_ft_projected_milli: i64,
    has_wrist_ft: bool,
    impact_threshold_milli: i64,
) -> bool {
    if impact_threshold_milli <= 0 {
        return true;
    }
    let residual = if has_wrist_ft {
        gmo_residual_milli.saturating_sub(wrist_ft_projected_milli)
    } else {
        gmo_residual_milli
    };
    residual.saturating_abs() >= impact_threshold_milli
}

/// Threshold parameters for one deterministic tick of [`ContactAutomatonState`].
#[derive(Debug, Clone, Copy)]
pub struct ContactStepParams {
    pub normal_force_milli: i64,
    pub lateral_wedge_milli: i64,
    pub progress_um: i64,
    pub depth_error_um: i64,
    pub unexpected_force_milli: i64,
    pub contact_onset_milli: i64,
    pub jam_force_milli: i64,
    pub max_force_milli: i64,
    pub settled_force_milli: i64,
    pub stall_progress_um: i64,
    pub max_wedge_milli: i64,
    pub target_tol_um: i64,
    pub required_dwell_ticks: u32,
    pub contact_intent_authorized: bool,
    pub passivity_tank_ok: bool,
    pub upstream_link_impact: bool,
    pub allow_retry: bool,
}

/// Persistent state for the 6-state hybrid contact-mode reflex automaton.
#[derive(Debug, Clone, Copy)]
pub struct ContactAutomatonState {
    pub mode: ContactReflexMode,
    pub dwell_ticks: u32,
    pub retract_ticks: u32,
}

impl Default for ContactAutomatonState {
    fn default() -> Self {
        Self::new()
    }
}

impl ContactAutomatonState {
    pub const fn new() -> Self {
        Self {
            mode: ContactReflexMode::FreeSpace,
            dwell_ticks: 0,
            retract_ticks: 0,
        }
    }

    /// Clear a latched `ImpactSafeHold` ONLY when explicitly authenticated.
    pub fn reset_authenticated(&mut self, auth_ok: bool) -> bool {
        if !auth_ok {
            return false;
        }
        self.mode = ContactReflexMode::FreeSpace;
        self.dwell_ticks = 0;
        self.retract_ticks = 0;
        true
    }

    /// Step the contact automaton, returning `(new_mode, authority_cmd_scale_milli)`.
    ///
    /// Authority scale: `-500` (retract), `0` (hold), `300` (guarded), `1000` (compliant).
    pub fn step_contact_automaton(&mut self, p: &ContactStepParams) -> (ContactReflexMode, i32) {
        if self.mode == ContactReflexMode::ImpactSafeHold {
            return (ContactReflexMode::ImpactSafeHold, 0);
        }
        if p.upstream_link_impact {
            self.mode = ContactReflexMode::ImpactSafeHold;
            self.dwell_ticks = 0;
            return (ContactReflexMode::ImpactSafeHold, 0);
        }
        match self.mode {
            ContactReflexMode::FreeSpace => {
                if p.normal_force_milli > p.unexpected_force_milli {
                    self.mode = ContactReflexMode::ImpactSafeHold;
                    (ContactReflexMode::ImpactSafeHold, 0)
                } else if p.contact_intent_authorized {
                    self.mode = ContactReflexMode::GuardedApproach;
                    (ContactReflexMode::GuardedApproach, 300)
                } else {
                    (ContactReflexMode::FreeSpace, 1000)
                }
            }
            ContactReflexMode::GuardedApproach => {
                if p.normal_force_milli > p.max_force_milli {
                    self.mode = ContactReflexMode::ImpactSafeHold;
                    (ContactReflexMode::ImpactSafeHold, 0)
                } else if p.normal_force_milli >= p.contact_onset_milli {
                    self.mode = ContactReflexMode::CompliantContact;
                    (ContactReflexMode::CompliantContact, 1000)
                } else {
                    (ContactReflexMode::GuardedApproach, 300)
                }
            }
            ContactReflexMode::CompliantContact => {
                if !p.passivity_tank_ok || p.normal_force_milli > p.max_force_milli {
                    self.mode = ContactReflexMode::ImpactSafeHold;
                    self.dwell_ticks = 0;
                    return (ContactReflexMode::ImpactSafeHold, 0);
                }
                let axial_jam = p.normal_force_milli >= p.jam_force_milli
                    && p.progress_um.saturating_abs() <= p.stall_progress_um;
                let wedge_jam = p.lateral_wedge_milli.saturating_abs() >= p.max_wedge_milli;
                if axial_jam || wedge_jam {
                    self.mode = ContactReflexMode::JamRetraction;
                    self.retract_ticks = 1;
                    self.dwell_ticks = 0;
                    return (ContactReflexMode::JamRetraction, -500);
                }
                if p.depth_error_um.saturating_abs() <= p.target_tol_um
                    && p.normal_force_milli <= p.settled_force_milli
                {
                    self.dwell_ticks = self.dwell_ticks.saturating_add(1);
                    if self.dwell_ticks >= p.required_dwell_ticks {
                        self.mode = ContactReflexMode::SeatedDwell;
                        return (ContactReflexMode::SeatedDwell, 0);
                    }
                } else {
                    self.dwell_ticks = 0;
                }
                (ContactReflexMode::CompliantContact, 1000)
            }
            ContactReflexMode::JamRetraction => {
                self.retract_ticks = self.retract_ticks.saturating_add(1);
                if p.normal_force_milli > p.contact_onset_milli {
                    (ContactReflexMode::JamRetraction, -500)
                } else if p.allow_retry {
                    self.mode = ContactReflexMode::GuardedApproach;
                    (ContactReflexMode::GuardedApproach, 300)
                } else {
                    self.mode = ContactReflexMode::ImpactSafeHold;
                    (ContactReflexMode::ImpactSafeHold, 0)
                }
            }
            ContactReflexMode::SeatedDwell => (ContactReflexMode::SeatedDwell, 0),
            ContactReflexMode::ImpactSafeHold => (ContactReflexMode::ImpactSafeHold, 0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_params() -> ContactStepParams {
        ContactStepParams {
            normal_force_milli: 0,
            lateral_wedge_milli: 0,
            progress_um: 500,
            depth_error_um: 1000,
            unexpected_force_milli: 2000,
            contact_onset_milli: 500,
            jam_force_milli: 5000,
            max_force_milli: 12000,
            settled_force_milli: 1500,
            stall_progress_um: 50,
            max_wedge_milli: 3000,
            target_tol_um: 100,
            required_dwell_ticks: 2,
            contact_intent_authorized: true,
            passivity_tank_ok: true,
            upstream_link_impact: false,
            allow_retry: false,
        }
    }

    #[test]
    fn gmo_and_upstream_impact_detection() {
        let mut gmo = GmoObserver1D::new();
        assert_eq!(gmo.step(0, 0, 0, 1, 20_000), Some(0));
        // Sudden external momentum jump with zero motor torque -> positive disturbance residual.
        let r = gmo.step(500, 0, 0, 1, 20_000).unwrap();
        assert!(r > 0);
        assert!(detect_upstream_link_impact_milli(r, 0, true, 5_000));
        assert!(!detect_upstream_link_impact_milli(r, r, true, 5_000));
    }

    #[test]
    fn jam_retraction_and_latched_safe_hold() {
        let mut st = ContactAutomatonState::new();
        let mut p = base_params();
        assert_eq!(st.step_contact_automaton(&p), (ContactReflexMode::GuardedApproach, 300));
        p.normal_force_milli = 1000;
        assert_eq!(st.step_contact_automaton(&p), (ContactReflexMode::CompliantContact, 1000));
        // Axial stall -> immediate JamRetraction with negative retraction scale.
        p.normal_force_milli = 6000;
        p.progress_um = 10;
        assert_eq!(st.step_contact_automaton(&p), (ContactReflexMode::JamRetraction, -500));
        // Relieved force with no retry -> ImpactSafeHold latched.
        p.normal_force_milli = 0;
        assert_eq!(st.step_contact_automaton(&p), (ContactReflexMode::ImpactSafeHold, 0));
        assert!(!st.reset_authenticated(false));
        assert_eq!(st.mode, ContactReflexMode::ImpactSafeHold);
        assert!(st.reset_authenticated(true));
        assert_eq!(st.mode, ContactReflexMode::FreeSpace);
    }
}
