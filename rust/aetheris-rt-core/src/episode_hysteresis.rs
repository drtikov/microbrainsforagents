//! Four-phase hysteretic episode & persistence automaton (`#![no_std]`, zero `std::`, zero `unsafe`).
//!
//! Enforces orthogonal latching across four operational facts:
//!   1. `link_reachable`: transport connectivity (reconnect never clears an episode or repair obligation).
//!   2. `episode_active`: alarm condition cleared only after `required_normals_to_clear` consecutive normals.
//!   3. `critical_trip_latched`: latched only after `required_criticals_to_trip` consecutive critical samples.
//!   4. `maintenance_obligation_open`: cleared strictly by `EpisodeEvent::AuthenticatedRepairReceipt`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpisodeEvent {
    NormalSample,
    AlarmSample,
    CriticalSample,
    Disconnect,
    Reconnect,
    AuthenticatedRepairReceipt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HystereticEpisodeConfig {
    pub required_normals_to_clear: u16,
    pub required_criticals_to_trip: u16,
}

impl HystereticEpisodeConfig {
    pub const fn normalized(self) -> Self {
        let normals = if self.required_normals_to_clear < 2 {
            2
        } else {
            self.required_normals_to_clear
        };
        let criticals = if self.required_criticals_to_trip < 1 {
            1
        } else {
            self.required_criticals_to_trip
        };
        Self {
            required_normals_to_clear: normals,
            required_criticals_to_trip: criticals,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HystereticEpisodeState {
    pub link_reachable: bool,
    pub episode_active: bool,
    pub critical_trip_latched: bool,
    pub maintenance_obligation_open: bool,
    pub consecutive_normals: u16,
    pub consecutive_criticals: u16,
}

impl Default for HystereticEpisodeState {
    fn default() -> Self {
        Self::new()
    }
}

impl HystereticEpisodeState {
    pub const fn new() -> Self {
        Self {
            link_reachable: true,
            episode_active: false,
            critical_trip_latched: false,
            maintenance_obligation_open: false,
            consecutive_normals: 0,
            consecutive_criticals: 0,
        }
    }
}

/// Deterministic, panic-free single-step transition of the four-phase episode automaton.
pub fn step_hysteretic_episode(
    state: HystereticEpisodeState,
    event: EpisodeEvent,
    cfg: HystereticEpisodeConfig,
) -> HystereticEpisodeState {
    let c = cfg.normalized();
    let mut next = state;
    match event {
        EpisodeEvent::Disconnect => {
            next.link_reachable = false;
            next.consecutive_normals = 0;
            next.consecutive_criticals = 0;
        }
        EpisodeEvent::Reconnect => {
            next.link_reachable = true;
            next.consecutive_normals = 0;
            next.consecutive_criticals = 0;
        }
        EpisodeEvent::AlarmSample => {
            next.link_reachable = true;
            next.episode_active = true;
            next.maintenance_obligation_open = true;
            next.consecutive_normals = 0;
            next.consecutive_criticals = 0;
        }
        EpisodeEvent::CriticalSample => {
            next.link_reachable = true;
            next.episode_active = true;
            next.maintenance_obligation_open = true;
            next.consecutive_normals = 0;
            next.consecutive_criticals = next.consecutive_criticals.saturating_add(1);
            if next.consecutive_criticals >= c.required_criticals_to_trip {
                next.critical_trip_latched = true;
            }
        }
        EpisodeEvent::NormalSample => {
            next.link_reachable = true;
            next.consecutive_criticals = 0;
            next.consecutive_normals = next.consecutive_normals.saturating_add(1);
            if next.episode_active && next.consecutive_normals >= c.required_normals_to_clear {
                next.episode_active = false;
            }
        }
        EpisodeEvent::AuthenticatedRepairReceipt => {
            next.maintenance_obligation_open = false;
            if !next.episode_active {
                next.critical_trip_latched = false;
                next.consecutive_criticals = 0;
            }
        }
    }
    next
}
