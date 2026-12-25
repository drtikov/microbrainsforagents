//! `#![no_std]` topological fault-locus isolation, unidirectional data-diode gate,
//! and overflow-safe kinematic order-ratio band verifier (`v0.30`).
//!
//! Zero floats, zero heap allocations, zero `std::` references, zero integer division.
//! Designed for instantaneous bounded model checking under `cargo kani`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultLocus {
    NominalHealthy = 0,
    SharedBusOutage = 1,
    GatewayBridgeFault = 2,
    EndpointUnitTimeout = 3,
    RegisterContractException = 4,
    PhysicalProcessExcursion = 5,
    UnattestedChannelStale = 6,
}

impl FaultLocus {
    pub const fn as_str(self) -> &'static str {
        match self {
            FaultLocus::NominalHealthy => "NOMINAL_HEALTHY",
            FaultLocus::SharedBusOutage => "SHARED_BUS_OUTAGE",
            FaultLocus::GatewayBridgeFault => "GATEWAY_BRIDGE_FAULT",
            FaultLocus::EndpointUnitTimeout => "ENDPOINT_UNIT_TIMEOUT",
            FaultLocus::RegisterContractException => "REGISTER_CONTRACT_EXCEPTION",
            FaultLocus::PhysicalProcessExcursion => "PHYSICAL_PROCESS_EXCURSION",
            FaultLocus::UnattestedChannelStale => "UNATTESTED_CHANNEL_STALE",
        }
    }
}

/// Deterministic hierarchical root-locus isolation over `bus -> gateway -> unit -> channel`.
pub const fn isolate_fault_locus(
    bus_any_alive: bool,
    gateway_any_alive: bool,
    peer_gateway_alive: bool,
    unit_alive: bool,
    sibling_unit_alive: bool,
    register_contract_ok: bool,
    reading_in_bounds: bool,
) -> FaultLocus {
    if !bus_any_alive {
        return FaultLocus::SharedBusOutage;
    }
    if !gateway_any_alive && peer_gateway_alive {
        return FaultLocus::GatewayBridgeFault;
    }
    if !unit_alive && (sibling_unit_alive || peer_gateway_alive) {
        return FaultLocus::EndpointUnitTimeout;
    }
    if !unit_alive {
        return FaultLocus::UnattestedChannelStale;
    }
    if !register_contract_ok {
        return FaultLocus::RegisterContractException;
    }
    if !reading_in_bounds {
        return FaultLocus::PhysicalProcessExcursion;
    }
    FaultLocus::NominalHealthy
}

/// Authorize remote process actuation or mechanical equipment repair ONLY when the
/// boundary is bidirectional AND the isolated locus is process-side (never comms/register).
pub const fn authorize_remote_process_actuation(
    locus: FaultLocus,
    unidirectional_diode: bool,
) -> bool {
    if unidirectional_diode {
        return false;
    }
    matches!(
        locus,
        FaultLocus::NominalHealthy | FaultLocus::PhysicalProcessExcursion
    )
}

/// Overflow-safe, division-free kinematic order-ratio band verifier in milli-Hz / milli-order units.
///
/// Checks `min_order_milli <= (peak_milli_hz * 1000) / shaft_milli_hz <= max_order_milli`
/// via exact `u64` cross-multiplication (since `(u32::MAX as u64)^2 < u64::MAX`, shrinking
/// CBMC's multiplier circuit by 4x relative to `u128`):
///   `shaft * min_order <= peak * 1000 <= shaft * max_order`.
/// Fails closed (`false`) on zero shaft speed, zero peak frequency, or inverted band.
pub const fn verify_order_ratio_band_milli(
    peak_milli_hz: u32,
    shaft_milli_hz: u32,
    min_order_milli: u32,
    max_order_milli: u32,
) -> bool {
    if shaft_milli_hz == 0 || peak_milli_hz == 0 || min_order_milli > max_order_milli {
        return false;
    }
    let lhs: u64 = (peak_milli_hz as u64) * 1000_u64;
    let lo: u64 = (shaft_milli_hz as u64) * (min_order_milli as u64);
    let hi: u64 = (shaft_milli_hz as u64) * (max_order_milli as u64);
    lhs >= lo && lhs <= hi
}
