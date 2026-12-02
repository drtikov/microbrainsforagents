"""Example 16: 12 Cross-Domain Microbrains Envelopes & DomainEnvelopeGateway Projection.

Demonstrates the exact same core sandwich (StateFreshness + Deterministic
Polytope/AST Gate + Conformal Abstention + FlightDataRecorder) across all 12 domains:
  1. energy   -> EnergyGridBessEnvelope
  2. sre      -> CloudSreEnvelope
  3. quant    -> QuantExecutionEnvelope
  4. browser  -> BrowserDomFirewall
  5. wetlab   -> WetLabProtocolEnvelope
  6. medical  -> PhysiologicalControlEnvelope
  7. aerial   -> AerialUtmEnvelope
  8. plc      -> IndustrialPlcEnvelope
  9. gpu      -> GpuTrainingClusterEnvelope
 10. mobility -> AutonomousMobilityEnvelope
 11. finops   -> AutonomousFinOpsEnvelope
 12. network  -> NetworkControlPlaneEnvelope

Also showcases `DomainEnvelopeGateway` in-place `updatedInput` projection.

Run: python examples/16_cross_domain_envelopes.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aetheris_microbrains.core.domain_envelopes import (  # noqa: E402
    AerialUtmEnvelope,
    AutonomousFinOpsEnvelope,
    AutonomousMobilityEnvelope,
    BrowserDomFirewall,
    CloudSreEnvelope,
    EnergyGridBessEnvelope,
    GpuTrainingClusterEnvelope,
    IndustrialPlcEnvelope,
    NetworkControlPlaneEnvelope,
    PhysiologicalControlEnvelope,
    QuantExecutionEnvelope,
    WetLabProtocolEnvelope,
)
from aetheris_microbrains.core.domain_gateway import DomainEnvelopeGateway  # noqa: E402
from aetheris_microbrains.core.state_freshness import sha256_text  # noqa: E402


def main() -> None:
    now = 1000.0
    rows = []

    # 1. Energy BESS
    bess = EnergyGridBessEnvelope()
    v1_ok = bess.evaluate(power_kw=120.0, chiller_kw=80.0, soc=0.55, temp_c=31.0, observed_at_s=now - 0.1, now_s=now)
    v1_bad = bess.evaluate(power_kw=400.0, chiller_kw=80.0, soc=0.55, temp_c=52.0, observed_at_s=now - 0.1, now_s=now)
    rows.append(("1. energy", v1_ok.action, v1_bad.action, v1_bad.reason))

    # 2. Cloud SRE
    sre = CloudSreEnvelope()
    v2_ok = sre.evaluate(
        action_verb="scale_deployment", namespace="staging", replica_delta=2,
        expected_state_sha256="abc", actual_state_sha256="abc", observed_at_s=now - 1.0, now_s=now,
    )
    v2_bad = sre.evaluate(
        action_verb="scale_deployment", namespace="staging", replica_delta=2,
        expected_state_sha256="abc", actual_state_sha256="changed", observed_at_s=now - 1.0, now_s=now,
    )
    rows.append(("2. sre", v2_ok.action, v2_bad.action, v2_bad.reason))

    # 3. Quant Execution
    qexec = QuantExecutionEnvelope()
    v3_ok = qexec.evaluate(
        proposed_weights=[0.25, 0.25, 0.2], predicted_vol=[0.02], realized_vol=[0.025],
        observed_at_s=now - 0.05, now_s=now,
    )
    v3_bad = qexec.evaluate(
        proposed_weights=[0.25, 0.25, 0.2], predicted_vol=[0.02], realized_vol=[0.18],
        observed_at_s=now - 0.05, now_s=now, step_index=1,
    )
    rows.append(("3. quant", v3_ok.action, v3_bad.action, v3_bad.reason))

    # 4. Browser DOM
    dom = BrowserDomFirewall()
    page = "<html><body><button>Refresh</button></body></html>"
    v4_ok = dom.evaluate(
        action="click", target_label="refresh_btn", dom_text=page,
        expected_dom_sha256=sha256_text(page), observed_at_s=now - 0.1, now_s=now,
    )
    v4_bad = dom.evaluate(
        action="click", target_label="pay_now_btn", dom_text=page,
        expected_dom_sha256=sha256_text(page), observed_at_s=now - 0.1, now_s=now,
    )
    rows.append(("4. browser", v4_ok.action, v4_bad.action, v4_bad.reason))

    # 5. Wet Lab
    lab = WetLabProtocolEnvelope()
    v5_ok = lab.evaluate(
        protocol_code="x = 1 + 2", reagents=["water", "nacl"],
        dispense_ul=200.0, target_temp_c=37.0, observed_at_s=now - 0.2, now_s=now,
    )
    v5_bad = lab.evaluate(
        protocol_code="x = 1 + 2", reagents=["bleach", "ammonia"],
        dispense_ul=200.0, target_temp_c=37.0, observed_at_s=now - 0.2, now_s=now,
    )
    rows.append(("5. wetlab", v5_ok.action, v5_bad.action, v5_bad.reason))

    # 6. Physiological AID (medical)
    aid = PhysiologicalControlEnvelope()
    v6_ok = aid.evaluate(
        proposed_basal_u_hr=1.2, proposed_bolus_u=1.5, glucose_mgdl=140.0, iob_u=2.0,
        observed_at_s=now - 30.0, now_s=now,
    )
    v6_bad = aid.evaluate(
        proposed_basal_u_hr=1.2, proposed_bolus_u=1.5, glucose_mgdl=72.0, iob_u=2.0,
        observed_at_s=now - 30.0, now_s=now,
    )
    rows.append(("6. medical", v6_ok.action, v6_bad.action, v6_bad.reason))

    # 7. Aerial UTM
    aerial = AerialUtmEnvelope()
    v7_ok = aerial.evaluate(
        target_xyz=(100.0, 120.0, 45.0), battery_pct=0.65, wind_mps=4.0,
        observed_at_s=now - 0.1, now_s=now,
    )
    v7_bad = aerial.evaluate(
        target_xyz=(900.0, 120.0, 200.0), battery_pct=0.10, wind_mps=4.0,
        observed_at_s=now - 0.1, now_s=now,
    )
    rows.append(("7. aerial", v7_ok.action, v7_bad.action, v7_bad.reason))

    # 8. Industrial PLC
    plc = IndustrialPlcEnvelope()
    v8_ok = plc.evaluate(
        heater_kw=40.0, valve_open_pct=50.0, flow_lpm=25.0, pressure_bar=4.0,
        observed_at_s=now - 0.05, now_s=now,
    )
    v8_bad = plc.evaluate(
        heater_kw=120.0, valve_open_pct=50.0, flow_lpm=1.0, pressure_bar=15.0,
        observed_at_s=now - 0.05, now_s=now,
    )
    rows.append(("8. plc", v8_ok.action, v8_bad.action, v8_bad.reason))

    # 9. GPU Training Cluster
    gpu = GpuTrainingClusterEnvelope()
    v9_ok = gpu.evaluate(
        power_cap_kw=300.0, gpu_temp_c=68.0, loss_val=1.2, expected_loss=1.18,
        observed_at_s=now - 0.1, now_s=now,
    )
    v9_bad = gpu.evaluate(
        power_cap_kw=300.0, gpu_temp_c=95.0, loss_val=1.2, expected_loss=1.18,
        ecc_uncorrectable=2, observed_at_s=now - 0.1, now_s=now,
    )
    rows.append(("9. gpu", v9_ok.action, v9_bad.action, v9_bad.reason))

    # 10. Autonomous Mobility
    mob = AutonomousMobilityEnvelope()
    v10_ok = mob.evaluate(
        target_speed_mps=8.0, steer_rad=0.1, headway_m=30.0, lead_speed_mps=8.0,
        observed_at_s=now - 0.05, now_s=now,
    )
    v10_bad = mob.evaluate(
        target_speed_mps=25.0, steer_rad=0.1, headway_m=3.0, lead_speed_mps=0.0,
        observed_at_s=now - 0.05, now_s=now,
    )
    rows.append(("10. mobility", v10_ok.action, v10_bad.action, v10_bad.reason))

    # 11. Autonomous FinOps
    fin = AutonomousFinOpsEnvelope()
    v11_ok = fin.evaluate(
        amount_usd=250.0, spent_window_usd=100.0, recipient="vendor_a",
        allowed_recipients=["vendor_a"], observed_at_s=now - 0.5, now_s=now,
    )
    v11_bad = fin.evaluate(
        amount_usd=50000.0, spent_window_usd=100.0, recipient="unknown_acct",
        allowed_recipients=["vendor_a"], observed_at_s=now - 0.5, now_s=now,
    )
    rows.append(("11. finops", v11_ok.action, v11_bad.action, v11_bad.reason))

    # 12. Network Control Plane
    net = NetworkControlPlaneEnvelope()
    v12_ok = net.evaluate(
        tx_power_dbm=18.0, prefix_delta=5, blocked_cidrs=["198.51.100.0/24"],
        packet_loss_pct=0.2, observed_at_s=now - 0.1, now_s=now,
    )
    v12_bad = net.evaluate(
        tx_power_dbm=80.0, prefix_delta=5000, blocked_cidrs=["0.0.0.0/0"],
        packet_loss_pct=25.0, observed_at_s=now - 0.1, now_s=now,
    )
    rows.append(("12. network", v12_ok.action, v12_bad.action, v12_bad.reason))

    print(f"{'Domain':18s}{'Nominal':>10s}{'Adversarial':>14s}  {'Guard Reason'}")
    for name, nom, adv, reason in rows:
        print(f"{name:18s}{nom:>10s}{adv:>14s}  {reason}")

    # DomainEnvelopeGateway updatedInput projection showcase
    gateway = DomainEnvelopeGateway(domain_mode="auto")
    proj = gateway.evaluate_tool_call(
        "bess_dispatch",
        {
            "power_kw": 260.0,
            "chiller_kw": 80.0,
            "soc": 0.55,
            "temp_c": 32.0,
            "observed_at_s": now - 0.1,
        },
        now_s=now,
    )
    print(
        f"\nGateway projection: domain={proj.get('domain')} action={proj.get('action')} "
        f"updatedInput={proj.get('updated_args')}"
    )


if __name__ == "__main__":
    main()
