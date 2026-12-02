"""Example 16: 6 Cross-Domain Microbrains Envelopes Sharing One Architecture.

Demonstrates the exact same core sandwich (StateFreshness + Deterministic
Polytope/AST Gate + Conformal Abstention + FlightDataRecorder) across:
  1. EnergyGridBessEnvelope
  2. CloudSreEnvelope
  3. QuantExecutionEnvelope
  4. BrowserDomFirewall
  5. WetLabProtocolEnvelope
  6. PhysiologicalControlEnvelope

Run: python examples/16_cross_domain_envelopes.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aetheris_microbrains.core.domain_envelopes import (  # noqa: E402
    BrowserDomFirewall,
    CloudSreEnvelope,
    EnergyGridBessEnvelope,
    PhysiologicalControlEnvelope,
    QuantExecutionEnvelope,
    WetLabProtocolEnvelope,
)
from aetheris_microbrains.core.state_freshness import sha256_text  # noqa: E402


def main() -> None:
    now = 1000.0
    rows = []

    # 1. Energy BESS
    bess = EnergyGridBessEnvelope()
    v1_ok = bess.evaluate(power_kw=120.0, chiller_kw=80.0, soc=0.55, temp_c=31.0, observed_at_s=now - 0.1, now_s=now)
    v1_bad = bess.evaluate(power_kw=400.0, chiller_kw=80.0, soc=0.55, temp_c=52.0, observed_at_s=now - 0.1, now_s=now)
    rows.append(("1. Energy/BESS", v1_ok.action, v1_bad.action, v1_bad.reason))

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
    rows.append(("2. Cloud SRE", v2_ok.action, v2_bad.action, v2_bad.reason))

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
    rows.append(("3. Quant Exec", v3_ok.action, v3_bad.action, v3_bad.reason))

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
    rows.append(("4. Browser DOM", v4_ok.action, v4_bad.action, v4_bad.reason))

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
    rows.append(("5. Wet Lab", v5_ok.action, v5_bad.action, v5_bad.reason))

    # 6. Physiological AID
    aid = PhysiologicalControlEnvelope()
    v6_ok = aid.evaluate(
        proposed_basal_u_hr=1.2, proposed_bolus_u=1.5, glucose_mgdl=140.0, iob_u=2.0,
        observed_at_s=now - 30.0, now_s=now,
    )
    v6_bad = aid.evaluate(
        proposed_basal_u_hr=1.2, proposed_bolus_u=1.5, glucose_mgdl=72.0, iob_u=2.0,
        observed_at_s=now - 30.0, now_s=now,
    )
    rows.append(("6. Physio AID", v6_ok.action, v6_bad.action, v6_bad.reason))

    print(f"{'Domain':18s}{'Nominal':>10s}{'Adversarial':>14s}  {'Guard Reason'}")
    for name, nom, adv, reason in rows:
        print(f"{name:18s}{nom:>10s}{adv:>14s}  {reason}")


if __name__ == "__main__":
    main()
