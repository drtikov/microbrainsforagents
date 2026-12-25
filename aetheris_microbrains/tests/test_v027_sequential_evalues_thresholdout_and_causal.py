"""v0.27 Sequential Anytime e-Processes, Thresholdout, TOST Power & Pearlian Causal DAG tests."""

from __future__ import annotations

from decimal import Decimal
import json

from aetheris_microbrains.cli import main as cli_main
from aetheris_microbrains.core.causal_discovery_verifier import (
    CausalDAG,
    CausalIdentificationVerifier,
)
from aetheris_microbrains.core.sequential_science_stats import (
    EValueMartingaleLedger,
    EquivalenceAndPowerGate,
    ThresholdoutHoldoutVault,
)


def test_anytime_evalue_martingale_ebh_eholm_and_calibrators():
    ledger = EValueMartingaleLedger(alpha_total="0.05")
    # Ville threshold at alpha=0.05 is 20.0
    s1 = ledger.update_and_test("h_cat", "4.5")
    assert s1["significant"] is False
    s2 = ledger.update_and_test("h_cat", "5.0")  # wealth = 22.5 >= 20.0
    assert s2["significant"] is True
    assert Decimal(s2["e_wealth"]) == Decimal("22.5")

    # Sub-Gaussian & Binomial likelihood ratios under null signal stay bounded near 1
    ef_sub = EValueMartingaleLedger.compute_subgaussian_e_factor(
        "1.5", null_mean="0.0", sigma="1.0", betting_lambda="1.0"
    )
    assert ef_sub > Decimal("2.5")
    ef_bin = EValueMartingaleLedger.compute_binomial_e_factor(
        9, 10, null_p="0.5", alt_p="0.8"
    )
    assert ef_bin > Decimal("10")

    # Vovk-Wang p-to-e calibrator: at p=0.0001, kappa=0.5 -> 0.5 / 0.01 = 50 >= 20
    cal_e = EValueMartingaleLedger.calibrate_p_to_e("0.0001", kappa="0.5")
    assert cal_e == Decimal("50.0")

    # e-BH and e-Holm under arbitrary dependence (m=3, alpha=0.05)
    # Thresholds for e-BH: rank 1 >= 60, rank 2 >= 30, rank 3 >= 20
    ebh = EValueMartingaleLedger.evaluate_ebh_batch(
        {"h1": "40", "h2": "35", "h3": "5"},
        alpha_total="0.05",
    )
    # rank 1 (40 < 60), rank 2 (2 * 35 * 0.05 = 3.5 >= 3!) -> k_star = 2 rejects both h1 and h2!
    assert ebh["rejected_hypotheses"] == ["h1", "h2"]
    assert ebh["retained_hypotheses"] == ["h3"]

    eholm = EValueMartingaleLedger.evaluate_eholm_batch(
        {"h1": "65", "h2": "45", "h3": "10"},
        alpha_total="0.05",
    )
    assert eholm["rejected_hypotheses"] == ["h1", "h2"]
    assert eholm["retained_hypotheses"] == ["h3"]


def test_thresholdout_reusable_holdout_and_tost_power_gates():
    vault = ThresholdoutHoldoutVault(max_budget=5, gap_breach_cost=3, default_tolerance="0.02")

    # Within tolerance band: suppresses raw holdout scalar (0.114), reports val_metric (0.100)
    r1 = vault.evaluate_holdout(
        split_id="holdout_v1",
        model_config_digest="model_sha_1",
        val_metric="0.100",
        holdout_metric="0.114",
        direction="lower",
    )
    assert r1["ok"] is True
    assert r1["status"] == "WITHIN_BAND"
    assert r1["reported_metric"] == "0.100"
    assert r1["raw_holdout_suppressed"] is True
    assert vault.budget_used == 1

    # Out-of-band overfitting degradation (lower is better, holdout=0.250 >> val=0.100)
    r2 = vault.evaluate_holdout(
        split_id="holdout_v1",
        model_config_digest="model_sha_1",
        val_metric="0.100",
        holdout_metric="0.250",
        direction="lower",
    )
    assert r2["ok"] is False
    assert r2["status"] == "GENERALIZATION_GAP_EXCEEDED"
    assert vault.budget_used == 4

    # Adaptive model mutation on same holdout split latches contamination
    r3 = vault.evaluate_holdout(
        split_id="holdout_v1",
        model_config_digest="model_sha_2_mutated",
        val_metric="0.095",
        holdout_metric="0.096",
    )
    assert r3["ok"] is False
    assert vault.contaminated is True

    # TOST equivalence & sample power
    assert EquivalenceAndPowerGate.verify_tost_equivalence(
        ci_low="-0.03", ci_high="0.04", equivalence_margin="0.05"
    )["ok"] is True
    assert EquivalenceAndPowerGate.verify_tost_equivalence(
        ci_low="-0.08", ci_high="0.04", equivalence_margin="0.05"
    )["ok"] is False

    pw_bad = EquivalenceAndPowerGate.verify_minimum_sample_power(
        n_per_arm=5, sigma="1.0", mde="0.5"
    )
    assert pw_bad["ok"] is False
    assert pw_bad["required_n_per_arm"] >= 62
    assert EquivalenceAndPowerGate.verify_minimum_sample_power(
        n_per_arm=70, sigma="1.0", mde="0.5"
    )["ok"] is True


def test_pearlian_causal_dag_backdoor_frontdoor_collider_and_minimal_do(capsys):
    # 1. Classic confounder Z -> X, Z -> Y, X -> Y
    conf_dag = CausalDAG(
        nodes=("Z", "X", "Y"),
        directed_edges=(("Z", "X"), ("Z", "Y"), ("X", "Y")),
    )
    assert CausalIdentificationVerifier.verify_causal_claim(
        conf_dag, treatment="X", outcome="Y", adjustment_set=()
    )["ok"] is False
    assert CausalIdentificationVerifier.verify_causal_claim(
        conf_dag, treatment="X", outcome="Y", adjustment_set=("Z",)
    )["ok"] is True

    # 2. M-bias collider: U1 -> X, U1 -> C, U2 -> C, U2 -> Y, X -> Y
    # Empty adjustment is VALID; conditioning on collider C OPENS spurious path!
    m_dag = CausalDAG(
        nodes=("X", "Y", "C"),
        unobserved_nodes=("U1", "U2"),
        directed_edges=(("U1", "X"), ("U1", "C"), ("U2", "C"), ("U2", "Y"), ("X", "Y")),
    )
    assert CausalIdentificationVerifier.verify_causal_claim(
        m_dag, treatment="X", outcome="Y", adjustment_set=()
    )["ok"] is True
    m_bad = CausalIdentificationVerifier.verify_causal_claim(
        m_dag, treatment="X", outcome="Y", adjustment_set=("C",)
    )
    assert m_bad["ok"] is False
    assert "collider_bias" in m_bad["reason"]

    # 3. Post-treatment mediator conditioning forbidden in Backdoor
    med_dag = CausalDAG(
        nodes=("X", "M", "Y"),
        directed_edges=(("X", "M"), ("M", "Y")),
    )
    post_bad = CausalIdentificationVerifier.verify_backdoor(
        med_dag, treatment="X", outcome="Y", adjustment_set=("M",)
    )
    assert post_bad["ok"] is False
    assert "post_treatment" in post_bad["reason"]

    # 4. Pearl's Smoking (X) -> Tar (M) -> Cancer (Y) with unobserved Genotype (X <-> Y)
    # Backdoor fails (unobserved confounder), Frontdoor via M SUCCEEDS!
    front_dag = CausalDAG(
        nodes=("X", "M", "Y"),
        directed_edges=(("X", "M"), ("M", "Y")),
        bidirected_edges=(("X", "Y"),),
    )
    assert CausalIdentificationVerifier.verify_backdoor(
        front_dag, treatment="X", outcome="Y", adjustment_set=()
    )["ok"] is False
    fd_ok = CausalIdentificationVerifier.verify_causal_claim(
        front_dag, treatment="X", outcome="Y", mediator_set=("M",)
    )
    assert fd_ok["ok"] is True
    assert fd_ok["criterion"] == "frontdoor"

    # 5. Minimal-cost interventional do(X) solver across Markov-equivalent X -> Y vs Y -> X
    g_xy = CausalDAG(nodes=("X", "Y"), directed_edges=(("X", "Y"),))
    g_yx = CausalDAG(nodes=("X", "Y"), directed_edges=(("Y", "X"),))
    do_sel = CausalIdentificationVerifier.select_minimal_do_interventions(
        candidate_dags=(g_xy, g_yx),
        target_cause="X",
        target_effect="Y",
        intervention_costs={"X": "25.0", "Y": "150.0"},
    )
    assert do_sel["ok"] is True
    assert do_sel["recommended_do_variable"] == "X"

    # CLI sci-audit causal
    rc = cli_main(
        [
            "sci-audit",
            "causal",
            "--dag",
            '{"nodes":["Z","X","Y"],"directed_edges":[["Z","X"],["Z","Y"],["X","Y"]]}',
            "--treatment",
            "X",
            "--outcome",
            "Y",
            "--adjust",
            "Z",
            "--json",
        ]
    )
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
