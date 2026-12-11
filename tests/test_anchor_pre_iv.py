"""Tests for Anchor Deep Research -> Relevant Feature Design -> Partition Studies -> AutoCausal IV."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autocausal import (
    AnchorPreIVPipeline,
    AnchorPreIVReport,
    AutoCausal,
    EvidenceGateError,
    build_anchor_handoff,
    design_relevant_features,
    infer_anchor_spec,
    library_help,
    run_anchor_pre_iv,
    run_anchor_research,
    run_partition_study,
)
from autocausal.mcp.registry import build_default_registry
from autocausal.research import (
    LocalDocumentProvider,
    ResearchApprovalRequired,
    ResearchPolicy,
    SourceRecord,
)


def _anchor_iv_frame(
    n: int = 360,
    *,
    seed: int = 7,
    true_beta: float = 2.0,
    heterogeneous: bool = False,
    flip_monotonicity: bool = False,
    weak_z: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    regions = rng.choice(["north", "south", "east"], size=n, p=[0.35, 0.35, 0.30])
    age = rng.normal(45.0, 10.0, size=n)
    baseline_risk = np.abs(rng.normal(2.5, 1.0, size=n)) + 0.5
    income = np.exp(rng.normal(3.5, 0.6, size=n))  # positively skewed
    unobserved_u = rng.normal(0.0, 1.0, size=n)

    # Observed exogenous instrument Z
    lottery_z = rng.normal(0.0, 1.0, size=n)

    # First stage: Z -> D (optionally weak or sign-reversing across regions)
    if weak_z:
        pi_z = np.full(n, 0.02)
    elif flip_monotonicity:
        pi_z = np.where(regions == "south", -1.1, 1.1)
    else:
        pi_z = np.where(regions == "north", 1.2, np.where(regions == "south", 0.95, 1.05))

    region_shift = np.where(regions == "north", 0.4, np.where(regions == "south", -0.3, 0.1))
    treatment = (
        pi_z * lottery_z
        + 0.04 * age
        + 0.35 * baseline_risk
        + region_shift
        + 0.8 * unobserved_u
        + rng.normal(0.0, 0.5, size=n)
    )

    if heterogeneous:
        beta_vec = np.where(regions == "north", 1.0, np.where(regions == "south", 3.5, 2.0))
    else:
        beta_vec = np.full(n, true_beta)

    outcome = (
        beta_vec * treatment
        + 0.06 * age
        + 0.5 * baseline_risk
        + 0.15 * np.log1p(income)
        + 1.2 * unobserved_u
        + rng.normal(0.0, 0.5, size=n)
    )

    return pd.DataFrame(
        {
            "region": regions,
            "age": age,
            "baseline_risk": baseline_risk,
            "income": income,
            "lottery_z": lottery_z,
            "treatment": treatment,
            "outcome": outcome,
        }
    )


def _anchor_sources() -> list[SourceRecord]:
    return [
        SourceRecord(
            provider="local",
            stable_id="anchor-lit-1",
            doi="10.1000/anchor.1",
            title="Instrumental variable analysis across regional cohorts and age subgroups",
            authors=["A. Researcher"],
            date="2024",
            abstract=(
                "In regional cohorts, lottery_z strongly shifts treatment compliance, "
                "while age and baseline_risk show nonlinear quadratic and interaction "
                "confounding with skewed income. Subgroup heterogeneity across region "
                "partitions should be tested for monotonicity before pooling 2SLS."
            ),
            availability="abstract",
            metadata={"population": "adults", "context": "regional", "study_id": "S1"},
        ),
        SourceRecord(
            provider="local",
            stable_id="anchor-lit-2",
            doi="10.1000/anchor.2",
            title="Anchor regression and exclusion restriction risks for lottery instruments",
            authors=["B. Econometrician"],
            date="2025",
            abstract=(
                "Decomposing baseline_risk into within-region deviation and region mean "
                "improves covariate balance. Investigators should also check potential "
                "exclusion restriction direct effect risks and ratio proxies across strata."
            ),
            availability="abstract",
            metadata={"population": "adults", "context": "regional", "study_id": "S2"},
        ),
    ]


def test_stage1_anchor_handoff_is_privacy_safe_and_generates_pre_iv_questions():
    df = _anchor_iv_frame(120)
    spec = infer_anchor_spec(
        df,
        treatment="treatment",
        outcome="outcome",
        instruments=["lottery_z"],
        anchors=["region"],
        domain="health_economics",
        question="Does treatment improve outcome across region cohorts with lottery_z?",
    )
    handoff = build_anchor_handoff(df, spec)
    payload = handoff.to_dict()
    assert payload["provenance"]["contains_raw_frame"] is False
    assert payload["provenance"]["stage"] == "pre_iv_anchor"
    kinds = {u["kind"] for u in handoff.uncertainty}
    assert "anchor_feature_design" in kinds
    assert "anchor_partition_study" in kinds
    assert "unverified_iv_assumptions" in kinds

    # High-impact domain requires explicit approval when high-severity uncertainty exists
    with pytest.raises(ResearchApprovalRequired):
        run_anchor_research(
            df,
            spec,
            intensity="standard",
            policy=ResearchPolicy(allowed_providers=("local",)),
            providers=[LocalDocumentProvider(_anchor_sources())],
            use_slm=False,
        )

    artifact = run_anchor_research(
        df,
        spec,
        intensity="standard",
        policy=ResearchPolicy(allowed_providers=("local",)),
        providers=[LocalDocumentProvider(_anchor_sources())],
        use_slm=False,
        approval_granted=True,
    )
    assert len(artifact.report.sources) == 2
    assert "interaction" in artifact.recommended_feature_patterns
    assert "nonlinear_square" in artifact.recommended_feature_patterns
    assert "region" in artifact.recommended_partition_axes
    assert any("exclusion restriction" in sig.lower() for sig in artifact.exclusion_risk_signals)
    # Literature never upgrades causal identification grade
    assert all(grade == "unverified" for grade in artifact.handoff.evidence_grades.values())


def test_stage2_feature_design_is_relevant_leakage_free_and_forbids_synthetic_iv():
    df = _anchor_iv_frame(240)
    df["auto_instrument_z"] = df["treatment"] * 0.8 + 0.1
    df["constant_col"] = 1.0
    df["user_id"] = [f"id_{i}" for i in range(len(df))]

    spec = infer_anchor_spec(
        df,
        treatment="treatment",
        outcome="outcome",
        instruments=["lottery_z"],
        anchors=["region"],
        domain="health_economics",
        question="Check age and baseline_risk nonlinear interactions across region.",
    )
    artifact = run_anchor_research(
        df,
        spec,
        policy=ResearchPolicy(allowed_providers=("local",)),
        providers=[LocalDocumentProvider(_anchor_sources())],
        use_slm=False,
        approval_granted=True,
    )
    designed_df, frep = design_relevant_features(
        df, spec, artifact, max_engineered_features=8
    )

    assert len(frep.materialized_columns) >= 3
    for col in frep.materialized_columns:
        assert col in designed_df.columns

    # Strictly zero outcome/treatment leakage in all designed feature specs
    for feat in frep.designed_features:
        assert "outcome" not in feat.source_columns
        assert "treatment" not in feat.source_columns
        assert "auto_instrument_z" not in feat.source_columns
        assert feat.leakage_checked is True

    rejected_names = {r["name"]: r["reason"] for r in frep.rejected_features}
    assert "auto_instrument_z" in rejected_names
    assert "synthetic_instrument" in rejected_names["auto_instrument_z"]
    assert "constant_col" in rejected_names
    assert "user_id" in rejected_names


def test_stage3_partition_study_ready_on_clean_iv_data():
    df = _anchor_iv_frame(360, true_beta=2.0)
    spec = infer_anchor_spec(
        df,
        treatment="treatment",
        outcome="outcome",
        instruments=["lottery_z"],
        anchors=["region"],
    )
    designed_df, frep = design_relevant_features(df, spec)
    prep = run_partition_study(
        designed_df,
        spec,
        feature_report=frep,
        min_partition_size=25,
        min_first_stage_f=10.0,
    )

    assert prep.pre_iv_readiness in ("ready", "caution")
    assert prep.schemes
    region_scheme = next(s for s in prep.schemes if s.partition_column == "region")
    assert region_scheme.n_partitions == 3
    assert region_scheme.viable_partitions == 3
    assert region_scheme.monotonicity_consistent is True
    assert region_scheme.first_stage_f_min is not None
    assert region_scheme.first_stage_f_min >= 10.0
    assert region_scheme.anchor_invariance_score >= 0.7
    assert all(p.wald_iv_estimate is not None for p in region_scheme.partitions)
    assert all(abs(p.wald_iv_estimate - 2.0) < 0.6 for p in region_scheme.partitions)
    # Compliance tree scheme should also be produced
    assert any(s.strategy == "recursive_tree" for s in prep.schemes)


def test_stage3_partition_study_detects_monotonicity_reversal():
    df = _anchor_iv_frame(360, flip_monotonicity=True)
    spec = infer_anchor_spec(
        df,
        treatment="treatment",
        outcome="outcome",
        instruments=["lottery_z"],
        anchors=["region"],
    )
    prep = run_partition_study(
        df,
        spec,
        partition_columns=["region"],
        min_partition_size=25,
        min_first_stage_f=10.0,
        include_tree_partitions=False,
    )
    region_scheme = next(s for s in prep.schemes if s.partition_column == "region")
    assert region_scheme.monotonicity_consistent is False
    assert any(
        "sign_reversal_monotonicity_risk" in p.flags for p in region_scheme.partitions
    )
    assert prep.pre_iv_readiness == "caution"
    mono_gate = next(g for g in prep.gates if g["id"] == "partition_monotonicity_sign")
    assert mono_gate["ok"] is False


def test_stage3_partition_study_detects_heterogeneity_across_regimes():
    df = _anchor_iv_frame(450, heterogeneous=True)
    spec = infer_anchor_spec(
        df,
        treatment="treatment",
        outcome="outcome",
        instruments=["lottery_z"],
        anchors=["region"],
    )
    prep = run_partition_study(
        df,
        spec,
        partition_columns=["region"],
        min_partition_size=30,
        min_first_stage_f=10.0,
        include_tree_partitions=False,
    )
    region_scheme = next(s for s in prep.schemes if s.partition_column == "region")
    assert region_scheme.heterogeneity_i2 is not None
    assert region_scheme.heterogeneity_i2 >= 0.50
    assert any("heterogeneity" in w.lower() for w in region_scheme.warnings)


def test_stage3_partition_study_blocks_weak_or_missing_or_synthetic_instrument():
    df_weak = _anchor_iv_frame(300, weak_z=True)
    spec_weak = infer_anchor_spec(
        df_weak,
        treatment="treatment",
        outcome="outcome",
        instruments=["lottery_z"],
        anchors=["region"],
    )
    prep_weak = run_partition_study(df_weak, spec_weak, min_first_stage_f=10.0)
    assert prep_weak.pre_iv_readiness == "blocked"

    # Synthetic instrument explicitly blocked
    df_syn = df_weak.rename(columns={"lottery_z": "auto_instrument_z"})
    spec_syn = infer_anchor_spec(
        df_syn,
        treatment="treatment",
        outcome="outcome",
        instruments=["auto_instrument_z"],
        anchors=["region"],
    )
    prep_syn = run_partition_study(df_syn, spec_syn)
    assert prep_syn.pre_iv_readiness == "blocked"
    obs_gate = next(g for g in prep_syn.gates if g["id"] == "observed_instrument_present")
    assert obs_gate["ok"] is False


def test_stage4_end_to_end_pipeline_recovers_iv_effect_and_serializes(tmp_path: Path):
    df = _anchor_iv_frame(420, true_beta=2.0)
    report = run_anchor_pre_iv(
        df,
        treatment="treatment",
        outcome="outcome",
        instruments=["lottery_z"],
        anchors=["region"],
        domain="marketing",
        question="Estimate causal effect of treatment on outcome using lottery_z across regions.",
        policy=ResearchPolicy(allowed_providers=("local",)),
        providers=[LocalDocumentProvider(_anchor_sources())],
        use_slm=False,
        run_iv=True,
        run_discovery=True,
        run_partition_iv=True,
    )

    assert report.partition_study.pre_iv_readiness in ("ready", "caution")
    assert report.feature_design.materialized_columns
    assert report.iv_discovery is not None
    assert any(e.get("type") == "iv_2sls" for e in (report.iv_discovery.get("edges") or []))
    assert report.iv_estimates

    pooled = next(e for e in report.iv_estimates if e.get("scope") == "pooled")
    assert abs(float(pooled["estimate"]) - 2.0) < 0.35
    # Also includes per-partition estimates for viable anchor categories
    assert len(report.iv_estimates) >= 2

    # Round-trip JSON + Markdown + file write
    raw_json = report.to_json()
    restored = AnchorPreIVReport.from_json(raw_json)
    assert restored.run_id == report.run_id
    assert restored.partition_study.pre_iv_readiness == report.partition_study.pre_iv_readiness
    assert len(restored.feature_design.designed_features) == len(
        report.feature_design.designed_features
    )
    md = report.to_markdown()
    assert "Anchor Deep Research" in md
    assert "Relevant Feature Design" in md
    assert "Partition Studies Prior to IV" in md
    out_md = report.write(tmp_path / "anchor_pre_iv.md")
    assert out_md.exists()


def test_autocausal_session_methods_and_production_fail_closed():
    df = _anchor_iv_frame(300, true_beta=2.0)
    ac = AutoCausal.from_dataframe(df)
    report = ac.anchor_pre_iv(
        treatment="treatment",
        outcome="outcome",
        instruments=["lottery_z"],
        anchors=["region"],
        domain="marketing",
        policy=ResearchPolicy(allowed_providers=("local",)),
        providers=[LocalDocumentProvider(_anchor_sources())],
        use_slm=False,
        apply_features=True,
        run_iv=True,
    )
    # Materialized features applied to session dataframe
    for col in report.feature_design.materialized_columns:
        assert col in ac.df.columns
    req = ac.to_causaliv_request()
    assert req["schema"] == "CausalIVRequest.v1"
    assert req["z"] == "lottery_z"
    assert req["pre_iv_readiness"] in ("ready", "caution")
    assert req["designed_features"]

    # Production mode fails closed when partition study readiness is blocked
    df_weak = _anchor_iv_frame(240, weak_z=True)
    ac_prod = AutoCausal.from_dataframe(df_weak, mode="production")
    with pytest.raises(EvidenceGateError):
        ac_prod.anchor_pre_iv(
            treatment="treatment",
            outcome="outcome",
            instruments=["lottery_z"],
            anchors=["region"],
            use_slm=False,
            run_iv=True,
        )


def test_mcp_anchor_tools_and_cli_and_help(tmp_path: Path):
    registry = build_default_registry()
    names = set(registry.list_names())
    for tool_name in (
        "autocausal_anchor_research",
        "autocausal_anchor_design_features",
        "autocausal_partition_study",
        "autocausal_anchor_pre_iv",
    ):
        assert tool_name in names

    df = _anchor_iv_frame(240)
    csv_path = tmp_path / "anchor_iv.csv"
    df.to_csv(csv_path, index=False)

    from autocausal.mcp.session import SessionStore

    store = SessionStore()
    load_res = registry.invoke(
        "autocausal_from_csv",
        {"session_id": "anchor-s1", "path": str(csv_path)},
        store=store,
    )
    assert load_res["ok"] is True

    res_stage1 = registry.invoke(
        "autocausal_anchor_research",
        {
            "session_id": "anchor-s1",
            "treatment": "treatment",
            "outcome": "outcome",
            "instruments": ["lottery_z"],
            "anchors": ["region"],
            "domain": "marketing",
            "sources": [s.to_dict() for s in _anchor_sources()],
            "use_slm": False,
        },
        store=store,
    )
    assert res_stage1["ok"] is True, res_stage1

    res_stage2 = registry.invoke(
        "autocausal_anchor_design_features",
        {
            "session_id": "anchor-s1",
            "treatment": "treatment",
            "outcome": "outcome",
            "instruments": ["lottery_z"],
            "anchors": ["region"],
            "apply": True,
        },
        store=store,
    )
    assert res_stage2["ok"] is True, res_stage2

    res_stage3 = registry.invoke(
        "autocausal_partition_study",
        {
            "session_id": "anchor-s1",
            "treatment": "treatment",
            "outcome": "outcome",
            "instruments": ["lottery_z"],
            "anchors": ["region"],
        },
        store=store,
    )
    assert res_stage3["ok"] is True, res_stage3

    pre_res = registry.invoke(
        "autocausal_anchor_pre_iv",
        {
            "session_id": "anchor-s1",
            "treatment": "treatment",
            "outcome": "outcome",
            "instruments": ["lottery_z"],
            "anchors": ["region"],
            "domain": "marketing",
            "sources": [s.to_dict() for s in _anchor_sources()],
            "use_slm": False,
            "run_iv": True,
        },
        store=store,
    )
    assert pre_res["ok"] is True, pre_res
    assert pre_res["pre_iv_readiness"] in ("ready", "caution")
    assert pre_res["report"]["schema"] == "AutoCausalAnchorPreIVReport.v1"

    # CLI test
    from autocausal.cli import main

    out_json = tmp_path / "cli_out.json"
    rc = main(
        [
            "anchor",
            "pre-iv",
            "--csv",
            str(csv_path),
            "--treatment",
            "treatment",
            "--outcome",
            "outcome",
            "--instruments",
            "lottery_z",
            "--anchors",
            "region",
            "--format",
            "json",
            "-o",
            str(out_json),
        ]
    )
    assert rc == 0
    cli_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_payload["schema"] == "AutoCausalAnchorPreIVReport.v1"

    # Help catalog includes anchor module
    help_text = library_help(module="anchor", format="markdown")
    assert "autocausal.anchor" in help_text
    assert "AnchorPreIVPipeline" in help_text or "run_anchor_pre_iv" in help_text
