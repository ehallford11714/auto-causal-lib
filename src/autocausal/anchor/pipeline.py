"""Stage 4: End-to-end Anchor Deep Research -> Feature Design -> Partition Studies -> AutoCausal IV."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from autocausal.anchor.features import design_relevant_features
from autocausal.anchor.models import (
    ANCHOR_EPISTEMIC_CAVEATS,
    AnchorPreIVReport,
    AnchorResearchArtifact,
    AnchorSpec,
    FeatureDesignReport,
    PartitionStudyReport,
)
from autocausal.anchor.partitions import run_partition_study
from autocausal.anchor.research_anchor import infer_anchor_spec, run_anchor_research
from autocausal.inference.native import iv_2sls
from autocausal.inference.types import CausalSpec
from autocausal.panel import iv_handoff_notes
from autocausal.production import EvidenceGateError, ProductionPolicy
from autocausal.research.models import ResearchPolicy, SearchIntensity, SourceRecord
from autocausal.research.suite import DeepResearchSuite


class AnchorPreIVPipeline:
    """Orchestrate Anchor Deep Research -> Relevant Feature Design -> Partition Studies -> IV."""

    def __init__(
        self,
        *,
        mode: str = "exploratory",
        policy: Optional[ResearchPolicy | Mapping[str, Any]] = None,
        production_policy: Optional[ProductionPolicy] = None,
        providers: Optional[Sequence[Any]] = None,
        local_records: Optional[Sequence[SourceRecord | Mapping[str, Any]]] = None,
        prior_sources: Optional[Sequence[SourceRecord | Mapping[str, Any]]] = None,
        use_slm: bool = False,
        suite: Optional[DeepResearchSuite] = None,
        random_state: int = 42,
    ) -> None:
        self.mode = str(mode or "exploratory").lower()
        self.policy = policy
        self.production_policy = production_policy
        self.providers = providers
        self.local_records = local_records
        self.prior_sources = prior_sources
        self.use_slm = bool(use_slm)
        self.suite = suite
        self.random_state = int(random_state)
        self.designed_frame: Optional[pd.DataFrame] = None

    def run(
        self,
        df: pd.DataFrame,
        *,
        spec: Optional[AnchorSpec] = None,
        treatment: Optional[str] = None,
        outcome: Optional[str] = None,
        instruments: Optional[Sequence[str] | str] = None,
        anchors: Optional[Sequence[str] | str] = None,
        confounders: Optional[Sequence[str]] = None,
        domain: str = "general",
        question: str = "",
        context: Optional[Mapping[str, Any]] = None,
        intensity: SearchIntensity | str = SearchIntensity.STANDARD,
        budget_overrides: Optional[Mapping[str, Any]] = None,
        approval_granted: Optional[bool] = None,
        max_engineered_features: int = 8,
        partition_columns: Optional[Sequence[str]] = None,
        min_partition_size: int = 25,
        max_partitions: int = 6,
        min_first_stage_f: float = 10.0,
        max_balance_smd: float = 0.25,
        include_tree_partitions: bool = True,
        run_iv: bool = True,
        run_discovery: bool = True,
        run_partition_iv: bool = True,
    ) -> AnchorPreIVReport:
        resolved_spec = spec or infer_anchor_spec(
            df,
            treatment=treatment,
            outcome=outcome,
            instruments=instruments,
            anchors=anchors,
            confounders=confounders,
            domain=domain,
            question=question,
            context=context,
        )

        # Stage 1: Anchor Deep Research
        anchor_artifact: AnchorResearchArtifact = run_anchor_research(
            df,
            resolved_spec,
            intensity=intensity,
            policy=self.policy,
            providers=self.providers,
            local_records=self.local_records,
            prior_sources=self.prior_sources,
            use_slm=self.use_slm,
            suite=self.suite,
            budget_overrides=budget_overrides,
            approval_granted=approval_granted,
            mode=self.mode,
        )

        # Stage 2: Relevant Feature Design (strictly pre-treatment / leakage-safe)
        designed_df, feature_report = design_relevant_features(
            df,
            resolved_spec,
            anchor_artifact,
            max_engineered_features=max_engineered_features,
            mode=self.mode,
            random_state=self.random_state,
        )
        self.designed_frame = designed_df

        # Stage 3: Partition Studies prior to AutoCausal IV work
        partition_report: PartitionStudyReport = run_partition_study(
            designed_df,
            resolved_spec,
            feature_report=feature_report,
            anchor_artifact=anchor_artifact,
            partition_columns=partition_columns,
            min_partition_size=min_partition_size,
            max_partitions=max_partitions,
            min_first_stage_f=min_first_stage_f,
            max_balance_smd=max_balance_smd,
            include_tree_partitions=include_tree_partitions,
            mode=self.mode,
            random_state=self.random_state,
        )

        # Stage 4: Pre-IV Handoff & AutoCausal IV Work
        primary_z = (
            partition_report.instruments[0] if partition_report.instruments else None
        )
        iv_controls = list(partition_report.recommended_iv_controls)

        causaliv_available = False
        try:
            from importlib.util import find_spec

            causaliv_available = find_spec("causaliv") is not None
        except Exception:
            causaliv_available = False

        iv_handoff: dict[str, Any] = {
            "schema": "CausalIVRequest.v1",
            "produced_by": "autocausal.anchor",
            "y": resolved_spec.outcome,
            "d": resolved_spec.treatment,
            "z": primary_z,
            "instruments": list(partition_report.instruments),
            "w": iv_controls,
            "anchors": list(resolved_spec.anchors),
            "n_rows": int(len(designed_df)),
            "columns": [str(c) for c in designed_df.columns],
            "designed_features": list(feature_report.materialized_columns),
            "pre_iv_readiness": partition_report.pre_iv_readiness,
            "recommended_partition_scheme": partition_report.recommended_scheme,
            "viable_partition_filters": list(partition_report.viable_partition_filters),
            "anchor_research_sources": len(anchor_artifact.report.sources),
            "exclusion_risk_signals": list(anchor_artifact.exclusion_risk_signals),
            "causaliv_available": causaliv_available,
            "notes": iv_handoff_notes(
                treatment=resolved_spec.treatment,
                outcome=resolved_spec.outcome,
                instrument=primary_z,
                confounders=iv_controls,
            ),
            "soft": True,
        }

        iv_discovery_dict: Optional[dict[str, Any]] = None
        iv_estimates: list[dict[str, Any]] = []
        caveats = list(ANCHOR_EPISTEMIC_CAVEATS)

        if run_iv:
            if partition_report.pre_iv_readiness == "blocked":
                if self.mode == "production":
                    raise EvidenceGateError(
                        "Pre-IV partition study readiness is 'blocked'; refusing IV "
                        "estimation in production mode.",
                        code="pre_iv_partition_study_blocked",
                        recommendations=[
                            "Provide a strong observed instrument (first-stage F >= threshold) "
                            "and verify partition support before running IV."
                        ],
                    )
                caveats.append(
                    "AutoCausal IV work was skipped because pre-IV partition study "
                    "readiness is 'blocked' (see partition_study.gates)."
                )
            elif (
                resolved_spec.treatment
                and resolved_spec.outcome
                and partition_report.instruments
            ):
                # 4a. AutoCausal IV discovery on the feature-enriched frame
                if run_discovery:
                    from autocausal.api import AutoCausal

                    ac = AutoCausal.from_dataframe(
                        designed_df,
                        source="anchor_pre_iv",
                        mode=self.mode if self.mode in ("exploratory", "review", "production") else "exploratory",  # type: ignore[arg-type]
                        policy=self.production_policy,
                        random_state=self.random_state,
                    )
                    ac.set_iv_roles(
                        treatment=resolved_spec.treatment,
                        outcome=resolved_spec.outcome,
                        instrument=partition_report.instruments,
                        confounder=iv_controls,
                    )
                    disc = ac.discover(
                        use_iv=True,
                        auto_instrument=False,
                        qc="off" if self.mode == "exploratory" else None,
                    )
                    iv_discovery_dict = disc.to_dict()
                    iv_handoff["edges"] = list(disc.edges[:20])

                # 4b. Pooled observed-instrument 2SLS using designed/recommended controls
                pooled_spec = CausalSpec(
                    treatment=resolved_spec.treatment,
                    outcome=resolved_spec.outcome,
                    instrument=list(partition_report.instruments),
                    confounders=list(iv_controls),
                    instrument_provenance="observed",
                )
                try:
                    pooled_est = iv_2sls(designed_df, pooled_spec, alpha=0.05)
                    pooled_est["scope"] = "pooled"
                    pooled_est["controls_used"] = list(iv_controls)
                    iv_estimates.append(pooled_est)
                except Exception as exc:
                    caveats.append(f"Pooled 2SLS estimation failed cleanly: {exc}")

                # 4c. Per-viable-partition 2SLS for the recommended discrete scheme
                if run_partition_iv and partition_report.schemes:
                    rec_scheme = next(
                        (
                            s
                            for s in partition_report.schemes
                            if s.scheme_id == partition_report.recommended_scheme
                            and s.strategy == "anchor_category"
                            and s.partition_column in designed_df.columns
                        ),
                        None,
                    )
                    if rec_scheme is None:
                        rec_scheme = next(
                            (
                                s
                                for s in partition_report.schemes
                                if s.strategy == "anchor_category"
                                and s.viable_partitions > 0
                                and s.partition_column in designed_df.columns
                            ),
                            None,
                        )
                    if (
                        rec_scheme is not None
                        and rec_scheme.partition_column in designed_df.columns
                    ):
                        pcol = rec_scheme.partition_column
                        for part in rec_scheme.partitions:
                            if not part.iv_viable:
                                continue
                            sub = designed_df.loc[
                                designed_df[pcol].astype(str) == str(part.partition_label)
                            ]
                            stratum_ctrls = [
                                c
                                for c in iv_controls
                                if c != pcol
                                and c in sub.columns
                                and float(
                                    pd.to_numeric(sub[c], errors="coerce").dropna().std(ddof=0)
                                    or 0.0
                                )
                                > 1e-10
                            ]
                            max_c = max(0, min(len(stratum_ctrls), (len(sub) // 8) - 2))
                            stratum_ctrls = stratum_ctrls[:max_c]
                            part_spec = CausalSpec(
                                treatment=resolved_spec.treatment,
                                outcome=resolved_spec.outcome,
                                instrument=list(partition_report.instruments),
                                confounders=stratum_ctrls,
                                instrument_provenance="observed",
                            )
                            try:
                                p_est = iv_2sls(sub, part_spec, alpha=0.05)
                                p_est["scope"] = f"{pcol}={part.partition_label}"
                                p_est["controls_used"] = stratum_ctrls
                                iv_estimates.append(p_est)
                            except Exception:
                                continue

        return AnchorPreIVReport(
            run_id=anchor_artifact.handoff.run_id,
            mode=self.mode,
            spec=resolved_spec,
            anchor_research=anchor_artifact,
            feature_design=feature_report,
            partition_study=partition_report,
            iv_handoff=iv_handoff,
            iv_discovery=iv_discovery_dict,
            iv_estimates=iv_estimates,
            caveats=caveats,
        )


def run_anchor_pre_iv(
    df: pd.DataFrame,
    *,
    spec: Optional[AnchorSpec] = None,
    treatment: Optional[str] = None,
    outcome: Optional[str] = None,
    instruments: Optional[Sequence[str] | str] = None,
    anchors: Optional[Sequence[str] | str] = None,
    confounders: Optional[Sequence[str]] = None,
    domain: str = "general",
    question: str = "",
    context: Optional[Mapping[str, Any]] = None,
    intensity: SearchIntensity | str = SearchIntensity.STANDARD,
    policy: Optional[ResearchPolicy | Mapping[str, Any]] = None,
    production_policy: Optional[ProductionPolicy] = None,
    providers: Optional[Sequence[Any]] = None,
    local_records: Optional[Sequence[SourceRecord | Mapping[str, Any]]] = None,
    prior_sources: Optional[Sequence[SourceRecord | Mapping[str, Any]]] = None,
    use_slm: bool = False,
    suite: Optional[DeepResearchSuite] = None,
    budget_overrides: Optional[Mapping[str, Any]] = None,
    approval_granted: Optional[bool] = None,
    max_engineered_features: int = 8,
    partition_columns: Optional[Sequence[str]] = None,
    min_partition_size: int = 25,
    max_partitions: int = 6,
    min_first_stage_f: float = 10.0,
    max_balance_smd: float = 0.25,
    include_tree_partitions: bool = True,
    run_iv: bool = True,
    run_discovery: bool = True,
    run_partition_iv: bool = True,
    mode: str = "exploratory",
    random_state: int = 42,
) -> AnchorPreIVReport:
    """Convenience runner for Anchor Deep Research -> Feature Design -> Partition Studies -> IV."""
    pipeline = AnchorPreIVPipeline(
        mode=mode,
        policy=policy,
        production_policy=production_policy,
        providers=providers,
        local_records=local_records,
        prior_sources=prior_sources,
        use_slm=use_slm,
        suite=suite,
        random_state=random_state,
    )
    return pipeline.run(
        df,
        spec=spec,
        treatment=treatment,
        outcome=outcome,
        instruments=instruments,
        anchors=anchors,
        confounders=confounders,
        domain=domain,
        question=question,
        context=context,
        intensity=intensity,
        budget_overrides=budget_overrides,
        approval_granted=approval_granted,
        max_engineered_features=max_engineered_features,
        partition_columns=partition_columns,
        min_partition_size=min_partition_size,
        max_partitions=max_partitions,
        min_first_stage_f=min_first_stage_f,
        max_balance_smd=max_balance_smd,
        include_tree_partitions=include_tree_partitions,
        run_iv=run_iv,
        run_discovery=run_discovery,
        run_partition_iv=run_partition_iv,
    )


__all__ = [
    "AnchorPreIVPipeline",
    "run_anchor_pre_iv",
]
