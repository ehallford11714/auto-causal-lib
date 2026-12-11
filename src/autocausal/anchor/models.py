"""Typed, privacy-safe contracts for Anchor Deep Research -> Feature Design -> Partition Studies -> IV."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Optional

from autocausal.research.models import (
    ResearchHandoff,
    ResearchReport,
    _json,
    utc_now,
)


FeatureKind = Literal[
    "existing_selected",
    "interaction",
    "ratio",
    "nonlinear_square",
    "log1p_abs",
    "anchor_centered",
    "anchor_deviation",
    "regime_indicator",
    "proxy_composite",
]

FeatureRole = Literal[
    "confounder",
    "effect_modifier",
    "anchor",
    "instrument_candidate",
    "control",
    "stratifier",
]

PreIVReadiness = Literal["ready", "caution", "blocked"]


ANCHOR_EPISTEMIC_CAVEATS: tuple[str, ...] = (
    "Anchor deep research supplies domain literature context for feature and partition "
    "design; it does not prove causal identification or upgrade evidence grades.",
    "Pre-IV feature design uses strictly pre-treatment covariates and anchors to avoid "
    "outcome/post-treatment leakage and never fabricates synthetic instruments.",
    "Partition studies check sample support, covariate balance, first-stage strength, "
    "sign consistency (monotonicity), and cross-partition stability; instrument "
    "exclusion and independence still require substantive domain justification.",
)


@dataclass
class AnchorSpec:
    """Privacy-safe specification of roles, anchors, and domain context prior to IV."""

    treatment: Optional[str] = None
    outcome: Optional[str] = None
    instruments: list[str] = field(default_factory=list)
    anchors: list[str] = field(default_factory=list)
    confounders: list[str] = field(default_factory=list)
    domain: str = "general"
    question: str = ""
    context: dict[str, Any] = field(default_factory=dict)
    candidate_columns: list[str] = field(default_factory=list)
    schema: str = "AutoCausalAnchorSpec.v1"

    def __post_init__(self) -> None:
        self.treatment = str(self.treatment) if self.treatment else None
        self.outcome = str(self.outcome) if self.outcome else None
        self.instruments = list(dict.fromkeys(str(c) for c in self.instruments if c))
        self.anchors = list(dict.fromkeys(str(c) for c in self.anchors if c))
        self.confounders = list(dict.fromkeys(str(c) for c in self.confounders if c))
        self.domain = str(self.domain or "general")
        self.question = str(self.question or "").strip()
        self.context = dict(self.context or {})
        self.candidate_columns = list(
            dict.fromkeys(str(c) for c in self.candidate_columns if c)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "treatment": self.treatment,
            "outcome": self.outcome,
            "instruments": list(self.instruments),
            "anchors": list(self.anchors),
            "confounders": list(self.confounders),
            "domain": self.domain,
            "question": self.question,
            "context": _json(self.context),
            "candidate_columns": list(self.candidate_columns),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AnchorSpec":
        payload = dict(value)
        payload.pop("schema", None)
        return cls(**payload)


@dataclass
class AnchorResearchArtifact:
    """Output of Stage 1: upstream Anchor Deep Research grounding features & partitions."""

    handoff: ResearchHandoff
    report: ResearchReport
    extracted_concepts: list[str] = field(default_factory=list)
    evidence_backed_roles: dict[str, list[str]] = field(default_factory=dict)
    domain_hypotheses: list[dict[str, Any]] = field(default_factory=list)
    recommended_feature_patterns: list[str] = field(default_factory=list)
    recommended_partition_axes: list[str] = field(default_factory=list)
    exclusion_risk_signals: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=lambda: [ANCHOR_EPISTEMIC_CAVEATS[0]])
    created_at: str = field(default_factory=utc_now)
    schema: str = "AutoCausalAnchorResearchArtifact.v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "handoff": self.handoff.to_dict(),
            "report": self.report.to_dict(),
            "extracted_concepts": list(self.extracted_concepts),
            "evidence_backed_roles": {
                str(k): list(v) for k, v in self.evidence_backed_roles.items()
            },
            "domain_hypotheses": _json(self.domain_hypotheses),
            "recommended_feature_patterns": list(self.recommended_feature_patterns),
            "recommended_partition_axes": list(self.recommended_partition_axes),
            "exclusion_risk_signals": list(self.exclusion_risk_signals),
            "caveats": list(self.caveats),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AnchorResearchArtifact":
        payload = dict(value)
        payload.pop("schema", None)
        handoff = payload["handoff"]
        if isinstance(handoff, Mapping):
            payload["handoff"] = ResearchHandoff.from_dict(handoff)
        report = payload["report"]
        if isinstance(report, Mapping):
            payload["report"] = ResearchReport.from_dict(report)
        return cls(**payload)


@dataclass
class DesignedFeatureSpec:
    """Specification and provenance for one pre-IV designed or selected feature."""

    name: str
    kind: FeatureKind
    source_columns: list[str]
    proposed_role: FeatureRole
    relevance_score: float
    literature_score: float = 0.0
    empirical_score: float = 0.0
    literature_support: list[str] = field(default_factory=list)
    rationale: str = ""
    leakage_checked: bool = True
    materialized: bool = False
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.relevance_score = round(
            min(1.0, max(0.0, float(self.relevance_score))), 4
        )
        self.literature_score = round(
            min(1.0, max(0.0, float(self.literature_score))), 4
        )
        self.empirical_score = round(
            min(1.0, max(0.0, float(self.empirical_score))), 4
        )
        self.source_columns = list(dict.fromkeys(str(c) for c in self.source_columns))
        self.literature_support = list(
            dict.fromkeys(str(s) for s in self.literature_support if s)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "source_columns": list(self.source_columns),
            "proposed_role": self.proposed_role,
            "relevance_score": self.relevance_score,
            "literature_score": self.literature_score,
            "empirical_score": self.empirical_score,
            "literature_support": list(self.literature_support),
            "rationale": self.rationale,
            "leakage_checked": bool(self.leakage_checked),
            "materialized": bool(self.materialized),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DesignedFeatureSpec":
        return cls(**dict(value))


@dataclass
class FeatureDesignReport:
    """Output of Stage 2: relevance-guided pre-IV feature design."""

    designed_features: list[DesignedFeatureSpec] = field(default_factory=list)
    selected_controls: list[str] = field(default_factory=list)
    selected_anchors: list[str] = field(default_factory=list)
    selected_instruments: list[str] = field(default_factory=list)
    selected_modifiers: list[str] = field(default_factory=list)
    materialized_columns: list[str] = field(default_factory=list)
    rejected_features: list[dict[str, Any]] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    schema: str = "AutoCausalAnchorFeatureDesign.v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "designed_features": [f.to_dict() for f in self.designed_features],
            "selected_controls": list(self.selected_controls),
            "selected_anchors": list(self.selected_anchors),
            "selected_instruments": list(self.selected_instruments),
            "selected_modifiers": list(self.selected_modifiers),
            "materialized_columns": list(self.materialized_columns),
            "rejected_features": _json(self.rejected_features),
            "provenance": _json(self.provenance),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "FeatureDesignReport":
        payload = dict(value)
        payload.pop("schema", None)
        payload["designed_features"] = [
            f if isinstance(f, DesignedFeatureSpec) else DesignedFeatureSpec.from_dict(f)
            for f in (payload.get("designed_features") or [])
        ]
        return cls(**payload)


@dataclass
class PartitionMetrics:
    """Aggregate pre-IV diagnostics for a single partition stratum (no raw rows)."""

    partition_column: str
    partition_label: str
    strategy: str
    n: int
    share: float
    treatment_mean: Optional[float] = None
    treatment_std: Optional[float] = None
    outcome_mean: Optional[float] = None
    outcome_std: Optional[float] = None
    first_stage_f: Optional[float] = None
    first_stage_coef: Optional[float] = None
    first_stage_r2: Optional[float] = None
    reduced_form_coef: Optional[float] = None
    reduced_form_se: Optional[float] = None
    wald_iv_estimate: Optional[float] = None
    wald_iv_se: Optional[float] = None
    naive_ols_coef: Optional[float] = None
    balance_smd_max: Optional[float] = None
    overlap_score: Optional[float] = None
    iv_viable: bool = False
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "partition_column": self.partition_column,
            "partition_label": self.partition_label,
            "strategy": self.strategy,
            "n": int(self.n),
            "share": round(float(self.share), 4),
            "treatment_mean": self.treatment_mean,
            "treatment_std": self.treatment_std,
            "outcome_mean": self.outcome_mean,
            "outcome_std": self.outcome_std,
            "first_stage_f": self.first_stage_f,
            "first_stage_coef": self.first_stage_coef,
            "first_stage_r2": self.first_stage_r2,
            "reduced_form_coef": self.reduced_form_coef,
            "reduced_form_se": self.reduced_form_se,
            "wald_iv_estimate": self.wald_iv_estimate,
            "wald_iv_se": self.wald_iv_se,
            "naive_ols_coef": self.naive_ols_coef,
            "balance_smd_max": self.balance_smd_max,
            "overlap_score": self.overlap_score,
            "iv_viable": bool(self.iv_viable),
            "flags": list(self.flags),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PartitionMetrics":
        return cls(**dict(value))


@dataclass
class PartitionSchemeSummary:
    """Cross-partition diagnostic summary for one candidate partitioning scheme."""

    scheme_id: str
    partition_column: str
    strategy: str
    n_partitions: int
    viable_partitions: int
    monotonicity_consistent: bool
    first_stage_f_min: Optional[float] = None
    first_stage_f_median: Optional[float] = None
    heterogeneity_q: Optional[float] = None
    heterogeneity_i2: Optional[float] = None
    anchor_invariance_score: float = 0.0
    recommended_for_iv: bool = False
    partitions: list[PartitionMetrics] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scheme_id": self.scheme_id,
            "partition_column": self.partition_column,
            "strategy": self.strategy,
            "n_partitions": int(self.n_partitions),
            "viable_partitions": int(self.viable_partitions),
            "monotonicity_consistent": bool(self.monotonicity_consistent),
            "first_stage_f_min": self.first_stage_f_min,
            "first_stage_f_median": self.first_stage_f_median,
            "heterogeneity_q": self.heterogeneity_q,
            "heterogeneity_i2": self.heterogeneity_i2,
            "anchor_invariance_score": round(float(self.anchor_invariance_score), 4),
            "recommended_for_iv": bool(self.recommended_for_iv),
            "partitions": [p.to_dict() for p in self.partitions],
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PartitionSchemeSummary":
        payload = dict(value)
        payload["partitions"] = [
            p if isinstance(p, PartitionMetrics) else PartitionMetrics.from_dict(p)
            for p in (payload.get("partitions") or [])
        ]
        return cls(**payload)


@dataclass
class PartitionStudyReport:
    """Output of Stage 3: pre-IV partition studies, invariance checks, and gates."""

    treatment: Optional[str]
    outcome: Optional[str]
    instruments: list[str] = field(default_factory=list)
    controls: list[str] = field(default_factory=list)
    schemes: list[PartitionSchemeSummary] = field(default_factory=list)
    recommended_scheme: Optional[str] = None
    viable_partition_filters: list[dict[str, Any]] = field(default_factory=list)
    recommended_iv_controls: list[str] = field(default_factory=list)
    pre_iv_readiness: PreIVReadiness = "blocked"
    gates: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    schema: str = "AutoCausalPartitionStudy.v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "treatment": self.treatment,
            "outcome": self.outcome,
            "instruments": list(self.instruments),
            "controls": list(self.controls),
            "schemes": [s.to_dict() for s in self.schemes],
            "recommended_scheme": self.recommended_scheme,
            "viable_partition_filters": _json(self.viable_partition_filters),
            "recommended_iv_controls": list(self.recommended_iv_controls),
            "pre_iv_readiness": self.pre_iv_readiness,
            "gates": _json(self.gates),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PartitionStudyReport":
        payload = dict(value)
        payload.pop("schema", None)
        payload["schemes"] = [
            s
            if isinstance(s, PartitionSchemeSummary)
            else PartitionSchemeSummary.from_dict(s)
            for s in (payload.get("schemes") or [])
        ]
        return cls(**payload)


@dataclass
class AnchorPreIVReport:
    """End-to-end Anchor Deep Research -> Feature Design -> Partition Studies -> IV report."""

    run_id: str
    mode: str
    spec: AnchorSpec
    anchor_research: AnchorResearchArtifact
    feature_design: FeatureDesignReport
    partition_study: PartitionStudyReport
    iv_handoff: dict[str, Any] = field(default_factory=dict)
    iv_discovery: Optional[dict[str, Any]] = None
    iv_estimates: list[dict[str, Any]] = field(default_factory=list)
    caveats: list[str] = field(default_factory=lambda: list(ANCHOR_EPISTEMIC_CAVEATS))
    created_at: str = field(default_factory=utc_now)
    schema: str = "AutoCausalAnchorPreIVReport.v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "run_id": self.run_id,
            "mode": self.mode,
            "spec": self.spec.to_dict(),
            "anchor_research": self.anchor_research.to_dict(),
            "feature_design": self.feature_design.to_dict(),
            "partition_study": self.partition_study.to_dict(),
            "iv_handoff": _json(self.iv_handoff),
            "iv_discovery": _json(self.iv_discovery),
            "iv_estimates": _json(self.iv_estimates),
            "caveats": list(self.caveats),
            "created_at": self.created_at,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, default=str)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "AnchorPreIVReport":
        payload = dict(value)
        payload.pop("schema", None)
        if isinstance(payload.get("spec"), Mapping):
            payload["spec"] = AnchorSpec.from_dict(payload["spec"])
        if isinstance(payload.get("anchor_research"), Mapping):
            payload["anchor_research"] = AnchorResearchArtifact.from_dict(
                payload["anchor_research"]
            )
        if isinstance(payload.get("feature_design"), Mapping):
            payload["feature_design"] = FeatureDesignReport.from_dict(
                payload["feature_design"]
            )
        if isinstance(payload.get("partition_study"), Mapping):
            payload["partition_study"] = PartitionStudyReport.from_dict(
                payload["partition_study"]
            )
        return cls(**payload)

    @classmethod
    def from_json(cls, text: str) -> "AnchorPreIVReport":
        raw = json.loads(text)
        if not isinstance(raw, dict):
            raise TypeError("AnchorPreIVReport JSON must contain an object")
        return cls.from_dict(raw)

    def to_markdown(self) -> str:
        lines: list[str] = [
            f"# AutoCausal Anchor Pre-IV Report (`{self.run_id}`)",
            "",
            f"- **Mode:** `{self.mode}`",
            f"- **Domain:** `{self.spec.domain}`",
            f"- **Treatment (D):** `{self.spec.treatment or 'unspecified'}`",
            f"- **Outcome (Y):** `{self.spec.outcome or 'unspecified'}`",
            f"- **Observed Instruments (Z):** `{', '.join(self.spec.instruments) or 'none'}`",
            f"- **Anchors (A):** `{', '.join(self.spec.anchors) or 'none'}`",
            f"- **Pre-IV Readiness:** `{self.partition_study.pre_iv_readiness}`",
            "",
            "## 1. Anchor Deep Research",
            "",
            f"- **Intensity:** `{self.anchor_research.report.selected_intensity.value}` "
            f"(recommended: `{self.anchor_research.report.recommended_intensity.value}`)",
            f"- **Sources retrieved:** {len(self.anchor_research.report.sources)}",
            f"- **Claims verified:** {len(self.anchor_research.report.claims)}",
            f"- **Extracted concepts:** {', '.join(self.anchor_research.extracted_concepts[:12]) or 'none'}",
            f"- **Recommended feature patterns:** {', '.join(self.anchor_research.recommended_feature_patterns) or 'none'}",
            f"- **Recommended partition axes:** {', '.join(self.anchor_research.recommended_partition_axes) or 'none'}",
        ]
        if self.anchor_research.exclusion_risk_signals:
            lines.append("")
            lines.append("### Exclusion-Restriction & Confounding Signals")
            for sig in self.anchor_research.exclusion_risk_signals:
                lines.append(f"- {sig}")

        lines.extend(
            [
                "",
                "## 2. Relevant Feature Design",
                "",
                f"- **Selected controls:** `{', '.join(self.feature_design.selected_controls) or 'none'}`",
                f"- **Selected anchors:** `{', '.join(self.feature_design.selected_anchors) or 'none'}`",
                f"- **Materialized engineered columns:** `{', '.join(self.feature_design.materialized_columns) or 'none'}`",
                "",
            ]
        )
        if self.feature_design.designed_features:
            lines.append("| Feature | Kind | Role | Relevance | Literature | Materialized |")
            lines.append("|---------|------|------|-----------|------------|--------------|")
            for feat in self.feature_design.designed_features[:15]:
                lines.append(
                    f"| `{feat.name}` | `{feat.kind}` | `{feat.proposed_role}` | "
                    f"{feat.relevance_score:.3f} | {feat.literature_score:.3f} | "
                    f"{'yes' if feat.materialized else 'no'} |"
                )
            lines.append("")

        lines.extend(
            [
                "## 3. Partition Studies Prior to IV",
                "",
                f"- **Recommended scheme:** `{self.partition_study.recommended_scheme or 'none'}`",
                f"- **Recommended IV controls:** `{', '.join(self.partition_study.recommended_iv_controls) or 'none'}`",
                "",
            ]
        )
        if self.partition_study.schemes:
            lines.append(
                "| Scheme | Column | Strategy | Viable/Total | Monotonic | Min F | I² | Invariance |"
            )
            lines.append(
                "|--------|--------|----------|--------------|-----------|-------|----|------------|"
            )
            for s in self.partition_study.schemes:
                fmin = f"{s.first_stage_f_min:.2f}" if s.first_stage_f_min is not None else "n/a"
                i2 = f"{s.heterogeneity_i2:.2f}" if s.heterogeneity_i2 is not None else "n/a"
                lines.append(
                    f"| `{s.scheme_id}` | `{s.partition_column}` | `{s.strategy}` | "
                    f"{s.viable_partitions}/{s.n_partitions} | "
                    f"{'yes' if s.monotonicity_consistent else 'NO'} | {fmin} | {i2} | "
                    f"{s.anchor_invariance_score:.3f} |"
                )
            lines.append("")

        if self.partition_study.gates:
            lines.append("### Pre-IV Gates")
            for g in self.partition_study.gates:
                lines.append(
                    f"- `{g.get('id')}` [{g.get('status')}]: {g.get('detail')}"
                )
            lines.append("")

        lines.append("## 4. AutoCausal IV Work & Handoff")
        lines.append("")
        if self.iv_estimates:
            lines.append("| Scope | Effect | SE | First-Stage F | n |")
            lines.append("|-------|--------|----|---------------|---|")
            for est in self.iv_estimates:
                eff = est.get("estimate", est.get("effect"))
                se = est.get("standard_error", est.get("std_error"))
                fsf = (est.get("diagnostics") or {}).get("first_stage_f")
                eff_s = f"{float(eff):.4f}" if eff is not None else "n/a"
                se_s = f"{float(se):.4f}" if se is not None else "n/a"
                fsf_s = f"{float(fsf):.2f}" if fsf is not None else "n/a"
                lines.append(
                    f"| `{est.get('scope', 'pooled')}` | {eff_s} | {se_s} | {fsf_s} | {est.get('n', 'n/a')} |"
                )
            lines.append("")
        else:
            lines.append(
                "- IV estimation not executed (or blocked by pre-IV readiness gate); "
                "see `iv_handoff` for structured `CausalIVRequest.v1` specification."
            )
            lines.append("")

        lines.append("## Epistemic Caveats")
        lines.append("")
        for c in self.caveats:
            lines.append(f"- {c}")
        lines.append("")
        return "\n".join(lines)

    def report(self, *, as_markdown: bool = True) -> str:
        return self.to_markdown() if as_markdown else self.to_json()

    def write(self, path: str | Path, *, fmt: Optional[str] = None) -> Path:
        target = Path(path)
        resolved = (fmt or target.suffix.lstrip(".") or "markdown").lower()
        content = self.to_json() if resolved == "json" else self.to_markdown()
        target.write_text(content, encoding="utf-8")
        return target


__all__ = [
    "ANCHOR_EPISTEMIC_CAVEATS",
    "AnchorPreIVReport",
    "AnchorResearchArtifact",
    "AnchorSpec",
    "DesignedFeatureSpec",
    "FeatureDesignReport",
    "FeatureKind",
    "FeatureRole",
    "PartitionMetrics",
    "PartitionSchemeSummary",
    "PartitionStudyReport",
    "PreIVReadiness",
]
