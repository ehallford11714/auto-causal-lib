"""Stage 1: Upstream Anchor Deep Research prior to feature design, partition studies, and IV."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from autocausal.anchor.models import (
    ANCHOR_EPISTEMIC_CAVEATS,
    AnchorResearchArtifact,
    AnchorSpec,
)
from autocausal.research.handoff import redact_context, safe_variable_label
from autocausal.research.models import (
    ResearchHandoff,
    ResearchPolicy,
    ResearchReport,
    SearchIntensity,
    SourceRecord,
)
from autocausal.research.suite import DeepResearchSuite
from autocausal.roles import ColumnRole, infer_column_roles


_TREATMENT_HINTS = (
    "treat",
    "treatment",
    "exposure",
    "dose",
    "policy",
    "intervention",
    "promo",
    "spend",
    "price",
    "campaign",
    "ad_spend",
    "exercise",
)
_OUTCOME_HINTS = (
    "outcome",
    "target",
    "revenue",
    "sales",
    "profit",
    "churn",
    "conversion",
    "recovery",
    "score",
    "response",
    "blood_pressure",
    "bp",
    "wage",
    "income",
    "yield",
    "y",
)
_INSTRUMENT_HINTS = (
    "instrument",
    "iv_",
    "lottery",
    "assignment",
    "encourage",
    "voucher",
    "random",
    "rand_",
    "draft",
    "weather",
    "distance",
    "supply_shock",
    "tariff",
    "z",
)
_ANCHOR_HINTS = (
    "anchor",
    "env",
    "environment",
    "regime",
    "cohort",
    "region",
    "site",
    "clinic",
    "market",
    "segment",
    "stratum",
    "strata",
    "group",
    "cluster",
    "wave",
    "period",
    "year",
    "country",
    "state",
    "city",
    "channel",
)

_FEATURE_PATTERN_CUES: dict[str, tuple[str, ...]] = {
    "interaction": (
        "interaction",
        "moderation",
        "moderator",
        "modifier",
        "synergy",
        "joint effect",
        "heterogeneous",
        "depends on",
    ),
    "nonlinear_square": (
        "nonlinear",
        "non-linear",
        "quadratic",
        "diminishing",
        "concave",
        "convex",
        "u-shaped",
        "threshold",
        "curvature",
    ),
    "log1p_abs": (
        "log",
        "skew",
        "elasticity",
        "multiplicative",
        "percentage",
        "heavy-tailed",
        "scale",
    ),
    "ratio": (
        "ratio",
        "per capita",
        "per-capita",
        "rate",
        "intensity",
        "normalized",
        "proportion",
        "density",
        "index",
    ),
    "anchor_centered": (
        "anchor",
        "fixed effect",
        "within",
        "between",
        "region",
        "cohort",
        "site",
        "environment",
        "cluster",
        "demeaned",
    ),
    "anchor_deviation": (
        "deviation",
        "shock",
        "shift",
        "within",
        "residual",
        "demeaned",
        "relative to",
    ),
    "regime_indicator": (
        "regime",
        "subgroup",
        "strata",
        "stratum",
        "quantile",
        "tertile",
        "quartile",
        "partition",
        "segment",
        "complier",
    ),
    "proxy_composite": (
        "proxy",
        "latent",
        "index",
        "composite",
        "principal component",
        "confounder",
        "socioeconomic",
        "baseline risk",
    ),
}

_PARTITION_CUES = (
    "subgroup",
    "heterogeneity",
    "heterogeneous",
    "partition",
    "strata",
    "stratum",
    "regime",
    "cohort",
    "region",
    "environment",
    "complier",
    "monotonicity",
    "effect modification",
    "segment",
    "cluster",
    "site",
)

_EXCLUSION_RISK_CUES = (
    "exclusion restriction",
    "direct effect",
    "pleiotropy",
    "invalid instrument",
    "weak instrument",
    "collider",
    "selection bias",
    "defier",
    "monotonicity violation",
    "endogenous",
    "confounded instrument",
)


def _tokens(text: str) -> list[str]:
    return [tok for tok in re.split(r"[^a-z0-9]+", str(text).lower()) if len(tok) > 1]


def _col_matches_hints(col: str, hints: Sequence[str]) -> bool:
    low = str(col).lower()
    toks = set(_tokens(low))
    for hint in hints:
        if len(hint) == 1:
            if low == hint or hint in toks:
                return True
        elif hint in low:
            return True
    return False


def _is_synthetic_col(col: str) -> bool:
    return str(col).lower().startswith("auto_instrument")


def infer_anchor_spec(
    df: pd.DataFrame,
    *,
    treatment: Optional[str] = None,
    outcome: Optional[str] = None,
    instruments: Optional[Sequence[str] | str] = None,
    anchors: Optional[Sequence[str] | str] = None,
    confounders: Optional[Sequence[str]] = None,
    domain: str = "general",
    question: str = "",
    context: Optional[Mapping[str, Any]] = None,
) -> AnchorSpec:
    """Infer a privacy-safe pre-IV AnchorSpec from schema/roles without synthetic IVs."""
    cols = [str(c) for c in df.columns]
    col_set = set(cols)
    roles = infer_column_roles(df)

    def _as_list(val: Optional[Sequence[str] | str]) -> list[str]:
        if val is None:
            return []
        if isinstance(val, str):
            return [val] if val in col_set else []
        return [str(v) for v in val if str(v) in col_set]

    inst_list = _as_list(instruments)
    anchor_list = _as_list(anchors)
    conf_list = _as_list(confounders)

    non_id_cols = [
        c
        for c in cols
        if roles.get(c) not in (ColumnRole.ID, ColumnRole.TEXT, ColumnRole.UNKNOWN)
        and int(df[c].nunique(dropna=True)) > 1
    ]
    numeric_cols = [
        c
        for c in non_id_cols
        if roles.get(c) in (ColumnRole.NUMERIC, ColumnRole.BOOLEAN)
    ]

    # Resolve observed instruments (never auto-create synthetic instruments here).
    if not inst_list:
        for c in non_id_cols:
            if _is_synthetic_col(c):
                continue
            if c in (treatment, outcome):
                continue
            if _col_matches_hints(c, _INSTRUMENT_HINTS):
                inst_list.append(c)

    # Resolve treatment.
    resolved_d = treatment if (treatment and treatment in col_set) else None
    if resolved_d is None:
        for c in numeric_cols:
            if c == outcome or c in inst_list or _is_synthetic_col(c):
                continue
            if _col_matches_hints(c, _TREATMENT_HINTS):
                resolved_d = c
                break
    if resolved_d is None:
        for c in numeric_cols:
            if c != outcome and c not in inst_list and not _is_synthetic_col(c):
                resolved_d = c
                break

    # Resolve outcome.
    resolved_y = outcome if (outcome and outcome in col_set) else None
    if resolved_y is None:
        for c in numeric_cols:
            if c == resolved_d or c in inst_list or _is_synthetic_col(c):
                continue
            if _col_matches_hints(c, _OUTCOME_HINTS):
                resolved_y = c
                break
    if resolved_y is None:
        for c in reversed(numeric_cols):
            if c != resolved_d and c not in inst_list and not _is_synthetic_col(c):
                resolved_y = c
                break

    reserved = {c for c in (resolved_d, resolved_y) if c} | set(inst_list)

    # Resolve anchors (environment / regime / categorical / low-cardinality discrete shift vars).
    if not anchor_list:
        for c in non_id_cols:
            if c in reserved or _is_synthetic_col(c):
                continue
            role = roles.get(c)
            nunique = int(df[c].nunique(dropna=True))
            if _col_matches_hints(c, _ANCHOR_HINTS) and 2 <= nunique <= 24:
                anchor_list.append(c)
            elif role == ColumnRole.CATEGORICAL and 2 <= nunique <= 12:
                anchor_list.append(c)
        # Fallback: if no categorical anchor exists, allow one discrete/boolean anchor if present
        if not anchor_list:
            for c in non_id_cols:
                if c in reserved or _is_synthetic_col(c):
                    continue
                nunique = int(df[c].nunique(dropna=True))
                if roles.get(c) == ColumnRole.BOOLEAN and nunique == 2:
                    anchor_list.append(c)
                    break

    # Resolve confounders (pre-treatment covariates excluding Y, D, Z).
    if not conf_list:
        for c in non_id_cols:
            if c in reserved or _is_synthetic_col(c):
                continue
            if roles.get(c) in (
                ColumnRole.NUMERIC,
                ColumnRole.BOOLEAN,
                ColumnRole.CATEGORICAL,
            ):
                conf_list.append(c)

    return AnchorSpec(
        treatment=resolved_d,
        outcome=resolved_y,
        instruments=inst_list,
        anchors=anchor_list,
        confounders=conf_list,
        domain=domain,
        question=question,
        context=dict(context or {}),
        candidate_columns=non_id_cols,
    )


def build_anchor_handoff(
    df: pd.DataFrame,
    spec: AnchorSpec,
    *,
    policy: Optional[ResearchPolicy] = None,
    mode: str = "exploratory",
    run_id: Optional[str] = None,
) -> ResearchHandoff:
    """Build a privacy-safe pre-IV ResearchHandoff from schema + AnchorSpec (zero raw rows)."""
    research_policy = policy or ResearchPolicy()
    redact_vars = research_policy.redact_variable_labels

    all_vars: list[str] = []
    for item in (
        [spec.treatment, spec.outcome]
        + list(spec.instruments)
        + list(spec.anchors)
        + list(spec.confounders)
        + list(spec.candidate_columns)
    ):
        if item and str(item) not in all_vars:
            all_vars.append(str(item))

    labels = {
        name: safe_variable_label(name, redact=redact_vars) for name in all_vars
    }

    d_label = labels.get(spec.treatment or "", "treatment")
    y_label = labels.get(spec.outcome or "", "outcome")
    z_labels = [labels[z] for z in spec.instruments if z in labels]
    a_labels = [labels[a] for a in spec.anchors if a in labels]
    w_labels = [labels[w] for w in spec.confounders if w in labels]

    findings: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    evidence_grades: dict[str, str] = {}
    uncertainty: list[dict[str, Any]] = []

    primary_id = "anchor:d_to_y"
    primary_edge: dict[str, Any] = {
        "finding_id": primary_id,
        "source": d_label,
        "target": y_label,
        "method": "anchor_prior",
        "evidence_grade": "unverified",
        "production_eligible": False,
    }
    if z_labels:
        primary_edge["instrument"] = z_labels[0]
    edges.append(primary_edge)
    evidence_grades[primary_id] = "unverified"
    findings.append(
        {
            "id": primary_id,
            "kind": "anchor_hypothesis",
            "summary": f"Pre-IV anchor hypothesis: {d_label} -> {y_label}",
            "evidence_grade": "unverified",
            "method": "anchor_prior",
            "production_eligible": False,
        }
    )

    # Uncertainty 1: Relevant feature design prior to IV
    uncertainty.append(
        {
            "kind": "anchor_feature_design",
            "finding_id": primary_id,
            "severity": "high",
            "detail": (
                f"Design relevant pre-treatment covariates, interactions, proxies, "
                f"and anchor transforms for {d_label} -> {y_label} prior to IV work."
            ),
        }
    )

    # Uncertainty 2: Partition studies prior to IV
    uncertainty.append(
        {
            "kind": "anchor_partition_study",
            "finding_id": primary_id,
            "severity": "high",
            "detail": (
                f"Evaluate compliance regimes, monotonicity, balance, and stability "
                f"across anchor partitions ({', '.join(a_labels[:4]) or 'candidate strata'}) "
                f"prior to IV estimation."
            ),
        }
    )

    # Uncertainty 3: IV assumptions (relevance, exclusion, independence)
    uncertainty.append(
        {
            "kind": "unverified_iv_assumptions",
            "finding_id": primary_id,
            "severity": "high",
            "detail": (
                f"Observed instrument(s) ({', '.join(z_labels) or 'unspecified'}) require "
                f"domain review of relevance, exclusion restriction, and independence."
            ),
        }
    )

    # Uncertainty 4: Confounder adjustment set
    uncertainty.append(
        {
            "kind": "confounder_uncertainty",
            "finding_id": primary_id,
            "severity": "medium",
            "detail": (
                f"Identify domain confounders and collider risks among candidate "
                f"columns ({len(w_labels)} candidate covariates)."
            ),
        }
    )

    # Uncertainty 5: Subgroup / regime heterogeneity
    uncertainty.append(
        {
            "kind": "surprising_subgroup_effect",
            "finding_id": primary_id,
            "severity": "medium",
            "detail": (
                "Check pre-specified subgroup/regime heterogeneity and effect modification "
                "before pooling an IV estimate."
            ),
        }
    )

    safe_context = redact_context(
        {
            **dict(spec.context),
            "question": spec.question,
            "n_rows": int(len(df)),
            "n_columns": int(len(df.columns)),
            "anchor_columns": a_labels,
            "stage": "pre_iv_anchor",
        }
    )

    aliases: dict[str, list[str]] = {}
    for _, label in labels.items():
        if label.startswith("private_variable_"):
            aliases[label] = []
        else:
            toks = _tokens(label)
            aliases[label] = list(dict.fromkeys([label, *toks]))

    handoff_mode = "production" if str(mode).lower() == "production" else "exploratory"
    rid = run_id or (
        "anchor-"
        + hashlib.sha256(
            f"{spec.domain}:{d_label}:{y_label}:{','.join(z_labels)}:{len(df)}".encode(
                "utf-8"
            )
        ).hexdigest()[:12]
    )

    return ResearchHandoff(
        run_id=rid,
        findings=findings,
        edges=edges,
        evidence_grades=evidence_grades,
        gate_failures=[],
        uncertainty=uncertainty,
        candidate_roles={
            "treatment": [d_label] if spec.treatment else [],
            "outcome": [y_label] if spec.outcome else [],
            "instrument": z_labels,
            "anchor": a_labels,
            "confounder": w_labels,
        },
        domain=spec.domain,
        context=safe_context if isinstance(safe_context, dict) else {},
        variable_labels={label: label for label in dict.fromkeys(labels.values())},
        recommended_experiments=[],
        aliases=aliases,
        mode=handoff_mode,
        source_type="AnchorSpec",
        provenance={
            "adapter": "autocausal.anchor.research_anchor",
            "stage": "pre_iv_anchor",
            "contains_raw_frame": False,
            "contains_raw_text_columns": False,
            "variable_labels_redacted": redact_vars,
            "context_redacted": research_policy.redact_context,
        },
    )


def _extract_research_intelligence(
    report: ResearchReport,
    spec: AnchorSpec,
) -> dict[str, Any]:
    """Deterministically distill verified research spans/sources into feature & partition cues."""
    corpus_chunks: list[tuple[str, str]] = []
    if spec.question:
        corpus_chunks.append(("question", spec.question))

    for source in report.sources:
        text = " ".join(
            part
            for part in (source.title, source.abstract or "", source.snippet or "")
            if part
        )
        if text:
            corpus_chunks.append((source.source_id, text))
    for claim in report.claims:
        for span in claim.evidence_spans:
            if span.exact_text:
                corpus_chunks.append((span.source_id, span.exact_text))

    combined_lower = " ".join(text.lower() for _, text in corpus_chunks)

    # 1. Match candidate schema columns to literature evidence.
    evidence_backed_roles: dict[str, list[str]] = {
        "treatment": [spec.treatment] if spec.treatment else [],
        "outcome": [spec.outcome] if spec.outcome else [],
        "instrument": list(spec.instruments),
        "anchor": list(spec.anchors),
        "confounder": [],
        "effect_modifier": [],
    }
    col_hits: dict[str, list[str]] = {}
    for col in spec.candidate_columns:
        toks = [t for t in _tokens(col) if len(t) >= 2]
        if not toks:
            continue
        matched_sources: list[str] = []
        for src_id, text in corpus_chunks:
            low = text.lower()
            if col.lower() in low or any(
                re.search(rf"\b{re.escape(tok)}\b", low) for tok in toks
            ):
                matched_sources.append(src_id)
        if matched_sources:
            col_hits[col] = list(dict.fromkeys(matched_sources))

    # 2. Detect feature engineering patterns backed by literature / question.
    recommended_patterns: list[str] = []
    for pattern, cues in _FEATURE_PATTERN_CUES.items():
        if any(cue in combined_lower for cue in cues):
            recommended_patterns.append(pattern)
    # Sensible pre-IV defaults even when corpus is sparse.
    if spec.anchors and "anchor_centered" not in recommended_patterns:
        recommended_patterns.append("anchor_centered")
    if spec.anchors and "anchor_deviation" not in recommended_patterns:
        recommended_patterns.append("anchor_deviation")
    if "regime_indicator" not in recommended_patterns:
        recommended_patterns.append("regime_indicator")

    # 3. Assign evidence-backed confounders, effect modifiers, and partition axes.
    recommended_partition_axes: list[str] = list(spec.anchors)
    domain_hypotheses: list[dict[str, Any]] = []

    for col, srcs in col_hits.items():
        if col in (spec.treatment, spec.outcome) or col in spec.instruments:
            continue
        # Check whether literature mentions this column near heterogeneity/partition cues.
        modifier_hit = False
        for src_id, text in corpus_chunks:
            if src_id not in srcs:
                continue
            low = text.lower()
            if any(cue in low for cue in _PARTITION_CUES):
                modifier_hit = True
                break
        if modifier_hit:
            evidence_backed_roles["effect_modifier"].append(col)
            if col not in recommended_partition_axes:
                recommended_partition_axes.append(col)
        if col not in evidence_backed_roles["confounder"]:
            evidence_backed_roles["confounder"].append(col)
        domain_hypotheses.append(
            {
                "column": col,
                "role_hint": "effect_modifier" if modifier_hit else "confounder",
                "supporting_source_ids": [s for s in srcs if s != "question"],
                "question_matched": "question" in srcs,
                "detail": (
                    f"Column `{col}` matched anchor deep research evidence "
                    f"({len([s for s in srcs if s != 'question'])} retrieved source(s))."
                ),
            }
        )

    # Preserve remaining user-specified confounders after literature-backed ones.
    for col in spec.confounders:
        if col not in evidence_backed_roles["confounder"]:
            evidence_backed_roles["confounder"].append(col)

    # 4. Extract exclusion-restriction / confounding risk signals.
    exclusion_risks: list[str] = []
    for src_id, text in corpus_chunks:
        low = text.lower()
        for cue in _EXCLUSION_RISK_CUES:
            if cue in low:
                label = (
                    f"Literature source `{src_id}` flags `{cue}` risk."
                    if src_id != "question"
                    else f"Research question highlights `{cue}` concern."
                )
                if label not in exclusion_risks:
                    exclusion_risks.append(label)
    for contra in report.contradictions:
        detail = str(contra.get("detail") or "contradictory literature spans")
        msg = f"Literature contradiction detected: {detail}"
        if msg not in exclusion_risks:
            exclusion_risks.append(msg)

    # 5. Extract concise concept list (matched column tokens + domain/pattern terms).
    concepts: list[str] = []
    for col in col_hits:
        concepts.append(col)
    for pattern in recommended_patterns:
        concepts.append(pattern)
    for cue in _PARTITION_CUES:
        if cue in combined_lower and cue not in concepts:
            concepts.append(cue)

    return {
        "extracted_concepts": list(dict.fromkeys(concepts)),
        "evidence_backed_roles": {
            k: list(dict.fromkeys(v)) for k, v in evidence_backed_roles.items()
        },
        "domain_hypotheses": domain_hypotheses,
        "recommended_feature_patterns": list(dict.fromkeys(recommended_patterns)),
        "recommended_partition_axes": list(dict.fromkeys(recommended_partition_axes)),
        "exclusion_risk_signals": exclusion_risks,
    }


def run_anchor_research(
    df: pd.DataFrame,
    spec: Optional[AnchorSpec] = None,
    *,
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
    providers: Optional[Sequence[Any]] = None,
    local_records: Optional[Sequence[SourceRecord | Mapping[str, Any]]] = None,
    prior_sources: Optional[Sequence[SourceRecord | Mapping[str, Any]]] = None,
    use_slm: bool = False,
    suite: Optional[DeepResearchSuite] = None,
    budget_overrides: Optional[Mapping[str, Any]] = None,
    approval_granted: Optional[bool] = None,
    mode: str = "exploratory",
) -> AnchorResearchArtifact:
    """Execute Stage 1: Anchor Deep Research grounded in DeepResearchSuite."""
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
    resolved_policy = (
        policy
        if isinstance(policy, ResearchPolicy)
        else ResearchPolicy.from_dict(policy)
        if isinstance(policy, Mapping)
        else ResearchPolicy(
            allowed_providers=("local",),
            production_mode=(str(mode).lower() == "production"),
        )
    )
    handoff = build_anchor_handoff(
        df,
        resolved_spec,
        policy=resolved_policy,
        mode=mode,
    )
    runner = suite or DeepResearchSuite(
        policy=resolved_policy,
        providers=providers,
        local_records=local_records,
        prior_sources=prior_sources,
        use_slm=use_slm,
    )
    report = runner.run(
        handoff,
        intensity=intensity,
        budget_overrides=budget_overrides,
        approval_granted=approval_granted,
    )
    intel = _extract_research_intelligence(report, resolved_spec)
    caveats = [ANCHOR_EPISTEMIC_CAVEATS[0]]
    if not report.sources:
        caveats.append(
            "No external or local literature records were retrieved during anchor "
            "deep research; feature and partition guidance falls back to schema, "
            "anchor roles, and domain question heuristics."
        )
    return AnchorResearchArtifact(
        handoff=handoff,
        report=report,
        extracted_concepts=intel["extracted_concepts"],
        evidence_backed_roles=intel["evidence_backed_roles"],
        domain_hypotheses=intel["domain_hypotheses"],
        recommended_feature_patterns=intel["recommended_feature_patterns"],
        recommended_partition_axes=intel["recommended_partition_axes"],
        exclusion_risk_signals=intel["exclusion_risk_signals"],
        caveats=caveats,
    )


__all__ = [
    "build_anchor_handoff",
    "infer_anchor_spec",
    "run_anchor_research",
]
