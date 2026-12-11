"""Stage 2: Relevance-guided, leakage-safe pre-IV feature design from anchor deep research."""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from autocausal.anchor.models import (
    AnchorResearchArtifact,
    AnchorSpec,
    DesignedFeatureSpec,
    FeatureDesignReport,
)
from autocausal.roles import ColumnRole, infer_column_roles


def _slug(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", str(name)).strip("_").lower()
    return cleaned[:32] or "col"


def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", str(text).lower()) if len(t) > 1}


def _safe_numeric(series: pd.Series) -> Optional[np.ndarray]:
    num = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(num)
    if finite.sum() < 5:
        return None
    if float(np.nanstd(num[finite])) < 1e-10:
        return None
    return num


def _abs_corr(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 5:
        return 0.0
    xv = x[mask]
    yv = y[mask]
    sx = float(np.std(xv))
    sy = float(np.std(yv))
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(min(1.0, abs(np.corrcoef(xv, yv)[0, 1])))


def _anchor_shift_r2(series: pd.Series, anchor: pd.Series) -> float:
    """Fraction of variance in numeric series explained by discrete anchor groups."""
    num = pd.to_numeric(series, errors="coerce")
    frame = pd.DataFrame({"x": num, "a": anchor}).dropna()
    if len(frame) < 10 or frame["a"].nunique() < 2:
        return 0.0
    total_var = float(frame["x"].var(ddof=0))
    if total_var <= 1e-12:
        return 0.0
    group_means = frame.groupby("a", observed=True)["x"].transform("mean")
    between_var = float(((group_means - frame["x"].mean()) ** 2).mean())
    return float(min(1.0, max(0.0, between_var / total_var)))


def _literature_alignment(
    col: str,
    artifact: Optional[AnchorResearchArtifact],
    spec: AnchorSpec,
) -> tuple[float, list[str]]:
    if artifact is None:
        q_toks = _tokens(spec.question)
        c_toks = _tokens(col)
        if q_toks and c_toks and (q_toks & c_toks):
            return 0.45, ["question"]
        return 0.0, []

    hits: list[str] = []
    score = 0.0
    for hyp in artifact.domain_hypotheses:
        if str(hyp.get("column")) == str(col):
            srcs = [str(s) for s in (hyp.get("supporting_source_ids") or [])]
            hits.extend(srcs)
            score = max(score, min(1.0, 0.55 + 0.15 * len(srcs)))
            if hyp.get("question_matched"):
                score = max(score, 0.45)

    c_toks = _tokens(col)
    concept_toks = {t for concept in artifact.extracted_concepts for t in _tokens(concept)}
    overlap = c_toks & concept_toks
    if overlap:
        score = max(score, min(1.0, 0.35 + 0.2 * len(overlap)))
    return round(min(1.0, score), 4), list(dict.fromkeys(hits))


def _is_redundant(
    candidate: np.ndarray,
    existing_numeric: dict[str, np.ndarray],
    *,
    max_abs_corr: float = 0.98,
) -> Optional[str]:
    for col, arr in existing_numeric.items():
        if _abs_corr(candidate, arr) >= max_abs_corr:
            return col
    return None


def design_relevant_features(
    df: pd.DataFrame,
    spec: AnchorSpec,
    artifact: Optional[AnchorResearchArtifact] = None,
    *,
    max_engineered_features: int = 8,
    min_relevance: float = 0.05,
    max_missing_fraction: float = 0.50,
    allow_interactions: bool = True,
    allow_nonlinear: bool = True,
    allow_anchor_transforms: bool = True,
    allow_ratios: bool = True,
    allow_regime_bins: bool = True,
    allow_composite_proxy: bool = True,
    mode: str = "exploratory",
    random_state: int = 42,
) -> tuple[pd.DataFrame, FeatureDesignReport]:
    """Stage 2: Design and materialize leakage-safe pre-IV features guided by anchor research.

    Strictly forbids using outcome ``Y``, treatment ``D``, or synthetic instruments
    as inputs to engineered controls/anchors/modifiers.
    """
    _ = random_state  # deterministic transforms; reserved for API parity
    work = df.copy()
    roles = infer_column_roles(work)
    forbidden_inputs = {
        c
        for c in (spec.outcome, spec.treatment)
        if c and c in work.columns
    }
    synthetic_cols = {
        str(c) for c in work.columns if str(c).lower().startswith("auto_instrument")
    }
    instrument_set = {z for z in spec.instruments if z in work.columns and z not in synthetic_cols}

    d_arr = (
        _safe_numeric(work[spec.treatment])
        if (spec.treatment and spec.treatment in work.columns)
        else None
    )

    patterns = set(artifact.recommended_feature_patterns) if artifact is not None else {
        "anchor_centered",
        "anchor_deviation",
        "regime_indicator",
    }
    lit_modifiers = set(
        (artifact.evidence_backed_roles.get("effect_modifier") or [])
        if artifact is not None
        else []
    )

    designed: list[DesignedFeatureSpec] = []
    rejected: list[dict[str, Any]] = []
    existing_numeric: dict[str, np.ndarray] = {}
    selected_controls: list[str] = []
    selected_anchors: list[str] = []
    selected_instruments: list[str] = []
    selected_modifiers: list[str] = []
    materialized_cols: list[str] = []
    notes: list[str] = []

    # Step 1: Audit and score existing schema columns (pre-treatment only).
    ranked_numeric_controls: list[tuple[float, str, list[str]]] = []
    discrete_anchors: list[str] = []

    for col in [str(c) for c in work.columns]:
        if col in forbidden_inputs:
            continue
        if col in synthetic_cols:
            rejected.append(
                {
                    "name": col,
                    "reason": "synthetic_instrument_forbidden_in_feature_design",
                }
            )
            continue
        role = roles.get(col)
        miss_frac = float(work[col].isna().mean())
        nunique_col = int(work[col].nunique(dropna=True))
        if role in (ColumnRole.ID, ColumnRole.TEXT, ColumnRole.UNKNOWN):
            rejected.append({"name": col, "reason": f"ineligible_role:{role.value}"})
            continue
        if nunique_col <= 1:
            rejected.append({"name": col, "reason": "constant_column"})
            continue
        if miss_frac > max_missing_fraction:
            rejected.append(
                {
                    "name": col,
                    "reason": f"excessive_missingness:{miss_frac:.2f}",
                }
            )
            continue

        lit_score, lit_sources = _literature_alignment(col, artifact, spec)
        arr = _safe_numeric(work[col])
        if arr is not None:
            existing_numeric[col] = arr

        # Observed instrument candidate
        if col in instrument_set:
            emp = _abs_corr(arr, d_arr) if (arr is not None and d_arr is not None) else 0.0
            rel = min(1.0, 0.45 * lit_score + 0.55 * max(emp, 0.2))
            selected_instruments.append(col)
            designed.append(
                DesignedFeatureSpec(
                    name=col,
                    kind="existing_selected",
                    source_columns=[col],
                    proposed_role="instrument_candidate",
                    relevance_score=rel,
                    literature_score=lit_score,
                    empirical_score=emp,
                    literature_support=lit_sources,
                    rationale=(
                        f"Observed instrument `{col}` audited for pre-treatment "
                        f"first-stage relevance (|r(Z,D)|={emp:.3f})."
                    ),
                    leakage_checked=True,
                    materialized=False,
                )
            )
            continue

        # Anchor column (discrete environment / regime / grouping)
        nunique = int(work[col].nunique(dropna=True))
        is_anchor = col in spec.anchors or (
            role == ColumnRole.CATEGORICAL and 2 <= nunique <= 12
        )
        if is_anchor and 2 <= nunique <= 24:
            emp = (
                _anchor_shift_r2(work[spec.treatment], work[col])
                if (spec.treatment and spec.treatment in work.columns)
                else 0.25
            )
            rel = min(1.0, 0.45 * lit_score + 0.55 * max(emp, 0.2))
            selected_anchors.append(col)
            discrete_anchors.append(col)
            if col in lit_modifiers and col not in selected_modifiers:
                selected_modifiers.append(col)
            designed.append(
                DesignedFeatureSpec(
                    name=col,
                    kind="existing_selected",
                    source_columns=[col],
                    proposed_role="anchor",
                    relevance_score=rel,
                    literature_score=lit_score,
                    empirical_score=emp,
                    literature_support=lit_sources,
                    rationale=(
                        f"Discrete anchor `{col}` ({nunique} strata) retained for "
                        f"within/between decomposition and partition studies."
                    ),
                    leakage_checked=True,
                    materialized=False,
                )
            )
            continue

        # Pre-treatment numeric/binary control or effect modifier
        if arr is not None:
            corr_d = _abs_corr(arr, d_arr) if d_arr is not None else 0.0
            anchor_r2 = 0.0
            for anc in spec.anchors:
                if anc in work.columns and anc != col:
                    anchor_r2 = max(anchor_r2, _anchor_shift_r2(work[col], work[anc]))
            emp = min(1.0, max(corr_d, 0.7 * anchor_r2))
            rel = min(1.0, 0.50 * lit_score + 0.50 * emp + (0.10 if col in spec.confounders else 0.0))
            if rel < min_relevance and col not in spec.confounders:
                rejected.append(
                    {
                        "name": col,
                        "reason": f"low_pre_iv_relevance:{rel:.3f}",
                    }
                )
                continue
            proposed_role = "effect_modifier" if col in lit_modifiers else "confounder"
            selected_controls.append(col)
            if proposed_role == "effect_modifier":
                selected_modifiers.append(col)
            ranked_numeric_controls.append((rel, col, lit_sources))
            designed.append(
                DesignedFeatureSpec(
                    name=col,
                    kind="existing_selected",
                    source_columns=[col],
                    proposed_role=proposed_role,  # type: ignore[arg-type]
                    relevance_score=rel,
                    literature_score=lit_score,
                    empirical_score=emp,
                    literature_support=lit_sources,
                    rationale=(
                        f"Pre-treatment covariate `{col}` selected "
                        f"(lit={lit_score:.2f}, |r(X,D)|={corr_d:.2f}, anchor_R2={anchor_r2:.2f})."
                    ),
                    leakage_checked=True,
                    materialized=False,
                )
            )

    ranked_numeric_controls.sort(key=lambda item: (-item[0], item[1]))
    top_controls = [col for _, col, _ in ranked_numeric_controls]
    top_sources_map = {col: srcs for _, col, srcs in ranked_numeric_controls}
    top_rel_map = {col: rel for rel, col, _ in ranked_numeric_controls}

    # Helper to safely register an engineered numeric column.
    engineered_count = 0

    def _register_numeric(
        *,
        name: str,
        values: np.ndarray,
        kind: str,
        source_columns: Sequence[str],
        proposed_role: str,
        lit_score: float,
        lit_support: Sequence[str],
        rationale: str,
    ) -> bool:
        nonlocal engineered_count
        if engineered_count >= max_engineered_features:
            return False
        if name in work.columns:
            return False
        # Strict leakage check: never allow outcome or treatment as a source column.
        if any(src in forbidden_inputs or src in synthetic_cols for src in source_columns):
            rejected.append({"name": name, "reason": "leakage_guard_blocked"})
            return False
        finite = np.isfinite(values)
        if finite.mean() < (1.0 - max_missing_fraction):
            rejected.append({"name": name, "reason": "engineered_excessive_missing"})
            return False
        if finite.sum() < 5 or float(np.nanstd(values[finite])) < 1e-8:
            rejected.append({"name": name, "reason": "engineered_near_constant"})
            return False
        dup = _is_redundant(values, existing_numeric, max_abs_corr=0.98)
        if dup is not None:
            rejected.append({"name": name, "reason": f"collinear_with:{dup}"})
            return False

        emp = _abs_corr(values, d_arr) if d_arr is not None else 0.15
        rel = min(1.0, 0.45 * lit_score + 0.55 * max(emp, 0.15))
        work[name] = values
        existing_numeric[name] = values
        materialized_cols.append(name)
        if proposed_role in ("confounder", "control", "effect_modifier"):
            selected_controls.append(name)
        if proposed_role == "effect_modifier" and name not in selected_modifiers:
            selected_modifiers.append(name)
        designed.append(
            DesignedFeatureSpec(
                name=name,
                kind=kind,  # type: ignore[arg-type]
                source_columns=list(source_columns),
                proposed_role=proposed_role,  # type: ignore[arg-type]
                relevance_score=rel,
                literature_score=lit_score,
                empirical_score=emp,
                literature_support=list(lit_support),
                rationale=rationale,
                leakage_checked=True,
                materialized=True,
            )
        )
        engineered_count += 1
        return True

    # Step 2: Anchor-centered & within-anchor deviation features (Anchor Regression style).
    if (
        allow_anchor_transforms
        and discrete_anchors
        and top_controls
        and (
            "anchor_centered" in patterns
            or "anchor_deviation" in patterns
            or bool(spec.anchors)
        )
    ):
        primary_anchor = discrete_anchors[0]
        for col in top_controls[:2]:
            s = pd.to_numeric(work[col], errors="coerce")
            group_mean = s.groupby(work[primary_anchor], observed=True).transform("mean")
            between_arr = group_mean.to_numpy(dtype=float)
            within_arr = (s - group_mean).to_numpy(dtype=float)
            lit_s = max(0.35, top_rel_map.get(col, 0.3))
            srcs = top_sources_map.get(col, [])
            if "anchor_centered" in patterns or bool(spec.anchors):
                _register_numeric(
                    name=f"feat_{_slug(col)}_by_{_slug(primary_anchor)}_mean",
                    values=between_arr,
                    kind="anchor_centered",
                    source_columns=[col, primary_anchor],
                    proposed_role="control",
                    lit_score=lit_s,
                    lit_support=srcs,
                    rationale=(
                        f"Between-anchor mean of `{col}` grouped by `{primary_anchor}` "
                        "to isolate anchor-level confounding prior to IV."
                    ),
                )
            if "anchor_deviation" in patterns or bool(spec.anchors):
                _register_numeric(
                    name=f"feat_{_slug(col)}_within_{_slug(primary_anchor)}_dev",
                    values=within_arr,
                    kind="anchor_deviation",
                    source_columns=[col, primary_anchor],
                    proposed_role="control",
                    lit_score=lit_s,
                    lit_support=srcs,
                    rationale=(
                        f"Within-anchor deviation of `{col}` relative to `{primary_anchor}` "
                        "group mean for anchor-invariant adjustment."
                    ),
                )

    # Step 3: Literature-guided / top-control interaction features.
    if (
        allow_interactions
        and len(top_controls) >= 2
        and ("interaction" in patterns or len(lit_modifiers) >= 1)
    ):
        c1, c2 = top_controls[0], top_controls[1]
        a1 = existing_numeric[c1]
        a2 = existing_numeric[c2]
        m1, s1 = float(np.nanmean(a1)), float(np.nanstd(a1)) or 1.0
        m2, s2 = float(np.nanmean(a2)), float(np.nanstd(a2)) or 1.0
        prod = ((a1 - m1) / s1) * ((a2 - m2) / s2)
        _register_numeric(
            name=f"feat_{_slug(c1)}_x_{_slug(c2)}",
            values=prod,
            kind="interaction",
            source_columns=[c1, c2],
            proposed_role="effect_modifier",
            lit_score=max(0.45, 0.5 * (top_rel_map[c1] + top_rel_map[c2])),
            lit_support=list(dict.fromkeys(top_sources_map[c1] + top_sources_map[c2])),
            rationale=(
                f"Standardized pre-treatment interaction `{c1} * {c2}` guided by "
                "anchor deep research moderation/interaction signals."
            ),
        )

    # Step 4: Nonlinear curvature / log transforms for skewed or nonlinear-flagged controls.
    if allow_nonlinear and top_controls:
        for col in top_controls[:2]:
            arr = existing_numeric[col]
            finite = arr[np.isfinite(arr)]
            if len(finite) < 10:
                continue
            mean_v = float(np.mean(finite))
            std_v = float(np.std(finite)) or 1.0
            skew_v = float(np.mean(((finite - mean_v) / std_v) ** 3))
            if "nonlinear_square" in patterns or abs(skew_v) >= 0.8:
                sq = ((arr - mean_v) / std_v) ** 2
                _register_numeric(
                    name=f"feat_{_slug(col)}_sq",
                    values=sq,
                    kind="nonlinear_square",
                    source_columns=[col],
                    proposed_role="control",
                    lit_score=max(0.4 if "nonlinear_square" in patterns else 0.2, top_rel_map[col]),
                    lit_support=top_sources_map[col],
                    rationale=(
                        f"Centered quadratic transform of `{col}` (skew={skew_v:.2f}) "
                        "to control nonlinear confounding before 2SLS."
                    ),
                )
            if "log1p_abs" in patterns or abs(skew_v) >= 1.5:
                signed_log = np.sign(arr) * np.log1p(np.abs(arr))
                _register_numeric(
                    name=f"feat_{_slug(col)}_log1p",
                    values=signed_log,
                    kind="log1p_abs",
                    source_columns=[col],
                    proposed_role="control",
                    lit_score=max(0.4 if "log1p_abs" in patterns else 0.2, top_rel_map[col]),
                    lit_support=top_sources_map[col],
                    rationale=(
                        f"Signed log1p scale transform of `{col}` (skew={skew_v:.2f}) "
                        "to stabilize heavy tails prior to IV estimation."
                    ),
                )

    # Step 5: Safe ratio feature when literature cues rate/ratio/per-capita.
    if allow_ratios and "ratio" in patterns and len(top_controls) >= 2:
        c1, c2 = top_controls[0], top_controls[1]
        a1 = existing_numeric[c1]
        a2 = existing_numeric[c2]
        denom = np.where(np.abs(a2) < 1e-3, np.sign(a2) * 1e-3 + (a2 == 0) * 1e-3, a2)
        ratio_vals = a1 / denom
        # Clip extreme 1st/99th percentile outliers deterministically
        finite = ratio_vals[np.isfinite(ratio_vals)]
        if len(finite) >= 10:
            lo, hi = np.percentile(finite, [1.0, 99.0])
            ratio_vals = np.clip(ratio_vals, lo, hi)
            _register_numeric(
                name=f"feat_{_slug(c1)}_over_{_slug(c2)}",
                values=ratio_vals,
                kind="ratio",
                source_columns=[c1, c2],
                proposed_role="control",
                lit_score=0.5,
                lit_support=list(dict.fromkeys(top_sources_map[c1] + top_sources_map[c2])),
                rationale=(
                    f"Clipped pre-treatment ratio `{c1}/{c2}` guided by anchor "
                    "deep research ratio/rate cues."
                ),
            )

    # Step 6: Composite proxy confounder via deterministic SVD when >= 3 numeric controls exist.
    if (
        allow_composite_proxy
        and len(top_controls) >= 3
        and ("proxy_composite" in patterns or len(top_controls) >= 4)
        and engineered_count < max_engineered_features
    ):
        cols_pca = top_controls[: min(6, len(top_controls))]
        mat_df = work[cols_pca].apply(pd.to_numeric, errors="coerce")
        medians = mat_df.median()
        filled = mat_df.fillna(medians).to_numpy(dtype=float)
        mu = np.mean(filled, axis=0)
        sd = np.std(filled, axis=0)
        sd = np.where(sd < 1e-10, 1.0, sd)
        z_mat = (filled - mu) / sd
        try:
            u, s_vals, vt = np.linalg.svd(z_mat, full_matrices=False)
            if len(s_vals) > 0 and s_vals[0] > 1e-8:
                # Deterministic sign convention: align with largest-magnitude loading
                v0 = vt[0]
                sign = 1.0 if v0[int(np.argmax(np.abs(v0)))] >= 0 else -1.0
                pc1 = sign * (z_mat @ v0)
                _register_numeric(
                    name="feat_confounder_proxy_pc1",
                    values=pc1,
                    kind="proxy_composite",
                    source_columns=cols_pca,
                    proposed_role="control",
                    lit_score=0.45 if "proxy_composite" in patterns else 0.25,
                    lit_support=list(
                        dict.fromkeys(
                            src for c in cols_pca for src in top_sources_map.get(c, [])
                        )
                    ),
                    rationale=(
                        f"Deterministic first principal component across {len(cols_pca)} "
                        "standardized pre-treatment controls for parsimonious 2SLS adjustment."
                    ),
                )
        except np.linalg.LinAlgError:
            pass

    # Step 7: Quantile regime strata for continuous top modifier/control (feeds Stage 3 partition studies!).
    if allow_regime_bins and top_controls and engineered_count < max_engineered_features:
        # Prefer a literature-backed effect modifier, else top relevant continuous control.
        strata_source = next(
            (c for c in top_controls if c in lit_modifiers and int(work[c].nunique(dropna=True)) >= 6),
            next(
                (c for c in top_controls if int(work[c].nunique(dropna=True)) >= 6),
                None,
            ),
        )
        if strata_source is not None:
            strata_name = f"feat_{_slug(strata_source)}_strata"
            if strata_name not in work.columns:
                num_s = pd.to_numeric(work[strata_source], errors="coerce")
                try:
                    binned = pd.qcut(num_s, q=3, labels=["Q1_low", "Q2_mid", "Q3_high"], duplicates="drop")
                    if binned.nunique(dropna=True) >= 2:
                        work[strata_name] = binned.astype("object").where(binned.notna(), None)
                        materialized_cols.append(strata_name)
                        selected_anchors.append(strata_name)
                        if strata_name not in selected_modifiers:
                            selected_modifiers.append(strata_name)
                        designed.append(
                            DesignedFeatureSpec(
                                name=strata_name,
                                kind="regime_indicator",
                                source_columns=[strata_source],
                                proposed_role="stratifier",
                                relevance_score=max(0.45, top_rel_map.get(strata_source, 0.4)),
                                literature_score=0.45 if strata_source in lit_modifiers else 0.25,
                                empirical_score=top_rel_map.get(strata_source, 0.3),
                                literature_support=top_sources_map.get(strata_source, []),
                                rationale=(
                                    f"Pre-treatment tertile strata of `{strata_source}` "
                                    "constructed for Stage 3 partition studies prior to IV."
                                ),
                                leakage_checked=True,
                                materialized=True,
                            )
                        )
                        engineered_count += 1
                except ValueError:
                    pass

    designed.sort(key=lambda item: (-item.relevance_score, item.name))
    notes.append(
        f"Designed {len(designed)} relevant pre-IV features ({len(materialized_cols)} "
        f"materialized, {len(rejected)} rejected); outcome/treatment leakage excluded."
    )
    if str(mode).lower() == "production":
        notes.append(
            "Production mode: engineered features are restricted to deterministic "
            "pre-treatment covariates/stratifiers; synthetic instruments are forbidden."
        )

    report = FeatureDesignReport(
        designed_features=designed,
        selected_controls=list(dict.fromkeys(selected_controls)),
        selected_anchors=list(dict.fromkeys(selected_anchors)),
        selected_instruments=list(dict.fromkeys(selected_instruments)),
        selected_modifiers=list(dict.fromkeys(selected_modifiers)),
        materialized_columns=list(dict.fromkeys(materialized_cols)),
        rejected_features=rejected,
        provenance={
            "mode": str(mode),
            "anchor_research_sources": len(artifact.report.sources) if artifact else 0,
            "recommended_patterns": sorted(patterns),
            "outcome_excluded_from_inputs": True,
            "treatment_excluded_from_inputs": True,
            "synthetic_iv_forbidden": True,
        },
        notes=notes,
    )
    return work, report


__all__ = ["design_relevant_features"]
