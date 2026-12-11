"""Stage 3: Pre-IV partition studies (first-stage strength, monotonicity, balance, invariance)."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from autocausal.anchor.models import (
    AnchorResearchArtifact,
    AnchorSpec,
    FeatureDesignReport,
    PartitionMetrics,
    PartitionSchemeSummary,
    PartitionStudyReport,
    PreIVReadiness,
)
from autocausal.inference.native import iv_2sls
from autocausal.inference.types import CausalSpec
from autocausal.roles import ColumnRole, infer_column_roles
from autocausal.statistical_gates import first_stage_diagnostics


def _is_synthetic(col: str) -> bool:
    return str(col).lower().startswith("auto_instrument")


def _ols_slope_se(
    y: np.ndarray,
    x_interest: np.ndarray,
    controls: Optional[np.ndarray] = None,
) -> tuple[Optional[float], Optional[float]]:
    """OLS slope + HC1 robust SE on ``x_interest`` controlling for ``controls``."""
    n = len(y)
    if controls is not None and controls.size:
        design = np.column_stack([np.ones(n), x_interest, controls])
    else:
        design = np.column_stack([np.ones(n), x_interest])
    if n <= design.shape[1] + 1:
        return None, None
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    xtx_inv = np.linalg.pinv(design.T @ design)
    score = design * resid[:, None]
    meat = score.T @ score
    corr = n / max(n - design.shape[1], 1)
    cov = corr * (xtx_inv @ meat @ xtx_inv)
    var = float(max(0.0, cov[1, 1]))
    se = float(np.sqrt(var))
    coef = float(beta[1])
    if not np.isfinite(coef):
        return None, None
    return coef, (se if np.isfinite(se) else None)


def _max_balance_smd(
    sub: pd.DataFrame,
    instrument: str,
    controls: Sequence[str],
) -> Optional[float]:
    """Max absolute standardized mean difference of numeric controls across high/low Z."""
    if not controls or instrument not in sub.columns:
        return None
    z = pd.to_numeric(sub[instrument], errors="coerce")
    med = float(z.median()) if z.notna().any() else float("nan")
    if not np.isfinite(med):
        return None
    hi_mask = z > med
    lo_mask = z <= med
    if hi_mask.sum() < 3 or lo_mask.sum() < 3:
        hi_mask = z >= med
        lo_mask = z < med
    if hi_mask.sum() < 3 or lo_mask.sum() < 3:
        return None
    smds: list[float] = []
    for col in controls:
        if col not in sub.columns or col == instrument:
            continue
        vals = pd.to_numeric(sub[col], errors="coerce")
        hi = vals[hi_mask].dropna()
        lo = vals[lo_mask].dropna()
        if len(hi) < 3 or len(lo) < 3:
            continue
        sd_hi = float(hi.std(ddof=1))
        sd_lo = float(lo.std(ddof=1))
        pooled = float(np.sqrt(0.5 * (sd_hi**2 + sd_lo**2)))
        if pooled > 1e-10:
            smds.append(abs(float(hi.mean() - lo.mean())) / pooled)
    if not smds:
        return None
    return round(float(max(smds)), 4)


def _overlap_score(
    d_sub: np.ndarray,
    d_full_std: float,
) -> Optional[float]:
    finite = d_sub[np.isfinite(d_sub)]
    if len(finite) < 3:
        return None
    uniq = set(np.unique(finite).tolist())
    if uniq.issubset({0.0, 1.0}):
        p = float(np.mean(finite))
        return round(float(max(0.0, min(1.0, 4.0 * p * (1.0 - p)))), 4)
    sd = float(np.std(finite))
    if d_full_std <= 1e-10:
        return 0.0
    return round(float(max(0.0, min(1.0, sd / d_full_std))), 4)


def _active_numeric_controls(
    sub: pd.DataFrame,
    controls: Sequence[str],
    exclude: Sequence[str],
) -> list[str]:
    excluded = set(exclude)
    out: list[str] = []
    for col in controls:
        if col in excluded or col not in sub.columns:
            continue
        num = pd.to_numeric(sub[col], errors="coerce")
        finite = num.dropna()
        if len(finite) < 5:
            continue
        if float(finite.std(ddof=0)) <= 1e-10:
            continue
        out.append(col)
    return out


def _evaluate_partition(
    sub: pd.DataFrame,
    *,
    total_n: int,
    partition_column: str,
    partition_label: str,
    strategy: str,
    treatment: Optional[str],
    outcome: Optional[str],
    instruments: Sequence[str],
    controls: Sequence[str],
    d_full_std: float,
    min_partition_size: int,
    min_first_stage_f: float,
    max_balance_smd: float,
) -> PartitionMetrics:
    n = int(len(sub))
    share = float(n / max(total_n, 1))
    flags: list[str] = []

    t_mean = t_std = y_mean = y_std = None
    overlap: Optional[float] = None
    if treatment and treatment in sub.columns:
        d_s = pd.to_numeric(sub[treatment], errors="coerce").dropna().to_numpy(dtype=float)
        if len(d_s) >= 2:
            t_mean = round(float(np.mean(d_s)), 4)
            t_std = round(float(np.std(d_s)), 4)
            overlap = _overlap_score(d_s, d_full_std)
    if outcome and outcome in sub.columns:
        y_s = pd.to_numeric(sub[outcome], errors="coerce").dropna().to_numpy(dtype=float)
        if len(y_s) >= 2:
            y_mean = round(float(np.mean(y_s)), 4)
            y_std = round(float(np.std(y_s)), 4)

    if n < min_partition_size:
        flags.append("small_sample")
    if t_std is not None and t_std < 1e-8:
        flags.append("degenerate_treatment")
    if overlap is not None and overlap < 0.15:
        flags.append("low_overlap")

    observed_z = [z for z in instruments if z in sub.columns and not _is_synthetic(z)]
    if not observed_z:
        flags.append("no_observed_instrument")

    active_ctrls = _active_numeric_controls(
        sub,
        controls,
        exclude=[partition_column, treatment or "", outcome or "", *observed_z],
    )
    # Limit control count inside small strata to preserve finite-sample degrees of freedom.
    max_ctrl_in_stratum = max(0, min(len(active_ctrls), (n // 8) - 2))
    stratum_ctrls = active_ctrls[:max_ctrl_in_stratum]

    fs_f: Optional[float] = None
    fs_coef: Optional[float] = None
    fs_r2: Optional[float] = None
    rf_coef: Optional[float] = None
    rf_se: Optional[float] = None
    iv_est: Optional[float] = None
    iv_se: Optional[float] = None
    naive_coef: Optional[float] = None
    smd_max: Optional[float] = None

    if treatment and outcome and treatment in sub.columns and outcome in sub.columns:
        cols_naive = [outcome, treatment, *stratum_ctrls]
        frame_naive = sub[cols_naive].apply(pd.to_numeric, errors="coerce").dropna()
        if len(frame_naive) > len(stratum_ctrls) + 3:
            c_mat = (
                frame_naive[stratum_ctrls].to_numpy(dtype=float)
                if stratum_ctrls
                else None
            )
            nc, _ = _ols_slope_se(
                frame_naive[outcome].to_numpy(dtype=float),
                frame_naive[treatment].to_numpy(dtype=float),
                c_mat,
            )
            if nc is not None:
                naive_coef = round(nc, 4)

    if observed_z and treatment and treatment in sub.columns:
        primary_z = observed_z[0]
        z_std = float(pd.to_numeric(sub[primary_z], errors="coerce").dropna().std(ddof=0) or 0.0)
        if z_std < 1e-8:
            flags.append("degenerate_instrument")
        else:
            smd_max = _max_balance_smd(sub, primary_z, active_ctrls)
            if smd_max is not None and smd_max > max_balance_smd:
                flags.append("high_imbalance")

            fs_diag = first_stage_diagnostics(
                sub,
                treatment=treatment,
                instrument=observed_z,
                controls=stratum_ctrls,
            )
            if fs_diag.get("ok"):
                raw_f = fs_diag.get("first_stage_f")
                if raw_f is not None and np.isfinite(float(raw_f)):
                    fs_f = round(float(raw_f), 4)
                raw_r2 = fs_diag.get("first_stage_r2")
                if raw_r2 is not None and np.isfinite(float(raw_r2)):
                    fs_r2 = round(float(raw_r2), 4)

            cols_fs = [treatment, primary_z, *stratum_ctrls]
            frame_fs = sub[cols_fs].apply(pd.to_numeric, errors="coerce").dropna()
            if len(frame_fs) > len(stratum_ctrls) + 3:
                c_mat = (
                    frame_fs[stratum_ctrls].to_numpy(dtype=float)
                    if stratum_ctrls
                    else None
                )
                coef, _ = _ols_slope_se(
                    frame_fs[treatment].to_numpy(dtype=float),
                    frame_fs[primary_z].to_numpy(dtype=float),
                    c_mat,
                )
                if coef is not None:
                    fs_coef = round(coef, 4)

            if outcome and outcome in sub.columns:
                cols_rf = [outcome, primary_z, *stratum_ctrls]
                frame_rf = sub[cols_rf].apply(pd.to_numeric, errors="coerce").dropna()
                if len(frame_rf) > len(stratum_ctrls) + 3:
                    c_mat = (
                        frame_rf[stratum_ctrls].to_numpy(dtype=float)
                        if stratum_ctrls
                        else None
                    )
                    rc, rse = _ols_slope_se(
                        frame_rf[outcome].to_numpy(dtype=float),
                        frame_rf[primary_z].to_numpy(dtype=float),
                        c_mat,
                    )
                    if rc is not None:
                        rf_coef = round(rc, 4)
                    if rse is not None:
                        rf_se = round(rse, 4)

                # Exploratory within-partition 2SLS for stability/heterogeneity comparison.
                if n >= min_partition_size and fs_f is not None and fs_f >= 1.0:
                    try:
                        spec_iv = CausalSpec(
                            treatment=treatment,
                            outcome=outcome,
                            instrument=list(observed_z),
                            confounders=list(stratum_ctrls),
                            instrument_provenance="observed",
                        )
                        res = iv_2sls(sub, spec_iv, alpha=0.05)
                        eff = res.get("estimate", res.get("effect"))
                        se = res.get("standard_error", res.get("std_error"))
                        if eff is not None and np.isfinite(float(eff)):
                            iv_est = round(float(eff), 4)
                        if se is not None and np.isfinite(float(se)) and float(se) > 0:
                            iv_se = round(float(se), 4)
                    except Exception:
                        pass

    if fs_f is None or fs_f < min_first_stage_f:
        if "no_observed_instrument" not in flags:
            flags.append("weak_first_stage")

    iv_viable = bool(
        n >= min_partition_size
        and bool(observed_z)
        and fs_f is not None
        and fs_f >= min_first_stage_f
        and "degenerate_treatment" not in flags
        and "degenerate_instrument" not in flags
        and (overlap is None or overlap >= 0.10)
    )

    return PartitionMetrics(
        partition_column=partition_column,
        partition_label=str(partition_label),
        strategy=strategy,
        n=n,
        share=share,
        treatment_mean=t_mean,
        treatment_std=t_std,
        outcome_mean=y_mean,
        outcome_std=y_std,
        first_stage_f=fs_f,
        first_stage_coef=fs_coef,
        first_stage_r2=fs_r2,
        reduced_form_coef=rf_coef,
        reduced_form_se=rf_se,
        wald_iv_estimate=iv_est,
        wald_iv_se=iv_se,
        naive_ols_coef=naive_coef,
        balance_smd_max=smd_max,
        overlap_score=overlap,
        iv_viable=iv_viable,
        flags=list(dict.fromkeys(flags)),
    )


def _heterogeneity_q_i2(
    estimates: Sequence[tuple[float, float]],
) -> tuple[Optional[float], Optional[float]]:
    """Inverse-variance Cochran's Q and I^2 across K >= 2 partition estimates."""
    valid = [(b, se) for b, se in estimates if np.isfinite(b) and np.isfinite(se) and se > 1e-10]
    k = len(valid)
    if k < 2:
        return None, None
    weights = np.array([1.0 / (se**2) for _, se in valid], dtype=float)
    betas = np.array([b for b, _ in valid], dtype=float)
    pooled = float(np.sum(weights * betas) / np.sum(weights))
    q_stat = float(np.sum(weights * ((betas - pooled) ** 2)))
    if q_stat <= 1e-12:
        return 0.0, 0.0
    i2 = max(0.0, (q_stat - (k - 1)) / q_stat)
    return round(q_stat, 4), round(float(min(1.0, i2)), 4)


def _summarize_scheme(
    scheme_id: str,
    partition_column: str,
    strategy: str,
    partitions: list[PartitionMetrics],
) -> PartitionSchemeSummary:
    warnings: list[str] = []
    n_parts = len(partitions)
    viable = [p for p in partitions if p.iv_viable]
    n_viable = len(viable)

    # Monotonicity check: compare first-stage slope signs across non-trivial partitions.
    sign_parts = [
        p
        for p in partitions
        if p.first_stage_coef is not None
        and abs(p.first_stage_coef) > 1e-4
        and (p.first_stage_f is not None and p.first_stage_f >= 2.0)
    ]
    signs = {1 if p.first_stage_coef > 0 else -1 for p in sign_parts}  # type: ignore[operator]
    monotonicity_consistent = len(signs) <= 1
    if not monotonicity_consistent:
        warnings.append(
            f"First-stage sign reverses across `{partition_column}` partitions "
            "(monotonicity / defier risk for LATE interpretation)."
        )
        # Tag opposite-sign minority partitions explicitly
        pos_n = sum(1 for p in sign_parts if (p.first_stage_coef or 0.0) > 0)
        neg_n = len(sign_parts) - pos_n
        minority_sign = -1 if pos_n >= neg_n else 1
        for p in sign_parts:
            if (1 if (p.first_stage_coef or 0.0) > 0 else -1) == minority_sign:
                if "sign_reversal_monotonicity_risk" not in p.flags:
                    p.flags.append("sign_reversal_monotonicity_risk")

    f_vals = [p.first_stage_f for p in partitions if p.first_stage_f is not None]
    f_min = round(float(min(f_vals)), 4) if f_vals else None
    f_med = round(float(np.median(f_vals)), 4) if f_vals else None

    iv_pairs = [
        (p.wald_iv_estimate, p.wald_iv_se)
        for p in viable
        if p.wald_iv_estimate is not None and p.wald_iv_se is not None
    ]
    if len(iv_pairs) < 2:
        # Fallback to reduced-form heterogeneity if <2 viable IV SEs
        iv_pairs = [
            (p.reduced_form_coef, p.reduced_form_se)
            for p in partitions
            if p.reduced_form_coef is not None and p.reduced_form_se is not None
        ]
    q_stat, i2 = _heterogeneity_q_i2(iv_pairs)
    if i2 is not None and i2 >= 0.50:
        warnings.append(
            f"Substantial cross-partition heterogeneity on `{partition_column}` "
            f"(I^2={i2:.2f}); consider partition-stratified IV or partition controls."
        )

    viable_frac = float(n_viable / max(n_parts, 1))
    stability_term = 1.0 - (i2 if i2 is not None else 0.5)
    invariance = (
        0.45 * (1.0 if monotonicity_consistent else 0.0)
        + 0.35 * viable_frac
        + 0.20 * stability_term
    )
    invariance = round(float(max(0.0, min(1.0, invariance))), 4)

    if n_viable == 0:
        warnings.append(
            f"No `{partition_column}` partition met IV viability thresholds."
        )

    return PartitionSchemeSummary(
        scheme_id=scheme_id,
        partition_column=partition_column,
        strategy=strategy,
        n_partitions=n_parts,
        viable_partitions=n_viable,
        monotonicity_consistent=monotonicity_consistent,
        first_stage_f_min=f_min,
        first_stage_f_median=f_med,
        heterogeneity_q=q_stat,
        heterogeneity_i2=i2,
        anchor_invariance_score=invariance,
        recommended_for_iv=bool(n_viable >= 1 and monotonicity_consistent),
        partitions=partitions,
        warnings=warnings,
    )


def _best_variance_split(
    x_mat: np.ndarray,
    y: np.ndarray,
    col_names: Sequence[str],
    min_leaf: int,
) -> Optional[tuple[int, float, float, str]]:
    """Find best binary split minimizing SSE on y using pure NumPy quantile candidates."""
    n, p = x_mat.shape
    if n < 2 * min_leaf or p == 0:
        return None
    y_mean = float(np.mean(y))
    parent_sse = float(np.sum((y - y_mean) ** 2))
    if parent_sse <= 1e-12:
        return None

    best: Optional[tuple[int, float, float, str]] = None
    best_gain = 1e-9
    quantiles = (0.2, 0.35, 0.5, 0.65, 0.8)

    for j in range(p):
        col = x_mat[:, j]
        thresholds = sorted(set(float(v) for v in np.quantile(col, quantiles)))
        for thresh in thresholds:
            left_mask = col <= thresh
            n_left = int(np.sum(left_mask))
            n_right = n - n_left
            if n_left < min_leaf or n_right < min_leaf:
                continue
            y_l = y[left_mask]
            y_r = y[~left_mask]
            sse_l = float(np.sum((y_l - float(np.mean(y_l))) ** 2))
            sse_r = float(np.sum((y_r - float(np.mean(y_r))) ** 2))
            gain = parent_sse - (sse_l + sse_r)
            if gain > best_gain:
                best_gain = gain
                best = (j, thresh, gain, str(col_names[j]))
    return best


def _compliance_tree_partitions(
    df: pd.DataFrame,
    *,
    treatment: str,
    feature_cols: Sequence[str],
    min_partition_size: int,
    max_partitions: int,
    random_state: int,
) -> Optional[pd.Series]:
    """Outcome-free pure-NumPy depth-2 recursive partition tree on treatment D."""
    _ = random_state  # fully deterministic quantile-split CART
    if not feature_cols or treatment not in df.columns:
        return None

    d_num = pd.to_numeric(df[treatment], errors="coerce")
    x_df = df[list(feature_cols)].apply(pd.to_numeric, errors="coerce")
    valid = d_num.notna()
    min_leaf = max(10, int(min_partition_size))
    if int(valid.sum()) < max(2 * min_leaf, 30):
        return None

    x_valid = x_df.loc[valid].copy()
    for col in list(x_valid.columns):
        med = x_valid[col].median()
        if pd.isna(med):
            x_valid = x_valid.drop(columns=[col])
        else:
            x_valid[col] = x_valid[col].fillna(med)
    if x_valid.shape[1] == 0:
        return None

    col_names = [str(c) for c in x_valid.columns]
    x_mat = x_valid.to_numpy(dtype=float)
    y_vec = d_num.loc[valid].to_numpy(dtype=float)
    idx_all = np.arange(len(y_vec))

    root_split = _best_variance_split(x_mat, y_vec, col_names, min_leaf)
    if root_split is None:
        return None

    j0, t0, _, name0 = root_split
    left_mask = x_mat[:, j0] <= t0
    nodes: list[tuple[np.ndarray, str]] = [
        (idx_all[left_mask], f"{name0}<={t0:.2f}"),
        (idx_all[~left_mask], f"{name0}>{t0:.2f}"),
    ]

    # Optional depth-2 split up to max_partitions (capped at 4 leaves)
    target_max = max(2, min(int(max_partitions), 4))
    final_leaves: list[tuple[np.ndarray, str]] = []
    for node_idx, desc in nodes:
        if len(final_leaves) + (len(nodes) - len(final_leaves)) < target_max:
            sub_split = _best_variance_split(
                x_mat[node_idx], y_vec[node_idx], col_names, min_leaf
            )
            if sub_split is not None and (len(final_leaves) + 2 <= target_max):
                j1, t1, _, name1 = sub_split
                sub_left = x_mat[node_idx, j1] <= t1
                final_leaves.append((node_idx[sub_left], f"{desc} & {name1}<={t1:.2f}"))
                final_leaves.append((node_idx[~sub_left], f"{desc} & {name1}>{t1:.2f}"))
                continue
        final_leaves.append((node_idx, desc))

    if len(final_leaves) < 2:
        return None

    labels_arr = np.empty(len(y_vec), dtype=object)
    for leaf_idx, leaf_label in final_leaves:
        labels_arr[leaf_idx] = leaf_label

    labels = pd.Series(index=df.index, dtype="object")
    labels.loc[valid] = labels_arr
    return labels


def run_partition_study(
    df: pd.DataFrame,
    spec: AnchorSpec,
    *,
    feature_report: Optional[FeatureDesignReport] = None,
    anchor_artifact: Optional[AnchorResearchArtifact] = None,
    partition_columns: Optional[Sequence[str]] = None,
    min_partition_size: int = 25,
    max_partitions: int = 6,
    min_first_stage_f: float = 10.0,
    max_balance_smd: float = 0.25,
    include_tree_partitions: bool = True,
    mode: str = "exploratory",
    random_state: int = 42,
) -> PartitionStudyReport:
    """Stage 3: Run pre-IV partition studies across anchor, quantile, and compliance-tree schemes."""
    total_n = int(len(df))
    roles = infer_column_roles(df)

    treatment = spec.treatment if (spec.treatment and spec.treatment in df.columns) else None
    outcome = spec.outcome if (spec.outcome and spec.outcome in df.columns) else None

    raw_instruments = list(spec.instruments)
    if feature_report and not raw_instruments:
        raw_instruments = list(feature_report.selected_instruments)
    synthetic_detected = [z for z in raw_instruments if _is_synthetic(z)]
    observed_instruments = [
        z for z in raw_instruments if z in df.columns and not _is_synthetic(z)
    ]

    controls: list[str] = []
    if feature_report is not None:
        controls.extend(feature_report.selected_controls)
    controls.extend(spec.confounders)
    controls = list(
        dict.fromkeys(
            c
            for c in controls
            if c in df.columns
            and c not in (treatment, outcome)
            and c not in raw_instruments
            and not _is_synthetic(c)
        )
    )

    d_full_std = 0.0
    if treatment:
        d_all = pd.to_numeric(df[treatment], errors="coerce").dropna().to_numpy(dtype=float)
        if len(d_all) >= 2:
            d_full_std = float(np.std(d_all))

    # Candidate partition columns ordered by priority:
    # explicit user partition_columns -> anchors -> literature partition axes -> designed modifiers
    candidates: list[str] = []
    for source_list in (
        list(partition_columns or []),
        list(spec.anchors),
        list(anchor_artifact.recommended_partition_axes) if anchor_artifact else [],
        list(feature_report.selected_anchors) if feature_report else [],
        list(feature_report.selected_modifiers) if feature_report else [],
    ):
        for col in source_list:
            if (
                col in df.columns
                and col not in (treatment, outcome)
                and col not in raw_instruments
                and col not in candidates
            ):
                candidates.append(col)

    # Fallback: add top numeric control if still no partition axes
    if not candidates:
        for col in controls[:2]:
            if col not in candidates:
                candidates.append(col)

    schemes: list[PartitionSchemeSummary] = []

    for col in candidates[:5]:
        series = df[col]
        nunique = int(series.nunique(dropna=True))
        if nunique < 2:
            continue
        role = roles.get(col)
        is_discrete = (
            role in (ColumnRole.CATEGORICAL, ColumnRole.BOOLEAN)
            or str(series.dtype) in ("object", "category", "string", "bool")
            or nunique <= max_partitions
        )

        if is_discrete and nunique <= max_partitions:
            strategy = "anchor_category"
            groups = series.dropna().unique().tolist()
            part_rows: list[PartitionMetrics] = []
            for val in sorted(groups, key=lambda x: str(x)):
                sub = df.loc[series == val]
                part_rows.append(
                    _evaluate_partition(
                        sub,
                        total_n=total_n,
                        partition_column=col,
                        partition_label=str(val),
                        strategy=strategy,
                        treatment=treatment,
                        outcome=outcome,
                        instruments=observed_instruments,
                        controls=controls,
                        d_full_std=d_full_std,
                        min_partition_size=min_partition_size,
                        min_first_stage_f=min_first_stage_f,
                        max_balance_smd=max_balance_smd,
                    )
                )
            schemes.append(
                _summarize_scheme(
                    scheme_id=f"anchor_category:{col}",
                    partition_column=col,
                    strategy=strategy,
                    partitions=part_rows,
                )
            )
        else:
            # Continuous column -> balanced quantile bins
            num_s = pd.to_numeric(series, errors="coerce")
            if num_s.notna().sum() < max(2 * min_partition_size, 20):
                continue
            q_bins = min(max_partitions, max(2, min(4, total_n // max(min_partition_size, 1))))
            if q_bins < 2:
                continue
            try:
                binned = pd.qcut(num_s, q=q_bins, duplicates="drop")
            except ValueError:
                continue
            if binned.nunique(dropna=True) < 2:
                continue
            strategy = "quantile_bin"
            part_rows = []
            for idx, interval in enumerate(binned.cat.categories):
                sub = df.loc[binned == interval]
                label = f"Q{idx + 1} ({interval.left:.2f}, {interval.right:.2f}]"
                part_rows.append(
                    _evaluate_partition(
                        sub,
                        total_n=total_n,
                        partition_column=col,
                        partition_label=label,
                        strategy=strategy,
                        treatment=treatment,
                        outcome=outcome,
                        instruments=observed_instruments,
                        controls=controls,
                        d_full_std=d_full_std,
                        min_partition_size=min_partition_size,
                        min_first_stage_f=min_first_stage_f,
                        max_balance_smd=max_balance_smd,
                    )
                )
            schemes.append(
                _summarize_scheme(
                    scheme_id=f"quantile_bin:{col}",
                    partition_column=col,
                    strategy=strategy,
                    partitions=part_rows,
                )
            )

    # Outcome-free compliance-regime recursive tree partitioning
    if include_tree_partitions and treatment:
        numeric_tree_feats = [
            c
            for c in controls
            if c in df.columns
            and roles.get(c) in (ColumnRole.NUMERIC, ColumnRole.BOOLEAN)
        ]
        tree_labels = _compliance_tree_partitions(
            df,
            treatment=treatment,
            feature_cols=numeric_tree_feats[:8],
            min_partition_size=min_partition_size,
            max_partitions=min(max_partitions, 4),
            random_state=random_state,
        )
        if tree_labels is not None:
            part_rows = []
            for lbl in sorted(tree_labels.dropna().unique().tolist()):
                sub = df.loc[tree_labels == lbl]
                part_rows.append(
                    _evaluate_partition(
                        sub,
                        total_n=total_n,
                        partition_column="compliance_tree",
                        partition_label=str(lbl),
                        strategy="recursive_tree",
                        treatment=treatment,
                        outcome=outcome,
                        instruments=observed_instruments,
                        controls=controls,
                        d_full_std=d_full_std,
                        min_partition_size=min_partition_size,
                        min_first_stage_f=min_first_stage_f,
                        max_balance_smd=max_balance_smd,
                    )
                )
            schemes.append(
                _summarize_scheme(
                    scheme_id="recursive_tree:compliance_tree",
                    partition_column="compliance_tree",
                    strategy="recursive_tree",
                    partitions=part_rows,
                )
            )

    # Rank schemes: prefer monotonicity-consistent, high viable partition count, high invariance
    schemes.sort(
        key=lambda s: (
            int(s.recommended_for_iv),
            int(s.monotonicity_consistent),
            s.viable_partitions,
            s.anchor_invariance_score,
            s.scheme_id,
        ),
        reverse=True,
    )
    best_scheme = schemes[0] if schemes else None
    recommended_scheme_id = best_scheme.scheme_id if best_scheme else None

    viable_filters: list[dict[str, Any]] = []
    if best_scheme is not None:
        for part in best_scheme.partitions:
            if part.iv_viable:
                viable_filters.append(
                    {
                        "scheme_id": best_scheme.scheme_id,
                        "partition_column": part.partition_column,
                        "partition_label": part.partition_label,
                        "strategy": part.strategy,
                        "n": part.n,
                        "first_stage_f": part.first_stage_f,
                    }
                )

    # Pooled first-stage check for overall gate context
    pooled_fs: dict[str, Any] = {"ok": False, "first_stage_f": None}
    if observed_instruments and treatment and treatment in df.columns:
        numeric_ctrls = _active_numeric_controls(
            df,
            controls,
            exclude=[treatment, outcome or "", *observed_instruments],
        )
        pooled_fs = first_stage_diagnostics(
            df,
            treatment=treatment,
            instrument=observed_instruments,
            controls=numeric_ctrls[:8],
        )

    # Build auditable Pre-IV Gates
    gates: list[dict[str, Any]] = []
    is_prod = str(mode).lower() == "production"

    obs_ok = bool(observed_instruments) and not bool(synthetic_detected)
    gates.append(
        {
            "id": "observed_instrument_present",
            "ok": obs_ok,
            "status": "pass" if obs_ok else "fail",
            "detail": (
                f"Observed instrument(s): {', '.join(observed_instruments)}"
                if obs_ok
                else (
                    f"Synthetic instrument(s) rejected: {', '.join(synthetic_detected)}"
                    if synthetic_detected
                    else "No observed instrument candidate available prior to IV."
                )
            ),
        }
    )

    any_viable = any(s.viable_partitions > 0 for s in schemes)
    best_viable = best_scheme.viable_partitions if best_scheme else 0
    sample_ok = best_scheme is not None and any(p.n >= min_partition_size for p in best_scheme.partitions)
    gates.append(
        {
            "id": "partition_sample_adequacy",
            "ok": sample_ok,
            "status": "pass" if sample_ok else "fail",
            "detail": (
                f"Best scheme `{recommended_scheme_id}` has {best_viable}/{best_scheme.n_partitions} "
                f"IV-viable partitions (min_partition_size={min_partition_size})."
                if best_scheme
                else "No valid partition scheme could be constructed."
            ),
        }
    )

    pooled_f = pooled_fs.get("first_stage_f")
    fs_ok = bool(
        obs_ok
        and (any_viable or (pooled_f is not None and float(pooled_f) >= min_first_stage_f))
    )
    gates.append(
        {
            "id": "partition_first_stage_strength",
            "ok": fs_ok,
            "status": "pass" if fs_ok else "fail",
            "detail": (
                f"Pooled F={pooled_f:.2f}; viable partitions={best_viable} (threshold={min_first_stage_f})."
                if pooled_f is not None and np.isfinite(float(pooled_f))
                else f"Pooled F=n/a; viable partitions={best_viable} (threshold={min_first_stage_f})."
            ),
        }
    )

    mono_ok = best_scheme.monotonicity_consistent if best_scheme else True
    gates.append(
        {
            "id": "partition_monotonicity_sign",
            "ok": mono_ok,
            "status": "pass" if mono_ok else ("fail" if is_prod else "warn"),
            "detail": (
                "First-stage instrument sign is consistent across non-trivial partitions."
                if mono_ok
                else "First-stage sign reverses across partitions — monotonicity/LATE risk."
            ),
        }
    )

    smds = [
        p.balance_smd_max
        for p in (best_scheme.partitions if best_scheme else [])
        if p.iv_viable and p.balance_smd_max is not None
    ]
    bal_ok = not smds or (float(np.median(smds)) <= max_balance_smd)
    gates.append(
        {
            "id": "partition_instrument_balance",
            "ok": bal_ok,
            "status": "pass" if bal_ok else "warn",
            "detail": (
                f"Median max covariate SMD across viable partitions={float(np.median(smds)):.3f} "
                f"(threshold={max_balance_smd:.2f})."
                if smds
                else "Balance SMD not computable (no numeric controls or viable partitions)."
            ),
        }
    )

    i2_best = best_scheme.heterogeneity_i2 if best_scheme else None
    het_ok = i2_best is None or i2_best < 0.50
    gates.append(
        {
            "id": "partition_heterogeneity_invariance",
            "ok": het_ok,
            "status": "pass" if het_ok else "warn",
            "detail": (
                f"Cross-partition heterogeneity I^2={i2_best:.2f} "
                f"({'stable for pooled IV' if het_ok else 'high heterogeneity; stratify or include partition controls'})."
                if i2_best is not None
                else "Insufficient viable partitions for I^2 heterogeneity estimate."
            ),
        }
    )

    # Determine overall Pre-IV Readiness
    if not obs_ok or not fs_ok or not sample_ok:
        readiness: PreIVReadiness = "blocked"
    elif (not mono_ok) or (not bal_ok) or (not het_ok) or (
        best_scheme is not None and best_scheme.viable_partitions < best_scheme.n_partitions
    ):
        readiness = "caution"
    else:
        readiness = "ready"

    # Recommend numeric controls for IV (prioritizing top designed/selected controls)
    recommended_iv_controls = _active_numeric_controls(
        df,
        controls,
        exclude=[treatment or "", outcome or "", *observed_instruments],
    )[:8]

    notes: list[str] = [
        f"Evaluated {len(schemes)} partition scheme(s) prior to IV work; readiness={readiness}.",
        "Partition studies check first-stage strength, balance, monotonicity sign consistency, "
        "and cross-partition invariance; exclusion and independence remain unverified by data alone.",
    ]
    if best_scheme and best_scheme.warnings:
        notes.extend(best_scheme.warnings)

    return PartitionStudyReport(
        treatment=treatment,
        outcome=outcome,
        instruments=observed_instruments,
        controls=controls,
        schemes=schemes,
        recommended_scheme=recommended_scheme_id,
        viable_partition_filters=viable_filters,
        recommended_iv_controls=recommended_iv_controls,
        pre_iv_readiness=readiness,
        gates=gates,
        notes=notes,
    )


__all__ = ["run_partition_study"]
