# -*- coding: utf-8 -*-
"""
Statistical Analysis Module
==========================================
Corresponding to paper section 4.4 "Statistical Analysis".

Implemented with pure numpy/scipy (no SPSS dependency):
- Shapiro-Wilk normality test
- Independent samples t-test / paired samples t-test
- ANCOVA (baseline as covariate, adjusted marginal means and partial eta2)
- Hedges' g (bias-corrected effect size)
- Kaplan-Meier survival analysis + Log-rank test
- Structured result output (for reports / visualization)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from utils import get_logger, safe_div

logger = get_logger("osits.stats")


# ============================ Basic Tests ============================
def shapiro_wilk(x: np.ndarray) -> Dict:
    """Shapiro-Wilk normality test."""
    try:
        from scipy import stats
        w, p = stats.shapiro(np.asarray(x, dtype=float))
        return {"statistic": float(w), "p_value": float(p),
                "normal": bool(p > 0.05)}
    except ImportError:
        return {"statistic": None, "p_value": None, "normal": True}


def independent_ttest(x: np.ndarray, y: np.ndarray) -> Dict:
    """Independent samples t-test (Welch, unequal variances)."""
    try:
        from scipy import stats
        t, p = stats.ttest_ind(x, y, equal_var=False)
        return {"t": float(t), "p_value": float(p)}
    except ImportError:
        x, y = np.asarray(x, float), np.asarray(y, float)
        nx, ny = len(x), len(y)
        vx, vy = x.var(ddof=1), y.var(ddof=1)
        se = np.sqrt(vx / nx + vy / ny)
        t = (x.mean() - y.mean()) / (se + 1e-8)
        dof = ((vx / nx + vy / ny) ** 2) / (
            ((vx / nx) ** 2) / (nx - 1) + ((vy / ny) ** 2) / (ny - 1) + 1e-8)
        from scipy import stats
        p = 2 * stats.t.sf(abs(t), dof)
        return {"t": float(t), "p_value": float(p)}


def paired_ttest(x: np.ndarray, y: np.ndarray) -> Dict:
    """Paired samples t-test."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    try:
        from scipy import stats
        t, p = stats.ttest_rel(x, y)
        return {"t": float(t), "p_value": float(p)}
    except ImportError:
        d = x - y
        n = len(d)
        t = d.mean() / (d.std(ddof=1) / np.sqrt(n) + 1e-8)
        from scipy import stats
        p = 2 * stats.t.sf(abs(t), n - 1)
        return {"t": float(t), "p_value": float(p)}


# ============================ Effect Sizes ============================
def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Cohen's d (pooled standard deviation)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) /
                 (nx + ny - 2))
    return float((x.mean() - y.mean()) / (sp + 1e-8))


def hedges_g(x: np.ndarray, y: np.ndarray) -> float:
    """
    Hedges' g (bias-corrected Cohen's d).
    Paper 4.4: g = d * (1 - 3/(4(n1+n2) - 9))
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = cohens_d(x, y)
    n = len(x) + len(y)
    correction = 1 - 3.0 / (4 * n - 9)
    return float(d * correction)


def partial_eta_squared(ss_effect: float, ss_total: float) -> float:
    """Partial eta2 = SS_effect / (SS_effect + SS_error)."""
    return float(safe_div(ss_effect, ss_total, default=0.0))


# ============================ ANCOVA ============================
def ancova(post: np.ndarray, group: np.ndarray, covariate: np.ndarray) -> Dict:
    """
    One-way ANCOVA (two levels, one covariate).
    Uses a linear-regression approach:
        post ~ b0 + b1*group + b2*covariate
    Returns adjusted marginal means, significance, and partial eta2.
    """
    from scipy import stats
    post = np.asarray(post, float)
    covariate = np.asarray(covariate, float)
    group = np.asarray(group)
    g = (group == np.unique(group)[1]).astype(float)  # 0/1 encoding

    # Design matrix
    X = np.column_stack([np.ones(len(post)), g, covariate])
    beta, _, _, _ = np.linalg.lstsq(X, post, rcond=None)
    resid = post - X @ beta
    df_error = len(post) - X.shape[1]
    mse = resid @ resid / df_error

    # Significance of the group coefficient
    se_beta = np.sqrt(np.diag(np.linalg.inv(X.T @ X) * mse))
    t_val = beta[1] / (se_beta[1] + 1e-8)
    p_val = 2 * stats.t.sf(abs(t_val), df_error)

    # Adjusted marginal means (covariate at its mean)
    cov_mean = covariate.mean()
    adj_mean_cg = beta[0] + beta[2] * cov_mean
    adj_mean_eg = beta[0] + beta[1] + beta[2] * cov_mean

    # Partial eta2
    ss_group = np.sum((X @ beta - post.mean()) ** 2)
    ss_error = resid @ resid
    eta2 = partial_eta_squared(ss_group, ss_error + ss_group)

    return {
        "adj_mean_EG": float(adj_mean_eg),
        "adj_mean_CG": float(adj_mean_cg),
        "b_group": float(beta[1]),
        "t": float(t_val),
        "p_value": float(p_val),
        "partial_eta2": float(eta2),
        "df_error": int(df_error),
        "significant": bool(p_val < 0.05),
    }


# ============================ Kaplan-Meier ============================
def kaplan_meier(event_times: np.ndarray, censored: np.ndarray,
                 n_participants: int, label: str = "") -> Dict:
    """
    Kaplan-Meier survival analysis.
    event_times: time points of events (injuries)
    censored: whether right-censored (1 = censored / no event)
    Returns survival rates at each time point.
    """
    times = sorted(set(float(t) for t in event_times if t > 0))
    survival = 1.0
    at_risk = n_participants
    table = [{"time": 0, "at_risk": n_participants, "survival": 1.0}]
    for t in times:
        events = int(np.sum((event_times == t) & (censored == 0)))
        if at_risk <= 0:
            break
        survival *= (1 - events / at_risk)
        at_risk -= events
        table.append({"time": float(t), "at_risk": at_risk,
                      "survival": round(survival, 4)})
    return {"label": label, "table": table}


def logrank_test(event_times1: np.ndarray, cens1: np.ndarray,
                 event_times2: np.ndarray, cens2: np.ndarray) -> Dict:
    """
    Log-rank test (two samples).
    Based on accumulated observed/expected events at each event time point
    with the at-risk sets.

    Note: pass all subjects of each group as (event time, censoring flag).
    Censored subjects (no event) may use a sentinel time such as 999 with
    censored=1.
    censored: 1 = right-censored (no event / withdrawn), 0 = event occurred.
    """
    times1 = np.asarray(event_times1, dtype=float)
    times2 = np.asarray(event_times2, dtype=float)
    cens1 = np.asarray(cens1, dtype=int)
    cens2 = np.asarray(cens2, dtype=int)
    n1, n2 = len(times1), len(times2)
    if n1 == 0 or n2 == 0:
        raise ValueError("logrank_test requires at least one subject per group")

    # All event times (exclude the censoring sentinel 999)
    all_events = [t for t in np.concatenate([times1, times2])
                  if t > 0 and not np.isclose(t, 999.0)]
    event_times = sorted(set(all_events))

    o1 = o2 = 0.0
    e1 = e2 = 0.0
    r1, r2 = float(n1), float(n2)
    for t in event_times:
        d1 = float(np.sum((times1 == t) & (cens1 == 0)))
        d2 = float(np.sum((times2 == t) & (cens2 == 0)))
        d = d1 + d2
        if r1 + r2 > 1e-8:
            e1 += d * r1 / (r1 + r2)
            e2 += d * r2 / (r1 + r2)
        o1 += d1
        o2 += d2
        r1 -= d1
        r2 -= d2

    # Chi-square statistic (log-rank approximation, only positive-expected terms)
    chi2 = 0.0
    if e1 > 1e-9:
        chi2 += (o1 - e1) ** 2 / e1
    if e2 > 1e-9:
        chi2 += (o2 - e2) ** 2 / e2

    try:
        from scipy import stats
        p = 1 - stats.chi2.cdf(chi2, df=1)
    except ImportError:
        p = None
    return {"chi2": float(chi2),
            "p_value": float(p) if p is not None else None,
            "o1": float(o1), "e1": float(e1),
            "o2": float(o2), "e2": float(e2)}


# ============================ Summary Interface ============================
def compare_groups(df, post_col: str, group_col: str = "group",
                   cov_col: str = None) -> Dict:
    """
    Compare EG vs CG for a single metric; returns the complete statistical
    result.
    """
    eg = df[df[group_col] == "EG"][post_col].dropna().values
    cg = df[df[group_col] == "CG"][post_col].dropna().values

    result = {
        "metric": post_col,
        "eg_mean": float(np.mean(eg)),
        "eg_sd": float(np.std(eg, ddof=1)),
        "cg_mean": float(np.mean(cg)),
        "cg_sd": float(np.std(cg, ddof=1)),
        "n_eg": int(len(eg)),
        "n_cg": int(len(cg)),
    }
    result["eg_normal"] = shapiro_wilk(eg)["normal"]
    result["cg_normal"] = shapiro_wilk(cg)["normal"]
    result.update(independent_ttest(eg, cg))
    result["cohens_d"] = cohens_d(eg, cg)
    result["hedges_g"] = hedges_g(eg, cg)
    if cov_col is not None and cov_col in df.columns:
        mask = df[post_col].notna() & df[cov_col].notna() & \
            df[group_col].isin(["EG", "CG"])
        sub = df[mask]
        result["ancova"] = ancova(
            sub[post_col].values, sub[group_col].values, sub[cov_col].values)
    return result
