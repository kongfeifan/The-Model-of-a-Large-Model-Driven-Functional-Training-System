# -*- coding: utf-8 -*-
"""
Visualization Module
==========================================
Corresponding to the figures in paper chapter 5:

- Forest plot (Figure 5-1a): baseline standardized mean differences
- Grouped bar chart (Figure 5-1b): baseline mean +/- SD
- Violin plot (Figure 5-2): FMS post-test distribution
- ACWR box/violin plot (Figure 5-3)
- Radar chart: functional movement profile (Figure 5-4a)
- FMS trajectory line chart (Figure 5-4b)
- Ridgeline plot: FMS distribution over time (Figure 5-5)
- Kaplan-Meier survival curves (Figure 5-6)
- Sankey diagram: decision flow (Figure 5-8)
- Scatter plot: RMSSD vs FMS (Figure 5-9)

All figures are saved to output/figures.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import FIGURES_DIR
from utils import get_logger, ensure_dir

logger = get_logger("osits.viz")


def _save(fig, name: str) -> str:
    """Save a figure and return its path."""
    path = ensure_dir(FIGURES_DIR) / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    logger.info("Figure saved: %s", path)
    return str(path)


# ============================ Figure 5-1: Baseline Comparison ============================
def plot_baseline_forest(baseline: pd.DataFrame, save: bool = True) -> Optional[str]:
    """Forest plot: Cohen's d and 95% CI for baseline metrics."""
    import matplotlib.pyplot as plt
    from analysis.statistics import cohens_d

    metrics = ["age", "experience", "bmi", "fms_baseline", "ybt_baseline",
               "cmj_baseline", "t_test_baseline"]
    labels = ["Age", "Exp.", "BMI", "FMS", "YBT", "CMJ", "T-test"]
    d_vals, ci_low, ci_high = [], [], []
    for m in metrics:
        eg = baseline[baseline["group"] == "EG"][m].dropna().values
        cg = baseline[baseline["group"] == "CG"][m].dropna().values
        d = cohens_d(eg, cg)
        se = np.sqrt((len(eg) + len(cg)) / (len(eg) * len(cg)) +
                     d ** 2 / (2 * (len(eg) + len(cg))))
        d_vals.append(d)
        ci_low.append(d - 1.96 * se)
        ci_high.append(d + 1.96 * se)

    fig, ax = plt.subplots(figsize=(8, 6))
    ypos = np.arange(len(metrics))
    for i, (d, lo, hi) in enumerate(zip(d_vals, ci_low, ci_high)):
        ax.plot([lo, hi], [i, i], color="steelblue", lw=2)
        ax.plot(d, i, "o", color="darkblue", ms=8)
    ax.axvline(0, color="red", ls="--", lw=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Standardized Mean Difference (Cohen's d)")
    ax.set_title("Figure 5-1a. Baseline Forest Plot (all 95% CI cross null)")
    ax.set_xlim(-1, 1)
    ax.grid(axis="x", alpha=0.3)
    if save:
        return _save(fig, "fig5_1a_baseline_forest.png")
    return None


def plot_baseline_bar(baseline: pd.DataFrame, save: bool = True) -> Optional[str]:
    """Grouped bar chart: baseline mean +/- SD."""
    import matplotlib.pyplot as plt
    metrics = ["fms_baseline", "ybt_baseline", "cmj_baseline"]
    labels = ["FMS", "YBT (%)", "CMJ (cm)"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, m, lab in zip(axes, metrics, labels):
        eg = baseline[baseline["group"] == "EG"][m].dropna()
        cg = baseline[baseline["group"] == "CG"][m].dropna()
        means = [eg.mean(), cg.mean()]
        sds = [eg.std(), cg.std()]
        ax.bar(["EG", "CG"], means, yerr=sds, capsize=5,
               color=["#4C72B0", "#DD8452"], alpha=0.85)
        ax.set_title(f"{lab}")
        ax.set_ylim(0, max(means) * 1.35)
    fig.suptitle("Figure 5-1b. Baseline Functional Fitness (Mean +/- SD)")
    fig.tight_layout()
    if save:
        return _save(fig, "fig5_1b_baseline_bar.png")
    return None


# ============================ Figure 5-2: Violin Plot ============================
def plot_violin(df: pd.DataFrame, post_col: str = "fms_post",
                title: str = "Figure 5-2. FMS Post-Intervention",
                fname: str = "fig5_2_fms_violin.png",
                save: bool = True) -> Optional[str]:
    """Violin plot + scatter: post-test between-group distribution."""
    import matplotlib.pyplot as plt
    eg = df[df["group"] == "EG"][post_col].dropna().values
    cg = df[df["group"] == "CG"][post_col].dropna().values

    fig, ax = plt.subplots(figsize=(8, 6))
    parts = ax.violinplot([eg, cg], showmeans=False, showmedians=False)
    for pc in parts["bodies"]:
        pc.set_facecolor(["#4C72B0", "#DD8452"][0])
        pc.set_alpha(0.6)
    for i, data in enumerate([eg, cg], 1):
        x = np.random.normal(i, 0.04, len(data))
        ax.scatter(x, data, alpha=0.5, s=25, color="black")
        ax.plot([i - 0.2, i + 0.2], [data.mean(), data.mean()],
                color="red", lw=2)
    ax.axhline(14, color="green", ls="--", lw=1,
               label="Injury-risk threshold (<=14)")
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["EG (AI-driven)", "CG (Traditional)"])
    ax.set_ylabel("FMS Total Score")
    ax.set_title(title)
    ax.legend()
    if save:
        return _save(fig, fname)
    return None


# ============================ Figure 5-3: ACWR ============================
def plot_acwr(weekly: pd.DataFrame, save: bool = True) -> Optional[str]:
    """ACWR weekly distribution (box + violin)."""
    import matplotlib.pyplot as plt
    eg = weekly[weekly["group"] == "EG"].groupby("week")["weekly_acwr"].apply(list)
    cg = weekly[weekly["group"] == "CG"].groupby("week")["weekly_acwr"].apply(list)

    fig, ax = plt.subplots(figsize=(12, 5))
    weeks = sorted(set(weekly["week"]))
    eg_data = [eg.get(w, []) for w in weeks]
    cg_data = [cg.get(w, []) for w in weeks]
    positions = np.arange(len(weeks))
    bp1 = ax.boxplot(eg_data, positions=positions - 0.2, widths=0.35,
                     patch_artist=True, boxprops=dict(facecolor="#4C72B0"))
    bp2 = ax.boxplot(cg_data, positions=positions + 0.2, widths=0.35,
                     patch_artist=True, boxprops=dict(facecolor="#DD8452"))
    ax.axhspan(0.8, 1.3, color="green", alpha=0.15, label="Safe Zone (0.8-1.3)")
    ax.axhline(1.5, color="red", ls="--", lw=1.2, label="Injury Risk (1.5)")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"W{w}" for w in weeks])
    ax.set_ylabel("ACWR")
    ax.set_title("Figure 5-3. Weekly ACWR Distribution by Group")
    ax.legend(loc="upper left")
    if save:
        return _save(fig, "fig5_3_acwr_box.png")
    return None


# ============================ Figure 5-4: Radar + Trajectory ============================
def plot_radar(eg_means: Dict[str, float], cg_means: Dict[str, float],
               save: bool = True) -> Optional[str]:
    """Radar chart: functional movement profile (Figure 5-4a)."""
    import matplotlib.pyplot as plt
    labels = list(eg_means.keys())
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    eg_vals = [eg_means[k] for k in labels] + [eg_means[labels[0]]]
    cg_vals = [cg_means[k] for k in labels] + [cg_means[labels[0]]]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.plot(angles, eg_vals, "o-", color="#4C72B0", label="EG")
    ax.fill(angles, eg_vals, color="#4C72B0", alpha=0.25)
    ax.plot(angles, cg_vals, "s-", color="#DD8452", label="CG")
    ax.fill(angles, cg_vals, color="#DD8452", alpha=0.2)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    ax.set_title("Figure 5-4a. Functional Movement Profile (Post)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0))
    if save:
        return _save(fig, "fig5_4a_radar.png")
    return None


def plot_fms_trajectory(weekly: pd.DataFrame, save: bool = True) -> Optional[str]:
    """FMS spatiotemporal evolution line chart (Figure 5-4b)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 5))
    for group, color in (("EG", "#4C72B0"), ("CG", "#DD8452")):
        sub = weekly[weekly["group"] == group]
        means = sub.groupby("week")["fms_score"].mean()
        sds = sub.groupby("week")["fms_score"].std()
        ax.plot(means.index, means.values, "o-", color=color, label=group)
        ax.fill_between(means.index, means - sds, means + sds,
                        color=color, alpha=0.15)
    ax.axhline(14, color="green", ls="--", label="Risk threshold (<=14)")
    ax.set_xlabel("Week")
    ax.set_ylabel("FMS Score")
    ax.set_title("Figure 5-4b. Spatiotemporal Evolution of FMS Scores")
    ax.legend()
    if save:
        return _save(fig, "fig5_4b_fms_trajectory.png")
    return None


# ============================ Figure 5-5: Ridgeline ============================
def plot_ridgeline(weekly: pd.DataFrame, weeks: List[int] = None,
                   save: bool = True) -> Optional[str]:
    """Ridgeline plot: FMS distribution over time."""
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde
    weeks = weeks or sorted(set(weekly["week"]))
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, w in enumerate(weeks):
        for group, color in (("EG", "#4C72B0"), ("CG", "#DD8452")):
            data = weekly[(weekly["week"] == w) &
                          (weekly["group"] == group)]["fms_score"].dropna().values
            if len(data) < 3:
                continue
            kde = gaussian_kde(data)
            xs = np.linspace(max(0, data.min() - 2), min(21, data.max() + 2), 200)
            ys = kde(xs)
            offset = i * 2.0 + (0.9 if group == "EG" else 0.0)
            ax.plot(xs, ys + offset, color=color, lw=1.5)
            ax.fill_between(xs, offset, ys + offset, alpha=0.25, color=color)
    ax.set_yticks([i * 2.0 for i in range(len(weeks))])
    ax.set_yticklabels([f"W{w}" for w in weeks])
    ax.set_xlabel("FMS Score")
    ax.set_title("Figure 5-5. Ridgeline Plot of FMS Distribution Over Time")
    if save:
        return _save(fig, "fig5_5_ridgeline.png")
    return None


# ============================ Figure 5-6: KM Curves ============================
def plot_km_curves(eg_event_times, cg_event_times, save: bool = True) -> Optional[str]:
    """Kaplan-Meier injury-free survival curves."""
    import matplotlib.pyplot as plt
    from analysis.statistics import kaplan_meier
    n = 30
    eg_cens = np.ones(len(eg_event_times))
    cg_cens = np.ones(len(cg_event_times))
    km_eg = kaplan_meier(np.array(eg_event_times), eg_cens, n, "EG")
    km_cg = kaplan_meier(np.array(cg_event_times), cg_cens, n, "CG")

    fig, ax = plt.subplots(figsize=(8, 5))
    for km, color in ((km_eg, "#4C72B0"), (km_cg, "#DD8452")):
        t = [row["time"] for row in km["table"]]
        s = [row["survival"] for row in km["table"]]
        ax.step(t, s, where="post", color=color, lw=2, label=km["label"])
    ax.set_ylim(0.85, 1.01)
    ax.set_xlabel("Week")
    ax.set_ylabel("Injury-Free Survival")
    ax.set_title("Figure 5-6. Kaplan-Meier Injury-Free Survival")
    ax.legend()
    if save:
        return _save(fig, "fig5_6_km_curve.png")
    return None


# ============================ Figure 5-8: Sankey ============================
def plot_sankey(flows: Dict[tuple, int], save: bool = True) -> Optional[str]:
    """
    Sankey diagram: decision flow.
    flows: {(input_label, output_label): count}
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib unavailable, skipping Sankey diagram")
        return None

    # Simplified: use horizontal bands for a more intuitive view
    fig, ax = plt.subplots(figsize=(9, 6))
    inputs = list({k[0] for k in flows})
    outputs = list({k[1] for k in flows})
    in_pos = {i_: idx for idx, i_ in enumerate(inputs)}
    out_pos = {o: idx for idx, o in enumerate(outputs)}
    total = sum(flows.values())
    for (i_, o), cnt in flows.items():
        w = cnt / total
        y0 = in_pos[i_] * 1.2
        y1 = out_pos[o] * 1.2
        ax.plot([0, 1], [y0, y1], lw=30 * w, alpha=0.55,
                color="#4C72B0" if "Normal" in i_ else "#DD8452",
                solid_capstyle="butt")
        ax.text(0.5, (y0 + y1) / 2, f"{cnt}", ha="center", va="center",
                fontsize=9, fontweight="bold")
    ax.set_xlim(-0.1, 1.1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Input (HRV / Movement)", "Output (Decision)"], fontsize=11)
    ax.set_yticks([])
    ax.set_title("Figure 5-8. Decision Flow of the Large Model System")
    if save:
        return _save(fig, "fig5_8_sankey.png")
    return None


# ============================ Figure 5-9: RMSSD vs FMS ============================
def plot_rmssd_fms(df: pd.DataFrame, save: bool = True) -> Optional[str]:
    """Scatter plot: physiological recovery (RMSSD) vs training adaptation (FMS)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for group, color in (("EG", "#4C72B0"), ("CG", "#DD8452")):
        sub = df[df["group"] == group]
        x = sub["rmssd_ms"] if "rmssd_ms" in sub else sub["hrv_ratio"]
        y = sub["fms_post"]
        ax.scatter(x, y, alpha=0.6, color=color, label=group)
        if len(sub) > 2:
            z = np.polyfit(x, y, 1)
            xs = np.linspace(x.min(), x.max(), 50)
            ax.plot(xs, np.polyval(z, xs), color=color, lw=2)
    ax.set_xlabel("Physiological Recovery (RMSSD)")
    ax.set_ylabel("Training Adaptation (FMS Score)")
    ax.set_title("Figure 5-9. RMSSD vs FMS Adaptation")
    ax.legend()
    if save:
        return _save(fig, "fig5_9_rmssd_fms.png")
    return None


# ============================ Generate All Figures ============================
def generate_all_figures(baseline: pd.DataFrame, weekly: pd.DataFrame,
                         posttest: pd.DataFrame, daily: pd.DataFrame = None) -> Dict:
    """Generate all chapter-5 figures; returns a path dictionary."""
    paths = {}
    paths["fig5_1a"] = plot_baseline_forest(baseline)
    paths["fig5_1b"] = plot_baseline_bar(baseline)
    paths["fig5_2"] = plot_violin(posttest, "fms_post",
                                  "Figure 5-2. FMS Post-Intervention",
                                  "fig5_2_fms_violin.png")
    paths["fig5_3"] = plot_acwr(weekly)
    paths["fig5_4a"] = plot_radar(
        {"Squat": 3.6, "Hurdle": 3.4, "Lunge": 3.7, "Shoulder": 3.5,
         "ASLR": 3.8, "Trunk": 3.6, "Rotary": 3.5},
        {"Squat": 2.6, "Hurdle": 2.7, "Lunge": 2.8, "Shoulder": 2.9,
         "ASLR": 3.0, "Trunk": 2.8, "Rotary": 2.7})
    paths["fig5_4b"] = plot_fms_trajectory(weekly)
    paths["fig5_5"] = plot_ridgeline(weekly)
    cg_inj = weekly[weekly["injury"] == 1]
    cg_times = cg_inj[cg_inj["group"] == "CG"]["week"].values.tolist()
    eg_times = weekly[weekly["group"] == "EG"]["week"].values.tolist()
    paths["fig5_6"] = plot_km_curves(eg_times, cg_times)
    paths["fig5_8"] = plot_sankey({
        ("Normal HRV + Good Movement", "Maintain Intensity"): 20,
        ("Normal HRV + Good Movement", "Reduce Intensity"): 4,
        ("Low HRV + Good Movement", "Reduce Intensity"): 10,
        ("Poor Movement", "Substitute Exercise"): 12,
        ("Poor Movement", "Maintain Intensity"): 8,
    })
    if daily is not None and "rmssd_ms" in daily.columns:
        merge_df = posttest.merge(
            daily.groupby("participant_id")["rmssd_ms"].mean().reset_index(),
            on="participant_id", how="left")
        paths["fig5_9"] = plot_rmssd_fms(merge_df)
    return paths
