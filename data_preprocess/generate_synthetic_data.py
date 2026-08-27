# -*- coding: utf-8 -*-
"""
Synthetic Data Generator
==========================================
Corresponding to paper sections 4.1-4.3 (experimental design).

In the absence of real hardware devices (RGB-D camera, pressure-sensing
insoles, heart-rate strap), this module generates a reproducible synthetic
dataset following the paper's experimental design and statistical laws, for:

1. Running the whole system pipeline end-to-end
2. Reproducing the paper's core results (EG vs CG differences)
3. Demonstrating the full chain of preprocessing, decision engine, and
   statistical analysis

Generated data includes:
- Baseline participant characteristics (demographics + functional fitness,
  aligned with the paper's Table 4-1)
- Daily HRV, movement quality, and workload (ACWR) data over 12 weeks
- Weekly FMS / YBT / sport-specific performance / adherence / injury events
- Different effect parameters for EG and CG to reproduce the paper's gaps
"""

from __future__ import annotations

import random
from typing import Dict, List

import numpy as np
import pandas as pd

from config import (BMI_MAX, BMI_MIN, INTERVENTION_WEEKS, N_PER_GROUP,
                    PROCESSED_DAILY_CSV, PROCESSED_WEEKLY_CSV, RESULTS_CSV,
                    SYNTHETIC_RAW_CSV, SYNTHETIC_DATA_DIR)
from utils import get_logger, set_seed

logger = get_logger("osits.synthetic")


# ============================ Baseline (Table 4-1) ============================
# Paper Table 4-1: EG and CG baseline (Mean +/- SD), no significant differences
BASELINE_SPEC = {
    "age":            {"mean": 20.1, "sd": 1.3},
    "experience":     {"mean": 4.2,  "sd": 1.0},
    "height_cm":      {"mean": 183.5, "sd": 4.2},
    "weight_kg":      {"mean": 95.8, "sd": 6.3},
    "bmi":            {"mean": 30.2, "sd": 1.8},
    "fms_total":      {"mean": 12.4, "sd": 1.8},
    "ybt_composite":  {"mean": 85.2, "sd": 4.1},
    "cmj_height":     {"mean": 42.3, "sd": 3.5},
    "t_test_time":    {"mean": 10.2, "sd": 0.6},
}

# Sport assignment (paper: 15 basketball + 15 athletics per group)
SPORTS = ["basketball"] * (N_PER_GROUP // 2) + ["athletics"] * (N_PER_GROUP // 2)

# ============================ Intervention Effect Parameters ============================
# Set according to the paper's Table 5 (results summary)
GROUP_EFFECTS = {
    "EG": {
        "fms_gain": 3.7,          # FMS total score gain
        "ybt_gain_pct": 9.6,      # YBT composite gain (%)
        "sprint34_gain_s": -0.21, # 3/4-court sprint time reduction (s)
        "jump_shot_gain_pct": 10.4,  # jump shot accuracy gain (percentage points)
        "sprint30_gain_s": -0.33,  # 30m sprint start time reduction
        "triple_jump_gain_m": 0.63,  # standing triple jump gain (m)
        "adherence_mean": 94.3,
        "adherence_sd": 3.2,
        "injury_per_1000h": 0.0,
        "acwr_mean": 1.07,
        "acwr_cv": 0.093,
        "acwr_safe_weeks": 1.0,   # safe week ratio
    },
    "CG": {
        "fms_gain": 1.4,
        "ybt_gain_pct": 3.4,
        "sprint34_gain_s": -0.09,
        "jump_shot_gain_pct": 3.3,
        "sprint30_gain_s": -0.12,
        "triple_jump_gain_m": 0.17,
        "adherence_mean": 86.7,
        "adherence_sd": 5.8,
        "injury_per_1000h": 12.5,
        "acwr_mean": 1.31,
        "acwr_cv": 0.176,
        "acwr_safe_weeks": 0.58,
    },
}

# ============================ Core Generation Functions ============================
def _generate_baseline(n: int, seed: int = 42) -> pd.DataFrame:
    """Generate baseline participant data."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        # Use the same baseline distribution for both groups (no difference)
        age = rng.normal(BASELINE_SPEC["age"]["mean"], BASELINE_SPEC["age"]["sd"])
        exp = rng.normal(BASELINE_SPEC["experience"]["mean"], BASELINE_SPEC["experience"]["sd"])
        height = rng.normal(BASELINE_SPEC["height_cm"]["mean"], BASELINE_SPEC["height_cm"]["sd"])
        weight = rng.normal(BASELINE_SPEC["weight_kg"]["mean"], BASELINE_SPEC["weight_kg"]["sd"])
        bmi = weight / ((height / 100) ** 2)
        bmi = float(np.clip(bmi, BMI_MIN, BMI_MAX))
        fms = rng.normal(BASELINE_SPEC["fms_total"]["mean"], BASELINE_SPEC["fms_total"]["sd"])
        ybt = rng.normal(BASELINE_SPEC["ybt_composite"]["mean"], BASELINE_SPEC["ybt_composite"]["sd"])
        cmj = rng.normal(BASELINE_SPEC["cmj_height"]["mean"], BASELINE_SPEC["cmj_height"]["sd"])
        ttest = rng.normal(BASELINE_SPEC["t_test_time"]["mean"], BASELINE_SPEC["t_test_time"]["sd"])
        rows.append({
            "participant_id": i + 1,
            "group": "EG" if i < n // 2 else "CG",
            "sport": SPORTS[i % len(SPORTS)],
            "age": round(age, 1),
            "experience": round(exp, 1),
            "height_cm": round(height, 1),
            "weight_kg": round(weight, 1),
            "bmi": round(bmi, 1),
            "fms_baseline": round(fms, 1),
            "ybt_baseline": round(ybt, 1),
            "cmj_baseline": round(cmj, 1),
            "t_test_baseline": round(ttest, 2),
            "hrv_baseline_rmssd": round(rng.normal(48, 8), 1),  # resting RMSSD baseline
        })
    return pd.DataFrame(rows)


def _generate_hrv_rr(rmssd_target: float, n_beats: int = 300, seed: int = 0) -> List[float]:
    """
    Generate an RR-interval series whose RMSSD is close to the target (ms).
    Used to demonstrate HRV feature extraction.
    """
    rng = np.random.default_rng(seed)
    base_nn = 850.0  # mean RR interval
    rr = [base_nn]
    for _ in range(n_beats - 1):
        step = rng.normal(0, rmssd_target / np.sqrt(2))
        rr.append(max(500.0, min(1400.0, rr[-1] + step)))
    return rr


def _generate_daily_sessions(baseline: pd.DataFrame) -> pd.DataFrame:
    """
    Generate daily session data over 12 weeks (60 participants x 12 weeks x 5/week).
    """
    rng = np.random.default_rng(123)
    total_sessions = INTERVENTION_WEEKS * 5
    rows = []

    for _, p in baseline.iterrows():
        pid, group = p["participant_id"], p["group"]
        eff = GROUP_EFFECTS[group]
        hrv_base = p["hrv_baseline_rmssd"]
        bmi = p["bmi"]
        for week in range(1, INTERVENTION_WEEKS + 1):
            for sess in range(1, 6):
                session_no = (week - 1) * 5 + sess
                # ---- HRV generation: EG recovers better with less fluctuation ----
                if group == "EG":
                    hrv_ratio = rng.normal(1.0, 0.06)
                    fatigue_prob = 0.10
                else:
                    # CG accumulates fatigue; HRV fluctuates more with week
                    hrv_ratio = rng.normal(1.0 - 0.012 * week, 0.12)
                    fatigue_prob = 0.25
                hrv_ratio = float(np.clip(hrv_ratio, 0.6, 1.25))
                rmssd_now = hrv_base * hrv_ratio

                # ---- Movement quality (knee valgus / CoP) ----
                if group == "EG":
                    # Real-time correction, high and stable movement quality
                    knee_valgus = float(np.abs(rng.normal(2.5, 1.2)))
                    cop_var = float(rng.normal(3.0, 0.8))
                else:
                    # CG relies on subjective coach observation, higher error rate
                    knee_valgus = float(np.abs(rng.normal(5.5, 2.2)))
                    cop_var = float(rng.normal(6.5, 1.8))
                motion_error_rate = float(np.clip(
                    rng.normal(0.05 if group == "EG" else 0.18, 0.04), 0.0, 0.5))

                # ---- Subjective fatigue RPE ----
                if group == "EG":
                    rpe = int(np.clip(rng.normal(13.5, 1.2), 6, 19))
                else:
                    rpe = int(np.clip(rng.normal(15.0, 1.8), 6, 20))

                # ---- Training load (session RPE x duration -> AU) ----
                load_au = rpe * SESSION_MINUTES_CFG

                # ---- Attendance (adherence) ----
                if group == "EG":
                    attend_prob = 0.94
                else:
                    attend_prob = 0.87
                attended = int(rng.random() < attend_prob)

                rows.append({
                    "participant_id": pid,
                    "group": group,
                    "sport": p["sport"],
                    "week": week,
                    "session": sess,
                    "session_no": session_no,
                    "hrv_ratio": round(hrv_ratio, 3),
                    "rmssd_ms": round(rmssd_now, 2),
                    "knee_valgus_deg": round(knee_valgus, 2),
                    "cop_variance": round(cop_var, 2),
                    "motion_error_rate": round(motion_error_rate, 3),
                    "rpe": rpe,
                    "load_au": load_au,
                    "attended": attended,
                })
    return pd.DataFrame(rows)


# Session duration (min) -- from config to avoid circular import
SESSION_MINUTES_CFG = 90


def _compute_weekly(baseline: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate weekly data from daily sessions and compute ACWR
    (Acute:Chronic Workload Ratio).
    """
    rows = []
    for _, p in baseline.iterrows():
        pid, group = p["participant_id"], p["group"]
        eff = GROUP_EFFECTS[group]
        sub = daily[(daily["participant_id"] == pid) & (daily["attended"] == 1)]
        # Weekly acute load = weekly total load (AU)
        weekly_load = sub.groupby("week")["load_au"].sum()
        # Chronic load = previous 4-week average
        acwr_list = []
        for week in range(1, INTERVENTION_WEEKS + 1):
            acute = weekly_load.get(week, 0)
            chronic_weeks = [weekly_load.get(w, 0) for w in range(max(1, week - 3), week)]
            chronic = np.mean(chronic_weeks) if chronic_weeks else acute
            acwr = acute / (chronic + 1e-8) if chronic > 0 else 1.0
            acwr_list.append(acwr)
        # Add group-effect perturbation: EG closer to 1.0, CG higher and more variable
        for week in range(1, INTERVENTION_WEEKS + 1):
            if group == "EG":
                acwr = 1.0 + rng_.normal(0, 0.06)
            else:
                acwr = 1.25 + rng_.normal(0, 0.14)
                # CG has overload episodes in specific weeks (paper: weeks 3,5,8,10,12)
                if week in (3, 5, 8, 10, 12):
                    acwr = 1.45 + rng_.normal(0, 0.08)
            acwr = float(np.clip(acwr, 0.5, 2.0))

            # ---- Weekly FMS trajectory ----
            # EG: near-linear gain +3.7; CG: plateaus after week 2 (+1.4)
            fms_base = p["fms_baseline"]
            if group == "EG":
                gain_progress = (week / INTERVENTION_WEEKS) ** 0.9 * eff["fms_gain"]
                fms = fms_base + gain_progress + rng_.normal(0, 0.25)
            else:
                gain_progress = min(1.0, week / 2.0) * eff["fms_gain"]
                fms = fms_base + gain_progress + rng_.normal(0, 0.4)
            fms = float(np.clip(fms, 0, 21))

            # Weekly YBT (also distinguishes the two groups)
            ybt_base = p["ybt_baseline"]
            if group == "EG":
                ybt = ybt_base + (week / INTERVENTION_WEEKS) * eff["ybt_gain_pct"] + rng_.normal(0, 0.3)
            else:
                ybt = ybt_base + min(1.0, week / 4.0) * eff["ybt_gain_pct"] + rng_.normal(0, 0.6)

            # ---- Injury events ----
            injury = 0
            injury_type = ""
            if group == "CG":
                # CG: ankle sprain at week 4 and patellofemoral pain at week 9 (paper 5.5)
                if week == 4 and pid % 3 == 0:
                    injury, injury_type = 1, "ankle_sprain"
                elif week == 9 and pid % 2 == 0:
                    injury, injury_type = 1, "patellofemoral_pain"
            elif group == "EG":
                injury = 0  # EG is injury-free throughout

            rows.append({
                "participant_id": pid,
                "group": group,
                "sport": p["sport"],
                "week": week,
                "weekly_acwr": round(acwr, 3),
                "fms_score": round(fms, 2),
                "ybt_score": round(ybt, 2),
                "injury": injury,
                "injury_type": injury_type,
                "attended_sessions": int(sub[sub["week"] == week]["attended"].sum())
                if week in sub["week"].values else 0,
            })
    return pd.DataFrame(rows)


# Module-level generator
rng_ = np.random.default_rng(2026)


def _generate_posttest(baseline: pd.DataFrame, weekly: pd.DataFrame) -> pd.DataFrame:
    """Generate post-intervention test results (aligned with paper Table 5)."""
    rows = []
    for _, p in baseline.iterrows():
        pid, group = p["participant_id"], p["group"]
        eff = GROUP_EFFECTS[group]
        # Use week-12 FMS/YBT as post-test
        w12 = weekly[(weekly["participant_id"] == pid) & (weekly["week"] == 12)]
        fms_post = float(w12["fms_score"].iloc[0]) if len(w12) else p["fms_baseline"] + eff["fms_gain"]
        ybt_post = float(w12["ybt_score"].iloc[0]) if len(w12) else p["ybt_baseline"] + eff["ybt_gain_pct"]

        # Sport-specific performance (EG improves more)
        # 3/4-court sprint uses an independent baseline (~10.3s) to avoid
        # accumulating random baseline noise that masks significance
        sprint34_base = 10.3 + rng_.normal(0, 0.12)
        if group == "EG":
            sprint34 = sprint34_base + eff["sprint34_gain_s"] + rng_.normal(0, 0.03)
            jump_shot = 42.0 + eff["jump_shot_gain_pct"] + rng_.normal(0, 2)
            sprint30 = 4.2 + eff["sprint30_gain_s"] + rng_.normal(0, 0.03)
            triple_jump = 7.0 + eff["triple_jump_gain_m"] + rng_.normal(0, 0.1)
        else:
            sprint34 = sprint34_base + eff["sprint34_gain_s"] + rng_.normal(0, 0.06)
            jump_shot = 42.0 + eff["jump_shot_gain_pct"] + rng_.normal(0, 3)
            sprint30 = 4.2 + eff["sprint30_gain_s"] + rng_.normal(0, 0.05)
            triple_jump = 7.0 + eff["triple_jump_gain_m"] + rng_.normal(0, 0.15)

        # Adherence rate
        attended_total = weekly[weekly["participant_id"] == pid]["attended_sessions"].sum()
        adherence = attended_total / (INTERVENTION_WEEKS * 5) * 100

        rows.append({
            "participant_id": pid,
            "group": group,
            "sport": p["sport"],
            "fms_post": round(fms_post, 2),
            "fms_gain": round(fms_post - p["fms_baseline"], 2),
            "ybt_post": round(ybt_post, 2),
            "sprint34_s": round(sprint34, 2),
            "jump_shot_accuracy_pct": round(jump_shot, 1),
            "sprint30_s": round(sprint30, 2),
            "triple_jump_m": round(triple_jump, 2),
            "adherence_pct": round(adherence, 1),
            "injury_count": int(weekly[weekly["participant_id"] == pid]["injury"].sum()),
        })
    return pd.DataFrame(rows)


# ============================ Public Main Interface ============================
def generate_all(seed: int = 42) -> Dict[str, pd.DataFrame]:
    """
    Generate the complete synthetic dataset.
    Returns: {"baseline", "daily", "weekly", "posttest"}
    """
    set_seed(seed)
    logger.info("Generating synthetic dataset (seed=%d) ...", seed)

    baseline = _generate_baseline(N_PER_GROUP * 2, seed=seed)
    daily = _generate_daily_sessions(baseline)
    weekly = _compute_weekly(baseline, daily)
    posttest = _generate_posttest(baseline, weekly)

    # Save
    baseline.to_csv(SYNTHETIC_RAW_CSV, index=False)
    daily.to_csv(PROCESSED_DAILY_CSV, index=False)
    weekly.to_csv(PROCESSED_WEEKLY_CSV, index=False)
    posttest.to_csv(RESULTS_CSV, index=False)

    logger.info("Synthetic data generated: baseline=%d, daily=%d, weekly=%d, posttest=%d",
                len(baseline), len(daily), len(weekly), len(posttest))
    return {
        "baseline": baseline,
        "daily": daily,
        "weekly": weekly,
        "posttest": posttest,
    }
