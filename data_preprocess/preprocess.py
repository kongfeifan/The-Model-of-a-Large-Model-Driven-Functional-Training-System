# -*- coding: utf-8 -*-
"""
Data Preprocessing Main Pipeline
==========================================
Corresponding to paper section 3.1. Cleans, extracts, and normalizes
multimodal raw data into a unified state vector consumed by the decision
engine (LLM).

Pipeline:
1. Load raw/synthetic data
2. Clean (missing values, outliers, attendance filtering)
3. Feature extraction (HRV / biomechanics / workload)
4. Normalization (z-score)
5. Assemble state dictionaries (for RAG and decision engine)
6. Output processed CSV
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import (ATTENDANCE_MIN_RATE, INTERVENTION_WEEKS,
                    PROCESSED_DAILY_CSV, PROCESSED_WEEKLY_CSV,
                    RAW_DATA_DIR, SESSIONS_PER_WEEK, SYNTHETIC_RAW_CSV,
                    RESULTS_CSV)
from utils import get_logger, save_json

logger = get_logger("osits.preprocess")


# ============================ Data Loading ============================
def load_dataset(raw_csv=None, results_csv=None,
                 daily_csv=None, weekly_csv=None) -> Dict[str, pd.DataFrame]:
    """
    Load the dataset. If raw data does not exist, generate synthetic data.
    """
    raw_csv = raw_csv or SYNTHETIC_RAW_CSV
    results_csv = results_csv or RESULTS_CSV
    daily_csv = daily_csv or PROCESSED_DAILY_CSV
    weekly_csv = weekly_csv or PROCESSED_WEEKLY_CSV

    if not os.path.exists(raw_csv):
        from data_preprocess.generate_synthetic_data import generate_all
        logger.info("Raw data not found, auto-generating synthetic dataset ...")
        generate_all()
    return {
        "baseline": pd.read_csv(raw_csv),
        "daily": pd.read_csv(daily_csv),
        "weekly": pd.read_csv(weekly_csv),
        "posttest": pd.read_csv(results_csv),
    }


# ============================ Data Cleaning ============================
def clean_data(dfs: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Data cleaning: missing-value handling and attendance filtering."""
    baseline = dfs["baseline"].copy()
    daily = dfs["daily"].copy()
    weekly = dfs["weekly"].copy()
    posttest = dfs["posttest"].copy()

    # 1. Drop participants with missing key fields
    baseline = baseline.dropna(subset=["bmi", "fms_baseline"])
    valid_ids = set(baseline["participant_id"])
    daily = daily[daily["participant_id"].isin(valid_ids)]
    weekly = weekly[weekly["participant_id"].isin(valid_ids)]
    posttest = posttest[posttest["participant_id"].isin(valid_ids)]

    # 2. Attendance filtering (paper exclusion: attendance < 80% dropped)
    total_expected = INTERVENTION_WEEKS * SESSIONS_PER_WEEK
    attend_stats = (
        daily.groupby("participant_id")["attended"].sum() / total_expected
    ).reset_index(name="attendance_rate")
    keep_ids = set(attend_stats[attend_stats["attendance_rate"] >= ATTENDANCE_MIN_RATE]["participant_id"])
    if len(keep_ids) < len(valid_ids):
        logger.info("Attendance >= %.0f%% filter removed %d participants",
                    ATTENDANCE_MIN_RATE * 100, len(valid_ids - keep_ids))
    baseline = baseline[baseline["participant_id"].isin(keep_ids)]
    daily = daily[daily["participant_id"].isin(keep_ids)]
    weekly = weekly[weekly["participant_id"].isin(keep_ids)]
    posttest = posttest[posttest["participant_id"].isin(keep_ids)]

    return {"baseline": baseline, "daily": daily,
            "weekly": weekly, "posttest": posttest}


# ============================ Feature Engineering ============================
def _zscore(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Apply z-score normalization to the given columns."""
    df = df.copy()
    for c in cols:
        if c in df.columns:
            mu, sd = df[c].mean(), df[c].std()
            df[f"{c}_z"] = (df[c] - mu) / (sd + 1e-8)
    return df


def build_state_vector(participant_row: pd.Series,
                       daily_row: pd.Series = None) -> Dict:
    """
    Assemble the state vector of a single athlete
    (paper section 3.1 State Space Representation).

    State = biomechanical features + physiological state + knowledge graph
    embedding (injected by the KG module).
    """
    state = {
        # ---- Static athlete profile ----
        "participant_id": int(participant_row.get("participant_id", 0)),
        "group": str(participant_row.get("group", "")),
        "sport": str(participant_row.get("sport", "")),
        "age": float(participant_row.get("age", 20)),
        "bmi": float(participant_row.get("bmi", 30.0)),
        "weight_kg": float(participant_row.get("weight_kg", 95.0)),
        "height_cm": float(participant_row.get("height_cm", 183.0)),

        # ---- Physiological state (HRV) ----
        "hrv_baseline_rmssd": float(participant_row.get("hrv_baseline_rmssd", 48.0)),
    }
    if daily_row is not None:
        state.update({
            "hrv_ratio": float(daily_row.get("hrv_ratio", 1.0)),
            "rmssd_ms": float(daily_row.get("rmssd_ms", 48.0)),
            "knee_valgus_deg": float(daily_row.get("knee_valgus_deg", 3.0)),
            "cop_variance": float(daily_row.get("cop_variance", 4.0)),
            "motion_error_rate": float(daily_row.get("motion_error_rate", 0.05)),
            "rpe": int(daily_row.get("rpe", 13)),
            "week": int(daily_row.get("week", 1)),
            "session": int(daily_row.get("session", 1)),
        })
    return state


# ============================ Main Pipeline ============================
def run_preprocess(raw_csv=None, save: bool = True) -> Dict[str, pd.DataFrame]:
    """
    Run the full preprocessing pipeline.
    Returns a cleaned, normalized DataFrame dictionary.
    """
    logger.info("===== Data preprocessing started =====")
    dfs = load_dataset(raw_csv)
    dfs = clean_data(dfs)

    # Apply z-score normalization to continuous metrics
    z_cols = ["bmi", "fms_baseline", "ybt_baseline", "cmj_baseline",
              "t_test_baseline", "rmssd_ms", "knee_valgus_deg",
              "cop_variance", "weekly_acwr"]
    for key in ("baseline", "daily", "weekly"):
        dfs[key] = _zscore(dfs[key], z_cols)

    # Save normalized data (optional)
    if save:
        dfs["baseline"].to_csv(SYNTHETIC_RAW_CSV, index=False)
        dfs["daily"].to_csv(PROCESSED_DAILY_CSV, index=False)
        dfs["weekly"].to_csv(PROCESSED_WEEKLY_CSV, index=False)
        dfs["posttest"].to_csv(RESULTS_CSV, index=False)

    logger.info("Preprocessing complete: %d participants", len(dfs["baseline"]))
    return dfs


def participant_state_lookup(dfs: Dict[str, pd.DataFrame],
                             participant_id: int,
                             week: int = 1,
                             session: int = 1) -> Dict:
    """Look up a state vector by participant and time point."""
    baseline = dfs["baseline"]
    daily = dfs["daily"]
    prow = baseline[baseline["participant_id"] == participant_id]
    if prow.empty:
        raise ValueError(f"Participant {participant_id} does not exist")
    drow = daily[(daily["participant_id"] == participant_id) &
                 (daily["week"] == week) &
                 (daily["session"] == session)]
    daily_row = drow.iloc[0] if not drow.empty else None
    return build_state_vector(prow.iloc[0], daily_row)
