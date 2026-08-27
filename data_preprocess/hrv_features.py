# -*- coding: utf-8 -*-
"""
HRV (Heart Rate Variability) Feature Computation
==========================================
Corresponding to paper section 3.1:

    HRV is modeled with non-linear dynamics, using Poincare plot
    analysis to derive short-term variability SD1 and long-term
    variability SD2.

This module implements:
- Basic cleaning of RR-interval series (abnormal interval removal)
- Time-domain metrics: RMSSD, SDNN, meanNN, pNN50
- Non-linear metrics: Poincare SD1 / SD2, SD1/SD2 ratio
- Frequency-domain metrics (optional): LF / HF / LF:HF
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


def clean_rr_intervals(rr: List[float],
                       min_rr: float = 300.0,
                       max_rr: float = 2000.0) -> np.ndarray:
    """
    Clean an RR-interval series (unit: ms).
    Remove physiologically impossible intervals (<300ms or >2000ms), then
    apply 3-sigma filtering.
    """
    arr = np.asarray(rr, dtype=float)
    arr = arr[(arr >= min_rr) & (arr <= max_rr)]
    if len(arr) == 0:
        return arr
    mean, std = arr.mean(), arr.std()
    arr = arr[(arr >= mean - 3 * std) & (arr <= mean + 3 * std)]
    return arr


def rmssd(rr: np.ndarray) -> float:
    """Root Mean Square of Successive Differences; reflects parasympathetic activity."""
    if len(rr) < 2:
        return 0.0
    diffs = np.diff(rr)
    return float(np.sqrt(np.mean(diffs ** 2)))


def sdnn(rr: np.ndarray) -> float:
    """Standard deviation of all NN intervals."""
    if len(rr) < 2:
        return 0.0
    return float(np.std(rr, ddof=1))


def mean_nn(rr: np.ndarray) -> float:
    """Mean NN interval."""
    return float(np.mean(rr)) if len(rr) else 0.0


def pnn50(rr: np.ndarray) -> float:
    """Percentage of successive NN interval differences > 50ms."""
    if len(rr) < 2:
        return 0.0
    diffs = np.abs(np.diff(rr))
    return float(np.mean(diffs > 50.0) * 100.0)


def poincare_sd1_sd2(rr: np.ndarray) -> Tuple[float, float]:
    """
    Poincare plot analysis:
        SD1 = sqrt(0.5) * std(RR[i+1] - RR[i])   # short-term variability
        SD2 = sqrt(2 * SDNN^2 - 0.5 * SDSD^2)    # long-term variability
    """
    if len(rr) < 3:
        return 0.0, 0.0
    diffs = np.diff(rr)
    sdsd = float(np.std(diffs, ddof=1))
    sdnn_val = sdnn(rr)
    sd1 = float(np.sqrt(0.5) * sdsd)
    sd2_sq = 2 * sdnn_val ** 2 - 0.5 * sdsd ** 2
    sd2 = float(np.sqrt(max(sd2_sq, 0.0)))
    return sd1, sd2


def spectral_bands(rr: np.ndarray, fs_hz: float = 4.0,
                   low_lf: float = 0.04, high_lf: float = 0.15,
                   low_hf: float = 0.15, high_hf: float = 0.4,
                   detrend: bool = True) -> Tuple[float, float, float]:
    """
    Frequency-domain metrics: estimate LF / HF power via Welch PSD.
    Returns (LF_power, HF_power, LF_HF_ratio).
    Returns (0,0,0) if scipy is unavailable.
    """
    try:
        from scipy import signal
    except ImportError:
        return 0.0, 0.0, 0.0
    rr = np.asarray(rr, dtype=float)
    if len(rr) < 16:
        return 0.0, 0.0, 0.0
    if detrend:
        rr = signal.detrend(rr)
    freqs, psd = signal.welch(rr, fs=fs_hz, nperseg=min(64, len(rr)))
    lf_mask = (freqs >= low_lf) & (freqs < high_lf)
    hf_mask = (freqs >= low_hf) & (freqs < high_hf)
    # Compatible with numpy < 2.0 (np.trapz) and >= 2.0 (np.trapezoid)
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    lf = float(_trapz(psd[lf_mask], freqs[lf_mask])) if lf_mask.any() else 0.0
    hf = float(_trapz(psd[hf_mask], freqs[hf_mask])) if hf_mask.any() else 0.0
    ratio = float(lf / hf) if hf > 1e-9 else 0.0
    return lf, hf, ratio


def compute_hrv_features(rr: List[float]) -> dict:
    """
    Compute the complete HRV feature dictionary. Input: RR-interval series (ms).
    Output includes all HRV metrics used in the paper.
    """
    rr_clean = clean_rr_intervals(rr)
    sd1, sd2 = poincare_sd1_sd2(rr_clean)
    lf, hf, lf_hf = spectral_bands(rr_clean)
    return {
        "n_rr": int(len(rr_clean)),
        "mean_nn_ms": mean_nn(rr_clean),
        "sdnn_ms": sdnn(rr_clean),
        "rmssd_ms": rmssd(rr_clean),
        "pnn50_pct": pnn50(rr_clean),
        "sd1_ms": sd1,          # short-term variability
        "sd2_ms": sd2,          # long-term variability
        "sd1_sd2_ratio": float(sd1 / sd2) if sd2 > 1e-9 else 0.0,
        "lf_power": lf,
        "hf_power": hf,
        "lf_hf_ratio": lf_hf,
    }


def hrv_baseline_percent(current: float, baseline: float) -> float:
    """Current HRV as a percentage of the personal baseline (for the traffic light)."""
    if baseline <= 0:
        return 1.0
    return float(current / baseline)
