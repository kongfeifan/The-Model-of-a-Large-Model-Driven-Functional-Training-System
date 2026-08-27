# -*- coding: utf-8 -*-
"""
Traffic-Light Safety Mechanism (Safety Light Gate)
==========================================
Corresponding to paper section 4.3.2 "Intensity Control Mechanism":

- Green: HRV normal and movement quality high -> execute the planned session
- Yellow: real-time HR above the ceiling / motion error rate > 15% / mild HRV
          suppression -> automatically reduce the next set intensity by 10-15%
- Red: high-risk movements (knee valgus > 8 deg) / RPE > 17 / severe HRV
       suppression -> forcibly pause, switch to non-weight-bearing core
       activation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from config import (HEART_RATE_CEILING, HRV_RED_RATIO, HRV_YELLOW_RATIO,
                    KNEE_VALGUS_HALT_DEG, KNEE_VALGUS_WARN_DEG,
                    MAX_HEART_RATE, MOTION_ERROR_RATE_YELLOW, RPE_HALT)
from utils import get_logger

logger = get_logger("osits.safety")


@dataclass
class SafetyDecision:
    """Traffic-light decision result."""
    light_state: str        # Green / Yellow / Red
    triggered_reasons: list
    message: str
    suggested_action: str   # maintain / reduce / substitute / halt


def evaluate_light_state(state: Dict,
                         hrv_ratio: Optional[float] = None,
                         heart_rate: Optional[float] = None,
                         knee_valgus_deg: Optional[float] = None,
                         motion_error_rate: Optional[float] = None,
                         rpe: Optional[int] = None) -> SafetyDecision:
    """
    Comprehensively evaluate the traffic-light state.

    Priority: Red > Yellow > Green
    Any Red condition -> Red; otherwise any Yellow condition -> Yellow.
    """
    reasons = []

    # Extract from state (if not passed separately)
    hrv_ratio = hrv_ratio if hrv_ratio is not None else state.get("hrv_ratio", 1.0)
    heart_rate = heart_rate if heart_rate is not None else state.get("heart_rate", None)
    knee_valgus = knee_valgus_deg if knee_valgus_deg is not None \
        else state.get("knee_valgus_deg", 0.0)
    err_rate = motion_error_rate if motion_error_rate is not None \
        else state.get("motion_error_rate", 0.0)
    rpe = rpe if rpe is not None else state.get("rpe", 13)

    # ---- Red evaluation ----
    if knee_valgus > KNEE_VALGUS_HALT_DEG:
        reasons.append(f"Knee valgus {knee_valgus:.1f} deg > {KNEE_VALGUS_HALT_DEG} deg (high risk)")
    if rpe > RPE_HALT:
        reasons.append(f"RPE {rpe} > {RPE_HALT} (excessive subjective fatigue)")
    if hrv_ratio < HRV_RED_RATIO:
        reasons.append(f"HRV ratio {hrv_ratio:.2f} < {HRV_RED_RATIO} (severely insufficient recovery)")
    if heart_rate is not None and heart_rate > MAX_HEART_RATE * HEART_RATE_CEILING:
        reasons.append(f"HR {heart_rate} exceeds the ceiling {int(MAX_HEART_RATE * HEART_RATE_CEILING)}")

    if reasons:
        return SafetyDecision(
            light_state="Red", triggered_reasons=reasons,
            message="High-risk signals detected, forcibly pause the current "
                    "exercise and switch to non-weight-bearing core activation "
                    "(dead bug / plank).",
            suggested_action="halt")

    # ---- Yellow evaluation ----
    if knee_valgus > KNEE_VALGUS_WARN_DEG:
        reasons.append(f"Knee valgus {knee_valgus:.1f} deg > {KNEE_VALGUS_WARN_DEG} deg (warning)")
    if err_rate > MOTION_ERROR_RATE_YELLOW:
        reasons.append(f"Motion error rate {err_rate:.0%} > {MOTION_ERROR_RATE_YELLOW:.0%}")
    if hrv_ratio < HRV_YELLOW_RATIO:
        reasons.append(f"HRV ratio {hrv_ratio:.2f} < {HRV_YELLOW_RATIO} (mild fatigue)")

    if reasons:
        return SafetyDecision(
            light_state="Yellow", triggered_reasons=reasons,
            message="Mild warning, automatically reduce the next set intensity "
                    "by 10-15% and extend the inter-set rest.",
            suggested_action="reduce")

    # ---- Green ----
    return SafetyDecision(
        light_state="Green", triggered_reasons=[],
        message="Metrics normal, execute the planned target intensity.",
        suggested_action="maintain")
