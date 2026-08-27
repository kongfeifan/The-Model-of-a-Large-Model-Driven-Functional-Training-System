# -*- coding: utf-8 -*-
"""
Biomechanical Feature Computation
==========================================
Corresponding to paper section 3.1 "State Space Representation":

    Biomechanical feature vector F_bio:
    - Joint angles: e.g., knee flexion angle, hip angle
    - Asymmetry metric: left-right differences
    - Postural stability: center-of-mass (CoM) trajectory variance
    - GAF (Gramian Angular Field): encodes temporal correlation of joint angles

This module provides a numerical implementation. In the real system, RGB-D
cameras and pressure-sensing insoles provide raw data. This project supports
two input modes:
  1) simulated keypoint data (synthetic)
  2) real keypoint arrays (N x 17 x 3, 17 joints x 3 axes)
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


# 17 keypoint indices (COCO style, for real data)
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


def joint_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """
    Compute the angle (degrees) between three points. p2 is the vertex.
    Example: knee flexion angle = angle(hip, knee, ankle)
    """
    v1 = np.asarray(p1, dtype=float) - np.asarray(p2, dtype=float)
    v2 = np.asarray(p3, dtype=float) - np.asarray(p2, dtype=float)
    cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def knee_flexion_angle(hip: np.ndarray, knee: np.ndarray, ankle: np.ndarray) -> float:
    """Knee flexion angle (hip-knee-ankle, vertex at knee)."""
    return joint_angle(hip, knee, ankle)


def knee_valgus_angle(hip_l: np.ndarray, knee_l: np.ndarray, ankle_l: np.ndarray,
                      hip_r: np.ndarray, knee_r: np.ndarray, ankle_r: np.ndarray) -> float:
    """
    Knee valgus angle (frontal plane projection angle, FPPA) estimation.
    Uses the angle between the ankle->knee vector and the vertical (Y) axis
    as the frontal-plane deviation, averaged across both legs. In a normal
    standing posture this angle is close to 0; it increases when the knee
    collapses inward. Positive values indicate valgus/collapse tendency.
    """
    def _frontal_angle(hip, knee, ankle):
        # Frontal plane = X (lateral) x Y (vertical)
        v = knee - ankle            # ankle -> knee
        lateral = abs(float(v[0]))  # lateral offset
        vertical = abs(float(v[1])) + 1e-8  # vertical component
        return float(np.degrees(np.arctan2(lateral, vertical)))

    left_angle = _frontal_angle(hip_l, knee_l, ankle_l)
    right_angle = _frontal_angle(hip_r, knee_r, ankle_r)
    # Sign: if the right knee's lateral displacement relative to the right
    # ankle is larger than the left, judge it as right-knee collapse (positive)
    lateral_r = abs(float(np.asarray(knee_r)[0] - np.asarray(ankle_r)[0]))
    lateral_l = abs(float(np.asarray(knee_l)[0] - np.asarray(ankle_l)[0]))
    sign = 1.0 if lateral_r >= lateral_l else -1.0
    return sign * (left_angle + right_angle) / 2.0


def center_of_mass(poses: np.ndarray) -> np.ndarray:
    """
    Center-of-mass (CoM) estimation: midpoint sequence of the two hip points.
    poses: (T, 17, 3)
    Returns: (T, 3)
    """
    left_hip = poses[:, 11, :]
    right_hip = poses[:, 12, :]
    return (left_hip + right_hip) / 2.0


def center_of_pressure_variance(cop_trajectory: np.ndarray) -> float:
    """
    Center-of-pressure (CoP) trajectory variance -- postural stability metric.
    Larger variance indicates worse balance.
    """
    return float(np.var(cop_trajectory, axis=0).sum())


def asymmetry_metric(left_series: np.ndarray, right_series: np.ndarray) -> float:
    """
    Left-right asymmetry metric (0-1):
        asymmetry = |mean(L) - mean(R)| / (|mean(L)| + |mean(R)| + eps)
    """
    ml, mr = float(np.mean(left_series)), float(np.mean(right_series))
    denom = abs(ml) + abs(mr) + 1e-8
    return float(abs(ml - mr) / denom)


def gramian_angular_field(series: np.ndarray, window: int = 30) -> np.ndarray:
    """
    GAF (Gramian Angular Field) encoding:
    Encodes a 1-D time series into a 2-D image for temporal correlation
    processing by LLM/CNN.
    Corresponds to the paper: "We compute the Gramian Angular Field (GAF)
    to encode temporal correlations of joint angles".
    """
    s = np.asarray(series, dtype=float)
    s = (s - s.min()) / (s.max() - s.min() + 1e-8) * 2 - 1  # normalize to [-1,1]
    # Polar coordinate encoding
    theta = np.arccos(s)
    # GAF (summation form)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    gaf = cos_t[:, None] * cos_t[None, :] - sin_t[:, None] * sin_t[None, :]
    if gaf.shape[0] > window:
        # Sliding-window mean downsampling to window x window (slice rows and cols)
        step = gaf.shape[0] // window
        gaf = gaf[: step * window, : step * window].reshape(
            window, step, window, step).mean(axis=(1, 3))
    return gaf


def compute_biomechanical_features(poses: np.ndarray) -> dict:
    """
    Compute biomechanical features from a keypoint sequence (T, 17, 3).
    Returns a feature dictionary.
    """
    T = poses.shape[0]
    # Knee flexion angle sequences (left and right)
    left_knee_seq = np.array([
        knee_flexion_angle(poses[t, 11], poses[t, 13], poses[t, 15])
        for t in range(T)])
    right_knee_seq = np.array([
        knee_flexion_angle(poses[t, 12], poses[t, 14], poses[t, 16])
        for t in range(T)])
    # Knee valgus angle sequence
    valgus_seq = np.array([
        knee_valgus_angle(poses[t, 11], poses[t, 13], poses[t, 15],
                          poses[t, 12], poses[t, 14], poses[t, 16])
        for t in range(T)])
    # Center-of-mass trajectory
    com = center_of_mass(poses)
    # CoP variance (approximated by CoM)
    cop_var = center_of_pressure_variance(com)
    # Asymmetry
    asym = asymmetry_metric(left_knee_seq, right_knee_seq)
    # GAF encoding (using the left knee flexion angle sequence)
    gaf = gramian_angular_field(left_knee_seq)

    features = {
        "mean_knee_flexion_left_deg": float(left_knee_seq.mean()),
        "mean_knee_flexion_right_deg": float(right_knee_seq.mean()),
        "max_knee_valgus_deg": float(np.max(np.abs(valgus_seq))),
        "mean_knee_valgus_deg": float(np.mean(np.abs(valgus_seq))),
        "cop_variance": float(cop_var),
        "asymmetry_index": float(asym),
        "com_sd": float(com.std(axis=0).mean()),
        "knee_valgus_deg": float(np.max(np.abs(valgus_seq))),  # shared with traffic light
        "gaf_shape": gaf.shape,
    }
    return features
