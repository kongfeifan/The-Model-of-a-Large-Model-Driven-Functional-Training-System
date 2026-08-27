# -*- coding: utf-8 -*-
"""
Domain Rules
==========================================
Corresponding to paper sections 3.1 / 4.3.2.

Core idea: formalize evidence-based sports science into machine-decidable
explicit rules as the first line of defense (safety guardrail). All rules
are derived from:

- NSCA position statement on plyometric training:
  * Athletes weighing over 100 kg should not perform depth jumps from
    platforms higher than 18 inches (~46 cm)
  * Squats with knee flexion beyond 90 degrees are discouraged for BMI > 30
- Biomechanical risks in obese populations (Foss et al. 2012; McMillan
  et al. 2010):
  * High BMI increases the risk of patellar tendinopathy and knee OA
  * Knee valgus during landing is an ACL injury risk factor
- Safe exercise substitution mapping from the paper's experimental protocol
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np


# ============================ Data Structures ============================
@dataclass(frozen=True)
class Exercise:
    """Exercise entity (maps to the 'exercise' entity in the KG)."""
    name: str
    target_muscles: tuple              # Target muscle groups
    movement_pattern: str              # squat/hinge/lunge/push/pull/carry/core/plyo/jump
    impact_level: str                  # Impact level: low/medium/high
    is_plyometric: bool = False        # Whether it is a plyometric (high-impact) exercise
    min_bmi_limit: float = 0.0         # Upper BMI limit (0 = no limit)
    weight_limit_kg: float = 0.0       # Upper body-weight limit (0 = no limit)


@dataclass
class Rule:
    """A contraindication / safety rule."""
    rule_id: str
    description: str
    condition: Callable[[dict], bool]          # Input athlete state, return whether matched
    action: str                                # "BLOCK" or "SUBSTITUTE" or "WARN"
    substitute: Optional[str] = None           # Substitute exercise
    priority: int = 1                          # Priority, higher evaluated first


# ============================ Exercise Library ============================
# Built according to the paper's Table 4-2 (CG three-phase protocol) and the
# safe-substitution logic.
EXERCISE_LIBRARY: Dict[str, Exercise] = {
    # ---- Low-impact / foundational exercises (safe zone) ----
    "bodyweight_squat": Exercise(
        "bodyweight_squat", ("quadriceps", "glutes", "core"),
        "squat", "low", is_plyometric=False),
    "lunge": Exercise(
        "lunge", ("quadriceps", "glutes", "hamstrings"),
        "lunge", "low", is_plyometric=False),
    "push_up": Exercise(
        "push_up", ("chest", "triceps", "core"),
        "push", "low", is_plyometric=False),
    "plank": Exercise(
        "plank", ("core", "shoulders"),
        "core", "low", is_plyometric=False),
    "band_lateral_walk": Exercise(
        "band_lateral_walk", ("gluteus_medius", "hip"),
        "carry", "low", is_plyometric=False),
    "glute_bridge": Exercise(
        "glute_bridge", ("glutes", "hamstrings", "core"),
        "hinge", "low", is_plyometric=False),
    "medicine_ball_chest_pass": Exercise(
        "medicine_ball_chest_pass", ("chest", "shoulders", "core"),
        "push", "low", is_plyometric=False),
    "resistance_band_row": Exercise(
        "resistance_band_row", ("back", "biceps", "core"),
        "pull", "low", is_plyometric=False),
    "dead_bug": Exercise(
        "dead_bug", ("core", "hip"),
        "core", "low", is_plyometric=False),
    # ---- Medium impact ----
    "single_leg_rdl": Exercise(
        "single_leg_rdl", ("hamstrings", "glutes", "balance"),
        "hinge", "medium", is_plyometric=False),
    "kettlebell_swing": Exercise(
        "kettlebell_swing", ("hamstrings", "glutes", "posterior_chain"),
        "hinge", "medium", is_plyometric=False),
    "step_up": Exercise(
        "step_up", ("quadriceps", "glutes"),
        "squat", "medium", is_plyometric=False),
    # ---- High impact (plyometric, strictly filtered) ----
    "hurdle_hop": Exercise(
        "hurdle_hop", ("calves", "quads", "achilles"),
        "plyo", "high", is_plyometric=True, min_bmi_limit=30.0),
    "box_jump_30cm": Exercise(
        "box_jump_30cm", ("quads", "glutes", "power"),
        "plyo", "high", is_plyometric=True, min_bmi_limit=30.0,
        weight_limit_kg=100.0),
    "depth_jump": Exercise(
        "depth_jump", ("quads", "glutes", "power"),
        "plyo", "high", is_plyometric=True, min_bmi_limit=28.0,
        weight_limit_kg=100.0),
    "tuck_jump": Exercise(
        "tuck_jump", ("quads", "calves", "core"),
        "plyo", "high", is_plyometric=True, min_bmi_limit=30.0),
}

# ============================ Rule Library ============================
def _build_rules() -> List[Rule]:
    """Build the contraindication and safe-substitution rule library
    (paper section 4.3.2)."""
    rules: List[Rule] = []

    # ---- R1: BMI > 30 prohibits squats with knee flexion beyond 90 deg ----
    # Basis: "prohibiting squats beyond 90 deg of knee flexion for BMI >30"
    def _r1_condition(s: dict) -> bool:
        return s.get("bmi", 0) > 30.0 and \
               s.get("knee_flexion_deg", 0) > 90.0
    rules.append(Rule(
        rule_id="R1_BMI30_SQUAT90",
        description="BMI>30 prohibits squats with knee flexion beyond 90 deg "
                    "to reduce patellofemoral joint stress",
        condition=_r1_condition,
        action="SUBSTITUTE",
        substitute="glute_bridge",
        priority=5,
    ))

    # ---- R2: weight > 100kg prohibits high box jumps / depth jumps ----
    # Basis: NSCA position statement "athletes weighing over 220 lbs (~100kg)
    #         should not perform depth jumps from platforms higher than 18 inches"
    def _r2_condition(s: dict) -> bool:
        return s.get("weight_kg", 0) > 100.0 and \
               s.get("exercise") in ("depth_jump", "box_jump_30cm")
    rules.append(Rule(
        rule_id="R2_100KG_PLYO",
        description="Weight>100kg prohibits depth jumps / high box jumps to "
                    "reduce lower-limb joint impact",
        condition=_r2_condition,
        action="SUBSTITUTE",
        substitute="step_up",
        priority=5,
    ))

    # ---- R3: plyometric exercises are high risk for obese populations by default ----
    def _r3_condition(s: dict) -> bool:
        return s.get("bmi", 0) >= 28.0 and \
               s.get("exercise") in EXERCISE_LIBRARY and \
               EXERCISE_LIBRARY[s["exercise"]].is_plyometric and \
               not s.get("progressive_cleared", False)
    rules.append(Rule(
        rule_id="R3_OBESE_PLYO",
        description="Plyometrics are prohibited for obese populations (BMI>=28) "
                    "until progressive assessment is passed",
        condition=_r3_condition,
        action="SUBSTITUTE",
        substitute="step_up",
        priority=4,
    ))

    # ---- R4: knee valgus > 8 deg forces a halt of the current exercise ----
    # Basis: "knee valgus >8 deg -> forcibly pause, switch to non-weight-bearing
    #         core activation"
    def _r4_condition(s: dict) -> bool:
        return s.get("knee_valgus_deg", 0) > 8.0
    rules.append(Rule(
        rule_id="R4_VALGUS_HALT",
        description="Knee valgus >8 deg indicates high ACL/joint injury risk, "
                    "forcefully halt",
        condition=_r4_condition,
        action="BLOCK",
        substitute="dead_bug",
        priority=6,
    ))

    # ---- R5: knee valgus 5~8 deg warns and suggests substitution ----
    def _r5_condition(s: dict) -> bool:
        return 5.0 < s.get("knee_valgus_deg", 0) <= 8.0
    rules.append(Rule(
        rule_id="R5_VALGUS_WARN",
        description="Knee valgus 5-8 deg warns; switch to banded lateral walks "
                    "to strengthen the gluteus medius",
        condition=_r5_condition,
        action="WARN",
        substitute="band_lateral_walk",
        priority=3,
    ))

    # ---- R6: avoid high impact when there is a knee/ankle injury history ----
    def _r6_condition(s: dict) -> bool:
        return s.get("injury_history", False) and \
               s.get("exercise") in EXERCISE_LIBRARY and \
               EXERCISE_LIBRARY[s["exercise"]].impact_level == "high"
    rules.append(Rule(
        rule_id="R6_INJURY_HISTORY",
        description="High-impact exercises are prohibited when a knee/ankle "
                    "injury history exists",
        condition=_r6_condition,
        action="SUBSTITUTE",
        substitute="medicine_ball_chest_pass",
        priority=4,
    ))

    # ---- R7: severely low HRV (Red state) forces non-weight-bearing core ----
    def _r7_condition(s: dict) -> bool:
        return s.get("light_state", "") == "Red"
    rules.append(Rule(
        rule_id="R7_RED_HRV",
        description="Severely low HRV (Red), switch to non-weight-bearing core "
                    "activation until metrics recover",
        condition=_r7_condition,
        action="SUBSTITUTE",
        substitute="dead_bug",
        priority=5,
    ))

    return rules


# Rule instances (built once at module load)
RULES = _build_rules()


# ============================ Public Interface ============================
def evaluate_rules(state: dict) -> List[dict]:
    """
    Evaluate all rules against a given athlete state.
    Returns matched rules sorted by priority:
    [
      {"rule_id": ..., "action": "BLOCK|SUBSTITUTE|WARN",
       "substitute": "exercise_name|None", "description": ...}
    ]
    """
    hits = []
    for rule in sorted(RULES, key=lambda r: -r.priority):
        try:
            if rule.condition(state):
                hits.append({
                    "rule_id": rule.rule_id,
                    "action": rule.action,
                    "substitute": rule.substitute,
                    "description": rule.description,
                })
        except Exception as e:  # rule fault tolerance, does not break the pipeline
            hits.append({
                "rule_id": rule.rule_id,
                "action": "WARN",
                "substitute": None,
                "description": f"rule evaluation error: {e}",
            })
    return hits


def is_exercise_safe(exercise_name: str, state: dict) -> bool:
    """Check whether an exercise is safe under the current state."""
    if exercise_name not in EXERCISE_LIBRARY:
        return False
    ex = EXERCISE_LIBRARY[exercise_name]
    if ex.min_bmi_limit > 0 and state.get("bmi", 0) > ex.min_bmi_limit:
        return False
    if ex.weight_limit_kg > 0 and state.get("weight_kg", 0) > ex.weight_limit_kg:
        return False
    return True


def get_safe_exercise_pool(state: dict) -> List[str]:
    """Return the safe exercise candidate pool for the current state."""
    pool = []
    for name, ex in EXERCISE_LIBRARY.items():
        if ex.is_plyometric:
            # Plyometrics require progressive assessment
            if not state.get("progressive_cleared", False):
                continue
            if ex.min_bmi_limit > 0 and state.get("bmi", 0) > ex.min_bmi_limit:
                continue
            if ex.weight_limit_kg > 0 and state.get("weight_kg", 0) > ex.weight_limit_kg:
                continue
            pool.append(name)
        else:
            pool.append(name)
    return pool


def rule_summary() -> str:
    """Output the rule library summary (for reports)."""
    lines = []
    for r in sorted(RULES, key=lambda x: -x.priority):
        lines.append(f"  [{r.rule_id}] ({r.action}) {r.description}"
                     + (f" -> substitute: {r.substitute}" if r.substitute else ""))
    return "\n".join(lines)
