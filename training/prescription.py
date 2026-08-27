# -*- coding: utf-8 -*-
"""
Training Prescription Generator
==========================================
Corresponding to paper section 3.1 "Action Space Definition":

    action a = (exercise e, intensity i, sets x reps v, rest interval r)

Prescription generation follows:
1. Obtain the safe exercise pool from the knowledge graph (KG contraindication
   filtering)
2. Modulate intensity/sets according to the traffic-light state
3. Choose exercise combinations according to the goal (fat loss / functional
   improvement / injury prevention)
4. Output a structured prescription + human-readable text (for LLM output)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from config import INTENSITY_REDUCE_FACTOR
from knowledge_graph.rules import EXERCISE_LIBRARY, get_safe_exercise_pool
from utils import clamp


@dataclass
class ExerciseSet:
    """A single exercise unit."""
    exercise: str
    sets: int
    reps: int
    intensity_pct_1rm: float      # intensity (%1RM or RPE)
    rest_seconds: int
    note: str = ""


@dataclass
class Prescription:
    """A training prescription (corresponds to the paper's action tuple)."""
    athlete_id: int
    date_desc: str
    goal: str
    light_state: str              # Green / Yellow / Red
    sets: List[ExerciseSet] = field(default_factory=list)
    duration_minutes: int = 90
    target_hr_zone: str = ""
    safety_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "athlete_id": self.athlete_id,
            "date": self.date_desc,
            "goal": self.goal,
            "light_state": self.light_state,
            "duration_minutes": self.duration_minutes,
            "target_hr_zone": self.target_hr_zone,
            "exercises": [
                {"exercise": s.exercise, "sets": s.sets, "reps": s.reps,
                 "intensity": s.intensity_pct_1rm, "rest": s.rest_seconds,
                 "note": s.note}
                for s in self.sets
            ],
            "safety_notes": self.safety_notes,
        }

    def to_text(self) -> str:
        """Generate a human-readable prescription text (for LLM output /
        coach interface)."""
        lines = [
            f"Training Prescription | Athlete #{self.athlete_id} | {self.date_desc}",
            f"Goal: {self.goal} | Traffic Light: {self.light_state}",
            f"Duration: {self.duration_minutes} min | Target HR zone: "
            f"{self.target_hr_zone or 'N/A'}",
            "Exercise plan:",
        ]
        for s in self.sets:
            lines.append(
                f"  - {s.exercise}: {s.sets} sets x {s.reps} reps | "
                f"Intensity {s.intensity_pct_1rm}%1RM/RPE | Rest {s.rest_seconds}s"
                + (f" [{s.note}]" if s.note else ""))
        if self.safety_notes:
            lines.append("Safety notes:")
            lines += [f"  ! {n}" for n in self.safety_notes]
        return "\n".join(lines)


# ============================ Goal -> Exercise Templates ============================
# Based on the CG three-phase protocol in paper 4.3.1
# (basic adaptation / strength / sport-specific transfer)
GOAL_TEMPLATES = {
    "basic_adaptation": {   # weeks 1-4: basic adaptation
        "core": ["bodyweight_squat", "glute_bridge", "push_up", "plank",
                 "band_lateral_walk", "dead_bug"],
        "target_hr": "55-65% HRmax",
        "intensity": 40,   # low intensity %1RM starting point
        "sets": 3,
        "reps": 12,
        "rest": 60,
    },
    "strength_building": {  # weeks 5-8: strength building
        "core": ["bodyweight_squat", "single_leg_rdl", "kettlebell_swing",
                 "resistance_band_row", "glute_bridge", "medicine_ball_chest_pass"],
        "target_hr": "65-75% HRmax",
        "intensity": 60,
        "sets": 4,
        "reps": 10,
        "rest": 90,
    },
    "sport_specific": {     # weeks 9-12: sport-specific transfer
        "core": ["step_up", "single_leg_rdl", "medicine_ball_chest_pass",
                 "band_lateral_walk", "glute_bridge", "kettlebell_swing"],
        "target_hr": "70-85% HRmax",
        "intensity": 70,
        "sets": 4,
        "reps": 8,
        "rest": 90,
    },
    "fat_loss": {
        "core": ["bodyweight_squat", "glute_bridge", "push_up", "dead_bug",
                 "band_lateral_walk", "medicine_ball_chest_pass"],
        "target_hr": "60-70% HRmax",
        "intensity": 50,
        "sets": 3,
        "reps": 15,
        "rest": 45,
    },
    "core_stability": {
        "core": ["plank", "dead_bug", "glute_bridge", "band_lateral_walk",
                 "bodyweight_squat"],
        "target_hr": "55-65% HRmax",
        "intensity": 40,
        "sets": 3,
        "reps": 15,
        "rest": 45,
    },
}


def pick_goal(week: int, bmi: float, injury_risk: bool = False) -> str:
    """Choose the training goal based on week/state."""
    if injury_risk:
        return "core_stability"
    if week <= 4:
        return "basic_adaptation"
    if week <= 8:
        return "strength_building"
    return "sport_specific"


# ============================ Prescription Generation ============================
def generate_prescription(state: Dict, goal: str = None,
                          light_state: str = "Green",
                          acwr: float = 1.0) -> Prescription:
    """
    Generate a training prescription.

    Args:
        state: athlete state dictionary (see data_preprocess.build_state_vector)
        goal: training goal ('auto' infers from week)
        light_state: traffic-light state Green/Yellow/Red
        acwr: current ACWR value
    """
    athlete_id = int(state.get("participant_id", 0))
    week = int(state.get("week", 1))
    bmi = float(state.get("bmi", 30.0))
    if goal is None:
        goal = pick_goal(week, bmi, injury_risk=(light_state == "Red"))

    template = GOAL_TEMPLATES.get(goal, GOAL_TEMPLATES["basic_adaptation"])

    # 1. Get the safe exercise pool from the knowledge graph
    safe_pool = get_safe_exercise_pool(state)
    if not safe_pool:
        safe_pool = ["plank", "dead_bug", "glute_bridge"]
    # Filter the template core exercises by the safe pool
    chosen = [e for e in template["core"] if e in safe_pool]
    if len(chosen) < 4:
        # Supplement with other safe-pool exercises
        for e in safe_pool:
            if e not in chosen and len(chosen) < 5:
                chosen.append(e)

    # 2. Traffic-light modulation (Green/Yellow/Red)
    intensity = template["intensity"]
    sets = template["sets"]
    reps = template["reps"]
    rest = template["rest"]
    safety_notes = []

    if light_state == "Yellow":
        # Paper 4.3.2: Yellow -> automatically reduce the next set intensity by 10-15%
        intensity = int(intensity * (1 - INTENSITY_REDUCE_FACTOR * 0.9))
        reps = max(6, int(reps * 0.9))
        rest = int(rest * 1.2)
        safety_notes.append("Yellow: HRV/movement-quality warning, intensity "
                            "automatically reduced by ~13.5%")
    elif light_state == "Red":
        # Paper 4.3.2: Red -> forcibly switch to non-weight-bearing core activation
        intensity = 30
        sets = 2
        reps = 15
        rest = 60
        safety_notes.append("Red: high risk detected (knee valgus >8 deg / RPE >17), "
                            "forcibly switched to non-weight-bearing core training")
        goal = "core_stability"
        chosen = ["dead_bug", "plank", "glute_bridge", "band_lateral_walk"]

    # Additional volume reduction when ACWR is too high
    if acwr > 1.3:
        sets = max(2, sets - 1)
        safety_notes.append(f"ACWR={acwr:.2f} exceeds the safe upper bound (1.3), "
                            "training volume proactively reduced")

    # 3. Assemble exercise units
    exercise_sets = []
    for ex in chosen:
        exercise_sets.append(ExerciseSet(
            exercise=ex,
            sets=sets,
            reps=reps,
            intensity_pct_1rm=float(intensity),
            rest_seconds=rest,
        ))

    return Prescription(
        athlete_id=athlete_id,
        date_desc=f"Week {week}",
        goal=goal,
        light_state=light_state,
        sets=exercise_sets,
        duration_minutes=90,
        target_hr_zone=template["target_hr"],
        safety_notes=safety_notes,
    )
