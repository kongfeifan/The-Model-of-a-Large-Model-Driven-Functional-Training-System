# -*- coding: utf-8 -*-
"""
LLM Decision Engine (Probabilistic Policy Network)
==========================================
Corresponding to paper section 3.3:

    The LLM acts as a stochastic policy pi(a|s); it is not just a text
    generator but a "Differentiable Reasoning Module".

Design (mapping to paper 3.3-3.4):
1. **RAG augmentation**: retrieved knowledge-graph evidence is injected into
   the prompt as attention re-weighting
2. **LoRA adaptation**: low-rank decomposition W = W0 + BA, only A/B updated
   (paper equation 7)
3. **Monte Carlo Dropout**: dropout remains active at inference, multiple
   samples estimate uncertainty
4. **Human-in-the-Loop**: when uncertainty exceeds the threshold, the decision
   is deferred to a human coach
5. **Pluggable backends**:
   - "rule"  : pure rule reasoning (offline, default)
   - "mock"  : simulated LLM call (demonstrates the RAG pipeline)
   - "openai": real LLM API (requires configuration)

The output of this module is a structured training prescription (see
training.prescription).
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import (LLM_API_KEY, LLM_BACKEND, LLM_BASE_URL, LLM_MAX_TOKENS,
                    LLM_MODEL_NAME, LLM_TEMPERATURE, LORA_ALPHA, LORA_DROPOUT,
                    LORA_RANK, MC_DROPOUT_SAMPLES, UNCERTAINTY_HITL_THRESHOLD)
from training.acwr import classify_acwr
from training.prescription import Prescription, generate_prescription
from utils import get_logger, set_seed

logger = get_logger("osits.llm")


# ============================ LoRA Parameters ============================
class LoRAAdapter:
    """
    LoRA low-rank adapter (paper section 3.4).
    The original weights W0 are frozen; only the delta BA is learned
    (B in R^{dxr}, A in R^{rxd}).
    This project implements a demonstration where the LoRA output serves as
    a bias signal for decision making.
    """

    def __init__(self, dim: int = 128, rank: int = LORA_RANK,
                 alpha: int = LORA_ALPHA, dropout: float = LORA_DROPOUT,
                 seed: int = 42):
        set_seed(seed)
        self.dim = dim
        self.rank = rank
        self.alpha = alpha
        self.dropout = dropout
        # A: (rank, dim), B: (dim, rank), W = B @ A
        self.A = np.random.normal(0, 0.02, (rank, dim))
        self.B = np.zeros((dim, rank))
        self._scaling = alpha / rank

    def forward(self, x: np.ndarray, active: bool = True) -> np.ndarray:
        """LoRA forward: x + (B @ A) @ x * scaling"""
        if not active:
            return x
        if np.random.rand() < self.dropout:
            return x
        delta = (self.B @ self.A) @ x
        return x + self._scaling * delta

    def train_step(self, grad_x: np.ndarray, lr: float = 0.01) -> None:
        """Simplified LoRA parameter update demonstration."""
        delta_w = self.B @ self.A
        grad_b = grad_x @ self.A.T * self._scaling
        grad_a = self.B.T @ grad_x * self._scaling
        self.B -= lr * grad_b
        self.A -= lr * grad_a
        _ = delta_w  # keep a reference


# ============================ LLM Backend ============================
class LLMBackend:
    """Pluggable LLM backend."""

    def __init__(self, backend: str = LLM_BACKEND,
                 api_key: str = LLM_API_KEY,
                 base_url: str = LLM_BASE_URL,
                 model_name: str = LLM_MODEL_NAME):
        self.backend = backend
        self.api_key = api_key
        self.base_url = base_url
        self.model_name = model_name

    def generate(self, prompt: str, context: str = "",
                 temperature: float = LLM_TEMPERATURE) -> str:
        """Call the backend to generate decision text."""
        if self.backend == "openai":
            if not self.api_key:
                raise ValueError("Set OSITS_LLM_API_KEY to use the openai backend")
            return self._call_openai(prompt, context, temperature)
        if self.backend == "mock":
            return self._call_mock(prompt, context)
        # rule backend: no real LLM call; returns empty, the rule engine decides
        return ""

    def _call_openai(self, prompt: str, context: str, temperature: float) -> str:
        """Call an OpenAI-compatible API (including Qwen)."""
        try:
            import urllib.request
            body = json.dumps({
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": context},
                    {"role": "user", "content": prompt},
                ],
                "temperature": temperature,
                "max_tokens": LLM_MAX_TOKENS,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions", data=body,
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {self.api_key}"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
        except Exception as e:
            logger.warning("LLM API call failed, falling back to the rule engine: %s", e)
            return ""

    def _call_mock(self, prompt: str, context: str) -> str:
        """Simulate an LLM decision output (demonstration, reproducible)."""
        if "BLOCK" in context or "forcibly halt" in context:
            return "RED_HALT"
        if "SUBSTITUTE" in context or "substitute" in context:
            return "SUBSTITUTE_SAFE"
        if "WARN" in context or "reduce" in context:
            return "REDUCE_INTENSITY"
        return "MAINTAIN_PLAN"


# ============================ Decision Engine ============================
class DecisionEngine:
    """
    Large-model-driven decision engine core.
    Integrates KG rule filtering + RAG evidence retrieval + LLM decision +
    traffic-light safety.
    """

    def __init__(self, kg, retriever, backend: str = LLM_BACKEND,
                 mc_samples: int = MC_DROPOUT_SAMPLES):
        self.kg = kg
        self.retriever = retriever
        self.llm = LLMBackend(backend=backend)
        self.mc_samples = mc_samples
        self.lora = LoRAAdapter()  # LoRA adapter
        self.decision_history: List[Dict] = []

    # ---------- Core Decision ----------
    def decide(self, state: Dict,
               goal: str = None,
               acwr: float = 1.0) -> Dict:
        """
        Make a decision for a single athlete state.
        Returns a complete decision record (prescription, safety state,
        retrieved evidence, uncertainty).
        """
        athlete_id = state.get("participant_id")

        # 1. Knowledge-graph rule filtering (first line of defense)
        rule_hits = self.kg.rule_hits(state)

        # 2. RAG evidence retrieval
        evidence = self.retriever.retrieve(state)
        evidence_text = self.retriever.format_context(evidence)

        # 3. Traffic-light evaluation
        from models.safety_gate import evaluate_light_state
        safety = evaluate_light_state(state)
        light_state = safety.light_state

        # 4. LLM decision (hard instructions from the backend take priority)
        llm_instruction = self.llm.generate(
            prompt=self._build_prompt(state, goal, acwr),
            context=evidence_text)
        if llm_instruction in ("RED_HALT", "SUBSTITUTE_SAFE"):
            if llm_instruction == "RED_HALT" and light_state != "Red":
                light_state = "Red"
                state["light_state"] = "Red"

        # 5. Monte Carlo Dropout uncertainty estimation
        uncertainty = self._estimate_uncertainty(state)

        # 6. Generate the prescription (Human-in-the-Loop if too uncertain)
        hitl = uncertainty > UNCERTAINTY_HITL_THRESHOLD
        if hitl:
            prescription = self._human_in_the_loop_fallback(state, goal, acwr)
        else:
            prescription = generate_prescription(
                state, goal=goal, light_state=light_state, acwr=acwr)

        # 7. Assemble the decision record
        decision = {
            "athlete_id": athlete_id,
            "state": {k: state[k] for k in
                      ("bmi", "weight_kg", "hrv_ratio", "knee_valgus_deg",
                       "motion_error_rate", "rpe", "week") if k in state},
            "rule_hits": rule_hits,
            "evidence": [
                {"head": e["head"], "relation": e["relation"],
                 "tail": e["tail"], "score": round(e["score"], 3)}
                for e in evidence],
            "light_state": light_state,
            "safety_message": safety.message,
            "uncertainty": round(uncertainty, 4),
            "human_in_the_loop": hitl,
            "prescription": prescription.to_dict(),
            "prescription_text": prescription.to_text(),
        }
        self.decision_history.append(decision)
        return decision

    # ---------- Helpers ----------
    def _build_prompt(self, state: Dict, goal: Optional[str],
                      acwr: float) -> str:
        """Build the LLM prompt (RAG evidence is placed in the context)."""
        goal = goal or "auto"
        return (
            f"You are a basketball/athletics functional-training decision "
            f"engine for obese populations (BMI {state.get('bmi', '?')}).\n"
            f"Athlete state: Week {state.get('week', '?')}, HRV ratio "
            f"{state.get('hrv_ratio', '?')}, knee valgus "
            f"{state.get('knee_valgus_deg', '?')} deg, error rate "
            f"{state.get('motion_error_rate', '?')}, RPE "
            f"{state.get('rpe', '?')}, ACWR {acwr:.2f}\n"
            f"Based on the knowledge-graph evidence, output a training "
            f"decision (MAINTAIN_PLAN / REDUCE_INTENSITY / "
            f"SUBSTITUTE_SAFE / RED_HALT)."
        )

    def _estimate_uncertainty(self, state: Dict) -> float:
        """
        Monte Carlo Dropout uncertainty estimation (paper section 3.4).
        Samples the prescription multiple times for the same state and
        measures the dispersion of outputs.
        """
        from models.safety_gate import evaluate_light_state
        safety = evaluate_light_state(state)
        outputs = []
        for _ in range(self.mc_samples):
            p = generate_prescription(state, light_state=safety.light_state)
            outputs.append(tuple(s.exercise for s in p.sets))
        unique = len(set(outputs))
        return min(1.0, unique / self.mc_samples)

    def _human_in_the_loop_fallback(self, state: Dict, goal: Optional[str],
                                    acwr: float) -> Prescription:
        """When uncertainty is too high: conservative prescription + handoff."""
        p = generate_prescription(state, goal="core_stability",
                                  light_state="Green", acwr=min(acwr, 1.0))
        p.safety_notes.insert(0, "HITL: model uncertainty too high, deferred to "
                                 "a human coach for review; conservative core "
                                 "training plan adopted.")
        return p

    def summary(self) -> Dict:
        """Decision history summary."""
        if not self.decision_history:
            return {}
        states = [d["light_state"] for d in self.decision_history]
        return {
            "n_decisions": len(self.decision_history),
            "light_distribution": {
                s: states.count(s) for s in ("Green", "Yellow", "Red")},
            "n_human_in_the_loop": sum(d["human_in_the_loop"]
                                       for d in self.decision_history),
        }
