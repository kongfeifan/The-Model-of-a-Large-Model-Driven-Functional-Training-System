# -*- coding: utf-8 -*-
"""
Knowledge Graph Construction and TransE Embedding
==========================================
Corresponding to paper section 3.1, equation (2):

    TransE embedding: head + relation ~= tail
    i.e. in vector space,  h + r ~= t

This module implements:
1. Construction of knowledge graph triples (entity, relation, entity)
2. A lightweight TransE training loop based on numpy (runs without PyTorch)
3. Subgraph retrieval: given the current state, retrieve relevant subgraphs
4. Graph visualization data export (for the analysis module)

Entity types in the knowledge graph:
- Exercise
- Muscle
- MovementPattern
- Injury
- BiomechanicalFault
- Rule
- Principle
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import numpy as np

from utils import get_logger, save_json, set_seed
from knowledge_graph import rules as kg_rules

logger = get_logger("osits.kg")


# ============================ Graph Data ============================
def build_triples() -> List[Tuple[str, str, str]]:
    """Build the knowledge graph triple set (head, relation, tail)."""
    triples = []

    def add(h, r, t):
        triples.append((h, r, t))

    # ---- Exercise - target muscles (TARGETS) ----
    for name, ex in kg_rules.EXERCISE_LIBRARY.items():
        for muscle in ex.target_muscles:
            add(name, "TARGETS", muscle)
        add(name, "HAS_PATTERN", ex.movement_pattern)
        add(name, "IMPACT_LEVEL", ex.impact_level)

    # ---- Movement pattern - exercise grouping ----
    pattern_examples = {
        "squat": ["bodyweight_squat", "step_up"],
        "hinge": ["glute_bridge", "single_leg_rdl", "kettlebell_swing"],
        "push": ["push_up", "medicine_ball_chest_pass"],
        "pull": ["resistance_band_row"],
        "core": ["plank", "dead_bug"],
        "carry": ["band_lateral_walk"],
        "plyo": ["hurdle_hop", "box_jump_30cm", "depth_jump", "tuck_jump"],
        "lunge": ["lunge"],
    }
    for pattern, exs in pattern_examples.items():
        add(pattern, "CONTAINS", "|".join(exs))

    # ---- Injury - biomechanical causes ----
    injury_causes = {
        "ACL_Injury": ["knee_valgus_collapse", "excessive_knee_flexion"],
        "Patellofemoral_Pain": ["deep_squat_overload", "high_impact_landing"],
        "Ankle_Sprain": ["lateral_instability", "uncontrolled_landing"],
        "Achilles_Tendinopathy": ["repeated_high_impact", "poor_recovery"],
        "Patellar_Tendinopathy": ["high_bmi", "plyometric_overload"],
    }
    for injury, faults in injury_causes.items():
        for fault in faults:
            add(injury, "CAUSED_BY", fault)
            add(fault, "CAUSES", injury)

    # ---- Biomechanical fault - corresponding safe correction/substitute ----
    fault_mitigation = {
        "knee_valgus_collapse": ["band_lateral_walk", "glute_bridge"],
        "excessive_knee_flexion": ["glute_bridge", "step_up"],
        "high_impact_landing": ["step_up", "medicine_ball_chest_pass"],
        "deep_squat_overload": ["glute_bridge"],
        "poor_recovery": ["dead_bug", "plank"],
        "lateral_instability": ["single_leg_rdl", "band_lateral_walk"],
    }
    for fault, mitigations in fault_mitigation.items():
        for ex in mitigations:
            add(fault, "MITIGATED_BY", ex)

    # ---- Obesity grade - contraindication/substitution (safety triples) ----
    contraindications = {
        "BMI_gt_30": ["depth_jump", "box_jump_30cm", "tuck_jump", "hurdle_hop"],
        "Weight_gt_100kg": ["depth_jump", "box_jump_30cm"],
        "Plyometric_obese": ["hurdle_hop", "box_jump_30cm", "depth_jump", "tuck_jump"],
    }
    for level, banned in contraindications.items():
        for ex in banned:
            add(level, "CONTRADICTS", ex)
            add(ex, "SAFE_ALTERNATIVE_FOR", _safe_alt_for(ex))

    # ---- Training principles (progressive overload, specificity, safety) ----
    add("Progressive_Overload", "GOVERNED_BY", "ACWR_Safe_Zone")
    add("ACWR_Safe_Zone", "RANGE", "0.8-1.3")
    add("Specificity", "APPLIES_TO", "basketball")
    add("Specificity", "APPLIES_TO", "athletics")
    add("Injury_Prevention", "ACHIEVED_VIA", "KG_Contraindication_Filter")
    add("Safety_First", "PRIORITY", "highest")

    return triples


def _safe_alt_for(exercise: str) -> str:
    """Return the recommended safe substitute for a given high-risk exercise."""
    mapping = {
        "depth_jump": "step_up",
        "box_jump_30cm": "step_up",
        "tuck_jump": "glute_bridge",
        "hurdle_hop": "band_lateral_walk",
    }
    return mapping.get(exercise, "glute_bridge")


# ============================ TransE Implementation ============================
class TransE:
    """
    Lightweight TransE knowledge-graph embedding (pure numpy).

    Objective: make h + r ~= t hold for positive triples, and push
    negative triples apart.
    Loss: hinge loss L = max(0, margin + d_pos - d_neg)
    """

    def __init__(self, entities: List[str], relations: List[str],
                 dim: int = 32, margin: float = 1.0,
                 lr: float = 0.01, epochs: int = 200, seed: int = 42):
        self.dim = dim
        self.margin = margin
        self.lr = lr
        self.epochs = epochs
        set_seed(seed)
        self.entities = list(entities)
        self.relations = list(relations)
        self.entity2id = {e: i for i, e in enumerate(self.entities)}
        self.rel2id = {r: i for i, r in enumerate(self.relations)}
        # Vector initialization (unit vectors + small perturbation)
        self.E = np.random.uniform(-0.6, 0.6, (len(self.entities), dim))
        self.R = np.random.uniform(-0.6, 0.6, (len(self.relations), dim))
        self._normalize(self.E)
        self._normalize(self.R)

    @staticmethod
    def _normalize(M: np.ndarray) -> None:
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        M /= norms

    def _dist(self, h: np.ndarray, r: np.ndarray, t: np.ndarray) -> float:
        return float(np.linalg.norm(h + r - t, ord=2))

    def _corrupt(self, pos_triple: Tuple[int, int, int]) -> Tuple[int, int, int]:
        """Negative sampling: randomly replace head or tail."""
        h, r, t = pos_triple
        if np.random.rand() < 0.5:
            h = np.random.randint(0, len(self.entities))
        else:
            t = np.random.randint(0, len(self.entities))
        return h, r, t

    def fit(self, triples: List[Tuple[str, str, str]]) -> "TransE":
        """Train the TransE model."""
        pos = [(self.entity2id[h], self.rel2id[r], self.entity2id[t])
               for h, r, t in triples]
        for epoch in range(self.epochs):
            total_loss = 0.0
            for h, r, t in pos:
                h_neg, r_neg, t_neg = self._corrupt((h, r, t))
                d_pos = self._dist(self.E[h], self.R[r], self.E[t])
                d_neg = self._dist(self.E[h_neg], self.R[r_neg], self.E[t_neg])
                loss = max(0.0, self.margin + d_pos - d_neg)
                total_loss += loss
                if loss > 0:
                    # Manual gradients: dL/dE etc.
                    g_h = self.E[h] + self.R[r] - self.E[t]
                    g_t = -(self.E[h] + self.R[r] - self.E[t])
                    g_r = self.E[h] + self.R[r] - self.E[t]
                    # Negative-sample gradients (approximate)
                    g_h_neg = self.E[h_neg] + self.R[r_neg] - self.E[t_neg]
                    g_t_neg = -(self.E[h_neg] + self.R[r_neg] - self.E[t_neg])
                    g_r_neg = self.E[h_neg] + self.R[r_neg] - self.E[t_neg]
                    # Update
                    self.E[h] -= self.lr * (g_h / (np.linalg.norm(g_h) + 1e-8))
                    self.E[t] -= self.lr * (g_t / (np.linalg.norm(g_t) + 1e-8))
                    self.R[r] -= self.lr * (g_r / (np.linalg.norm(g_r) + 1e-8))
                    self.E[h_neg] += self.lr * (g_h_neg / (np.linalg.norm(g_h_neg) + 1e-8))
                    self.E[t_neg] += self.lr * (g_t_neg / (np.linalg.norm(g_t_neg) + 1e-8))
                    self.R[r_neg] += self.lr * (g_r_neg / (np.linalg.norm(g_r_neg) + 1e-8))
            self._normalize(self.E)
            self._normalize(self.R)
            if epoch % 50 == 0:
                logger.debug("TransE epoch %d, loss=%.4f", epoch, total_loss)
        return self

    def entity_vector(self, entity: str) -> np.ndarray:
        return self.E[self.entity2id[entity]]

    def relation_vector(self, relation: str) -> np.ndarray:
        return self.R[self.rel2id[relation]]

    def embed_entity(self, entity: str) -> np.ndarray:
        """Uniform public interface."""
        return self.entity_vector(entity)


# ============================ Knowledge Graph Class ============================
class KnowledgeGraph:
    """Core knowledge graph wrapper of the system."""

    def __init__(self, embed_dim: int = 32, margin: float = 1.0,
                 lr: float = 0.01, epochs: int = 200, seed: int = 42):
        self.triples = build_triples()
        self.entities = sorted({e for h, r, t in self.triples
                                for e in (h, t)} | {r for _, r, _ in self.triples})
        self.relations = sorted({r for _, r, _ in self.triples})
        logger.info("Built knowledge graph: %d triples, %d entities, %d relations",
                    len(self.triples), len(self.entities), len(self.relations))
        self.transe = TransE(self.entities, self.relations,
                             dim=embed_dim, margin=margin, lr=lr,
                             epochs=epochs, seed=seed)
        self.transe.fit(self.triples)

    # ---------- Subgraph Retrieval ----------
    def retrieve_subgraph(self, state: dict, top_k: int = 10) -> List[Tuple[str, str, str]]:
        """
        Retrieve the relevant subgraph for the current athlete state.
        Matching strategy: keyword similarity between exercise / movement
        pattern / biomechanical-fault keywords in the state and triple
        head/tail; returns the top_k most relevant triples.
        """
        keywords = self._state_keywords(state)
        scored = []
        for h, r, t in self.triples:
            score = 0.0
            for kw in keywords:
                if kw in h or kw in t:
                    score += 1.0
                if kw in r:
                    score += 0.5
            if score > 0:
                scored.append((score, (h, r, t)))
        scored.sort(key=lambda x: -x[0])
        return [t for _, t in scored[:top_k]]

    def _state_keywords(self, state: dict) -> List[str]:
        """Extract keywords from the state vector for retrieval."""
        kws = []
        ex = state.get("exercise", "")
        if ex:
            kws.append(ex)
        pattern = state.get("movement_pattern", "")
        if pattern:
            kws.append(pattern)
        bmi = state.get("bmi", 0)
        if bmi > 30:
            kws.append("BMI_gt_30")
        if state.get("weight_kg", 0) > 100:
            kws.append("Weight_gt_100kg")
        for key in ("knee_valgus_collapse", "lateral_instability",
                    "high_impact_landing", "poor_recovery"):
            if state.get(key, False):
                kws.append(key)
        if state.get("injury_history", False):
            kws.extend(["ACL_Injury", "Ankle_Sprain", "Patellofemoral_Pain"])
        return list(set(kws))

    def vectorize_subgraph(self, triples: List[Tuple[str, str, str]]) -> np.ndarray:
        """Vectorize a subgraph of triples (head_vec + rel_vec + tail_vec concat)."""
        vecs = []
        for h, r, t in triples:
            v = np.concatenate([
                self.transe.entity_vector(h),
                self.transe.relation_vector(r),
                self.transe.entity_vector(t),
            ])
            vecs.append(v)
        if not vecs:
            return np.zeros(self.transe.dim * 3)
        return np.mean(vecs, axis=0)

    def export_graph_json(self, path=None) -> dict:
        """Export graph nodes/edges data (for visualization)."""
        nodes = [{"id": e, "type": self._infer_entity_type(e)} for e in self.entities]
        edges = [{"source": h, "target": t, "relation": r} for h, r, t in self.triples]
        data = {"nodes": nodes, "edges": edges}
        if path:
            save_json(data, path)
        return data

    @staticmethod
    def _infer_entity_type(entity: str) -> str:
        if entity in kg_rules.EXERCISE_LIBRARY:
            return "exercise"
        if "Injury" in entity or "Pain" in entity or "Tendinopathy" in entity:
            return "injury"
        if entity in ("squat", "hinge", "push", "pull", "core", "carry", "plyo", "lunge"):
            return "pattern"
        if "BMI" in entity or "Weight" in entity or "Plyometric" in entity:
            return "constraint"
        return "concept"

    def rule_hits(self, state: dict) -> List[dict]:
        """Convenience wrapper: return rule hits for the state."""
        return kg_rules.evaluate_rules(state)

    def safe_pool(self, state: dict) -> List[str]:
        """Convenience wrapper: return the safe exercise pool."""
        return kg_rules.get_safe_exercise_pool(state)
