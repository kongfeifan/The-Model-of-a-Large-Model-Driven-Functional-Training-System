# -*- coding: utf-8 -*-
"""
RAG (Retrieval-Augmented Generation) Retrieval Module
==========================================
Corresponding to paper section 3.3:

    RAG acts as an attention mechanism: given a query q (athlete state) and
    a knowledge base K, vector-similarity retrieval is used to re-weight
    attention with a mask matrix M, biasing the model toward factual
    evidence instead of hallucination.

Implementation:
1. Encode the athlete state into a query vector
2. Perform vector-similarity retrieval over knowledge-graph subgraphs
3. Return the top-k relevant triples (as LLM context evidence)
4. Output retrieval metadata (for auditing)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from config import RAG_SIMILARITY_THRESHOLD, RAG_TOP_K
from knowledge_graph.kg_builder import KnowledgeGraph
from utils import get_logger

logger = get_logger("osits.rag")


class RAGRetriever:
    """Knowledge-graph vector retriever."""

    def __init__(self, kg: KnowledgeGraph, top_k: int = RAG_TOP_K,
                 similarity_threshold: float = RAG_SIMILARITY_THRESHOLD):
        self.kg = kg
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def _state_to_query_vec(self, state: Dict) -> np.ndarray:
        """Encode the athlete state into a query vector (composed of KG
        entity embeddings)."""
        query_keywords = self.kg._state_keywords(state)
        vecs = []
        for kw in query_keywords:
            try:
                vecs.append(self.kg.transe.entity_vector(kw))
            except KeyError:
                continue
        if not vecs:
            return np.zeros(self.kg.transe.dim)
        return np.mean(vecs, axis=0)

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = np.linalg.norm(a) + 1e-8, np.linalg.norm(b) + 1e-8
        return float(np.dot(a, b) / (na * nb))

    def retrieve(self, state: Dict,
                 top_k: Optional[int] = None) -> List[Dict]:
        """
        Retrieve the knowledge triples most relevant to the current state.
        Returns: [{"head","relation","tail","score"}]
        """
        top_k = top_k or self.top_k
        query_vec = self._state_to_query_vec(state)

        # Subgraph recall (keyword matching)
        subgraph = self.kg.retrieve_subgraph(state, top_k=top_k * 4)
        if not subgraph:
            return []

        scored = []
        for h, r, t in subgraph:
            try:
                v = self.kg.vectorize_subgraph([(h, r, t)])
                score = self._cosine_similarity(query_vec, v[:self.kg.transe.dim])
            except KeyError:
                continue
            scored.append({"head": h, "relation": r, "tail": t, "score": score})

        scored.sort(key=lambda x: -x["score"])
        # Filter low-similarity results
        scored = [x for x in scored if x["score"] >= self.similarity_threshold]
        return scored[:top_k]

    def format_context(self, results: List[Dict]) -> str:
        """Format retrieval results as LLM context."""
        if not results:
            return "(no relevant retrieved evidence)"
        lines = ["<knowledge-graph evidence>"]
        for i, r in enumerate(results, 1):
            lines.append(
                f"[{i}] ({r['head']}) -[{r['relation']}]-> ({r['tail']}) "
                f"[sim={r['score']:.3f}]")
        lines.append("</knowledge-graph evidence>")
        return "\n".join(lines)

    def audit_log(self, state: Dict, results: List[Dict]) -> Dict:
        """Generate a retrieval audit record (traceability)."""
        return {
            "athlete_id": state.get("participant_id"),
            "bmi": state.get("bmi"),
            "exercise": state.get("exercise"),
            "query_keywords": self.kg._state_keywords(state),
            "retrieved_count": len(results),
            "top_evidence": [
                {"head": r["head"], "relation": r["relation"],
                 "tail": r["tail"], "score": round(r["score"], 4)}
                for r in results[:5]
            ],
        }
