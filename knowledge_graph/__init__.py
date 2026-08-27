# -*- coding: utf-8 -*-
"""
This package: Knowledge Graph Module
==========================================
Corresponding to paper sections 3.1-3.4. The knowledge graph is the
cornerstone of the system's "safety first" design. It is responsible for:

1. Encoding domain-expert-verified sports science knowledge:
   - Exercise -> target muscle groups / movement patterns
   - Obesity grade -> contraindicated exercises / safe substitutions
   - Common injuries -> biomechanical causes
   - Training principles (progressive overload, specificity, etc.)
2. Explicit risk-mitigation rules: e.g., squats with knee flexion beyond
   90 degrees are prohibited for BMI > 30.
3. TransE embedding: maps entities/relations to vectors
   (head + relation ~= tail) for numerical use by RAG retrieval and the
   decision engine.
4. Feasible-region constraints: derive the feasible action set from the
   KG to filter unsafe prescriptions.
"""
