# -*- coding: utf-8 -*-
"""
This package: Decision Engine
==========================================
Corresponding to paper sections 3.3/3.4:

- The Large Language Model (LLM) acts as a probabilistic policy network
  pi(a|s) parameterized by theta
- RAG acts as an attention mechanism: re-weight based on retrieved
  knowledge-graph evidence
- The traffic-light safety mechanism (Green/Yellow/Red) acts as a hard
  constraint
- LoRA low-rank adaptation + Monte Carlo Dropout uncertainty estimation
- Provides pluggable backends: rule (default offline) / mock / openai
"""
