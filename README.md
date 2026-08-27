# OSITS — Obesity-Specific Intelligent Training System

**A Large Model-Driven Functional Training System for Basketball and Athletics**
**For Obesity-Specific Intelligent Training**

> Corresponding paper: *The Model of a Large Model-Driven Functional Training System for Basketball and Athletics For Obesity-Specific Intelligent Training*

This project provides a complete reference implementation of the large-model-driven intelligent training system proposed in the paper, covering the end-to-end pipeline of **multimodal perception → data preprocessing → domain knowledge graph (KG) → RAG-enhanced LLM decision engine → dynamic training prescription → statistical analysis**.

---

## Overview

Obesity (BMI 28-35) raises the risk of injury in basketball and athletics training, yet conventional training programs ignore the biomechanical constraints of excess body weight. This system enforces "safety first" through **hard KG-based filtering of contraindicated exercises + RAG retrieval augmentation + real-time traffic-light safety modulation**, while generating personalized, dynamically adaptive training prescriptions.

The paper's 12-week stratified RCT showed that the experimental group (EG, this system) outperformed the control group (CG, traditional coaching) — FMS gain +3.7 vs +1.4 (p<0.001), YBT +9.6% vs +3.4%, adherence 94.3% vs 86.7%, and **zero injuries** (CG: 12.5/1000h, p=0.024).

In the absence of real hardware, this project reproduces the paper's core architecture and experimental pipeline using **synthetic data**.

---

## Architecture

```
+-----------------------------------------------------------------+
|                    Multimodal Perception Layer                   |
|   RGB-D camera · Pressure-sensing insole · Wearable HRV monitor  |
+--------------------------------+--------------------------------+
                                 v
+-----------------------------------------------------------------+
|                    Data Preprocessing                            |
|   Joint angles / knee valgus / CoM / GAF · HRV (SD1,SD2,RMSSD)   |
|   · ACWR                                                         |
+--------------------------------+--------------------------------+
                                 v
+-----------------------------------------------------------------+
|                    Knowledge Graph (KG)                          |
|   Contraindication rules · safe substitution · progressive load  |
|   · TransE embedding                                             |
+---------------+--------------------------------+----------------+
                v                                v
+-----------------------------------+  +-----------------------------------+
|      RAG Retriever                |  |   LLM Decision Engine             |
|   Vector-similarity evidence      |-->|   LoRA adaptation · traffic light |
|   injection                       |  |   · MC-Dropout uncertainty        |
+-----------------------------------+  +-----------------+-----------------+
                                                          v
+-----------------------------------------------------------------+
|                    Training Prescription                         |
|   exercise set · intensity (%1RM/RPE) · sets x reps · rest ·      |
|   safety notes                                                   |
+--------------------------------+--------------------------------+
                                 v
+-----------------------------------------------------------------+
|                    Statistical Analysis & Visualization          |
|   t-test · ANCOVA · Hedges' g · Kaplan-Meier · forest/violin     |
|   plots                                                          |
+-----------------------------------------------------------------+
```

---

## Project Structure

```
SCI-2/
├── main.py                        # Main entry (CLI)
├── config.py                      # Global configuration
├── requirements.txt               # Dependencies
├── README.md                      # This document
├── data_preprocess/               # Data preprocessing
│   ├── preprocess.py              # Main pipeline (clean/normalize/state vector)
│   ├── hrv_features.py            # HRV features (SD1/SD2, RMSSD, Poincare)
│   ├── biomechanics.py            # Biomechanics (joint angles/valgus/GAF/CoM)
│   └── generate_synthetic_data.py # Synthetic data (paper experiment reproduction)
├── knowledge_graph/               # Knowledge graph
│   ├── kg_builder.py              # KG construction + TransE + subgraph retrieval
│   └── rules.py                   # Contraindication / substitution rules
├── models/                        # Decision engine
│   ├── decision_engine.py         # LLM decision engine (LoRA/RAG/uncertainty)
│   ├── rag.py                     # RAG vector retrieval
│   └── safety_gate.py             # Traffic-light safety (Green/Yellow/Red)
├── training/                      # Training prescription
│   ├── prescription.py            # Prescription generator
│   └── acwr.py                    # ACWR workload management
├── analysis/                      # Analysis & visualization
│   ├── statistics.py              # t-test/ANCOVA/Hedges' g/Log-rank
│   └── visualization.py           # All paper figures
├── experiments/                   # Experiments
│   └── run_analysis.py            # End-to-end RCT simulation + report
├── utils/                         # Utilities (logging/seed/IO)
├── data/                          # Data directory (raw/processed/synthetic)
├── output/                        # Output (figures/reports)
└── checkpoints/                   # Model weight placeholder
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-name>/osits.git
cd osits

# Python 3.9+ recommended
pip install -r requirements.txt
```

Core dependencies (see `requirements.txt`):
- `numpy`, `pandas` — numerical and data processing
- `scipy` — statistical analysis
- `matplotlib` — visualization
- (Optional) `openai` / `torch` — real LLM access and deep learning

---

## Quick Start

### 1. End-to-end run (recommended)

```bash
python main.py all
```

This automatically performs: synthetic data generation → preprocessing → knowledge-graph construction → decision-engine run → statistical analysis → all figures → experiment report.

### 2. Data preprocessing

```bash
python main.py preprocess
```

### 3. Knowledge graph and safety rules

```bash
python main.py kg
```

### 4. Generate a prescription for a single athlete

```bash
# Athlete #1, Week 3, Session 1
python main.py decide --id 1 --week 3 --session 1 --acwr 1.05
```

### 5. Statistical analysis + visualization

```bash
python main.py analyze
```

---

## Core Mechanisms

### Knowledge Graph (KG)
- Encodes exercise→muscle, exercise→movement pattern, injury→biomechanical cause, obesity grade→contraindication/substitution triples
- Example safety rules:
  - `R1`: BMI>30 prohibits squats with knee flexion beyond 90 degrees
  - `R2`: weight>100kg prohibits depth jumps / high box jumps (per NSCA position statement)
  - `R4/R5`: knee valgus >8 deg forces halt / 5-8 deg warns and switches to banded lateral walks
- **TransE embedding**: `head + relation ~= tail`, used for RAG vector retrieval

### RAG Retrieval Augmentation
- Encodes the athlete state into a query vector and performs vector-similarity retrieval over knowledge-graph subgraphs
- Retrieved evidence triples are injected into the LLM context to suppress hallucination and ensure evidence-based decisions

### Traffic-Light Safety (Green / Yellow / Red)
| State | Trigger | System Action |
|-------|---------|---------------|
| Green | HRV normal, movement quality high | Execute the plan |
| Yellow | Mild HRV suppression / error rate>15% / knee valgus 5-8 deg | Reduce next-set intensity by 10-15% |
| Red | Knee valgus>8 deg / RPE>17 / severe HRV suppression | Forcibly pause, switch to non-weight-bearing core activation |

### LLM Decision Engine
- **Pluggable backends**: `rule` (default offline) / `mock` (simulated) / `openai` (real LLM such as Qwen)
- **LoRA adaptation**: low-rank decomposition `W = W0 + BA`, only the delta is updated
- **Monte-Carlo Dropout**: multiple inference samples estimate epistemic uncertainty
- **Human-in-the-Loop**: when uncertainty exceeds the threshold, the decision is deferred to a human coach

---

## Reproducing the Paper Results

After running `python main.py all`, `output/reports/experiment_report.md` reports between-group differences consistent with the paper:

| Metric | EG | CG | Paper p |
|--------|----|----|---------|
| FMS total | significantly higher | lower | <0.001 |
| YBT composite | significantly higher | lower | <0.001 |
| 3/4-court sprint | significantly faster | slower | <0.01 |
| Adherence | 94.3% | 86.7% | <0.001 |
| Injury rate | 0 | 12.5/1000h | 0.024 |

> Note: this project uses synthetic data; exact statistic values may differ slightly from the paper, but directions and significance are consistent.

---

## Testing

```bash
# Smoke test all subcommands
python main.py preprocess && python main.py kg && python main.py decide
# Full pipeline
python main.py all
```

---

## Scope of the Reference Implementation

This project is an **engineering reference implementation** of the paper, focusing on the algorithmic architecture and pipeline reproduction. For real-world hardware deployment:
1. Replace `data_preprocess/generate_synthetic_data.py` with a real sensor data stream
2. Configure `OSITS_LLM_BACKEND=openai` to connect a real LLM
3. Deploy per applicable IRB and ethical requirements

---

## License

MIT License (research-friendly). Please cite the paper when using this implementation.

## Acknowledgement

This implementation is based on: *Large Model-Driven Functional Training System for Basketball and Athletics For Obesity-Specific Intelligent Training*.
