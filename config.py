# -*- coding: utf-8 -*-
"""
Global Configuration File
==========================================
Large Model-Driven Functional Training System for Basketball and
Athletics For Obesity-Specific Intelligent Training (OSITS)

Corresponding paper:
    "The Model of a Large Model-Driven Functional Training System for
     Basketball and Athletics For Obesity-Specific Intelligent Training"

This file centralizes system paths, experiment parameters, knowledge
graph configuration, and decision engine configuration. All modules
read configuration from this file to avoid hardcoding.
"""

import os
from pathlib import Path

# ============================ Path Configuration ============================
# Project root directory (parent of this file)
ROOT_DIR = Path(__file__).resolve().parent

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"

OUTPUT_DIR = ROOT_DIR / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"
REPORTS_DIR = OUTPUT_DIR / "reports"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"

for _d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, SYNTHETIC_DATA_DIR,
           FIGURES_DIR, REPORTS_DIR, CHECKPOINTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ============================ Data Configuration ============================
RANDOM_SEED = 42            # Global random seed for reproducibility

# Data file names
SYNTHETIC_RAW_CSV = SYNTHETIC_DATA_DIR / "synthetic_participants.csv"
PROCESSED_DAILY_CSV = PROCESSED_DATA_DIR / "daily_session_data.csv"
PROCESSED_WEEKLY_CSV = PROCESSED_DATA_DIR / "weekly_summary.csv"
RESULTS_CSV = REPORTS_DIR / "trial_results.csv"

# ============================ Experimental Design ============================
# Stratified randomized controlled trial (Stratified RCT)
N_PER_GROUP = 30            # Participants per group (paper: 30, 15 basketball + 15 athletics)
N_GROUPS = 2                # Experimental group + Control group
INTERVENTION_WEEKS = 12     # Intervention duration (weeks)
SESSIONS_PER_WEEK = 5       # Training sessions per week
SESSION_MINUTES = 90        # Session duration (minutes)

# Inclusion criteria
AGE_MIN, AGE_MAX = 18, 24
BMI_MIN, BMI_MAX = 28.0, 35.0   # Obesity range (kg/m2)

# Exclusion criteria
ATTENDANCE_MIN_RATE = 0.80  # Drop participants with attendance < 80% (48/60 sessions)

# ============================ Knowledge Graph Configuration ============================
# TransE embedding dimension (paper: entities/relations mapped to vectors,
# head + relation = tail)
KG_EMBEDDING_DIM = 32
KG_EMBEDDING_LR = 0.01
KG_EMBEDDING_EPOCHS = 200
KG_MARGIN = 1.0             # TransE hinge loss margin

# ============================ RAG Retrieval Configuration ============================
RAG_TOP_K = 5               # Number of retrieved rules
RAG_SIMILARITY_THRESHOLD = 0.35   # Similarity threshold for evidence injection
FAISS_NLIST = 4             # Vector index nlist (paper mentions FAISS)

# ============================ Decision Engine (LLM) Configuration ============================
# The paper fine-tunes Qwen-72B with LoRA; this project provides a pluggable
# LLM backend.
# Available backends:
#   "rule"   : pure rule + knowledge graph reasoning (offline, default)
#   "mock"   : simulated LLM call (demonstrates the full RAG pipeline, reproducible)
#   "openai" : real LLM compatible with the OpenAI API (requires API key + base_url)
LLM_BACKEND = os.environ.get("OSITS_LLM_BACKEND", "rule")
LLM_API_KEY = os.environ.get("OSITS_LLM_API_KEY", "")
LLM_BASE_URL = os.environ.get("OSITS_LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL_NAME = os.environ.get("OSITS_LLM_MODEL_NAME", "qwen-72b-chat")
LLM_TEMPERATURE = 0.3       # Low temperature for stable prescriptions
LLM_MAX_TOKENS = 512

# ============================ Safety Mechanism Configuration ============================
# Traffic-light thresholds (Green / Yellow / Red) -- paper section 4.3.2
HRV_YELLOW_RATIO = 0.90     # HRV < 90% of baseline -> Yellow
HRV_RED_RATIO = 0.75        # HRV < 75% of baseline -> Red
HEART_RATE_CEILING = 0.88   # HR above 88% of max -> reduce intensity
MAX_HEART_RATE = 195        # Estimated max HR (participants around 20 y/o)
MOTION_ERROR_RATE_YELLOW = 0.15  # Motion error rate > 15% -> Yellow
KNEE_VALGUS_WARN_DEG = 5.0       # Knee valgus > 5 deg -> warn and substitute
KNEE_VALGUS_HALT_DEG = 8.0       # Knee valgus > 8 deg -> halt (Red)
RPE_HALT = 17                    # Self-reported RPE > 17 -> halt (Red)
INTENSITY_REDUCE_FACTOR = 0.15   # Intensity reduction of 10-15% in Yellow state

# ACWR (Acute:Chronic Workload Ratio) safe range -- paper section 5.5
ACWR_SAFE_LOW = 0.8
ACWR_SAFE_HIGH = 1.3
ACWR_INJURY_THRESHOLD = 1.5

# Uncertainty threshold (Monte Carlo Dropout)
UNCERTAINTY_HITL_THRESHOLD = 0.5  # Above this, trigger Human-in-the-Loop

# ============================ Model / Training Configuration ============================
# LoRA low-rank decomposition (paper 3.4): W = W0 + BA, B in R^{dxr}, A in R^{rxd}
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1

# Monte Carlo Dropout inference sampling count (epistemic uncertainty)
MC_DROPOUT_SAMPLES = 30

# ============================ Statistics Configuration ============================
ALPHA = 0.05                # Significance level
POWER = 0.80                # Statistical power
EFFECT_SIZE = 0.8           # Medium effect size Cohen's d
G_POWER_MIN_PER_GROUP = 26  # Minimum sample size per group from G*Power
