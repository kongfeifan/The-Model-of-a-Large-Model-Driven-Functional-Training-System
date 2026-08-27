# -*- coding: utf-8 -*-
"""
This package: Data Preprocessing
==========================================
Corresponding to paper section 3.1 "State Space Representation".

Raw data collected by the multimodal perception layer (RGB-D camera /
pressure-sensing insole / wearable HRV monitor) is processed here into a
unified numerical state vector:

- HRV features: RR-interval series -> Poincare SD1/SD2, RMSSD, LF/HF, etc.
- Biomechanical features: joint angles, knee valgus angle, CoM trajectory
  variance, movement asymmetry
- ACWR workload management metrics
- Data normalization / smoothing / cleaning

The module also provides `generate_synthetic_data.py` to generate the
reproducible synthetic dataset required by the paper experiment, so that
the whole system can run end-to-end without real hardware devices.
"""
