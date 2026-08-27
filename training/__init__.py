# -*- coding: utf-8 -*-
"""
This package: Training Prescription and Workload Management
==========================================
Corresponding to paper sections 3.1 / 4.3.2:

- Action space A = (exercise, intensity, sets x reps, rest interval)
- Feasible-region constraints: derived from the knowledge graph to filter
  unsafe prescriptions
- ACWR (Acute:Chronic Workload Ratio) workload management:
      ACWR = acute load (this week) / chronic load (previous 4-week average)
      Safe range 0.8~1.3, >1.5 is the injury-risk threshold (paper 5.5)
- Traffic-light mechanism (Green/Yellow/Red) drives load modulation
"""
