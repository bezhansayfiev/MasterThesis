# Causal Survival Modelling Using Continuously Updated Clinical Data

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)

This repository contains the source code and implementation framework for the Master's Thesis: **"Causal Survival Modelling Using Continuously Updated Clinical Data"** (FAU Erlangen-Nürnberg, 2026).

## Abstract

Clinical decision support systems using longitudinal clinical data must dynamically adapt to patient state changes. Standard baseline survival models (e.g., Cox PH, Random Survival Forests) degrade over time, while unconditional model retraining is computationally wasteful. 

This framework presents a **Dynamic Causal Survival Framework** integrating:
1. **Dynamic Landmarking** to incorporate evolving longitudinal biomarkers (e.g., Prothrombin time).
2. **Landmark T-Learner** meta-learning architecture to estimate Individualized Treatment Effects (ITE) and Average Treatment Effects (ATE).
3. **GateKeeper Layer** for automated monitoring of covariate drift, concept drift, and novelty detection to trigger selective model updates (`SAFE`, `RECALIBRATION`, `RETRAINING`, or `MANUAL REVIEW`).

## Repository Structure

```
.
├── data/
│   ├── csl.csv                          # CSL liver cirrhosis longitudinal dataset
│   └── csl_description.md               # Column-level dataset documentation
├── model/
│   ├── models.py                        # Cox PH, Random Survival Forest, Time-Varying Cox, and MSM wrappers
│   ├── tlearner.py                      # Landmark-based T-Learner (counterfactual survival, ITE/ATE)
│   └── gatekeeper.py                    # Covariate/concept drift and novelty detection layer
├── utils.py                             # Data loaders, landmark dataset builder, IPCW metrics, KM plotters
├── data_summary.py                      # Prints descriptive statistics for the cohort
├── dynamic_survival_prediction.py       # Trains and evaluates the landmark survival models
├── dynamic_causal_inference.py          # Estimates and compares ITE/ATE (T-Learner vs. MSM)
├── model_adaptation_and_gatekeeper.py   # Runs recalibration/retraining and GateKeeper drift scenarios
├── LICENSE
└── README.md
```

## Installation & Setup

1. Clone the repository:

```bash
git clone https://github.com/your-username/csl-causal-survival.git
cd csl-causal-survival
```
