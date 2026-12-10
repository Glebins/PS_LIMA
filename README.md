# PS-LIME: Local Explanations with Pattern Concept Lattices

Local explanations of a binary Random Forest classifier on the Wine Quality dataset using projected interval pattern structures and Close-by-One (CbO) concept lattices.

## Overview

Instead of fitting a weighted linear surrogate like tabular LIME, PS-LIME queries a black-box classifier on domain-valid local perturbations around an instance `x`, projects the top-4 locally correlated numerical features onto tertile quantile intervals (keeping wine `type` fixed), and builds an exact concept lattice over frequent closed patterns (`min_support = 15`). Selected concepts form a disjunctive interval rule accompanied by Hasse lattice fragments tracing how added constraints raise class purity.

Main experimental choices and findings:
- **Preprocessing (`data/raw/wine_quality.csv`)**: drops `34` rows with missing values and removes `1,168` exact duplicates prior to splitting (`5,295` unique wines; `4,236` train / `1,059` test, target `quality >= 6`).
- **Domain-aware perturbations**: keeps wine `type` fixed, scales Gaussian noise by type-conditional standard deviations (`gaussian_type`), clips values to training bounds, and enforces `free sulfur dioxide <= total sulfur dioxide`. Also compares `gaussian_global`, `local_quantile`, and `nn_interpolation`.
- **Concept selection**: strict pure rules (`purity = 1.0`) reach `0.819` mean fidelity across 8 test cases (and find no pure concept on borderline sample `5123`), whereas allowing `alpha = 0.80` purity increases mean fidelity to `0.928` (`0.934` weighted) across `2.0` concepts on average, compared with `0.942` for Tabular LIME (`k = 4`) and `0.950` for shallow local decision trees (`max_depth = 3`).

## Repository Structure

```text
├── data/
│   ├── raw/wine_quality.csv
│   └── processed/                  # Stratified train.csv, test.csv, metadata.json
├── notebooks/
│   └── ps_lime_pipeline.ipynb      # End-to-end experiments and visualizations
├── src/
│   ├── data.py                     # Cleaning, deduplication, stratified split
│   ├── blackbox.py                 # Random Forest pipeline and test case selection
│   ├── perturbation.py             # Domain-aware sampling strategies and kernel weights
│   ├── pattern_structure.py        # Feature projection, quantile bins, interordinal scaling
│   ├── lattice.py                  # Close-by-One (CbO) enumeration and Hasse edges
│   ├── concept_scoring.py          # Purity, fidelity, and Monte Carlo Kuznetsov stability
│   ├── explanations.py             # Disjunctive rule selection, paths, lattice plots
│   ├── evaluation.py               # Fidelity and coverage evaluation helpers
│   ├── baselines.py                # Tabular LIME and local decision tree baselines
│   └── experiments.py              # Strategy, kernel, alpha-weak, and baseline runs
├── outputs/
│   ├── blackbox_rf.joblib
│   ├── blackbox_metrics.json
│   ├── selected_instances.csv
│   ├── explanations/               # Per-instance JSON explanations and summary metrics
│   ├── experiments/                # Ablation and baseline comparison tables
│   └── local_lattices/             # Rendered Hasse lattice diagrams
├── reports/
│   ├── report.pdf                  # Technical report
│   └── presentation.pdf            # 9-slide presentation
├── README.md
└── requirements.txt
```

## Setup and Usage

Install the Python dependencies and run the notebook end-to-end:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/ps_lime_pipeline.ipynb
```
