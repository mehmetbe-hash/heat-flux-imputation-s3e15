%%writefile README.md
---
title: Heat Flux Imputation (x_e_out)
emoji: 🔥
colorFrom: red
colorTo: orange
sdk: streamlit
app_file: app.py
pinned: false
---

# Feature Imputation with a Heat Flux Dataset

Kaggle Playground Series — Season 3, Episode 15 baseline solution for imputing missing `x_e_out [-]` values using a catalog-compliant `GradientBoostingRegressor` workflow.

## Overview
- **Target:** `x_e_out [-]`
- **Dataset split:** `full` (21,229 rows) for training/validation, `empty` (10,415 rows) for submission imputation
- **Best Baseline Model:** `GradientBoostingRegressor`
- **Validation Metrics:** $R^2 = 0.425$, $\text{RMSE} = 0.0764$

## Repository Contents
- `app.py` — Streamlit application for single-row and batch CSV imputation
- `heat_flux_gb_model.pkl` — Serialized `GradientBoostingRegressor` model
- `submission.csv` — Generated Kaggle submission file (`id,x_e_out [-]`)
- `requirements.txt` — Python dependencies for local and cloud deployment

## Local Run
```bash
pip install -r requirements.txt
streamlit run app.py