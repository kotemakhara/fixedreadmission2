# Predicting 30-day hospital readmission (diabetes dataset)

ITEC 3040, Group F. One notebook, `readmission_model.ipynb`, that combines Kote's sectioned notebook,
the additions in `corrections.py`, and Ayesha's repo, with every known bug fixed.

## How to run

1. Open `readmission_model.ipynb` in Google Colab.
2. **Runtime → Restart session and run all.**

The data is downloaded with `kagglehub`. If `diabetic_data.csv` is in the same folder, that file is used
instead. Every random step uses `random_state = 42`, so results are the same on each run.

The notebook saves:
- `prepared_diabetes_data.pkl`: the cleaned, split and encoded data (section 5)
- `preprocessor.pkl`, `xgboost_model.pkl`, `threshold.pkl`: the final model files that the Streamlit app loads (section 7)

Libraries: pandas, NumPy, scikit-learn, XGBoost, SHAP, matplotlib (all preinstalled in Colab).

## Sections

| # | Section |
|---|---|
| 1 | Setup and data loading |
| 2 | Cleaning and feature engineering |
| 3 | Predictors, target and feature types (plus the readmission-rate-by-feature chart) |
| 4 | Patient-level train / validation / test split |
| 5 | Encoding, scaling and saving the prepared data |
| 6 | Baseline: majority class classifier |
| 7 | XGBoost (tuning, threshold, test results, overfitting check, recall threshold, saved model files) |
| 8 | SHAP explanations (summary, grouped importance, dependence and waterfall plots) |
| 9 | Decision tree (depth, threshold, test results, overfitting check) |
| 10 | Model comparison (table, confusion matrices, ROC curves) |
| 11 | Fairness check (race and gender) |

Cross-validation is intentionally not included.

## How fixes are marked in the code

| Marker | Meaning |
|---|---|
| `# FIX:` | the old code was wrong, crashed on a fresh run, or gave wrong results |
| `# CHANGE:` | a review improvement (the old code worked, this is better or safer) |
| `# ADDED:` | new code that was not in Kote's notebook |
| `# CLEANUP:` | duplicate or unused code that was removed |

## Fixes

| Fix | Section | Was in |
|---|---|---|
| XGBoost development metrics use the validation set, not the test set | 7 | Kote (original) |
| Final test predictions use `best_threshold` instead of a hardcoded 0.15 | 7 | Kote (original) |
| Patients who died removed (discharge codes 11, 19, 20, 21) | 2 | Kote (original) |
| Insulin split into `insulin_given` + `insulin_changed`, so "no insulin" and "steady dose" are different | 2 | Kote |
| `other_drugs` worked out from `rare_drugs` instead of typed by hand | 2 | Kote |
| `sparse_threshold=1.0` so the encoded data is always sparse | 5 | Kote, Ayesha |
| Feature lists saved in the pickle (needed by grouped SHAP) | 5 | Ayesha |
| Wrong `groups.iloc[train_idx]` line removed | 4 | Kote (original) |
| Thresholds rounded (0.13, not 0.13000000000000003) | 7, 9 | Kote, Ayesha |
| Baseline trained on training + validation like the other final models | 6 | Kote |
| Fairness: race and gender taken from the filtered data. Ayesha's version matched about 40% of test stays to the wrong patient | 11 | Ayesha |
| Run order: baseline trained before the data was loaded, and `y_scores_val` / `f1_score` used but never defined (crashed on a fresh run) | 6, 7 | Ayesha |
| Model files saved together from the same run (her `preprocessor.pkl` was older than the model) | 7 | Ayesha |

## Added (from `corrections.py` and Ayesha's repo)

XGBoost tuning on validation, overfitting checks for both models, a recall-focused threshold,
SHAP dependence and waterfall plots, grouped SHAP importance, model comparison, fairness check,
baseline PR-AUC, the readmission-rate-by-feature chart, and saving the model files for the app.

## Results (test set, 20,075 stays)

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| Baseline | — | 0.885 | 0.000 | 0.000 | 0.000 | 0.500 | 0.115 |
| Decision tree (depth 6) | 0.12 | 0.639 | 0.174 | 0.575 | 0.268 | 0.647 | 0.196 |
| XGBoost (depth 3, rate 0.1, 300 trees) | 0.13 | 0.720 | 0.199 | 0.477 | 0.281 | 0.663 | 0.210 |
