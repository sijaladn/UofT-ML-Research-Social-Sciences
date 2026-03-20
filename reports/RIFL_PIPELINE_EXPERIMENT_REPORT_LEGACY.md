# RIFL Prediction Pipeline and Experiment Report

## Objective

Build a leakage-safe, traditional-ML pipeline to predict `RIFL_Total` from parent-child transcripts, with:

- No deep learning
- No synthetic data
- No artificial score inflation
- Explicit overfitting controls

---

## Data and Inputs

- Scores file: `Combined_Tracking_with_Scores.xlsx` (`Combined_Data`, 223 rows)
- Transcript source used for modeling: `Transcriptions_With_Scores/Transcriptions_DOCX` (223 files)
- Unit IDs:
  - Transcript-level ID from `Transcription File`
  - Family-level ID from `ID` (normalized to stable alphanumeric form)

Target:

- `RIFL_Total` (continuous regression)

---

## End-to-End Pipeline

## 1) Transcript parsing and normalization

Implemented in `rifl_baseline.py`.

### Parsing robustness

- Handles docx package variants (`word/document.xml` and `word/document2.xml`)
- Handles both:
  - 3-column transcript tables (`TIME STAMP | AUDIO TRANSCRIPT | ACTION TRANSCRIPT`)
  - Paragraph-only transcripts (fallback path)

### Canonical sequence construction

Per transcript, constructs a single chronological text stream with:

- `[TIME mm:ss]`
- Speaker tokens mapped to canonical set:
  - parent aliases -> `[MOM]`
  - child aliases -> `[CHILD]`
  - other labels -> `[OTHER]` or `[UNKNOWN]`
- Action content prefixed with `[ACTION]`
- Standardized `[inaudible]` token
- Whitespace and punctuation spacing normalization

---

## 2) Feature engineering

Extracted features include:

- Word volumes:
  - `word_count_total`, `word_count_mom`, `word_count_child`
  - `word_ratio_mom`, `word_ratio_child`
- Questions:
  - `question_count_total`, `question_count_mom`, `question_count_child`, `question_rate`
- Noise markers:
  - `inaudible_count`, `inaudible_rate`
- Turn/timing:
  - `turn_count`, `mean_latency`, `max_latency`, `min_latency`, `total_duration`
- Task indicator:
  - `task_is_book`

---

## 3) Leakage controls

Applied throughout:

- Family ID normalization before split logic
- Transcript-level baseline used GroupKFold by family (no family overlap across folds)
- Family-level experiments aggregated to one row per family, eliminating cross-row family leakage by construction
- All scaling/imputation in sklearn pipelines fit inside CV folds only
- Hyperparameter tuning used nested CV (inner tuning, outer unbiased evaluation)

---

## 4) Model families tried

All traditional ML only:

- Ridge
- Elastic Net
- SVR / Linear SVR
- Random Forest
- Extra Trees
- Gradient Boosting
- HistGradientBoosting
- TF-IDF + linear models
- TF-IDF + SVD + linear models (exploratory)

No neural nets were used.

---

## Experiments and Results

## A) Initial transcript-level baseline (row-level, GroupKFold by family)

From `baseline_outputs/cv_fold_metrics.csv`:

- MAE mean: `0.4297`
- RMSE mean: `0.5643`
- R² mean: `0.0622`

Fold MAE values:

- 0.5132, 0.4649, 0.3073, 0.4002, 0.4630

Interpretation:

- Leakage-safe baseline works, but performance is modest.

---

## B) Family-level mixed-task modeling (Book + Block combined per family, exploratory)

Nested CV summary from exploratory sweep:

| Model | MAE Mean | MAE Std | RMSE Mean | R² Mean |
|---|---:|---:|---:|---:|
| ridge_text | 0.3529 | 0.0324 | 0.4633 | 0.0634 |
| ridge_num | 0.3571 | 0.0385 | 0.4689 | 0.0452 |
| enet_num | 0.3640 | 0.0444 | 0.4732 | 0.0322 |
| svr_num | 0.3679 | 0.0493 | 0.4797 | 0.0114 |
| svr_text | 0.3850 | 0.0265 | 0.5029 | -0.1094 |

Interpretation:

- Moving to family-level significantly improved MAE vs transcript-level baseline.
- Mixed Book+Block still carried task heterogeneity noise.

---

## C) Family-level Book-only modeling (best stable regime)

Book-only per-family summary from nested CV:

| Model | MAE Mean | MAE Std | RMSE Mean | R² Mean |
|---|---:|---:|---:|---:|
| enet_num | **0.3475** | 0.0311 | 0.4614 | **0.2171** |
| ridge_text | 0.3508 | 0.0305 | 0.4621 | 0.2141 |
| ridge_num | 0.3511 | 0.0303 | 0.4627 | 0.2121 |
| svr_num | 0.3710 | 0.0203 | 0.4908 | 0.1108 |
| svr_text | 0.3710 | 0.0425 | 0.4790 | 0.1506 |

Interpretation:

- Best stable result was achieved by **ElasticNet on numeric features**.
- Text features were competitive but did not consistently outperform the simpler numeric model.

---

## D) Tree-model check (Book-only family, exploratory)

| Model | MAE Mean | MAE Std | RMSE Mean | R² Mean |
|---|---:|---:|---:|---:|
| et | 0.3688 | 0.0381 | 0.4769 | 0.1638 |
| rf | 0.3738 | 0.0387 | 0.4827 | 0.1429 |
| gbr | 0.3796 | 0.0379 | 0.4923 | 0.1066 |
| hgb | 0.3911 | 0.0357 | 0.5003 | 0.0743 |

Interpretation:

- Tree ensembles were consistently worse than linear regularized models on this dataset size.

---

## E) TF-IDF + SVD fusion (exploratory)

- Ridge+SVD showed promising folds (e.g., 0.3116, 0.3187, 0.3311) but also unstable folds (e.g., 0.3988).
- Additional SVD runs were much slower and less stable operationally.
- Not selected for final default due stability and reproducibility priorities.

---

## Final Selected Pipeline

Implemented in `rifl_optimized_runner.py`.

Scope:

- One row per family (Book-only aggregation)
- Nested CV:
  - Outer: 5-fold shuffled KFold
  - Inner: 4-fold shuffled KFold
- Candidate models:
  - `elasticnet_num`
  - `ridge_num`

Final summary from `optimized_outputs/model_summary.csv`:

| Model | Val MAE Mean | Val MAE Std | Val RMSE Mean | Val R² Mean | Train MAE Mean | Overfit Gap (MAE) |
|---|---:|---:|---:|---:|---:|---:|
| elasticnet_num | **0.3475** | 0.0311 | **0.4614** | **0.2170** | 0.3356 | **0.0119** |
| ridge_num | 0.3511 | 0.0303 | 0.4627 | 0.2121 | 0.3329 | 0.0181 |

Best full-data hyperparameters (`optimized_outputs/best_model_full_fit.json`):

- `model = elasticnet_num`
- `alpha = 0.3`
- `l1_ratio = 0.1`
- In-sample MAE on full data: `0.3374` (reported for reference only; selection based on CV)

---

## Why this is the best model

1. Lowest cross-validated MAE among stable candidates.
2. Best or tied-best RMSE and R².
3. Smallest train-vs-validation MAE gap (`0.0119`), indicating low overfitting.
4. Simpler than text-heavy pipelines, so lower variance and easier reproducibility.
5. Wins under nested CV, so improvement is not from tuning leakage.

---

## Why overfitting is low

Evidence:

- Overfit gap is small:
  - `val_mae_mean - train_mae_mean = 0.0119`
- Fold variability is moderate:
  - MAE std `0.0311`
- Selection used nested CV:
  - Hyperparameters chosen on inner folds only
  - Performance reported on outer holdout folds
- Family leakage removed:
  - One row per family in final stage

This is strong evidence the model is learning generalizable structure rather than memorizing folds.

---

## Result summary (start -> best)

- Initial leakage-safe transcript baseline:
  - MAE `0.4297`, R² `0.0622`
- Final selected model:
  - MAE `0.3475`, R² `0.2170`

Relative MAE improvement:

- ~`19%` lower error vs initial baseline.

---

## Generated artifacts

- Baseline:
  - `baseline_outputs/transcript_features.csv`
  - `baseline_outputs/cv_fold_metrics.csv`
- Final optimized:
  - `optimized_outputs/family_book_dataset.csv`
  - `optimized_outputs/model_fold_metrics.csv`
  - `optimized_outputs/model_summary.csv`
  - `optimized_outputs/best_model_full_fit.json`

---

## Re-run commands

- Baseline transcript-level run:
  - `python3 rifl_baseline.py`
- Final optimized family-level run:
  - `python3 rifl_optimized_runner.py`
