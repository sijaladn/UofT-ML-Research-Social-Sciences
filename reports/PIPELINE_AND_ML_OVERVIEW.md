# Pipeline and ML Overview

## 1) Organized Project Structure

```text
Thesis 3/
├── data/
│   ├── score_sheets/
│   │   ├── Combined_Tracking_with_Scores.xlsx
│   │   ├── Child_Interaction_Scores_Data_Check (1).xlsx
│   │   └── data_unusable.xlsx
│   └── transcripts/
│       ├── with_scores/
│       │   ├── Transcriptions_DOCX/
│       │   ├── Transcriptions_PDF/
│       │   ├── transcript_word_counts.csv
│       │   └── ...
│       ├── root_docx/
│       └── root_pdf/
├── scripts/
│   ├── rifl_baseline.py
│   ├── rifl_optimized_runner.py
│   └── frozen_encoder_linear_baselines.py
├── outputs/
│   ├── baseline/
│   ├── optimized/
│   └── frozen_encoder/
└── reports/
    ├── PIPELINE_AND_ML_OVERVIEW.md
    └── RIFL_PIPELINE_EXPERIMENT_REPORT_LEGACY.md
```

## 2) End-to-End Pipeline (What Happens)

1. Load score sheet (`Combined_Data` in `data/score_sheets/Combined_Tracking_with_Scores.xlsx`).
2. Normalize transcript keys and family IDs.
3. Resolve each row to a DOCX transcript in `data/transcripts/with_scores/Transcriptions_DOCX`.
4. Parse transcript content (tables or paragraph fallback), normalize speakers/timestamps, build canonical sequence.
5. Build features (traditional numeric, frozen embeddings, and diagnostic feature sets).
6. Train only leakage-safe CV pipelines (imputer/scaler/model fit only on training folds).
7. Evaluate with MAE (primary), RMSE, R2, and overfit gap.
8. Save outputs to `outputs/`.

## 3) Traditional ML Methods

### A) Transcript-Level Baseline (`scripts/rifl_baseline.py`)
- Features: numeric interaction features from transcript parsing:
  - word counts/ratios (total, mom, child), question counts/rates, inaudible counts/rates,
  - turn count, mean/max/min latency, total duration, task indicator.
- Model: Ridge regression.
- Split: GroupKFold by family (no family overlap across folds).
- Output:
  - `outputs/baseline/transcript_features.csv`
  - `outputs/baseline/cv_fold_metrics.csv`

### B) Family-Level Optimized Traditional Runner (`scripts/rifl_optimized_runner.py`)
- Data regime: Book-only, aggregated to one row per family.
- Models: ElasticNet and Ridge.
- Tuning: nested CV (outer 5, inner 4).
- Hyperparameter grids:
  - ElasticNet: `alpha ∈ [0.03, 0.1, 0.3, 1.0]`, `l1_ratio ∈ [0.1, 0.3, 0.5, 0.7]`
  - Ridge: `alpha ∈ [30, 100, 300]`
- Selection metric: validation MAE.
- Output:
  - `outputs/optimized/family_book_dataset.csv`
  - `outputs/optimized/model_fold_metrics.csv`
  - `outputs/optimized/model_summary.csv`
  - `outputs/optimized/best_model_full_fit.json`

## 4) New Frozen Encoder Methods (No Fine-Tuning)

Implemented in `scripts/frozen_encoder_linear_baselines.py`.

### A) SBERT Frozen Embeddings
- Encoder: `sentence-transformers/all-MiniLM-L6-v2`.
- Long-text handling:
  1. split transcript into sentences,
  2. group ~3–5 sentence chunks,
  3. embed each chunk,
  4. mean-pool chunk embeddings to one transcript vector.
- Cache: `outputs/frozen_encoder/cache/sentence-transformers_all-MiniLM-L6-v2_embeddings.pkl`.

### B) DistilBERT Frozen Embeddings
- Encoder: `distilbert-base-uncased`.
- Long-text handling:
  1. tokenize full transcript,
  2. sliding token windows with stride,
  3. attention-mask-aware mean pooling per window,
  4. mean pooling over windows to one transcript vector.
- Cache: `outputs/frozen_encoder/cache/distilbert-base-uncased_embeddings.pkl`.

### C) Allowed Heads and CV Protocol
- Heads: Ridge / ElasticNet only (linear heads).
- Nested CV: outer GroupKFold(5), inner GroupKFold(4), grouped by family.
- Primary selection metric: inner-CV MAE.
- Determinism: `numpy`, `torch`, `python` seeds = 42.
- `torch.no_grad()` used during embedding extraction.

### D) Frozen-Encoder Experiment Feature Sets
- `sbert_frozen`
- `distilbert_frozen`
- `numeric_engineered` (traditional numeric baseline under same transcript-level protocol)
- Diagnostics:
  - `style_only`, `dynamics_only`, `liwc_proxy_only`
  - `sbert_plus_style`, `distilbert_plus_style`
  - `sbert_plus_dynamics`, `distilbert_plus_dynamics`
  - `sbert_plus_liwc_proxy`, `distilbert_plus_liwc_proxy`

### E) Diagnostic Feature Definitions
- Style features: avg sentence length, avg word length, type-token ratio, punctuation rates, pronoun rates, stopword ratio, readability proxy.
- Dynamics features: turn count, turn-taking ratio, mean turn length by speaker, short-turn interruption proxy, question rate by speaker, parent/child word ratio, latency proxy.
- LIWC-proxy features: open-lexicon category rates (joy, sadness, anger, fear, social, cognitive, affect total).

## 5) Current Best Results (Important Distinction)

- **Best overall validated result in this project (family-level optimized traditional ML):**
  - `elasticnet_num` from `outputs/optimized/model_summary.csv`
  - MAE `0.3475`, RMSE `0.4614`, R2 `0.2170`

- **Best in new transcript-level frozen-encoder study:**
  - `numeric_engineered` from `outputs/frozen_encoder/results.csv`
  - MAE `0.4347`, RMSE `0.5637`, R2 `0.0527`
  - SBERT/DistilBERT frozen variants did not beat the family-level optimized traditional model.

## 6) Repro Commands (from repo root)

```bash
python3 scripts/rifl_baseline.py
python3 scripts/rifl_optimized_runner.py
python3 scripts/frozen_encoder_linear_baselines.py
```

These defaults now point to the reorganized `data/`, `outputs/`, and `reports/` layout.
