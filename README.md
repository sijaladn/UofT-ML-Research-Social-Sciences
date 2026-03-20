# ML Research for Social Sciences - Child-Parent Interactions Scoring

This repository contains the research code used to study whether parent-child interaction transcripts can be used to predict observational scoring outcomes such as `RIFL_Total` and related item-level targets.

The core idea is simple:

- parent-child conversations contain behavioral signals
- those signals can be represented as structured numeric features and text embeddings
- a small, carefully evaluated machine learning pipeline may recover part of what human coders observe when they score these interactions

## Project Goal

This project asks whether language patterns from structured interaction tasks, especially `book` and `block` tasks, can be used to estimate child-parent interaction quality scores.

In practice, the repository focuses on:

- transcript parsing and normalization
- feature extraction from parent-child language and timing
- frozen-text-encoder experiments
- linear-model evaluation with leakage-safe cross-validation
- comparison across dataset slices such as `CCM`, `KFP`, `book only`, `block only`, and combined regimes

## Research Pipeline

The end-to-end pipeline is:

1. Load score sheets and transcript metadata.
2. Resolve each score row to the correct transcript file.
3. Normalize transcripts into a canonical form with timestamps, speaker roles, and action markers.
4. Build features:
   - engineered numeric features such as word counts, ratios, question counts, turn counts, and timing features
   - frozen embedding representations from models such as `DistilBERT`, `Longformer`, and related baselines
5. Train lightweight predictive heads such as `Ridge` and `ElasticNet`.
6. Evaluate with family-grouped cross-validation using `MAE`, `RMSE`, and `R2`.
7. Compare regimes and preserve the strongest validated results.

## Why Linear Models?

This repository intentionally uses simple predictive heads rather than end-to-end deep fine-tuning because:

- the dataset is relatively small for fully supervised deep learning
- linear models are easier to interpret and debug
- they are more stable under grouped cross-validation
- they make it easier to compare numeric features against embedding-based representations

## Repository Layout

```text
.
├── scripts/        Main experiment runners and shared pipeline code
├── reports/        Research notes and summary documents
├── data/           Local data directory (not tracked in GitHub)
├── outputs/        Local generated results (not tracked in GitHub)
└── experiments/    Local experimental artifacts (not tracked in GitHub)
```

## Main Scripts

- `scripts/rifl_baseline.py`
  - transcript parsing and baseline numeric modeling
- `scripts/rifl_optimized_runner.py`
  - optimized family-level book-only numeric baselines
- `scripts/frozen_encoder_linear_baselines.py`
  - frozen embedding baselines plus numeric, style, dynamics, and proxy features
- `scripts/rifl_combined_top2_runner.py`
  - reruns of top numeric families on the combined dataset
- `scripts/rifl_slice_rankings_runner.py`
  - slice-level comparisons across `CCM`, `KFP`, `book`, and `block`
- `scripts/block_book_style_experiment.py`
  - block-to-book transcript conversion experiments
- `scripts/ccm_kfp_exhaustive_runner.py`
  - broader source-regime screening for combined `CCM + KFP`
- `scripts/ccm_kfp_family_all_targets_runner.py`
  - family-level all-target evaluation for `RIFL_Total` and `RIFL_1` to `RIFL_11`

## Setup

Create a Python environment and install the main dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Typical Commands

Run a baseline numeric pipeline:

```bash
python3 scripts/rifl_baseline.py
```

Run the family-level optimized numeric comparison:

```bash
python3 scripts/rifl_optimized_runner.py
```

Run frozen encoder baselines:

```bash
python3 scripts/frozen_encoder_linear_baselines.py
```

Run slice-level comparisons:

```bash
python3 scripts/rifl_slice_rankings_runner.py
```

## Data and Privacy

This GitHub-facing version is code-first.

Raw transcripts, score sheets, caches, generated outputs, and other potentially sensitive or bulky research artifacts are intentionally excluded from version control.

In particular:

- the child-parent transcripts are private and are not included in this repository
- score sheets and locally derived artifacts are also excluded
- the repository structure still expects local `data/`, `outputs/`, and `experiments/` directories so the pipelines can be reproduced inside an approved research environment

## Notes on Reproducibility

- grouped cross-validation is used to reduce family-level leakage
- frozen encoders are cached locally for efficiency
- seeds are set in the main experiment runners where appropriate
- the repository keeps exploratory and final-result scripts separate so the modeling path remains transparent

## Status

This repository reflects an active research codebase rather than a packaged library. The emphasis is on transparent experimental workflows, reproducible comparisons, and clear documentation of modeling decisions.
