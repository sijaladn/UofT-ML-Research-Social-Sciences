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
- `scripts/rifl_item_proxy_runner.py`
  - RIFL item proxy features with Ridge and ElasticNet; no transformer encoders used
- `scripts/elasticnet_frozen_targets.py`
  - ElasticNet-only nested GroupKFold evaluation for numeric, SBERT, and DistilBERT representations across `RIFL_Total` and `RIFL_1` to `RIFL_11`
- `scripts/build_supervisor_review_table.py`
  - builds the supervisor review table with recalculated word counts and prior QC alignment
- `scripts/supervisor_split_benchmark.py`
  - fixed `train/val/test` benchmarking on the supervisor-provided split package, including selector-based top-275 variants and matched action-subset comparisons
- `scripts/supervisor_split_utils.py`
  - shared data-loading and ID-normalisation utilities for the supervisor-split benchmark package
- `scripts/run_attached_table_reproduction.py`
  - reproduces the supervisor-provided attached markdown table on the supervisor split without rerunning the full grid
- `scripts/recover_supervisor_archive_manifest.py`
  - inspects the encrypted supervisor archive and records whether a missing table attachment is present
- `scripts/build_combined_dataset_audit.py`
  - builds the dyad-corrected combined dataset plus workbook/transcript audit outputs
- `scripts/combined_ccm_kfp_dataset.py`
  - shared dataset-loading and QC utilities for the combined CCM+KFP workbook
- `scripts/add_missing_in_transcripts_column.py`
  - updates and aligns transcript-derived columns in Cognitive_Sensitivity_Time4 Excel workbooks from DOCX source files
- `scripts/ccm_kfp_ordinal_runner.py`
  - grouped ordinal-classification experiments on the cleaned combined CCM+KFP dataset
- `scripts/ccm_kfp_ordinal_exhaustive_search.py`
  - exhaustive ordinal classification search across model families and feature sets on the combined CCM+KFP dataset
- `scripts/build_ordinal_binning_note.py`
  - exports threshold, class-balance, and interpretation notes for the ordinal binning runs
- `scripts/block_book_style_experiment.py`
  - block-to-book transcript conversion experiments
- `scripts/ccm_kfp_exhaustive_runner.py`
  - broader source-regime screening for combined `CCM + KFP`
- `scripts/ccm_kfp_targeted_runner.py`
  - targeted follow-up sweeps on the combined CCM+KFP dataset based on exhaustive screening results
- `scripts/ccm_kfp_quick_best_runner.py`
  - fast rerun of best-known combined CCM+KFP configurations for rapid iteration
- `scripts/ccm_kfp_family_all_targets_runner.py`
  - family-level all-target evaluation for `RIFL_Total` and `RIFL_1` to `RIFL_11`
- `scripts/final_targeted_sweeps.py`
  - final targeted model sweeps integrating results from exhaustive and ordinal runners for thesis reporting
- `scripts/build_condensed_results_catalog.py`
  - assembles a condensed annotated results catalog CSV (`final_results_catalog_with_explanations.csv`) across all experiment families
- `scripts/build_thesis_results_exports.py`
  - builds the master thesis results CSV, summary table, guide document, and CCM+KFP regression-vs-ordinal comparison output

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

Build the supervisor review table:

```bash
python3 scripts/build_supervisor_review_table.py
```

Run the supervisor split benchmark:

```bash
python3 scripts/supervisor_split_benchmark.py
```

Inspect the encrypted supervisor archive for missing attachments:

```bash
python3 scripts/recover_supervisor_archive_manifest.py --password <student_number>
```

Build the cleaned combined CCM+KFP audit package:

```bash
python3 scripts/build_combined_dataset_audit.py
```

Run ordinal classification on the cleaned combined dataset:

```bash
python3 scripts/ccm_kfp_ordinal_runner.py --evaluation-level family --label-scheme fixed_3bin
```

Build the ordinal binning note:

```bash
python3 scripts/build_ordinal_binning_note.py
```

Run RIFL item proxy experiments (linear models only):

```bash
python3 scripts/rifl_item_proxy_runner.py
```

Run ElasticNet-only nested evaluation for RIFL_Total and item-level targets:

```bash
python3 scripts/elasticnet_frozen_targets.py
```

Run the exhaustive ordinal classification search on the combined dataset:

```bash
python3 scripts/ccm_kfp_ordinal_exhaustive_search.py --evaluation-level family --label-scheme fixed_3bin
```

Run targeted CCM+KFP follow-up sweeps:

```bash
python3 scripts/ccm_kfp_targeted_runner.py
```

Run a quick rerun of the best-known combined CCM+KFP configurations:

```bash
python3 scripts/ccm_kfp_quick_best_runner.py
```

Reproduce the attached supervisor table benchmark without a full grid rerun:

```bash
python3 scripts/run_attached_table_reproduction.py
```

Update transcript-derived columns in the Cognitive_Sensitivity_Time4 workbooks:

```bash
python3 scripts/add_missing_in_transcripts_column.py --workbook <path_to_workbook> --transcript-dir <path_to_docx_dir>
```

Build the condensed annotated results catalog:

```bash
python3 scripts/build_condensed_results_catalog.py
```

Build the master thesis results exports (CSV, summary, guide, comparison table):

```bash
python3 scripts/build_thesis_results_exports.py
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
- combined CCM+KFP KFP rows are explicitly restricted to primary caregiver dyads (`Dyad 3/4`)
- frozen encoders are cached locally for efficiency
- seeds are set in the main experiment runners where appropriate
- the repository keeps exploratory and final-result scripts separate so the modeling path remains transparent

## Status

This repository reflects an active research codebase rather than a packaged library. The emphasis is on transparent experimental workflows, reproducible comparisons, and clear documentation of modeling decisions.

The most recent phase of work focused on:

- exhaustive and targeted model sweeps across the combined CCM+KFP dataset (`ccm_kfp_exhaustive_runner.py`, `ccm_kfp_targeted_runner.py`, `ccm_kfp_quick_best_runner.py`, `final_targeted_sweeps.py`)
- ordinal classification experiments and exhaustive search (`ccm_kfp_ordinal_runner.py`, `ccm_kfp_ordinal_exhaustive_search.py`, `build_ordinal_binning_note.py`)
- ElasticNet-only and RIFL item-level runs for cleaner thesis comparisons (`elasticnet_frozen_targets.py`, `rifl_item_proxy_runner.py`)
- supervisor split utilities and attached-table reproduction (`supervisor_split_utils.py`, `run_attached_table_reproduction.py`)
- combined dataset loading utilities and workbook column alignment (`combined_ccm_kfp_dataset.py`, `add_missing_in_transcripts_column.py`)
- final thesis export tooling producing the master results CSV, summary, guide, and regression-vs-ordinal comparison (`build_condensed_results_catalog.py`, `build_thesis_results_exports.py`)
