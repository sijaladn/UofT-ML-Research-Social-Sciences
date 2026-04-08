# md_context

This file is the compact project context for any model or collaborator that needs to generate the presentation without re-exploring the full repository.

## 1. Project purpose

- Project: thesis work on predicting RIFL from parent-child interaction transcripts.
- Main question: which transcript representation and modeling level provide the strongest thesis-facing predictive signal under leakage-safe evaluation?
- Main final story: grouped-CV results on the cleaned combined CCM+KFP dataset.
- Presentation goal: explain the method progression, architecture, best defensible results, the ordinal confusion matrices, and the limitations.

## 2. Repository context

- Repo root: repository root
- Presentation handoff folder: `presentation/presentation final/`
- Main project overview source: `reports/PIPELINE_AND_ML_OVERVIEW.md`
- Main result-guide source: `outputs/thesis_results_guide.md`
- Thesis-first validated call pack source: `outputs/supervisor_call_pack/`

Relevant directories:
- `data/`: score sheets and transcripts.
- `scripts/`: experiment runners and export builders.
- `outputs/`: saved experiment outputs, summary CSVs, ordinal prediction files, supervisor benchmark outputs.
- `presentation/presentation final/`: curated presentation assets only.

## 3. Data regimes that matter

1. `my_data_ccm_book_only`
- Older legacy CCM book-only work.
- Data size: 165 family rows.
- Important only for historical context.

2. `my_data_ccm_and_kfp`
- Final combined cleaned CCM+KFP thesis setting.
- Data size: 528 transcript rows across 314 families.
- This is the main thesis comparison set and the main presentation story.

3. `supervisor_full_set` and `supervisor_ccm_book_action_subset`
- Fixed-split supervisor benchmark packages.
- Full package size: 462 rows with train/val/test = 317/74/71.
- These are appendix context only, not directly comparable to the grouped-CV thesis story.

## 4. Targets and evaluation rules

Main thesis track:
- Target: `RIFL_Total`
- Evaluation: grouped CV with family grouping
- Primary regression metric: `val MAE` where lower is better
- Primary ordinal metric: `QWK` where higher is better

Supervisor appendix track:
- Target: `RIFL_avg`
- Evaluation: fixed train/val/test split
- Metrics: `test MAE`, `test QWK`, and supporting metrics depending on row

Naming note:
- `RIFL_Total` and `RIFL_avg` refer to the same underlying 1-5 RIFL summary scale.
- The names differ by source package, and some CCM Block rows use rounded summary scores rather than exact item means.

Critical comparison rules:
- Do not compare grouped-CV thesis rows directly against fixed-split supervisor rows.
- Do not compare regression MAE and ordinal QWK as if they are one unified ranking scale.
- Treat quantile-bin ordinal results as sensitivity analyses because thresholds vary by fold.
- Treat fixed-bin ordinal results as the more stable interpretability story because thresholds are fixed.

## 5. Modeling evolution

The project moved through these milestone stages:

1. Legacy optimized CCM book-only numeric baseline
- Score: `val MAE = 0.3475`
- Why it matters: strongest early book-only numeric family result.
- Why it is not the final headline: older and narrower dataset.

2. Frozen encoder comparison
- Winner: `val MAE = 0.4347`
- Best pure embedding row: `val MAE = 0.4494`
- Main lesson: frozen text embeddings alone did not beat the strongest numeric setup in the legacy setting.

3. RIFL item proxy addition
- Score: `val MAE = 0.4274`
- Main lesson: proxy features improved the legacy setup.

4. Cleaned combined CCM+KFP transcript benchmark
- Score: `val MAE = 0.4626`
- Main lesson: strongest transcript-level grouped-CV regression baseline before family aggregation.

5. Cleaned combined numeric rerun
- Score: `val MAE = 0.5280`
- Main lesson: transcript-level numeric-only features underperformed on the combined data.

6. Family aggregation probe
- Score: `val MAE = 0.4265`
- Main lesson: family-level aggregation plus hybrid features was the major step forward.

7. Final targeted family sweep
- Score: `val MAE = 0.4151`
- Main lesson: this became the final grouped-CV regression headline for the thesis.

8. Ordinal extension
- Family quantile 3-bin: `QWK = 0.4189`
- Transcript quantile 3-bin: `QWK = 0.4108`
- Transcript fixed 3-bin: `QWK = 0.3180`
- Main lesson: quantile binning boosted ordinal ranking metrics, while fixed bins remained more interpretable.

## 6. Final shortlist to present

1. Main thesis regression headline
- Model: `family_longformer_plus_numeric_proxy_meta + ElasticNet`
- Score: `val MAE = 0.4151`
- Level: family
- Scope: final cleaned combined CCM+KFP grouped-CV thesis setting
- Why this is the main best result: strongest saved grouped-CV regression row in the final thesis regime.

2. Best family sensitivity (quantile bins)
- Model: family quantile 3-bin with `family_longformer_plus_numeric_proxy_meta`
- Score: `QWK = 0.4189`
- Balanced accuracy: `0.4947`
- Macro F1: `0.4920`
- Why it matters: highest saved ordinal QWK among the shortlisted models.

3. Best transcript sensitivity (quantile bins)
- Model: transcript quantile 3-bin with `longformer_plus_numeric_proxy_meta`
- Score: `QWK = 0.4108`
- Balanced accuracy: `0.5552`
- Macro F1: `0.5505`
- Why it matters: strongest transcript-level ordinal score when the bins are rebalanced by quantiles.

4. Main transcript ordinal (fixed bins)
- Model: transcript fixed 3-bin with `longformer_frozen`
- Score: `QWK = 0.3180`
- Balanced accuracy: `0.5409`
- Macro F1: `0.5081`
- Why it matters: most defensible threshold-based categorical interpretation because the thresholds are fixed and stable.

## 7. Ordinal binning context

Family quantile 3-bin:
- Thresholds: [3.1515, 3.7273]
- Class balance: low/medium/high = 105/104/105
- Interpretation: strong sensitivity setup because classes are balanced.

Transcript quantile 3-bin:
- Thresholds: [3.0000, 3.8182]
- Class balance: low/medium/high = 105/228/195
- Interpretation: stronger transcript ranking than fixed bins, but still sensitivity-only because thresholds vary by fold.

Transcript fixed 3-bin:
- Thresholds: [2.5000, 4.0000]
- Class balance: low/medium/high = 52/324/152
- Interpretation: lower QWK than transcript quantile, but more stable and easier to explain.

## 8. Regression vs ordinal comparison

Family level:
- Regression: `val MAE = 0.4151`
- Fixed-bin ordinal: `QWK = 0.2717`
- Quantile-bin ordinal: `QWK = 0.4189`
- Main message: family quantile ordinal works much better than family fixed-bin ordinal.

Transcript level:
- Regression: `val MAE = 0.4626`
- Fixed-bin ordinal: `QWK = 0.3180`
- Quantile-bin ordinal: `QWK = 0.4108`
- Main message: transcript quantile ordinal outperforms transcript fixed-bin ordinal.

## 9. Supervisor appendix context

Best full-set benchmark:
- Setup: `Provided 1024 + top275 linear SVR`
- Score: `test MAE = 0.4017`

Best action-subset benchmark:
- Setup: `My Distil + PCA`
- Score: `test MAE = 0.3801`

Strongest attached-table classifier:
- Setup: `Provided 1024 + top275 RF`
- Score: `test QWK = 0.4655`

Important note:
- These rows are useful context only.
- They are not directly comparable to the grouped-CV thesis results because they come from a separate fixed-split benchmark package with different row coverage and subsets.
- The thesis package names the summary score `RIFL_Total`, while the supervisor package names it `RIFL_avg`; they refer to the same underlying scale, with some source-specific rounding differences.

## 10. Curated assets already available in `presentation final`

- `methods_timeline_table.csv`
- `top_results_table.csv`
- `regression_vs_ordinal_table.csv`
- `supervisor_appendix_table.csv`
- `architecture_pipeline.svg`
- `cm_family_quantile.png`
- `cm_transcript_quantile.png`
- `cm_transcript_fixed.png`
- `presentation_outline.md`
- `md_general.md`
- `md_script.md`

## 11. Non-negotiable presentation guardrails

- Do not present the legacy `0.3475` MAE as the final best thesis result.
- Do not collapse the grouped-CV thesis story and the supervisor fixed-split story into one ranking.
- Do not overclaim quantile-bin ordinal runs as the main interpretability result without noting the fold-varying thresholds.
- Do not use the shared RIFL summary scale to collapse the thesis and supervisor tracks into one leaderboard; the split design and row packages still differ.
- Keep the presentation thesis-first, with the supervisor material in a short appendix only.
