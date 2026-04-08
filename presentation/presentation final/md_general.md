# md_general

This file explains every presentation asset in this folder, what result it represents, where it comes from, and how to talk through it in the presentation.

## 1. How to read this folder

- The main thesis story is the grouped-CV combined CCM+KFP work on `RIFL_Total`.
- The appendix story is the fixed-split benchmark package on `RIFL_avg`.
- `RIFL_Total` in the thesis package and `RIFL_avg` in the supervisor package refer to the same underlying 1-5 RIFL summary scale; the names differ by source package, and some CCM Block rows use rounded summary values instead of exact item means.
- These two tracks should not be ranked on one leaderboard because the row packages and split designs differ.
- Regression rows use `val MAE` or `test MAE`, where lower is better.
- Ordinal rows use `QWK`, where higher is better.
- Quantile-bin ordinal runs are sensitivity analyses because the thresholds vary by fold.
- Fixed-bin ordinal runs are easier to interpret because the thresholds stay fixed at `[2.5, 4.0]`.

## 2. What each file in `presentation final` is for

- `methods_timeline_table.csv`: concise milestone table showing how the project evolved from legacy book-only work to the final combined thesis story. It was derived from `outputs/final_results_catalog_with_explanations.csv` and `outputs/thesis_results_master.csv`.
- `top_results_table.csv`: the four results that matter most for the presentation. It comes from the validated shortlist in `outputs/supervisor_call_pack/shortlist_models.csv`.
- `regression_vs_ordinal_table.csv`: a compact comparison of regression vs ordinal framing at the family and transcript levels. It comes from `outputs/thesis_ccm_kfp_regression_vs_ordinal.csv`.
- `architecture_pipeline.svg`: a presentation-only visual distilled from `reports/PIPELINE_AND_ML_OVERVIEW.md`.
- `cm_family_quantile.png`: family-level quantile-bin confusion matrix visual built from `outputs/ccm_kfp_ordinal/family_quantile_3bin_predictions.csv`.
- `cm_transcript_quantile.png`: transcript-level quantile-bin confusion matrix visual built from `outputs/ccm_kfp_ordinal/transcript_quantile_3bin_predictions.csv`.
- `cm_transcript_fixed.png`: transcript-level fixed-bin confusion matrix visual built from `outputs/ccm_kfp_ordinal/transcript_fixed_3bin_predictions.csv`.
- `supervisor_appendix_table.csv`: the trimmed fixed-split appendix benchmark table drawn from `outputs/supervisor_split_benchmark/benchmark_results.csv` and `outputs/supervisor_split_benchmark/attached_table_reproduction_results.csv`.
- `presentation_outline.md`: short presentation flow.
- `md_script.md`: longer slide-by-slide script.

## 3. Which result is the best, and why

### 3.1 Best main thesis result

- Result: `family_longformer_plus_numeric_proxy_meta + ElasticNet`
- Score: `val MAE = 0.4151`
- Scope: combined cleaned CCM+KFP dataset, grouped CV, family level, `RIFL_Total`
- Rows / families: `314 / 314`
- Source file: `outputs/final_targeted_sweeps/combined_family_targeted_summary.csv`
- Why this is the main best result: it is the strongest saved grouped-CV regression row inside the final combined thesis setting, which is the fairest headline for the thesis story.
- Why not the lower `0.3475` legacy MAE: that older result came from the original CCM book-only family dataset, not the cleaned combined CCM+KFP thesis setup. It is useful historical context, but not the final apples-to-apples thesis headline.

### 3.2 Best family sensitivity result under quantile bins

- Result: family quantile 3-bin using `family_longformer_plus_numeric_proxy_meta`
- Score: `QWK = 0.4189`
- Extra metrics: balanced accuracy `0.4947`, macro F1 `0.4920`
- Scope: combined cleaned CCM+KFP dataset, grouped CV, family level
- Source file: `outputs/ccm_kfp_ordinal/family_quantile_3bin_summary.json`
- Why this is the best saved ordinal score: it is the highest saved `QWK` across the shortlisted ordinal models.
- Why it is still labeled sensitivity: the thresholds are quantile-based and vary by fold, so the categories are less fixed and less directly interpretable than the fixed-bin thesis result.
- Why it looks strong: global class balance is nearly perfect at low/medium/high = 105/104/105.

### 3.3 Best transcript-level ordinal sensitivity result

- Result: transcript quantile 3-bin using `longformer_plus_numeric_proxy_meta`
- Score: `QWK = 0.4108`
- Extra metrics: balanced accuracy `0.5552`, macro F1 `0.5505`
- Scope: combined cleaned CCM+KFP dataset, grouped CV, transcript level
- Source file: `outputs/ccm_kfp_ordinal/transcript_quantile_3bin_summary.json`
- Why it matters: this is the strongest transcript-level ordinal sensitivity run and shows that quantile binning helps the transcript story too.
- Why it is not the main thesis ordinal row: again, the quantile thresholds vary by fold, so it is stronger as robustness evidence than as the main categorical interpretation.

### 3.4 Main transcript ordinal result under fixed bins

- Result: transcript fixed 3-bin using `longformer_frozen`
- Score: `QWK = 0.3180`
- Extra metrics: balanced accuracy `0.5409`, macro F1 `0.5081`
- Scope: combined cleaned CCM+KFP dataset, grouped CV, transcript level
- Source file: `outputs/ccm_kfp_ordinal/transcript_fixed_3bin_summary.json`
- Why this is the thesis-main ordinal row: the thresholds are fixed at `[2.5000, 4.0000]`, which makes the categories stable and easier to explain clearly.
- Why the QWK is lower than the quantile runs: the fixed bins create a much more uneven class distribution at low/medium/high = 52/324/152, so the low class becomes harder to recover.

## 4. What else was tried, and why it was not chosen as the headline

1. Legacy optimized CCM book-only numeric baseline: `val MAE = 0.3475` from `outputs/optimized/model_summary.csv`. Strong early result, but it belongs to the old book-only CCM family setup rather than the final combined thesis setting.
2. Frozen encoder comparison winner: `val MAE = 0.4347` from `outputs/frozen_encoder/results.csv`. This comparison showed that frozen encoders did not beat the strongest numeric winner in the legacy setting.
3. Best pure frozen embedding in the legacy study: `val MAE = 0.4494` from `outputs/frozen_encoder/results.csv`. Useful evidence that embeddings alone were not enough.
4. RIFL item proxy winner: `val MAE = 0.4274` from `outputs/rifl_item_proxy/results.csv`. This improved the legacy setup, but it was still not the final combined thesis regime.
5. Combined transcript benchmark: `val MAE = 0.4626` from `outputs/slice_rankings/ccm_kfp_leaderboard_all.csv`. Important because it is the strongest transcript regression baseline in the final combined grouped-CV setting, but it underperformed the later family-level aggregation.
6. Combined numeric rerun: `val MAE = 0.5280` from `outputs/combined_top2_models/model_summary.csv`. This confirmed that numeric-only features were not enough on the cleaned combined data.
7. Family aggregation probe: `val MAE = 0.4265` from `outputs/ccm_kfp_quick_best/family_results.csv`. This was the first major step forward in the final thesis setting, but it was later beaten by the targeted family sweep.
8. Family fixed-bin ordinal result: `QWK = 0.2717` from `outputs/ccm_kfp_ordinal/family_fixed_3bin_summary.json`. It was not selected because the quantile family run was much stronger and the fixed-bin family categories were less balanced.
9. Transcript quantile 3-bin result: `QWK = 0.4108`. Stronger than transcript fixed-bin on ranking metrics, but kept as sensitivity because quantile thresholds vary by fold.

## 5. How to explain the tables

### `methods_timeline_table.csv`

- This is the short answer to “what did you try?”
- It is intentionally milestone-based, not exhaustive.
- The key pattern is: transcript-only numeric reruns were weak, family aggregation helped, and the targeted family sweep became the best grouped-CV thesis regression result.

### `top_results_table.csv`

- This is the shortlist of the four rows you are most likely to show or discuss.
- It mixes one regression headline with three ordinal rows because those are the models behind the three confusion-matrix visuals.
- The family quantile and transcript quantile rows are sensitivity results.
- The transcript fixed-bin row is the main threshold-based ordinal interpretation.

### `regression_vs_ordinal_table.csv`

- This table is for comparison within evaluation level, not across tasks.
- At the family level, the quantile ordinal framing is much stronger than the fixed-bin family framing (`0.4189` vs `0.2717` QWK).
- At the transcript level, quantile bins also outperform fixed bins (`0.4108` vs `0.3180` QWK).
- This does not mean ordinal is “better than regression” overall; it means the ordinal framing is more successful with quantile bins than with fixed bins.

### `supervisor_appendix_table.csv`

- This is only for appendix use.
- Best full-set fixed-split benchmark: `0.4017` `test MAE`.
- Best action-subset fixed-split benchmark: `0.3801` `test MAE`.
- Best attached-table classifier reproduction: `0.4655` `test QWK`.
- These rows use the same underlying RIFL summary scale, but a separate fixed-split benchmark package, different row coverage or subsets, and in one appendix row rounded labels, so they should be presented as context rather than direct rivals to the grouped-CV thesis headline.

## 6. How to explain each confusion matrix

### `cm_family_quantile.png`

- What it represents: family-level ordinal predictions after quantile 3-bin labeling.
- Source files: `outputs/ccm_kfp_ordinal/family_quantile_3bin_summary.json`, `outputs/ccm_kfp_ordinal/family_quantile_3bin_predictions.csv`
- Thresholds: [3.1515, 3.7273]
- Class balance: low/medium/high = 105/104/105
- Row-wise correct predictions for low/medium/high: 0.5400/0.4860/0.4860
- Interpretation: Most low mistakes go to medium, medium mistakes go to high, and high mistakes go to medium.
- Why it is useful: this is the cleanest family-level ordinal sensitivity visual because the classes are balanced and the QWK is the strongest saved ordinal score.

### `cm_transcript_quantile.png`

- What it represents: transcript-level ordinal predictions after quantile 3-bin labeling.
- Source files: `outputs/ccm_kfp_ordinal/transcript_quantile_3bin_summary.json`, `outputs/ccm_kfp_ordinal/transcript_quantile_3bin_predictions.csv`
- Thresholds: [3.0000, 3.8182]
- Class balance: low/medium/high = 105/228/195
- Row-wise correct predictions for low/medium/high: 0.5635/0.5236/0.5842
- Interpretation: Most low mistakes go to medium, medium mistakes go to high, and high mistakes go to medium.
- Why it is useful: among transcript-level ordinal visuals, this is the strongest metric-balanced sensitivity run.

### `cm_transcript_fixed.png`

- What it represents: transcript-level ordinal predictions using fixed thresholds.
- Source files: `outputs/ccm_kfp_ordinal/transcript_fixed_3bin_summary.json`, `outputs/ccm_kfp_ordinal/transcript_fixed_3bin_predictions.csv`
- Thresholds: [2.5000, 4.0000]
- Class balance: low/medium/high = 52/324/152
- Row-wise correct predictions for low/medium/high: 0.3077/0.6667/0.6447
- Interpretation: Most low mistakes go to medium, medium mistakes go to high, and high mistakes go to medium.
- Why it is still important even with lower QWK: this is the most interpretable ordinal result because the categories are fixed and stable.

## 7. Recommended presentation story

- If you need one main result, use the family grouped-CV regression headline at `0.4151 val MAE`.
- If you need one main ordinal interpretation, use the transcript fixed-bin result.
- If you need supporting robustness evidence, use the family and transcript quantile-bin confusion matrices.
- If you are asked why some older numbers look better, explain that they come from different datasets or evaluation regimes and are not the final thesis comparison set.
- If you are asked about the fixed-split benchmark package, move it to the appendix and repeat that it is context only.

## 8. What not to overclaim

- Do not say the legacy `0.3475` result is the final best thesis result. It is a stronger number on an older and narrower dataset.
- Do not put grouped-CV thesis rows and fixed-split appendix rows on one leaderboard just because both use the same underlying RIFL summary scale.
- Do not compare regression MAE directly against ordinal QWK as if they were one shared ranking metric.
- Do not present quantile-bin results as the main interpretability result without noting that their thresholds vary by fold.
