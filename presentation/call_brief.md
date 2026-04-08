# Supervisor Call Brief

## Main thesis story

- Best current grouped-CV regression headline on the cleaned combined CCM+KFP dataset is `family_longformer_plus_numeric_proxy_meta` with `ElasticNet` at `val MAE = 0.4151`.
- Best metric-ranked ordinal sensitivity run is the family quantile-bin model (`QWK = 0.4189`), followed by the transcript quantile-bin model (`QWK = 0.4108`).
- Main thesis fixed-bin ordinal result is the transcript fixed-bin longformer model (`QWK = 0.3180`, `balanced accuracy = 0.5409`, `macro F1 = 0.5081`).

## What improved scores

- Legacy optimized CCM book-only numeric baseline: `val MAE = 0.3475`. This was the legacy CCM book-only family-level numeric optimization on the original book transcripts.
- Frozen encoder comparison winner: `val MAE = 0.4347`. This was the legacy CCM book-only family-level feature comparison across numeric, proxy, style, dynamics, and frozen embedding sets.
- RIFL item proxy winner: `val MAE = 0.4274`. This was the legacy CCM book-only family-level experiment that added RIFL item proxy features to the numeric baseline.
- Combined dyad-corrected raw transcript benchmark: `val MAE = 0.4626`. Strongest saved transcript-level grouped-CV regression result before family aggregation became the main story.
- Combined numeric rerun: `val MAE = 0.5280`. Numeric rerun on the dyad-corrected combined dataset confirmed that transcript-level numeric features still lagged the strongest embedding baseline.
- Family-level hybrid probe: `val MAE = 0.4265`. Family aggregation plus hybrid longformer + numeric/proxy features delivered the first major combined-data improvement over the transcript benchmark.
- Final targeted family sweep: `val MAE = 0.4151`. Current combined grouped-CV regression headline; this superseded the earlier family probe result.
- Family quantile-bin ordinal extension: `QWK = 0.4189`. Best saved ordinal QWK result; quantile binning balanced the family classes and materially outperformed the fixed-bin family result.
- Transcript quantile-bin ordinal extension: `QWK = 0.4108`. Second-best saved ordinal QWK result and strongest transcript-level ordinal sensitivity run.
- Transcript fixed-bin ordinal extension: `QWK = 0.3180`. Main thesis fixed-bin ordinal result used for the headline fixed-threshold interpretation.

## Appendix-only context

- Best supervisor full-set fixed-split benchmark: `provided_1024 top275_linear_svr` with `SVR-rbf(C=1.0,epsilon=0.05,gamma=scale)` at `test MAE = 0.4017`.
- Best supervisor action-subset fixed-split benchmark: `my_distil + PCA` with `SVR-rbf(C=10.0,epsilon=0.05,gamma=scale)` at `test MAE = 0.3801`.
- Strongest attached-table classifier reproduction: `SVC-rbf(C=3.0,gamma=0.01,class_weight=balanced)` with `test QWK = 0.4655`.

## Cautions

- Grouped-CV thesis results and fixed-split supervisor results are reported in separate sections and should not be ranked on the same leaderboard.
- Regression MAE and ordinal QWK answer different questions and should be compared within task, not across task types.
- Quantile-bin confusion matrices are built from fold-wise thresholds, so prediction-level class support can differ from the global binning-note class counts.

## Generated artifacts

- `shortlist_models.csv`, `method_timeline.csv`, `combined_regression_vs_ordinal.csv`, and `supervisor_appendix.csv`
- `supervisor_call_pack.xlsx` with one sheet per table / matrix
- Three ordinal confusion-matrix CSV pairs plus three heatmap PNGs
