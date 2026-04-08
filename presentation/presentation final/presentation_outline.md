# Presentation Outline

This folder contains only the assets used in the thesis presentation.

## Slide 1. Title and objective
- Main message: we tested whether transcript-derived features can predict RIFL under leakage-safe family-grouped evaluation.
- Headline result to state up front: the best grouped-CV thesis regression model was the family hybrid + ElasticNet setup at 0.4151 val MAE.
- Keep the framing thesis-first: grouped-CV combined CCM+KFP results are the main story.

## Slide 2. Research question and success criteria
- Research question: which transcript representation and evaluation level gives the strongest thesis-facing prediction signal?
- Success criteria for regression: lower validation MAE within grouped CV.
- Success criteria for ordinal runs: higher QWK within grouped CV.
- Comparison rule: do not rank grouped-CV thesis rows against fixed-split appendix rows.

## Slide 3. Main obstacles and constraints
- Small and heterogeneous transcript data after combining CCM and KFP.
- Family-grouped evaluation was required to avoid leakage.
- Transcript-only numeric reruns were weaker on the cleaned combined data.
- Ordinal framing depends on threshold choice, so fixed bins and quantile bins answer slightly different questions.

## Slide 4. What we tried / method evolution
Show: `methods_timeline_table.csv`
- Walk from early book-only numeric baselines to frozen encoders, then to the cleaned combined dataset, family aggregation, targeted family sweeps, and ordinal extensions.
- Key milestone to emphasize: family aggregation plus hybrid longformer + numeric/proxy/meta features delivered the biggest thesis-facing improvement on the combined data.
- Timeline table includes 8 milestones only, not the full experimental dump.

## Slide 5. Architecture and pipeline
Show: `architecture_pipeline.svg`
- Explain the pipeline as inputs -> parsing and cleaning -> feature routes -> grouped evaluation -> thesis outputs.
- Highlight that the main deck uses grouped-CV results on cleaned combined CCM+KFP data.
- Mention that the supervisor fixed split is retained only as appendix context.

## Slide 6. Best overall results
Show: `top_results_table.csv`
Show: `regression_vs_ordinal_table.csv`
- Regression headline: family hybrid + ElasticNet at 0.4151 val MAE.
- Best saved family sensitivity result: family quantile 3-bin at 0.4189 QWK.
- Best transcript sensitivity result: transcript quantile 3-bin at 0.4108 QWK, with balanced accuracy 0.5552 and macro F1 0.5505.
- Main transcript ordinal interpretation: transcript fixed 3-bin at 0.3180 QWK, with balanced accuracy 0.5409 and macro F1 0.5081.
- Family comparison note: family quantile 3-bin outperformed family fixed 3-bin (0.4189 vs 0.2717 QWK).

## Slide 7. Ordinal confusion matrices
Show: `cm_family_quantile.png`
- Family quantile note: thresholds near [3.1515, 3.7273] gave almost perfectly balanced global classes low/medium/high = 105/104/105.
- Use this as the best ordinal sensitivity visual.
Show: `cm_transcript_quantile.png`
- Transcript quantile note: thresholds near [3.0000, 3.8182] improved transcript ordinal separation versus fixed bins.
Show: `cm_transcript_fixed.png`
- Transcript fixed note: fixed thresholds [2.5000, 4.0000] produced the thesis-main categorical interpretation with class counts low/medium/high = 52/324/152.
- Main takeaway: the low class is hardest, the medium class dominates under fixed bins, and quantile binning improves balance.

## Slide 8. Interpretation and takeaways
- What improved scores: family aggregation, hybrid longformer + numeric/proxy/meta features, and targeted family reruns.
- What did not improve enough: transcript-only numeric reruns and frozen encoders on their own.
- How to interpret the ordinal runs: quantile bins are strong sensitivity evidence, while fixed bins are the more defensible thesis-main categorical story.

## Slide 9. Conclusion and next-step recommendation
- Present the final thesis headline as the grouped-CV family hybrid regression result.
- Use the transcript fixed-bin ordinal model as the main threshold-based interpretation.
- Use the family and transcript quantile-bin matrices as supporting sensitivity evidence rather than replacements for the fixed-bin story.
- If asked about next steps, prioritize more data, stronger family-aware sequence modeling, and better class balance.

## Slide 10. Appendix
Show: `supervisor_appendix_table.csv`
- Open with the caveat: these are fixed train/val/test appendix benchmarks and are not directly comparable to grouped-CV thesis metrics.
- The appendix table keeps only 3 rows: best full-set benchmark, best action-subset benchmark, and strongest attached-table classifier reproduction.
