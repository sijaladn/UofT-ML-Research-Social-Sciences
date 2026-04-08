# md_script

This file is a speaker-ready script for delivering the presentation in the same order as the final deck.

## Opening summary

The cleanest one-sentence summary is: “On the final cleaned combined CCM+KFP dataset, the strongest grouped-CV thesis regression result was the family hybrid longformer + numeric/proxy/meta model with ElasticNet at `val MAE = 0.4151`, while the clearest ordinal interpretation was the transcript fixed-bin model at `QWK = 0.3180`, supported by stronger quantile-bin sensitivity checks.”

## Slide 1. Thesis overview

- Suggested title: `Predicting RIFL from Parent-Child Transcripts`
- Main message: the thesis asks which transcript representation gives the strongest leakage-safe signal for RIFL in the final combined dataset.
- What to say: “I’ll focus on the final thesis story on the cleaned combined CCM+KFP data, the modeling path that led to it, and the results I think are the most defensible to report.”
- Transition: “Before looking at the numbers, the main thing to understand is the evaluation setup.”

## Slide 2. Question and rules

- Suggested visual: no figure needed, or use a simple text slide.
- What to say: “There are two tracks in the project. The main thesis track uses grouped cross-validation by family, and the appendix track uses a separate fixed split. `RIFL_Total` in the thesis package and `RIFL_avg` in the appendix package refer to the same underlying 1 to 5 RIFL summary scale, but the benchmark designs are still different, so I keep those results separated.”
- Key phrases to use:
- “family-grouped CV was non-negotiable”
- “final thesis comparisons are on the cleaned combined CCM+KFP dataset”
- “fixed-split appendix benchmarks are context only”
- “MAE and QWK answer different task framings”
- Transition: “Once those rules are clear, the main design constraint comes from the data itself.”

## Slide 3. Data and leakage

- Suggested visual: text slide.
- What to say: “The final thesis dataset contains `528` transcripts across `314` families. Because multiple transcripts can come from the same family, a random split would leak family information. That is why grouped CV by family became a methodological requirement rather than just a modeling preference.”
- Key point: “The evaluation design is part of the thesis contribution.”
- Transition: “Given those constraints, the project moved through several method stages.”

## Slide 4. Method arc

- Show: `methods_timeline_table.csv`
- What to say: “We started with older numeric baselines, then compared frozen encoders, added RIFL item proxies, moved to the cleaned combined CCM+KFP dataset, and finally tested family-level aggregation with hybrid features. On this slide I also keep two weaker transcript examples in the table, at `0.4797` and `0.5280`, to make it clear that transcript-only reruns did not solve the problem.”
- Clarification: “The table header says `Score (MAE)`, it is ordered from worse to better, and lower MAE is better.”
- Key point: “The final targeted family sweep produced the best grouped-CV regression result in the final thesis setting.”
- Transition: “This is the pipeline that produced those final models.”

## Slide 5. Pipeline

- Show: `architecture_pipeline.svg`
- What to say: “The pipeline starts with score sheets and transcripts, cleans and aligns them, builds transcript and family views, creates numeric and proxy feature routes, and then evaluates everything with family-grouped CV. The outputs are the final regression result, the ordinal comparisons, and the confusion matrices.”
- Key point: “The architecture matters because the evaluation design is part of the contribution, not just the model choice.”
- Transition: “Once we put everything into the same grouped-CV thesis framework, a clear headline emerged.”

## Slide 6. Results snapshot

- Show: `top_results_table.csv`
- Show: `regression_vs_ordinal_table.csv`
- What to say: “The main regression headline is the family hybrid model with ElasticNet at `0.4151 val MAE`. The strongest family-level ordinal sensitivity result is the family quantile 3-bin model at `0.4189 QWK`. At the transcript level, the quantile-bin run reaches `0.4108 QWK`, while the fixed-bin transcript run reaches `0.3180 QWK` and stays the main ordinal interpretation because its thresholds are fixed.”
- Important clarification: “Regression MAE and ordinal QWK are different tasks, so I compare within task rather than across metrics.”
- Transition: “The confusion matrices help explain what the ordinal models are actually getting right and wrong.”

## Slide 7. Family sensitivity

- Show: `cm_family_quantile.png`
- What to say: “This is the strongest saved ordinal sensitivity result. It reaches `QWK = 0.4189`, balanced accuracy `0.4947`, and macro F1 `0.4920`. Its thresholds are around [3.1515, 3.7273], and they produce almost perfectly balanced classes at low/medium/high = 105/104/105.”
- Interpretation line: “Row-wise correct predictions are 0.5400/0.4860/0.4860 for low, medium, and high, so the model is doing a fairly even job across classes once the bins are balanced.”
- Short takeaway: “The model distinguishes the extremes reasonably well, but medium remains the main mixing region.”
- Caveat: “I treat this as sensitivity evidence rather than the main categorical interpretation because the thresholds vary by fold.”
- Transition: “The transcript quantile result shows the same class-balance effect at the transcript level.”

## Slide 8. Transcript sensitivity

- Show: `cm_transcript_quantile.png`
- What to say: “This transcript-level quantile-bin model reaches `QWK = 0.4108` with balanced accuracy `0.5552` and macro F1 `0.5505`.”
- Interpretation line: “Row-wise correct predictions are 0.5635/0.5236/0.5842 for low, medium, and high, making this the cleanest transcript-level ordinal sensitivity matrix.”
- Caveat: “I still treat it as sensitivity rather than the thesis-main categorical result because the thresholds vary by fold.”
- Transition: “For the thesis-main categorical interpretation, I prefer the fixed-bin transcript model.”

## Slide 9. Main ordinal readout

- Show: `cm_transcript_fixed.png`
- What to say: “This is the main ordinal result I would defend for interpretation because it uses fixed thresholds at [2.5000, 4.0000]. It achieves `QWK = 0.3180`, balanced accuracy `0.5409`, and macro F1 `0.5081`.”
- Interpretation line: “Row-wise correct predictions are 0.3077/0.6667/0.6447, and the low class is clearly the hardest because the fixed bins create the uneven class balance low/medium/high = 52/324/152.”
- Short takeaway: “So the fixed-bin model is not the highest-QWK ordinal result, but it is the most interpretable thesis-facing categorical result.”
- Transition: “That leads directly to the overall conclusion.”

## Slide 10. Main takeaways

- What to say: “My main thesis result is the family grouped-CV hybrid regression model at `0.4151 val MAE`. My main ordinal interpretation is the transcript fixed-bin model at `0.3180 QWK`, because it is easier to explain and defend. The family and transcript quantile matrices are supporting evidence showing that performance improves when the classes are more balanced.”
- One-sentence conclusion: “The biggest gains came from family-aware aggregation and hybrid representations, not from frozen text embeddings alone.”
- Closing statement: “So the final thesis answer is that family-aware hybrid regression gives the strongest continuous-score prediction, and the fixed-bin transcript model gives the clearest threshold-based categorical interpretation.”
- Transition if there is time: “I also kept a short appendix with the fixed-split benchmark rows, but I treat them separately.”

## Slide 11. Appendix benchmark

- Show: `supervisor_appendix_table.csv`
- What to say: “These fixed-split results are useful context, but they are not directly comparable to the grouped-CV thesis metrics because they come from a separate benchmark package with a fixed split, different row coverage or subsets, and in one appendix row rounded-label evaluation. The underlying RIFL summary scale is the same, but the evaluation design is different.”
- Use only if asked or if you need to connect the thesis story back to the fixed-split benchmark package.

## Likely questions

- `Why is 0.3475 not the best final result?`
- Answer: “That was on the older CCM book-only family dataset, not on the final cleaned combined CCM+KFP grouped-CV thesis setup.”
- `Why not use the family quantile model as the main ordinal headline if the QWK is highest?`
- Answer: “It is the best ordinal sensitivity result, but the thresholds vary by fold. The fixed-bin transcript result is easier to defend as the main categorical interpretation.”
- `What does sensitivity mean here?`
- Answer: “It just means a check. We changed how low, medium, and high were defined using quantile bins to make the classes more balanced, and that tells us how much class imbalance was limiting the fixed-bin results.”
- `Why did transcript quantile outperform transcript fixed?`
- Answer: “Quantile binning improved class balance, which made the ranking problem easier.”
- `Are these results just guessing?`
- Answer: “No. For the 3-class ordinal task, dummy performance is around `0.333` balanced accuracy and `0` QWK. The saved ordinal models are clearly above that.”
- `What helped most?`
- Answer: “Family aggregation and the hybrid longformer + numeric/proxy/meta representation.”
- `What did not help enough?`
- Answer: “Transcript-only numeric reruns and frozen embeddings on their own.”
