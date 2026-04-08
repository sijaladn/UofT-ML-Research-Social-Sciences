# Presentation Notes

## Slide 1 - Thesis overview

Open with the high-level purpose. The thesis asks which transcript representation gives the strongest leakage-safe RIFL signal in the final cleaned combined CCM+KFP setting. Keep the opening simple and thesis-first.

Transition: "To interpret the numbers correctly, I first need to explain the evaluation tracks and why they stay separate."

## Slide 2 - Question and rules

Explain that there are two tracks in the project: the thesis-main grouped-CV track and the appendix benchmark track. Clarify the correction explicitly: `RIFL_Total` in the thesis package and `RIFL_avg` in the appendix benchmark package refer to the same underlying 1-5 RIFL summary scale. The names differ by source package, and some CCM Block rows use rounded summary values rather than exact item means. The construct is the same; the evaluation framework is what differs.

State the real caveat clearly: The appendix benchmark still should not be ranked against the thesis leaderboard because it comes from a separate fixed-split benchmark package with different row coverage or subsets, while the thesis story uses grouped CV by family; one appendix classifier row also uses rounded labels.

Also distinguish regression and ordinal framing. Regression uses MAE on the continuous score. Ordinal framing uses QWK on low, medium, and high bins. Those are related but different tasks, so their metrics should not be merged.

Transition: "Once those rules are clear, the main design constraint comes from the data itself."

Likely question:
- Why not directly compare the appendix MAEs to the thesis MAE?
Answer: because the appendix comes from a separate fixed-split benchmark package with different row coverage and no grouped family CV constraint.

## Slide 3 - Data and leakage

Emphasize the nested family structure. Multiple transcripts can come from the same family, so random splits risk family-level leakage. That is why grouped CV by family became essential for the thesis story. Mention the size of the final main dataset: 528 transcript rows across 314 families.

Also note that the data are heterogeneous: CCM and KFP contribute different transcript regimes, and some CCM Block rows use rounded summary scores. This does not break the thesis, but it reinforces the need for careful interpretation and conservative evaluation.

Transition: "Given those constraints, the project moved through several method stages."

## Slide 4 - Method arc

Use the methods timeline as a narrative arc rather than a dump. Walk through the milestones:
- early book-only numeric family baseline
- frozen encoder comparison
- RIFL item proxies
- cleaned combined transcript benchmark
- targeted transcript rerun that still underperformed the original transcript benchmark
- transcript numeric rerun
- family aggregation probe
- final targeted family sweep
- ordinal extension

Main message: the largest thesis-facing gains came from moving into the final combined regime and then aggregating to family level with hybrid features. It also helps to show that the extra transcript reruns did not close the gap on their own, which is why the slide keeps the `0.4797` targeted transcript rerun and the `0.5280` numeric rerun in view.

Transition: "The pipeline view helps show where those gains came from."

## Slide 5 - Pipeline

Describe the architecture left to right: score sheets and transcripts enter, transcript keys and family alignment are cleaned, multiple feature routes are built, then everything is evaluated through the grouped-CV harness. The outputs are the regression headline, the ordinal comparisons, and the final presentation artifacts.

Stress that the evaluation harness is part of the contribution. The point is not simply that one model won, but that the comparison was made under a defensible family-grouped framework.

Transition: "Under that framework, one regression result became the clearest thesis headline."

## Slide 6 - Results snapshot

Say the headline number clearly: `0.4151 val MAE` for the family hybrid + ElasticNet model. Explain why this is the main result: it is the strongest saved grouped-CV regression row in the final combined thesis regime.

Then bring in the ordinal rows as supporting but distinct evidence. The family quantile model is the strongest saved ordinal sensitivity result, the transcript quantile model is the strongest transcript-level ordinal sensitivity result, and the transcript fixed-bin model is the most stable threshold-based interpretation.

Emphasize that MAE and QWK should be compared within task, not across tasks.

Transition: "The confusion matrices explain why the quantile and fixed-bin ordinal results play different roles."

## Slide 7 - Family sensitivity

Explain that this matrix is strong because the quantile thresholds create almost perfectly balanced classes. That makes it the strongest saved ordinal sensitivity result. Use it to show that the family-level signal is real and not entirely driven by class imbalance.

Keep the caveat in place: because the thresholds vary by fold, this is best presented as sensitivity evidence rather than the main categorical interpretation.

Transition: "The transcript quantile matrix shows a similar pattern at the transcript level."

## Slide 8 - Transcript sensitivity

Present the transcript quantile result as the best transcript-level ordinal sensitivity run. Mention the QWK, balanced accuracy, and macro F1 together so the audience can see it is not a one-metric fluke. Explain that quantile binning helped because it improved the balance of the categorical problem.

Again, repeat that this is still a sensitivity result because the thresholds vary by fold.

Transition: "For the thesis-main threshold-based interpretation, I prefer the fixed-bin transcript result."

## Slide 9 - Main ordinal readout

This is the model to defend as the main ordinal interpretation. Explain that the thresholds are fixed at `[2.5, 4.0]`, which makes the categories stable and easy to explain. Then point out the cost: the low class is much smaller, which makes that category harder to recover and lowers QWK relative to the quantile runs.

The important framing is: lower QWK does not make this result less useful for interpretation. It makes it more conservative and more stable.

Transition: "Putting those pieces together gives the main conclusion."

## Slide 10 - Bottom line

Summarize in one sentence: the strongest grouped-CV thesis result is the family hybrid regression model, and the clearest threshold-based categorical interpretation is the transcript fixed-bin model.

Then summarize what helped and what did not:
- helped: family aggregation, hybrid longformer + numeric/proxy/meta representation
- did not help enough: transcript-only numeric reruns and frozen text embeddings alone

Close by naming future work: more data, better low-class coverage, and family-aware sequence models.

Transition: "I also kept the fixed-split benchmark results in a short appendix for transparency."

## Slide 11 - Appendix benchmark

Open this slide with the corrected caveat. The appendix uses the same underlying RIFL summary scale, but it comes from a separate fixed-split benchmark package with different row coverage and subsets. The classifier row also uses rounded labels. That is why the appendix is context only.

If asked whether `0.3801` is better than `0.4151`, answer carefully: the numbers are both MAEs, but they come from different row packages and split designs, so a direct rank ordering would be misleading.

Likely question:
- Does this correction change the thesis?
Answer: no. It corrects the explanation of the appendix comparison. The saved experiments still used the intended columns consistently inside each package.
