# Presentation Deck

## Slide 1 - Thesis overview

**Takeaway:** The thesis asks which transcript representation gives the strongest leakage-safe RIFL signal in the final combined dataset.

- Final main story uses cleaned combined CCM+KFP transcripts
- Core rule: grouped CV by family to avoid leakage
- Main headline: family hybrid regression at `0.4151` `val MAE`
- Main ordinal readout: transcript fixed-bin model at `0.3180` `QWK`

**Visual:** text slide

**Speaker notes:** Open by framing this as a thesis-first evaluation problem, not a generic benchmark race. Preview that the family grouped-CV regression result becomes the main headline, while the ordinal models provide the threshold-based interpretation and the confusion-matrix evidence.

---

## Slide 2 - Question and rules

**Takeaway:** The thesis track and the appendix benchmark share the same underlying RIFL summary scale, but the evaluation frameworks still make them non-comparable.

- Thesis track: `RIFL_Total`, grouped CV by family
- Ordinal thesis track: same grouped-CV data, scored with `QWK`
- Appendix track: `RIFL_avg`, fixed `317/74/71` split
- `RIFL_Total` in the thesis package and `RIFL_avg` in the appendix benchmark package refer to the same underlying 1-5 RIFL summary scale. The names differ by source package, and some CCM Block rows use rounded summary values rather than exact item means.
- The appendix benchmark still should not be ranked against the thesis leaderboard because it comes from a separate fixed-split benchmark package with different row coverage or subsets, while the thesis story uses grouped CV by family; one appendix classifier row also uses rounded labels.

**Visual:** text slide

**Speaker notes:** Make the correction explicit: the naming difference does not imply a different construct. The real separation comes from grouped CV versus fixed split, different row coverage and subsets, and rounded-label evaluation for one appendix classifier row. Also note that MAE and QWK answer different task framings.

---

## Slide 3 - Data and leakage

**Takeaway:** The dataset structure made grouped family CV a methodological requirement, not just a modeling preference.

- Main thesis dataset: `528` transcripts across `314` families
- Multiple transcripts can come from the same family
- Random splitting would leak family information
- Grouped CV gives the most defensible thesis estimate

**Visual:** text slide

**Speaker notes:** Keep this slide practical. The point is that the data are small, heterogeneous, and family-nested. That is why grouped family CV became central, and why the appendix fixed-split results can look lower in MAE without replacing the thesis headline.

---

## Slide 4 - Method arc

**Takeaway:** The biggest gains came from moving out of transcript-only baselines and into family-aware hybrid modeling.

| Stage | Score (MAE) | Readout |
|------|-------------|---------|
| Combined numeric rerun | `0.5280` | Numeric-only transcript features stayed clearly weaker |
| Targeted transcript rerun | `0.4797` | Even the screened transcript rerun stayed below the original benchmark |
| Combined transcript benchmark | `0.4626` | Best transcript baseline in the final combined grouped-CV package |
| Family aggregation probe | `0.4265` | First clear lift from leaving transcript-level prediction |
| Final targeted family sweep | `0.4151` | Best saved grouped-CV regression headline |
| Legacy numeric baseline | `0.3475` | Older book-only CCM reference, not the final thesis regime |

- Frozen encoders alone did not win
- Numeric-only reruns stayed weak on combined data
- Family aggregation plus hybrid features produced the main gain

**Visual:** `methods_timeline_table.csv`

**Speaker notes:** Walk through this as a project arc, not an exhaustive log. Keep the older `0.3475` result framed as historical context from a smaller and older regime. Then use the `0.4797` and `0.5280` rows to show that even after transcript-only reruns and numeric reruns, the combined transcript setup stayed weaker than the later family-aware hybrid approach.

---

## Slide 5 - Pipeline

**Takeaway:** The pipeline matters because the evaluation harness is part of the contribution, not just the model choice.

- Inputs: score sheets plus transcripts
- Processing: cleaning, family alignment, usable-row filtering
- Feature routes: numeric, frozen longformer, hybrid longformer + numeric/proxy/meta
- Outputs: regression shortlist, ordinal comparisons, confusion matrices

**Visual:** `architecture_pipeline.svg`

**Speaker notes:** Read the diagram left to right and stress consistency. The value here is not only feature engineering; it is the fact that the thesis comparisons were all pushed through the same grouped-CV logic, while the fixed-split benchmark package was built separately.

---

## Slide 6 - Results snapshot

**Takeaway:** The family hybrid regression model is the main headline, and the ordinal rows explain how that signal behaves under categorical framing.

| Role | Task | Level | Score |
|------|------|-------|-------|
| Main headline | Regression | family | `0.4151` val MAE |
| Best family sensitivity (quantile bins) | Quantile 3-bin | family | `0.4189` QWK |
| Best transcript sensitivity (quantile bins) | Quantile 3-bin | transcript | `0.4108` QWK |
| Main transcript ordinal (fixed bins) | Fixed 3-bin | transcript | `0.3180` QWK |

- Family quantile beats family fixed-bin (`0.4189` vs `0.2717`)
- Transcript quantile beats transcript fixed-bin (`0.4108` vs `0.3180`)
- Compare within task, not across MAE and QWK

**Visual:** `top_results_table.csv` and `regression_vs_ordinal_table.csv`

**Speaker notes:** State the main regression number clearly first. Then explain the two transcript rows very plainly: the quantile row is the best transcript sensitivity score when the classes are rebalanced, while the fixed-bin row is the main transcript ordinal result because its thresholds stay fixed and easy to explain. Quantile binning improves ordinal ranking, but the fixed-bin transcript model stays central for interpretation.

---

## Slide 7 - Family sensitivity

**Takeaway:** The strongest saved ordinal sensitivity result appears at the family level once the classes are balanced.

- Family quantile 3-bin with `family_longformer_plus_numeric_proxy_meta`
- `QWK = 0.4189`
- Balanced accuracy `= 0.4947`
- Macro F1 `= 0.4920`
- Thresholds near `[3.1515, 3.7273]`
- Class balance: `low/medium/high = 105/104/105`
- Strong sensitivity evidence, not the main interpretability headline

**Visual:** `cm_family_quantile.png`

**Speaker notes:** Emphasize balance here. This result is strong because the quantile bins remove most of the class imbalance problem. Keep the caveat visible: the thresholds vary by fold, so this remains a sensitivity result rather than the main categorical interpretation.

---

## Slide 8 - Transcript sensitivity

**Takeaway:** Transcript-level ordinal performance improves under quantile binning, which shows that class balance is a major constraint.

- Transcript quantile 3-bin with `longformer_plus_numeric_proxy_meta`
- `QWK = 0.4108`
- Balanced accuracy `= 0.5552`
- Macro F1 `= 0.5505`
- Still sensitivity-only because thresholds vary by fold

**Visual:** `cm_transcript_quantile.png`

**Speaker notes:** This slide shows that transcript-level ordinal signal is not absent; it strengthens once the class-balance problem is reduced. The model is useful as robustness evidence, but the fold-varying thresholds keep it from becoming the main categorical story.

---

## Slide 9 - Main ordinal readout

**Takeaway:** The fixed-bin transcript model is the main ordinal interpretation because the thresholds are stable and easy to defend.

- Transcript fixed 3-bin with `longformer_frozen`
- `QWK = 0.3180`
- Balanced accuracy `= 0.5409`
- Fixed thresholds `[2.5000, 4.0000]`
- Uneven class balance `low/medium/high = 52/324/152`

**Visual:** `cm_transcript_fixed.png`

**Speaker notes:** Defend this slide as the main categorical interpretation. The low class is harder here because the fixed bins create an uneven label distribution, but the thresholds are stable and explainable, which makes this result better for the main thesis narrative.

---

## Slide 10 - Bottom line

**Takeaway:** Family-aware hybrid modeling helped most, and the fixed-bin transcript model provides the clearest ordinal interpretation.

- Thesis headline: family hybrid regression at `0.4151` `val MAE`
- Main ordinal interpretation: transcript fixed-bin at `0.3180` `QWK`
- Sensitivity support: family and transcript quantile-bin matrices
- Next best bets: more low-RIFL data and family-aware sequence models

**Visual:** text slide

**Speaker notes:** End with one main number and one main interpretation. Then explain that the quantile sensitivity results suggest class imbalance is a bigger limiter than raw model capacity in the fixed-bin setting.

---

## Slide 11 - Appendix benchmark

**Takeaway:** The appendix uses the same RIFL summary scale, but it stays separate because it comes from a different benchmark design.

| Item | Setup | Task | Score |
|------|-------|------|-------|
| Full-set benchmark | Provided 1024 + top275 linear SVR | Regression | `0.4017` test MAE |
| Action-subset benchmark | My Distil + PCA | Regression | `0.3801` test MAE |
| Attached-table classifier | Provided 1024 + top275 RF | Classification | `0.4655` test QWK |

- Same scale: `RIFL_avg` here, `RIFL_Total` in the thesis package
- Fixed split: `317/74/71`
- One classifier row uses rounded labels
- Keep this out of the thesis leaderboard

**Visual:** `supervisor_appendix_table.csv`

**Speaker notes:** Open with the corrected caveat. The naming difference does not mean a different construct. What blocks direct comparison is the separate fixed-split package, different row coverage and subsets, and rounded-label evaluation for one classifier row. If asked whether the appendix MAEs are “better,” answer that they come from a different and generally easier evaluation setup, so they should not replace the grouped-CV thesis headline.
