# Claude Presentation Prompt

Copy and paste the prompt below into Claude.

---

You are working inside this folder:

`presentation/presentation final/`

Your task is to generate a complete supervisor-ready presentation package in this same folder, using only the local project context and assets already prepared here. Do not browse the internet. Do not invent metrics, experiment names, datasets, caveats, or claims.

## Primary goal

Create a polished, thesis-first supervisor presentation that explains:
- the project objective,
- the data and evaluation constraints,
- what was tried over time,
- the pipeline / architecture,
- the key result comparisons,
- the three confusion matrices,
- the final conclusion and recommendation,
- and a short appendix for the supervisor fixed-split benchmarks.

## Files you must read first

Read these files in this order before writing anything:
1. `md_context.md`
2. `md_general.md`
3. `md_script.md`
4. `presentation_outline.md`
5. `methods_timeline_table.csv`
6. `top_results_table.csv`
7. `regression_vs_ordinal_table.csv`
8. `supervisor_appendix_table.csv`

Use these visuals directly:
- `architecture_pipeline.svg`
- `cm_family_quantile.png`
- `cm_transcript_quantile.png`
- `cm_transcript_fixed.png`

## Output files to create in the same folder

Create these files:

1. `supervisor_presentation_deck.md`
- This is the main slide deck in Markdown.
- Use `---` as slide separators.
- Each slide must have:
  - a slide title,
  - a one-sentence takeaway,
  - 3 to 5 concise on-slide bullets,
  - a `Visual:` line naming the local file or table used,
  - a `Speaker notes:` section with a compact paragraph.

2. `supervisor_presentation_notes.md`
- Expanded presenter notes, one section per slide.
- Include transitions between slides and likely audience questions.

3. `supervisor_presentation_asset_map.md`
- A short mapping from slide number to asset file name and purpose.

If your environment can also generate a rendered slide artifact such as HTML or PPTX, you may additionally create it, but the required deliverables are the three Markdown files above.

## Required presentation structure

Build exactly 11 slides:

1. Title and thesis objective
2. Research question, targets, and success criteria
3. Data constraints and evaluation design
4. What we tried over time
5. Architecture / pipeline
6. Best overall results
7. Family quantile confusion matrix
8. Transcript quantile confusion matrix
9. Transcript fixed-bin confusion matrix
10. Final conclusion and recommendation
11. Appendix: supervisor fixed-split benchmark context

## Factual rules you must follow

You must preserve these facts exactly:

- Main thesis regression headline:
  - `family_longformer_plus_numeric_proxy_meta + ElasticNet`
  - `val MAE = 0.4151`
  - final cleaned combined CCM+KFP grouped-CV family-level setting

- Best family sensitivity (quantile bins):
  - family quantile 3-bin
  - `QWK = 0.4189`

- Best transcript sensitivity (quantile bins):
  - transcript quantile 3-bin
  - `QWK = 0.4108`
  - balanced accuracy `0.5552`
  - macro F1 `0.5505`

- Main transcript ordinal (fixed bins):
  - transcript fixed 3-bin
  - `QWK = 0.3180`
  - balanced accuracy `0.5409`
  - macro F1 `0.5081`

- Family ordinal comparison:
  - family fixed-bin `QWK = 0.2717`
  - family quantile-bin `QWK = 0.4189`

- Transcript ordinal comparison:
  - transcript fixed-bin `QWK = 0.3180`
  - transcript quantile-bin `QWK = 0.4108`

- Legacy historical result:
  - book-only numeric family baseline `val MAE = 0.3475`
  - this is historical context only, not the final thesis headline

- Supervisor appendix:
  - full-set fixed-split benchmark `test MAE = 0.4017`
  - action-subset benchmark `test MAE = 0.3801`
  - attached-table classifier `test QWK = 0.4655`

## Critical caveats you must state clearly

- Grouped-CV thesis results and fixed-split supervisor results are not directly comparable.
- `RIFL_Total` and `RIFL_avg` are names for the same underlying RIFL summary scale, but they come from different source packages and should not be used to collapse the thesis and supervisor tracks into one leaderboard.
- Regression MAE and ordinal QWK should not be merged into one ranking.
- Quantile-bin ordinal results are sensitivity analyses because thresholds vary by fold.
- Fixed-bin ordinal results are more interpretable because thresholds are fixed.

## Slide-by-slide content requirements

### Slide 1: Title and thesis objective
Must explain the project in one sentence and preview the thesis-first result story.

### Slide 2: Research question, targets, and success criteria
Must distinguish:
- `RIFL_Total` grouped-CV thesis track
- `RIFL_avg` supervisor appendix track
- that these names refer to the same underlying RIFL summary scale, but the packages and evaluation designs differ
- regression vs ordinal metrics

### Slide 3: Data constraints and evaluation design
Must mention:
- combined cleaned CCM+KFP main dataset
- 528 transcript rows across 314 families
- grouped CV by family to avoid leakage
- why this matters for interpretation

### Slide 4: What we tried over time
Use `methods_timeline_table.csv`.
Must show the project arc from legacy numeric baselines to final family aggregation and ordinal extension.
Do not dump raw experiments; summarize the milestones.

### Slide 5: Architecture / pipeline
Use `architecture_pipeline.svg`.
Must explain:
- input data,
- transcript parsing / cleaning,
- feature routes,
- grouped evaluation,
- final outputs.

### Slide 6: Best overall results
Use `top_results_table.csv` and `regression_vs_ordinal_table.csv`.
Keep all tables concise.
Any table on a slide must have at most 6 columns and at most 4 data rows.
Must explain why the family regression result is the main headline and why the ordinal rows are included.

### Slide 7: Family quantile confusion matrix
Use `cm_family_quantile.png`.
Must explain:
- this is the strongest saved ordinal sensitivity result,
- thresholds near `[3.1515, 3.7273]`,
- balanced classes `105/104/105`,
- why it is strong but still sensitivity rather than the main interpretability result.

### Slide 8: Transcript quantile confusion matrix
Use `cm_transcript_quantile.png`.
Must explain:
- `QWK = 0.4108`,
- balanced accuracy `0.5552`,
- macro F1 `0.5505`,
- why quantile binning helped transcript ordinal performance,
- why this remains sensitivity rather than the thesis-main categorical result.

### Slide 9: Transcript fixed-bin confusion matrix
Use `cm_transcript_fixed.png`.
Must explain:
- `QWK = 0.3180`,
- balanced accuracy `0.5409`,
- macro F1 `0.5081`,
- fixed thresholds `[2.5000, 4.0000]`,
- uneven class balance `52/324/152`,
- why this is the main ordinal interpretation despite lower QWK.

### Slide 10: Final conclusion and recommendation
Must clearly answer:
- what the final thesis headline is,
- what helped most,
- what did not help enough,
- what should be presented as the main ordinal interpretation,
- and what future work would most likely improve results.

### Slide 11: Appendix
Use `supervisor_appendix_table.csv`.
Must clearly label this slide as appendix-only and not directly comparable to the thesis leaderboard.

## Writing style requirements

- Audience: thesis supervisors, academic but clear.
- Tone: confident, careful, evidence-based.
- On-slide text: concise and readable aloud.
- Speaker notes: a bit fuller, but still direct and structured.
- Do not use hype language.
- Do not use vague phrases like “state-of-the-art,” “breakthrough,” or “significantly better” unless the local files explicitly justify them.
- Prefer precise wording like “best saved grouped-CV regression result in the final combined thesis setting.”

## What not to do

- Do not invent missing metrics.
- Do not browse or cite web sources.
- Do not add extra experiments that are not grounded in the local files.
- Do not present the `0.3475` legacy result as the final best overall thesis result.
- Do not make the appendix feel like the main story.
- Do not create overly wide tables.
- Do not omit the caveat about grouped CV vs fixed split.

## Final quality bar

The output should be polished enough that a graduate student can present directly from it after only minor formatting changes. It should read as one coherent story rather than a dump of results.
