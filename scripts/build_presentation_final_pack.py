#!/usr/bin/env python3
"""Build a presentation-ready supervisor pack with only showable assets."""

from __future__ import annotations

import ast
import shutil
from pathlib import Path
from textwrap import dedent

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "outputs" / "supervisor_call_pack"
TARGET_DIR = ROOT / "presentation" / "presentation final"
ORDINAL_DIR = ROOT / "outputs" / "ccm_kfp_ordinal"

SHORTLIST_PATH = SOURCE_DIR / "shortlist_models.csv"
TIMELINE_PATH = SOURCE_DIR / "method_timeline.csv"
REGRESSION_VS_ORDINAL_PATH = SOURCE_DIR / "combined_regression_vs_ordinal.csv"
SUPERVISOR_APPENDIX_PATH = SOURCE_DIR / "supervisor_appendix.csv"
BINNING_PATH = ORDINAL_DIR / "binning_thresholds_and_class_balance.csv"
ROW_NORM_PATHS = {
    "family_quantile_3bin": SOURCE_DIR / "family_quantile_3bin_confusion_row_norm.csv",
    "transcript_quantile_3bin": SOURCE_DIR / "transcript_quantile_3bin_confusion_row_norm.csv",
    "transcript_fixed_3bin": SOURCE_DIR / "transcript_fixed_3bin_confusion_row_norm.csv",
}

CONFUSION_SOURCES = {
    "family_quantile_3bin_confusion_heatmap.png": "cm_family_quantile.png",
    "transcript_quantile_3bin_confusion_heatmap.png": "cm_transcript_quantile.png",
    "transcript_fixed_3bin_confusion_heatmap.png": "cm_transcript_fixed.png",
}

SAME_SCALE_NOTE = (
    "`RIFL_Total` in the thesis package and `RIFL_avg` in the appendix benchmark package refer to the same "
    "underlying 1-5 RIFL summary scale. The names differ by source package, and some CCM Block rows "
    "use rounded summary values rather than exact item means."
)

COMPARABILITY_NOTE = (
    "The appendix benchmark still should not be ranked against the thesis leaderboard because it comes "
    "from a separate fixed-split benchmark package with different row coverage or subsets, while the thesis "
    "story uses grouped CV by family; one appendix classifier row also uses rounded labels."
)


def fmt(value: float) -> str:
    return f"{float(value):.4f}"


def friendly_thresholds(value: str) -> str:
    thresholds = ast.literal_eval(value)
    return "[" + ", ".join(fmt(item) for item in thresholds) + "]"


def friendly_class_counts(value: str) -> str:
    counts = ast.literal_eval(value)
    return f"low/medium/high = {counts['0']}/{counts['1']}/{counts['2']}"


def short_representation(name: str) -> str:
    mapping = {
        "family_longformer_plus_numeric_proxy_meta": "Family longformer + numeric/proxy/meta",
        "longformer_plus_numeric_proxy_meta": "Longformer + numeric/proxy/meta",
        "longformer_frozen": "Longformer frozen",
        "numeric_engineered": "Numeric engineered",
        "elasticnet_num": "ElasticNet numeric",
        "provided_1024 top275_linear_svr": "Provided 1024 + top275 linear SVR",
        "my_distil + PCA": "My Distil + PCA",
        "provided_1024 top275_rf": "Provided 1024 + top275 RF",
    }
    return mapping.get(name, name)


def row_correct_triplet(df: pd.DataFrame) -> str:
    rows = df.set_index("actual_label")
    return (
        f"{fmt(rows.loc['low', 'low'])}/{fmt(rows.loc['medium', 'medium'])}/"
        f"{fmt(rows.loc['high', 'high'])}"
    )


def matrix_confusion_note(df: pd.DataFrame) -> str:
    rows = df.set_index("actual_label")
    low_target = rows.loc["low", ["medium", "high"]].astype(float).idxmax()
    med_target = rows.loc["medium", ["low", "high"]].astype(float).idxmax()
    high_target = rows.loc["high", ["low", "medium"]].astype(float).idxmax()
    return (
        f"Most low mistakes go to {low_target}, medium mistakes go to {med_target}, "
        f"and high mistakes go to {high_target}."
    )


def ensure_clean_target() -> None:
    if TARGET_DIR.exists():
        shutil.rmtree(TARGET_DIR)
    TARGET_DIR.mkdir(parents=True, exist_ok=True)


def build_methods_timeline(source: pd.DataFrame) -> pd.DataFrame:
    rows = source.set_index("timeline_order")
    return pd.DataFrame(
        [
            {
                "step": 1,
                "stage": "Legacy baseline",
                "main_change": "Book-only family numeric baseline",
                "level": "family",
                "metric": rows.loc[1, "primary_metric_label"],
                "score": fmt(rows.loc[1, "primary_metric_value"]),
                "takeaway": "Best early CCM baseline on the original book-only setup.",
            },
            {
                "step": 2,
                "stage": "Frozen encoder comparison",
                "main_change": "Compared numeric, proxy, style, dynamics, and frozen embeddings",
                "level": "family",
                "metric": rows.loc[2, "primary_metric_label"],
                "score": fmt(rows.loc[2, "primary_metric_value"]),
                "takeaway": "Frozen encoders did not beat the numeric winner in the legacy setup.",
            },
            {
                "step": 3,
                "stage": "RIFL item proxy",
                "main_change": "Added RIFL item proxies to the numeric baseline",
                "level": "family",
                "metric": rows.loc[4, "primary_metric_label"],
                "score": fmt(rows.loc[4, "primary_metric_value"]),
                "takeaway": "Proxy features improved on the frozen-comparison winner.",
            },
            {
                "step": 4,
                "stage": "Combined transcript benchmark",
                "main_change": "Moved to cleaned combined CCM+KFP transcript modeling",
                "level": "transcript",
                "metric": rows.loc[5, "primary_metric_label"],
                "score": fmt(rows.loc[5, "primary_metric_value"]),
                "takeaway": "Strongest transcript grouped-CV regression before family aggregation.",
            },
            {
                "step": 5,
                "stage": "Combined numeric rerun",
                "main_change": "Re-tested numeric features on the cleaned combined dataset",
                "level": "transcript",
                "metric": rows.loc[6, "primary_metric_label"],
                "score": fmt(rows.loc[6, "primary_metric_value"]),
                "takeaway": "Confirmed numeric-only features lagged on the combined data.",
            },
            {
                "step": 6,
                "stage": "Family aggregation probe",
                "main_change": "Aggregated to family level and added hybrid longformer features",
                "level": "family",
                "metric": rows.loc[7, "primary_metric_label"],
                "score": fmt(rows.loc[7, "primary_metric_value"]),
                "takeaway": "First major improvement over the transcript benchmark.",
            },
            {
                "step": 7,
                "stage": "Final targeted family sweep",
                "main_change": "Refined the family hybrid setup with targeted reruns",
                "level": "family",
                "metric": rows.loc[8, "primary_metric_label"],
                "score": fmt(rows.loc[8, "primary_metric_value"]),
                "takeaway": "Final grouped-CV regression headline for the thesis story.",
            },
            {
                "step": 8,
                "stage": "Ordinal extension",
                "main_change": "Added 3-bin ordinal framing after the regression sweep",
                "level": "family",
                "metric": rows.loc[9, "primary_metric_label"],
                "score": fmt(rows.loc[9, "primary_metric_value"]),
                "takeaway": "Quantile bins gave the strongest saved ordinal ranking result.",
            },
        ]
    )


def build_top_results(source: pd.DataFrame) -> pd.DataFrame:
    rows = source.set_index("slug")
    return pd.DataFrame(
        [
            {
                "story_role": "Main headline",
                "task": "Regression",
                "level": rows.loc["combined_family_targeted_final_sweep", "evaluation_level"],
                "representation": short_representation(
                    rows.loc["combined_family_targeted_final_sweep", "representation"]
                ),
                "model": "ElasticNet",
                "metric": rows.loc["combined_family_targeted_final_sweep", "primary_metric_label"],
                "score": fmt(rows.loc["combined_family_targeted_final_sweep", "primary_metric_value"]),
            },
            {
                "story_role": "Best family sensitivity (quantile bins)",
                "task": "Ordinal (quantile 3-bin)",
                "level": rows.loc["family_quantile_3bin", "evaluation_level"],
                "representation": short_representation(rows.loc["family_quantile_3bin", "representation"]),
                "model": "Mixed fold winners",
                "metric": rows.loc["family_quantile_3bin", "primary_metric_label"],
                "score": fmt(rows.loc["family_quantile_3bin", "primary_metric_value"]),
            },
            {
                "story_role": "Best transcript sensitivity (quantile bins)",
                "task": "Ordinal (quantile 3-bin)",
                "level": rows.loc["transcript_quantile_3bin", "evaluation_level"],
                "representation": short_representation(
                    rows.loc["transcript_quantile_3bin", "representation"]
                ),
                "model": "SVC-rbf",
                "metric": rows.loc["transcript_quantile_3bin", "primary_metric_label"],
                "score": fmt(rows.loc["transcript_quantile_3bin", "primary_metric_value"]),
            },
            {
                "story_role": "Main transcript ordinal (fixed bins)",
                "task": "Ordinal (fixed 3-bin)",
                "level": rows.loc["transcript_fixed_3bin", "evaluation_level"],
                "representation": short_representation(rows.loc["transcript_fixed_3bin", "representation"]),
                "model": "SVC-rbf / ExtraTrees",
                "metric": rows.loc["transcript_fixed_3bin", "primary_metric_label"],
                "score": fmt(rows.loc["transcript_fixed_3bin", "primary_metric_value"]),
            },
        ]
    )


def build_regression_vs_ordinal(source: pd.DataFrame) -> pd.DataFrame:
    rows = source.set_index("evaluation_level")
    return pd.DataFrame(
        [
            {
                "level": "family",
                "regression_setup": "Family hybrid + ElasticNet",
                "val_mae": fmt(rows.loc["family", "regression_val_mae"]),
                "fixed_bin_qwk": fmt(rows.loc["family", "fixed_3bin_qwk"]),
                "quantile_bin_qwk": fmt(rows.loc["family", "quantile_3bin_qwk"]),
                "takeaway": "Family quantile bins produced the strongest saved ordinal result.",
            },
            {
                "level": "transcript",
                "regression_setup": "Longformer frozen + ElasticNet",
                "val_mae": fmt(rows.loc["transcript", "regression_val_mae"]),
                "fixed_bin_qwk": fmt(rows.loc["transcript", "fixed_3bin_qwk"]),
                "quantile_bin_qwk": fmt(rows.loc["transcript", "quantile_3bin_qwk"]),
                "takeaway": "Quantile bins clearly improved transcript ordinal ranking.",
            },
        ]
    )


def build_supervisor_appendix(source: pd.DataFrame) -> pd.DataFrame:
    rows = source.set_index("appendix_order")
    return pd.DataFrame(
        [
            {
                "appendix_item": "Full-set benchmark",
                "setup": short_representation(rows.loc[1, "representation"]),
                "task": "Regression",
                "metric": rows.loc[1, "primary_metric_label"],
                "score": fmt(rows.loc[1, "primary_metric_value"]),
                "note": "Fixed split on RIFL_avg; appendix only.",
            },
            {
                "appendix_item": "Action-subset benchmark",
                "setup": short_representation(rows.loc[2, "representation"]),
                "task": "Regression",
                "metric": rows.loc[2, "primary_metric_label"],
                "score": fmt(rows.loc[2, "primary_metric_value"]),
                "note": "Action subset fixed split; appendix only.",
            },
            {
                "appendix_item": "Attached-table classifier",
                "setup": short_representation(rows.loc[3, "representation"]),
                "task": "Rounded-label classification",
                "metric": rows.loc[3, "primary_metric_label"],
                "score": fmt(rows.loc[3, "primary_metric_value"]),
                "note": "Rounded labels; not comparable to grouped-CV thesis rows.",
            },
        ]
    )


def build_architecture_svg() -> str:
    return dedent(
        """\
        <svg xmlns="http://www.w3.org/2000/svg" width="1780" height="980" viewBox="0 0 1780 980">
          <defs>
            <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#f6f1e8"/>
              <stop offset="100%" stop-color="#f2ede4"/>
            </linearGradient>
            <filter id="shadow" x="-20%" y="-20%" width="140%" height="160%">
              <feDropShadow dx="0" dy="16" stdDeviation="18" flood-color="#17313a" flood-opacity="0.10"/>
            </filter>
            <marker id="arrow" markerWidth="16" markerHeight="16" refX="12" refY="8" orient="auto">
              <path d="M0,0 L16,8 L0,16 z" fill="#4c6a72"/>
            </marker>
          </defs>

          <rect width="1780" height="980" fill="url(#bg)"/>

          <text x="90" y="92" font-family="Georgia, serif" font-size="40" font-weight="700" fill="#19323c">
            Thesis Modeling Pipeline
          </text>
          <text x="90" y="136" font-family="Arial, sans-serif" font-size="21" fill="#42606a">
            From cleaned transcript data to grouped-CV regression, ordinal readouts, and appendix context
          </text>

          <rect x="50" y="210" rx="30" ry="30" width="300" height="470" fill="#dfeae4" stroke="#7ea193" stroke-width="3" filter="url(#shadow)"/>
          <rect x="50" y="210" rx="30" ry="30" width="300" height="86" fill="#cfded6"/>
          <text x="85" y="263" font-family="Arial, sans-serif" font-size="17" font-weight="700" letter-spacing="1.8" fill="#4b6d61">1. DATA SOURCES</text>
          <text x="85" y="330" font-family="Arial, sans-serif" font-size="22" font-weight="700" fill="#19323c">Combined inputs</text>
          <text x="85" y="375" font-family="Arial, sans-serif" font-size="17" fill="#19323c">
            <tspan x="85" dy="0">• CCM + KFP score sheets</tspan>
            <tspan x="85" dy="34">• DOCX / PDF transcripts</tspan>
            <tspan x="85" dy="34">• Family IDs and dyad filters</tspan>
            <tspan x="85" dy="34">• Book / block task labels</tspan>
            <tspan x="85" dy="34">• Cleaned modeling rows</tspan>
          </text>

          <rect x="410" y="210" rx="30" ry="30" width="300" height="470" fill="#f0dfc7" stroke="#c48b4f" stroke-width="3" filter="url(#shadow)"/>
          <rect x="410" y="210" rx="30" ry="30" width="300" height="86" fill="#ead1af"/>
          <text x="445" y="263" font-family="Arial, sans-serif" font-size="17" font-weight="700" letter-spacing="1.8" fill="#8c6639">2. CLEANING</text>
          <text x="445" y="330" font-family="Arial, sans-serif" font-size="22" font-weight="700" fill="#19323c">Alignment and views</text>
          <text x="445" y="375" font-family="Arial, sans-serif" font-size="17" fill="#19323c">
            <tspan x="445" dy="0">• Normalize transcript keys</tspan>
            <tspan x="445" dy="34">• Parse turns and speakers</tspan>
            <tspan x="445" dy="34">• Repair family alignment</tspan>
            <tspan x="445" dy="34">• Build transcript view</tspan>
            <tspan x="445" dy="34">• Build family view</tspan>
          </text>

          <rect x="770" y="210" rx="30" ry="30" width="300" height="470" fill="#dce8f2" stroke="#5f88ac" stroke-width="3" filter="url(#shadow)"/>
          <rect x="770" y="210" rx="30" ry="30" width="300" height="86" fill="#cfe0ef"/>
          <text x="805" y="263" font-family="Arial, sans-serif" font-size="17" font-weight="700" letter-spacing="1.8" fill="#496a88">3. FEATURES</text>
          <text x="805" y="330" font-family="Arial, sans-serif" font-size="22" font-weight="700" fill="#19323c">Representation building</text>
          <text x="805" y="375" font-family="Arial, sans-serif" font-size="17" fill="#19323c">
            <tspan x="805" dy="0">• Numeric interaction features</tspan>
            <tspan x="805" dy="34">• RIFL item proxies</tspan>
            <tspan x="805" dy="34">• Frozen Longformer embeddings</tspan>
            <tspan x="805" dy="34">• Transcript/family hybrids</tspan>
            <tspan x="805" dy="34">• Fixed and quantile bins</tspan>
          </text>

          <rect x="1130" y="210" rx="30" ry="30" width="300" height="470" fill="#e6daea" stroke="#94789a" stroke-width="3" filter="url(#shadow)"/>
          <rect x="1130" y="210" rx="30" ry="30" width="300" height="86" fill="#dac8e0"/>
          <text x="1165" y="263" font-family="Arial, sans-serif" font-size="17" font-weight="700" letter-spacing="1.8" fill="#775a7d">4. MODELING</text>
          <text x="1165" y="330" font-family="Arial, sans-serif" font-size="22" font-weight="700" fill="#19323c">Grouped evaluation</text>
          <text x="1165" y="375" font-family="Arial, sans-serif" font-size="17" fill="#19323c">
            <tspan x="1165" dy="0">• Family-grouped outer CV</tspan>
            <tspan x="1165" dy="34">• Inner model selection</tspan>
            <tspan x="1165" dy="34">• MAE on held-out folds</tspan>
            <tspan x="1165" dy="34">• QWK, macro F1, BA</tspan>
            <tspan x="1165" dy="34">• Confusion matrices + ranking</tspan>
          </text>

          <rect x="1490" y="210" rx="30" ry="30" width="240" height="470" fill="#dee7d8" stroke="#7a9a64" stroke-width="3" filter="url(#shadow)"/>
          <rect x="1490" y="210" rx="30" ry="30" width="240" height="86" fill="#d0dcc5"/>
          <text x="1518" y="263" font-family="Arial, sans-serif" font-size="17" font-weight="700" letter-spacing="1.8" fill="#5d7c4a">5. OUTPUTS</text>
          <text x="1518" y="330" font-family="Arial, sans-serif" font-size="22" font-weight="700" fill="#19323c">Results</text>
          <text x="1518" y="375" font-family="Arial, sans-serif" font-size="17" fill="#19323c">
            <tspan x="1518" dy="0">• Regression snapshot</tspan>
            <tspan x="1518" dy="34">• Ordinal results table</tspan>
            <tspan x="1518" dy="34">• 3 confusion matrices</tspan>
            <tspan x="1518" dy="34">• Appendix benchmark</tspan>
            <tspan x="1518" dy="34">• Deck + visuals</tspan>
          </text>

          <line x1="360" y1="446" x2="398" y2="446" stroke="#4c6a72" stroke-width="5" marker-end="url(#arrow)"/>
          <line x1="720" y1="446" x2="758" y2="446" stroke="#4c6a72" stroke-width="5" marker-end="url(#arrow)"/>
          <line x1="1080" y1="446" x2="1118" y2="446" stroke="#4c6a72" stroke-width="5" marker-end="url(#arrow)"/>
          <line x1="1440" y1="446" x2="1478" y2="446" stroke="#4c6a72" stroke-width="5" marker-end="url(#arrow)"/>

          <circle cx="378" cy="446" r="5" fill="#4c6a72"/>
          <circle cx="738" cy="446" r="5" fill="#4c6a72"/>
          <circle cx="1098" cy="446" r="5" fill="#4c6a72"/>
          <circle cx="1458" cy="446" r="5" fill="#4c6a72"/>

          <rect x="90" y="760" rx="24" ry="24" width="1580" height="125" fill="#fffdfa" stroke="#d4ccc1" stroke-width="2"/>
          <text x="125" y="815" font-family="Arial, sans-serif" font-size="23" font-weight="700" fill="#19323c">
            Main thesis readout: grouped-CV results on cleaned CCM+KFP data.
          </text>
          <text x="125" y="852" font-family="Arial, sans-serif" font-size="21" fill="#35505a">
            Separate fixed-split benchmark is kept in the appendix because it is a different evaluation setup.
          </text>
        </svg>
        """
    )


def build_outline(
    top_results: pd.DataFrame,
    methods_timeline: pd.DataFrame,
    regression_vs_ordinal: pd.DataFrame,
    supervisor_appendix: pd.DataFrame,
    binning: pd.DataFrame,
) -> str:
    top_lookup = {
        row["story_role"]: row for row in top_results.to_dict("records")
    }
    family_quantile = binning[
        (binning["evaluation_level"] == "family") & (binning["label_scheme"] == "quantile_3bin")
    ].iloc[0]
    transcript_quantile = binning[
        (binning["evaluation_level"] == "transcript") & (binning["label_scheme"] == "quantile_3bin")
    ].iloc[0]
    transcript_fixed = binning[
        (binning["evaluation_level"] == "transcript") & (binning["label_scheme"] == "fixed_3bin")
    ].iloc[0]
    family_regression = regression_vs_ordinal[
        regression_vs_ordinal["level"] == "family"
    ].iloc[0]
    transcript_regression = regression_vs_ordinal[
        regression_vs_ordinal["level"] == "transcript"
    ].iloc[0]

    return dedent(
        f"""\
        # Presentation Outline

        This folder contains only the assets used in the thesis presentation.

        ## Slide 1. Title and objective
        - Main message: we tested whether transcript-derived features can predict RIFL under leakage-safe family-grouped evaluation.
        - Headline result to state up front: the best grouped-CV thesis regression model was the family hybrid + ElasticNet setup at {top_lookup["Main headline"]["score"]} {top_lookup["Main headline"]["metric"]}.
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
        - Timeline table includes {len(methods_timeline)} milestones only, not the full experimental dump.

        ## Slide 5. Architecture and pipeline
        Show: `architecture_pipeline.svg`
        - Explain the pipeline as inputs -> parsing and cleaning -> feature routes -> grouped evaluation -> thesis outputs.
        - Highlight that the main deck uses grouped-CV results on cleaned combined CCM+KFP data.
        - Mention that the supervisor fixed split is retained only as appendix context.

        ## Slide 6. Best overall results
        Show: `top_results_table.csv`
        Show: `regression_vs_ordinal_table.csv`
        - Regression headline: family hybrid + ElasticNet at {top_lookup["Main headline"]["score"]} val MAE.
        - Best saved family sensitivity result: family quantile 3-bin at {top_lookup["Best family sensitivity (quantile bins)"]["score"]} QWK.
        - Best transcript sensitivity result: transcript quantile 3-bin at {top_lookup["Best transcript sensitivity (quantile bins)"]["score"]} QWK, with balanced accuracy {fmt(transcript_quantile["balanced_accuracy_mean"])} and macro F1 {fmt(transcript_quantile["macro_f1_mean"])}.
        - Main transcript ordinal interpretation: transcript fixed 3-bin at {top_lookup["Main transcript ordinal (fixed bins)"]["score"]} QWK, with balanced accuracy {fmt(transcript_fixed["balanced_accuracy_mean"])} and macro F1 {fmt(transcript_fixed["macro_f1_mean"])}.
        - Family comparison note: family quantile 3-bin outperformed family fixed 3-bin ({family_regression["quantile_bin_qwk"]} vs {family_regression["fixed_bin_qwk"]} QWK).

        ## Slide 7. Ordinal confusion matrices
        Show: `cm_family_quantile.png`
        - Family quantile note: thresholds near {friendly_thresholds(family_quantile["global_thresholds"])} gave almost perfectly balanced global classes {friendly_class_counts(family_quantile["global_class_counts"])}.
        - Use this as the best ordinal sensitivity visual.
        Show: `cm_transcript_quantile.png`
        - Transcript quantile note: thresholds near {friendly_thresholds(transcript_quantile["global_thresholds"])} improved transcript ordinal separation versus fixed bins.
        Show: `cm_transcript_fixed.png`
        - Transcript fixed note: fixed thresholds {friendly_thresholds(transcript_fixed["global_thresholds"])} produced the thesis-main categorical interpretation with class counts {friendly_class_counts(transcript_fixed["global_class_counts"])}.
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
        - The appendix table keeps only {len(supervisor_appendix)} rows: best full-set benchmark, best action-subset benchmark, and strongest attached-table classifier reproduction.
        """
    )


def build_md_general(
    shortlist_raw: pd.DataFrame,
    timeline_raw: pd.DataFrame,
    regression_vs_ordinal_raw: pd.DataFrame,
    supervisor_appendix_raw: pd.DataFrame,
    binning: pd.DataFrame,
    row_norms: dict[str, pd.DataFrame],
) -> str:
    shortlist = shortlist_raw.set_index("slug")
    timeline = timeline_raw.set_index("timeline_order")
    regression_vs_ordinal = regression_vs_ordinal_raw.set_index("evaluation_level")
    supervisor = supervisor_appendix_raw.set_index("appendix_order")

    family_quantile = binning[
        (binning["evaluation_level"] == "family") & (binning["label_scheme"] == "quantile_3bin")
    ].iloc[0]
    transcript_quantile = binning[
        (binning["evaluation_level"] == "transcript") & (binning["label_scheme"] == "quantile_3bin")
    ].iloc[0]
    transcript_fixed = binning[
        (binning["evaluation_level"] == "transcript") & (binning["label_scheme"] == "fixed_3bin")
    ].iloc[0]

    return dedent(
        f"""\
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
        - Score: `val MAE = {fmt(shortlist.loc["combined_family_targeted_final_sweep", "primary_metric_value"])}`
        - Scope: combined cleaned CCM+KFP dataset, grouped CV, family level, `RIFL_Total`
        - Rows / families: `{int(shortlist.loc["combined_family_targeted_final_sweep", "rows"])} / {int(shortlist.loc["combined_family_targeted_final_sweep", "families"])}`
        - Source file: `{shortlist.loc["combined_family_targeted_final_sweep", "source_file"]}`
        - Why this is the main best result: it is the strongest saved grouped-CV regression row inside the final combined thesis setting, which is the fairest headline for the thesis story.
        - Why not the lower `0.3475` legacy MAE: that older result came from the original CCM book-only family dataset, not the cleaned combined CCM+KFP thesis setup. It is useful historical context, but not the final apples-to-apples thesis headline.

        ### 3.2 Best family sensitivity result under quantile bins

        - Result: family quantile 3-bin using `family_longformer_plus_numeric_proxy_meta`
        - Score: `QWK = {fmt(shortlist.loc["family_quantile_3bin", "primary_metric_value"])}`
        - Extra metrics: balanced accuracy `{fmt(shortlist.loc["family_quantile_3bin", "balanced_accuracy_mean"])}`, macro F1 `{fmt(shortlist.loc["family_quantile_3bin", "macro_f1_mean"])}`
        - Scope: combined cleaned CCM+KFP dataset, grouped CV, family level
        - Source file: `{shortlist.loc["family_quantile_3bin", "summary_file"]}`
        - Why this is the best saved ordinal score: it is the highest saved `QWK` across the shortlisted ordinal models.
        - Why it is still labeled sensitivity: the thresholds are quantile-based and vary by fold, so the categories are less fixed and less directly interpretable than the fixed-bin thesis result.
        - Why it looks strong: global class balance is nearly perfect at {friendly_class_counts(family_quantile["global_class_counts"])}.

        ### 3.3 Best transcript-level ordinal sensitivity result

        - Result: transcript quantile 3-bin using `longformer_plus_numeric_proxy_meta`
        - Score: `QWK = {fmt(shortlist.loc["transcript_quantile_3bin", "primary_metric_value"])}`
        - Extra metrics: balanced accuracy `{fmt(shortlist.loc["transcript_quantile_3bin", "balanced_accuracy_mean"])}`, macro F1 `{fmt(shortlist.loc["transcript_quantile_3bin", "macro_f1_mean"])}`
        - Scope: combined cleaned CCM+KFP dataset, grouped CV, transcript level
        - Source file: `{shortlist.loc["transcript_quantile_3bin", "summary_file"]}`
        - Why it matters: this is the strongest transcript-level ordinal sensitivity run and shows that quantile binning helps the transcript story too.
        - Why it is not the main thesis ordinal row: again, the quantile thresholds vary by fold, so it is stronger as robustness evidence than as the main categorical interpretation.

        ### 3.4 Main transcript ordinal result under fixed bins

        - Result: transcript fixed 3-bin using `longformer_frozen`
        - Score: `QWK = {fmt(shortlist.loc["transcript_fixed_3bin", "primary_metric_value"])}`
        - Extra metrics: balanced accuracy `{fmt(shortlist.loc["transcript_fixed_3bin", "balanced_accuracy_mean"])}`, macro F1 `{fmt(shortlist.loc["transcript_fixed_3bin", "macro_f1_mean"])}`
        - Scope: combined cleaned CCM+KFP dataset, grouped CV, transcript level
        - Source file: `{shortlist.loc["transcript_fixed_3bin", "summary_file"]}`
        - Why this is the thesis-main ordinal row: the thresholds are fixed at `{friendly_thresholds(transcript_fixed["global_thresholds"])}`, which makes the categories stable and easier to explain clearly.
        - Why the QWK is lower than the quantile runs: the fixed bins create a much more uneven class distribution at {friendly_class_counts(transcript_fixed["global_class_counts"])}, so the low class becomes harder to recover.

        ## 4. What else was tried, and why it was not chosen as the headline

        1. Legacy optimized CCM book-only numeric baseline: `val MAE = {fmt(timeline.loc[1, "primary_metric_value"])}` from `{timeline.loc[1, "source_file"]}`. Strong early result, but it belongs to the old book-only CCM family setup rather than the final combined thesis setting.
        2. Frozen encoder comparison winner: `val MAE = {fmt(timeline.loc[2, "primary_metric_value"])}` from `{timeline.loc[2, "source_file"]}`. This comparison showed that frozen encoders did not beat the strongest numeric winner in the legacy setting.
        3. Best pure frozen embedding in the legacy study: `val MAE = {fmt(timeline.loc[3, "primary_metric_value"])}` from `{timeline.loc[3, "source_file"]}`. Useful evidence that embeddings alone were not enough.
        4. RIFL item proxy winner: `val MAE = {fmt(timeline.loc[4, "primary_metric_value"])}` from `{timeline.loc[4, "source_file"]}`. This improved the legacy setup, but it was still not the final combined thesis regime.
        5. Combined transcript benchmark: `val MAE = {fmt(timeline.loc[5, "primary_metric_value"])}` from `{timeline.loc[5, "source_file"]}`. Important because it is the strongest transcript regression baseline in the final combined grouped-CV setting, but it underperformed the later family-level aggregation.
        6. Combined numeric rerun: `val MAE = {fmt(timeline.loc[6, "primary_metric_value"])}` from `{timeline.loc[6, "source_file"]}`. This confirmed that numeric-only features were not enough on the cleaned combined data.
        7. Family aggregation probe: `val MAE = {fmt(timeline.loc[7, "primary_metric_value"])}` from `{timeline.loc[7, "source_file"]}`. This was the first major step forward in the final thesis setting, but it was later beaten by the targeted family sweep.
        8. Family fixed-bin ordinal result: `QWK = {fmt(regression_vs_ordinal.loc["family", "fixed_3bin_qwk"])}` from `outputs/ccm_kfp_ordinal/family_fixed_3bin_summary.json`. It was not selected because the quantile family run was much stronger and the fixed-bin family categories were less balanced.
        9. Transcript quantile 3-bin result: `QWK = {fmt(shortlist.loc["transcript_quantile_3bin", "primary_metric_value"])}`. Stronger than transcript fixed-bin on ranking metrics, but kept as sensitivity because quantile thresholds vary by fold.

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
        - At the family level, the quantile ordinal framing is much stronger than the fixed-bin family framing (`{fmt(regression_vs_ordinal.loc["family", "quantile_3bin_qwk"])}` vs `{fmt(regression_vs_ordinal.loc["family", "fixed_3bin_qwk"])}` QWK).
        - At the transcript level, quantile bins also outperform fixed bins (`{fmt(regression_vs_ordinal.loc["transcript", "quantile_3bin_qwk"])}` vs `{fmt(regression_vs_ordinal.loc["transcript", "fixed_3bin_qwk"])}` QWK).
        - This does not mean ordinal is “better than regression” overall; it means the ordinal framing is more successful with quantile bins than with fixed bins.

        ### `supervisor_appendix_table.csv`

        - This is only for appendix use.
        - Best full-set fixed-split benchmark: `{fmt(supervisor.loc[1, "primary_metric_value"])}` `test MAE`.
        - Best action-subset fixed-split benchmark: `{fmt(supervisor.loc[2, "primary_metric_value"])}` `test MAE`.
        - Best attached-table classifier reproduction: `{fmt(supervisor.loc[3, "primary_metric_value"])}` `test QWK`.
        - These rows use the same underlying RIFL summary scale, but a separate fixed-split benchmark package, different row coverage or subsets, and in one appendix row rounded labels, so they should be presented as context rather than direct rivals to the grouped-CV thesis headline.

        ## 6. How to explain each confusion matrix

        ### `cm_family_quantile.png`

        - What it represents: family-level ordinal predictions after quantile 3-bin labeling.
        - Source files: `outputs/ccm_kfp_ordinal/family_quantile_3bin_summary.json`, `outputs/ccm_kfp_ordinal/family_quantile_3bin_predictions.csv`
        - Thresholds: {friendly_thresholds(family_quantile["global_thresholds"])}
        - Class balance: {friendly_class_counts(family_quantile["global_class_counts"])}
        - Row-wise correct predictions for low/medium/high: {row_correct_triplet(row_norms["family_quantile_3bin"])}
        - Interpretation: {matrix_confusion_note(row_norms["family_quantile_3bin"])}
        - Why it is useful: this is the cleanest family-level ordinal sensitivity visual because the classes are balanced and the QWK is the strongest saved ordinal score.

        ### `cm_transcript_quantile.png`

        - What it represents: transcript-level ordinal predictions after quantile 3-bin labeling.
        - Source files: `outputs/ccm_kfp_ordinal/transcript_quantile_3bin_summary.json`, `outputs/ccm_kfp_ordinal/transcript_quantile_3bin_predictions.csv`
        - Thresholds: {friendly_thresholds(transcript_quantile["global_thresholds"])}
        - Class balance: {friendly_class_counts(transcript_quantile["global_class_counts"])}
        - Row-wise correct predictions for low/medium/high: {row_correct_triplet(row_norms["transcript_quantile_3bin"])}
        - Interpretation: {matrix_confusion_note(row_norms["transcript_quantile_3bin"])}
        - Why it is useful: among transcript-level ordinal visuals, this is the strongest metric-balanced sensitivity run.

        ### `cm_transcript_fixed.png`

        - What it represents: transcript-level ordinal predictions using fixed thresholds.
        - Source files: `outputs/ccm_kfp_ordinal/transcript_fixed_3bin_summary.json`, `outputs/ccm_kfp_ordinal/transcript_fixed_3bin_predictions.csv`
        - Thresholds: {friendly_thresholds(transcript_fixed["global_thresholds"])}
        - Class balance: {friendly_class_counts(transcript_fixed["global_class_counts"])}
        - Row-wise correct predictions for low/medium/high: {row_correct_triplet(row_norms["transcript_fixed_3bin"])}
        - Interpretation: {matrix_confusion_note(row_norms["transcript_fixed_3bin"])}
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
        """
    )


def build_md_script(
    shortlist_raw: pd.DataFrame,
    binning: pd.DataFrame,
    row_norms: dict[str, pd.DataFrame],
) -> str:
    shortlist = shortlist_raw.set_index("slug")
    family_quantile = binning[
        (binning["evaluation_level"] == "family") & (binning["label_scheme"] == "quantile_3bin")
    ].iloc[0]
    transcript_quantile = binning[
        (binning["evaluation_level"] == "transcript") & (binning["label_scheme"] == "quantile_3bin")
    ].iloc[0]
    transcript_fixed = binning[
        (binning["evaluation_level"] == "transcript") & (binning["label_scheme"] == "fixed_3bin")
    ].iloc[0]

    return dedent(
        f"""\
        # md_script

        This file is a speaker-ready script for delivering the presentation in the same order as the final deck.

        ## Opening summary

        The cleanest one-sentence summary is: “On the final cleaned combined CCM+KFP dataset, the strongest grouped-CV thesis regression result was the family hybrid longformer + numeric/proxy/meta model with ElasticNet at `val MAE = {fmt(shortlist.loc["combined_family_targeted_final_sweep", "primary_metric_value"])}`, while the clearest ordinal interpretation was the transcript fixed-bin model at `QWK = {fmt(shortlist.loc["transcript_fixed_3bin", "primary_metric_value"])}`, supported by stronger quantile-bin sensitivity checks.”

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
        - What to say: “This is the strongest saved ordinal sensitivity result. It reaches `QWK = {fmt(shortlist.loc["family_quantile_3bin", "primary_metric_value"])}`, balanced accuracy `{fmt(shortlist.loc["family_quantile_3bin", "balanced_accuracy_mean"])}`, and macro F1 `{fmt(shortlist.loc["family_quantile_3bin", "macro_f1_mean"])}`. Its thresholds are around {friendly_thresholds(family_quantile["global_thresholds"])}, and they produce almost perfectly balanced classes at {friendly_class_counts(family_quantile["global_class_counts"])}.”
        - Interpretation line: “Row-wise correct predictions are {row_correct_triplet(row_norms["family_quantile_3bin"])} for low, medium, and high, so the model is doing a fairly even job across classes once the bins are balanced.”
        - Short takeaway: “The model distinguishes the extremes reasonably well, but medium remains the main mixing region.”
        - Caveat: “I treat this as sensitivity evidence rather than the main categorical interpretation because the thresholds vary by fold.”
        - Transition: “The transcript quantile result shows the same class-balance effect at the transcript level.”

        ## Slide 8. Transcript sensitivity

        - Show: `cm_transcript_quantile.png`
        - What to say: “This transcript-level quantile-bin model reaches `QWK = {fmt(shortlist.loc["transcript_quantile_3bin", "primary_metric_value"])}` with balanced accuracy `{fmt(shortlist.loc["transcript_quantile_3bin", "balanced_accuracy_mean"])}` and macro F1 `{fmt(shortlist.loc["transcript_quantile_3bin", "macro_f1_mean"])}`.”
        - Interpretation line: “Row-wise correct predictions are {row_correct_triplet(row_norms["transcript_quantile_3bin"])} for low, medium, and high, making this the cleanest transcript-level ordinal sensitivity matrix.”
        - Caveat: “I still treat it as sensitivity rather than the thesis-main categorical result because the thresholds vary by fold.”
        - Transition: “For the thesis-main categorical interpretation, I prefer the fixed-bin transcript model.”

        ## Slide 9. Main ordinal readout

        - Show: `cm_transcript_fixed.png`
        - What to say: “This is the main ordinal result I would defend for interpretation because it uses fixed thresholds at {friendly_thresholds(transcript_fixed["global_thresholds"])}. It achieves `QWK = {fmt(shortlist.loc["transcript_fixed_3bin", "primary_metric_value"])}`, balanced accuracy `{fmt(shortlist.loc["transcript_fixed_3bin", "balanced_accuracy_mean"])}`, and macro F1 `{fmt(shortlist.loc["transcript_fixed_3bin", "macro_f1_mean"])}`.”
        - Interpretation line: “Row-wise correct predictions are {row_correct_triplet(row_norms["transcript_fixed_3bin"])}, and the low class is clearly the hardest because the fixed bins create the uneven class balance {friendly_class_counts(transcript_fixed["global_class_counts"])}.”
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
        """
    )


def build_md_context(
    shortlist_raw: pd.DataFrame,
    timeline_raw: pd.DataFrame,
    regression_vs_ordinal_raw: pd.DataFrame,
    supervisor_appendix_raw: pd.DataFrame,
    binning: pd.DataFrame,
) -> str:
    shortlist = shortlist_raw.set_index("slug")
    timeline = timeline_raw.set_index("timeline_order")
    regression_vs_ordinal = regression_vs_ordinal_raw.set_index("evaluation_level")
    supervisor = supervisor_appendix_raw.set_index("appendix_order")

    family_quantile = binning[
        (binning["evaluation_level"] == "family") & (binning["label_scheme"] == "quantile_3bin")
    ].iloc[0]
    transcript_quantile = binning[
        (binning["evaluation_level"] == "transcript") & (binning["label_scheme"] == "quantile_3bin")
    ].iloc[0]
    transcript_fixed = binning[
        (binning["evaluation_level"] == "transcript") & (binning["label_scheme"] == "fixed_3bin")
    ].iloc[0]

    return dedent(
        f"""\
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
        - Score: `val MAE = {fmt(timeline.loc[1, "primary_metric_value"])}`
        - Why it matters: strongest early book-only numeric family result.
        - Why it is not the final headline: older and narrower dataset.

        2. Frozen encoder comparison
        - Winner: `val MAE = {fmt(timeline.loc[2, "primary_metric_value"])}`
        - Best pure embedding row: `val MAE = {fmt(timeline.loc[3, "primary_metric_value"])}`
        - Main lesson: frozen text embeddings alone did not beat the strongest numeric setup in the legacy setting.

        3. RIFL item proxy addition
        - Score: `val MAE = {fmt(timeline.loc[4, "primary_metric_value"])}`
        - Main lesson: proxy features improved the legacy setup.

        4. Cleaned combined CCM+KFP transcript benchmark
        - Score: `val MAE = {fmt(timeline.loc[5, "primary_metric_value"])}`
        - Main lesson: strongest transcript-level grouped-CV regression baseline before family aggregation.

        5. Cleaned combined numeric rerun
        - Score: `val MAE = {fmt(timeline.loc[6, "primary_metric_value"])}`
        - Main lesson: transcript-level numeric-only features underperformed on the combined data.

        6. Family aggregation probe
        - Score: `val MAE = {fmt(timeline.loc[7, "primary_metric_value"])}`
        - Main lesson: family-level aggregation plus hybrid features was the major step forward.

        7. Final targeted family sweep
        - Score: `val MAE = {fmt(timeline.loc[8, "primary_metric_value"])}`
        - Main lesson: this became the final grouped-CV regression headline for the thesis.

        8. Ordinal extension
        - Family quantile 3-bin: `QWK = {fmt(timeline.loc[9, "primary_metric_value"])}`
        - Transcript quantile 3-bin: `QWK = {fmt(timeline.loc[10, "primary_metric_value"])}`
        - Transcript fixed 3-bin: `QWK = {fmt(timeline.loc[11, "primary_metric_value"])}`
        - Main lesson: quantile binning boosted ordinal ranking metrics, while fixed bins remained more interpretable.

        ## 6. Final shortlist to present

        1. Main thesis regression headline
        - Model: `family_longformer_plus_numeric_proxy_meta + ElasticNet`
        - Score: `val MAE = {fmt(shortlist.loc["combined_family_targeted_final_sweep", "primary_metric_value"])}`
        - Level: family
        - Scope: final cleaned combined CCM+KFP grouped-CV thesis setting
        - Why this is the main best result: strongest saved grouped-CV regression row in the final thesis regime.

        2. Best family sensitivity (quantile bins)
        - Model: family quantile 3-bin with `family_longformer_plus_numeric_proxy_meta`
        - Score: `QWK = {fmt(shortlist.loc["family_quantile_3bin", "primary_metric_value"])}`
        - Balanced accuracy: `{fmt(shortlist.loc["family_quantile_3bin", "balanced_accuracy_mean"])}`
        - Macro F1: `{fmt(shortlist.loc["family_quantile_3bin", "macro_f1_mean"])}`
        - Why it matters: highest saved ordinal QWK among the shortlisted models.

        3. Best transcript sensitivity (quantile bins)
        - Model: transcript quantile 3-bin with `longformer_plus_numeric_proxy_meta`
        - Score: `QWK = {fmt(shortlist.loc["transcript_quantile_3bin", "primary_metric_value"])}`
        - Balanced accuracy: `{fmt(shortlist.loc["transcript_quantile_3bin", "balanced_accuracy_mean"])}`
        - Macro F1: `{fmt(shortlist.loc["transcript_quantile_3bin", "macro_f1_mean"])}`
        - Why it matters: strongest transcript-level ordinal score when the bins are rebalanced by quantiles.

        4. Main transcript ordinal (fixed bins)
        - Model: transcript fixed 3-bin with `longformer_frozen`
        - Score: `QWK = {fmt(shortlist.loc["transcript_fixed_3bin", "primary_metric_value"])}`
        - Balanced accuracy: `{fmt(shortlist.loc["transcript_fixed_3bin", "balanced_accuracy_mean"])}`
        - Macro F1: `{fmt(shortlist.loc["transcript_fixed_3bin", "macro_f1_mean"])}`
        - Why it matters: most defensible threshold-based categorical interpretation because the thresholds are fixed and stable.

        ## 7. Ordinal binning context

        Family quantile 3-bin:
        - Thresholds: {friendly_thresholds(family_quantile["global_thresholds"])}
        - Class balance: {friendly_class_counts(family_quantile["global_class_counts"])}
        - Interpretation: strong sensitivity setup because classes are balanced.

        Transcript quantile 3-bin:
        - Thresholds: {friendly_thresholds(transcript_quantile["global_thresholds"])}
        - Class balance: {friendly_class_counts(transcript_quantile["global_class_counts"])}
        - Interpretation: stronger transcript ranking than fixed bins, but still sensitivity-only because thresholds vary by fold.

        Transcript fixed 3-bin:
        - Thresholds: {friendly_thresholds(transcript_fixed["global_thresholds"])}
        - Class balance: {friendly_class_counts(transcript_fixed["global_class_counts"])}
        - Interpretation: lower QWK than transcript quantile, but more stable and easier to explain.

        ## 8. Regression vs ordinal comparison

        Family level:
        - Regression: `val MAE = {fmt(regression_vs_ordinal.loc["family", "regression_val_mae"])}`
        - Fixed-bin ordinal: `QWK = {fmt(regression_vs_ordinal.loc["family", "fixed_3bin_qwk"])}`
        - Quantile-bin ordinal: `QWK = {fmt(regression_vs_ordinal.loc["family", "quantile_3bin_qwk"])}`
        - Main message: family quantile ordinal works much better than family fixed-bin ordinal.

        Transcript level:
        - Regression: `val MAE = {fmt(regression_vs_ordinal.loc["transcript", "regression_val_mae"])}`
        - Fixed-bin ordinal: `QWK = {fmt(regression_vs_ordinal.loc["transcript", "fixed_3bin_qwk"])}`
        - Quantile-bin ordinal: `QWK = {fmt(regression_vs_ordinal.loc["transcript", "quantile_3bin_qwk"])}`
        - Main message: transcript quantile ordinal outperforms transcript fixed-bin ordinal.

        ## 9. Supervisor appendix context

        Best full-set benchmark:
        - Setup: `{short_representation(supervisor.loc[1, "representation"])}`
        - Score: `test MAE = {fmt(supervisor.loc[1, "primary_metric_value"])}`

        Best action-subset benchmark:
        - Setup: `{short_representation(supervisor.loc[2, "representation"])}`
        - Score: `test MAE = {fmt(supervisor.loc[2, "primary_metric_value"])}`

        Strongest attached-table classifier:
        - Setup: `{short_representation(supervisor.loc[3, "representation"])}`
        - Score: `test QWK = {fmt(supervisor.loc[3, "primary_metric_value"])}`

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
        """
    )


def build_claude_presentation_prompt() -> str:
    return dedent(
        f"""\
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
        """
    )


def build_supervisor_presentation_deck(
    shortlist_raw: pd.DataFrame,
    regression_vs_ordinal_raw: pd.DataFrame,
    supervisor_appendix_raw: pd.DataFrame,
    binning: pd.DataFrame,
) -> str:
    shortlist = shortlist_raw.set_index("slug")
    regression_vs_ordinal = regression_vs_ordinal_raw.set_index("evaluation_level")
    supervisor = supervisor_appendix_raw.set_index("appendix_order")

    family_quantile = binning[
        (binning["evaluation_level"] == "family") & (binning["label_scheme"] == "quantile_3bin")
    ].iloc[0]
    transcript_fixed = binning[
        (binning["evaluation_level"] == "transcript") & (binning["label_scheme"] == "fixed_3bin")
    ].iloc[0]

    return dedent(
        f"""\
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
        - {SAME_SCALE_NOTE}
        - {COMPARABILITY_NOTE}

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

        - Family quantile beats family fixed-bin (`{fmt(regression_vs_ordinal.loc["family", "quantile_3bin_qwk"])}` vs `{fmt(regression_vs_ordinal.loc["family", "fixed_3bin_qwk"])}`)
        - Transcript quantile beats transcript fixed-bin (`{fmt(regression_vs_ordinal.loc["transcript", "quantile_3bin_qwk"])}` vs `{fmt(regression_vs_ordinal.loc["transcript", "fixed_3bin_qwk"])}`)
        - Compare within task, not across MAE and QWK

        **Visual:** `top_results_table.csv` and `regression_vs_ordinal_table.csv`

        **Speaker notes:** State the main regression number clearly first. Then explain the two transcript rows very plainly: the quantile row is the best transcript sensitivity score when the classes are rebalanced, while the fixed-bin row is the main transcript ordinal result because its thresholds stay fixed and easy to explain. Quantile binning improves ordinal ranking, but the fixed-bin transcript model stays central for interpretation.

        ---

        ## Slide 7 - Family sensitivity

        **Takeaway:** The strongest saved ordinal sensitivity result appears at the family level once the classes are balanced.

        - Family quantile 3-bin with `family_longformer_plus_numeric_proxy_meta`
        - `QWK = {fmt(shortlist.loc["family_quantile_3bin", "primary_metric_value"])}`
        - Balanced accuracy `= {fmt(shortlist.loc["family_quantile_3bin", "balanced_accuracy_mean"])}`
        - Macro F1 `= {fmt(shortlist.loc["family_quantile_3bin", "macro_f1_mean"])}`
        - Thresholds near `{friendly_thresholds(family_quantile["global_thresholds"])}`
        - Class balance: `{friendly_class_counts(family_quantile["global_class_counts"])}`
        - Strong sensitivity evidence, not the main interpretability headline

        **Visual:** `cm_family_quantile.png`

        **Speaker notes:** Emphasize balance here. This result is strong because the quantile bins remove most of the class imbalance problem. Keep the caveat visible: the thresholds vary by fold, so this remains a sensitivity result rather than the main categorical interpretation.

        ---

        ## Slide 8 - Transcript sensitivity

        **Takeaway:** Transcript-level ordinal performance improves under quantile binning, which shows that class balance is a major constraint.

        - Transcript quantile 3-bin with `longformer_plus_numeric_proxy_meta`
        - `QWK = {fmt(shortlist.loc["transcript_quantile_3bin", "primary_metric_value"])}`
        - Balanced accuracy `= {fmt(shortlist.loc["transcript_quantile_3bin", "balanced_accuracy_mean"])}`
        - Macro F1 `= {fmt(shortlist.loc["transcript_quantile_3bin", "macro_f1_mean"])}`
        - Still sensitivity-only because thresholds vary by fold

        **Visual:** `cm_transcript_quantile.png`

        **Speaker notes:** This slide shows that transcript-level ordinal signal is not absent; it strengthens once the class-balance problem is reduced. The model is useful as robustness evidence, but the fold-varying thresholds keep it from becoming the main categorical story.

        ---

        ## Slide 9 - Main ordinal readout

        **Takeaway:** The fixed-bin transcript model is the main ordinal interpretation because the thresholds are stable and easy to defend.

        - Transcript fixed 3-bin with `longformer_frozen`
        - `QWK = {fmt(shortlist.loc["transcript_fixed_3bin", "primary_metric_value"])}`
        - Balanced accuracy `= {fmt(shortlist.loc["transcript_fixed_3bin", "balanced_accuracy_mean"])}`
        - Fixed thresholds `{friendly_thresholds(transcript_fixed["global_thresholds"])}`
        - Uneven class balance `{friendly_class_counts(transcript_fixed["global_class_counts"])}`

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
        """
    )


def build_supervisor_presentation_notes() -> str:
    return dedent(
        f"""\
        # Presentation Notes

        ## Slide 1 - Thesis overview

        Open with the high-level purpose. The thesis asks which transcript representation gives the strongest leakage-safe RIFL signal in the final cleaned combined CCM+KFP setting. Keep the opening simple and thesis-first.

        Transition: "To interpret the numbers correctly, I first need to explain the evaluation tracks and why they stay separate."

        ## Slide 2 - Question and rules

        Explain that there are two tracks in the project: the thesis-main grouped-CV track and the appendix benchmark track. Clarify the correction explicitly: {SAME_SCALE_NOTE} The construct is the same; the evaluation framework is what differs.

        State the real caveat clearly: {COMPARABILITY_NOTE}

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
        """
    )


def build_supervisor_presentation_html(
    shortlist_raw: pd.DataFrame,
    regression_vs_ordinal_raw: pd.DataFrame,
    supervisor_appendix_raw: pd.DataFrame,
    binning: pd.DataFrame,
) -> str:
    shortlist = shortlist_raw.set_index("slug")
    regression_vs_ordinal = regression_vs_ordinal_raw.set_index("evaluation_level")
    supervisor = supervisor_appendix_raw.set_index("appendix_order")
    family_quantile = binning[
        (binning["evaluation_level"] == "family") & (binning["label_scheme"] == "quantile_3bin")
    ].iloc[0]
    transcript_fixed = binning[
        (binning["evaluation_level"] == "transcript") & (binning["label_scheme"] == "fixed_3bin")
    ].iloc[0]

    return dedent(
        f"""\
        <!doctype html>
        <html lang="en">
        <head>
          <meta charset="utf-8">
          <meta name="viewport" content="width=device-width, initial-scale=1">
          <title>Thesis Presentation</title>
          <style>
            :root {{
              --bg: #f3efe6;
              --paper: #fffdf8;
              --paper-2: #f8f3ea;
              --ink: #17313a;
              --muted: #61757d;
              --line: #d7cbbd;
              --deep: #12343d;
              --deep-2: #1d4d59;
              --accent: #c77f4a;
              --accent-soft: #f5e3d4;
              --mint: #dcece6;
              --shadow: 0 24px 72px rgba(17, 42, 48, 0.14);
            }}
            * {{
              box-sizing: border-box;
            }}
            html {{
              scroll-behavior: smooth;
            }}
            body {{
              margin: 0;
              background:
                radial-gradient(circle at top left, rgba(199, 127, 74, 0.12), transparent 24rem),
                radial-gradient(circle at top right, rgba(29, 77, 89, 0.14), transparent 26rem),
                linear-gradient(180deg, #efe8dc 0%, var(--bg) 42%, #f6f2ea 100%);
              color: var(--ink);
              font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif;
            }}
            .rail {{
              position: fixed;
              top: 24px;
              left: 20px;
              width: 184px;
              padding: 18px 16px;
              border: 1px solid rgba(255, 255, 255, 0.45);
              border-radius: 24px;
              background: rgba(18, 52, 61, 0.88);
              box-shadow: 0 18px 48px rgba(12, 32, 38, 0.24);
              backdrop-filter: blur(12px);
              z-index: 10;
            }}
            .rail h1 {{
              margin: 0 0 10px;
              font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, serif;
              font-size: 1.05rem;
              line-height: 1.2;
              color: #f8f4ec;
            }}
            .rail p {{
              margin: 0 0 14px;
              font-size: 0.82rem;
              line-height: 1.4;
              color: rgba(248, 244, 236, 0.74);
            }}
            .rail nav {{
              display: grid;
              gap: 8px;
            }}
            .rail a {{
              display: grid;
              grid-template-columns: 26px 1fr;
              gap: 10px;
              align-items: start;
              padding: 9px 10px;
              border-radius: 14px;
              color: #f5eee5;
              text-decoration: none;
              transition: transform 180ms ease, background 180ms ease;
            }}
            .rail a:hover {{
              transform: translateX(4px);
              background: rgba(255, 255, 255, 0.09);
            }}
            .rail .index {{
              display: inline-flex;
              align-items: center;
              justify-content: center;
              width: 26px;
              height: 26px;
              border-radius: 999px;
              background: rgba(255, 255, 255, 0.12);
              font-size: 0.75rem;
              font-weight: 700;
            }}
            .rail .label {{
              font-size: 0.82rem;
              line-height: 1.25;
            }}
            .wrap {{
              margin-left: 228px;
              padding: 24px 28px 72px;
            }}
            .slide {{
              position: relative;
              min-height: calc(100vh - 48px);
              padding: 34px 38px 38px;
              margin: 0 0 28px;
              background:
                linear-gradient(180deg, rgba(255, 255, 255, 0.98), rgba(255, 252, 245, 0.97)),
                var(--paper);
              border: 1px solid rgba(112, 93, 74, 0.16);
              border-radius: 30px;
              box-shadow: var(--shadow);
              overflow: hidden;
              page-break-after: always;
              animation: rise 420ms ease both;
            }}
            .slide::before {{
              content: "";
              position: absolute;
              inset: 0 auto auto 0;
              width: 100%;
              height: 8px;
              background: linear-gradient(90deg, var(--deep), var(--accent));
              opacity: 0.95;
            }}
            .slide.cover {{
              background:
                radial-gradient(circle at top right, rgba(199, 127, 74, 0.18), transparent 24rem),
                linear-gradient(150deg, rgba(255, 255, 255, 0.06), transparent 45%),
                linear-gradient(180deg, var(--deep) 0%, #173f49 100%);
              color: #f8f4ec;
              border-color: rgba(255, 255, 255, 0.08);
            }}
            .slide.cover::before {{
              background: linear-gradient(90deg, rgba(255, 255, 255, 0.75), rgba(255, 221, 191, 0.8));
            }}
            .eyebrow {{
              margin-bottom: 12px;
              font-size: 0.78rem;
              font-weight: 700;
              letter-spacing: 0.16em;
              text-transform: uppercase;
              color: var(--muted);
            }}
            .cover .eyebrow {{
              color: rgba(248, 244, 236, 0.7);
            }}
            h1, h2 {{
              margin: 0;
              font-family: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, serif;
              line-height: 1.04;
              letter-spacing: -0.03em;
            }}
            h1 {{
              max-width: 11ch;
              font-size: clamp(3rem, 5vw, 4.8rem);
            }}
            h2 {{
              max-width: 13ch;
              font-size: clamp(2.2rem, 3.2vw, 3.3rem);
            }}
            .slide-head {{
              display: flex;
              gap: 16px;
              align-items: end;
              justify-content: space-between;
              margin-bottom: 18px;
            }}
            .pill {{
              flex: none;
              padding: 8px 12px;
              border-radius: 999px;
              background: var(--paper-2);
              color: var(--deep);
              font-size: 0.82rem;
              font-weight: 700;
              letter-spacing: 0.06em;
              text-transform: uppercase;
            }}
            .cover .pill {{
              background: rgba(255, 255, 255, 0.12);
              color: #fff8f0;
            }}
            .take {{
              max-width: 34ch;
              margin: 16px 0 24px;
              font-size: clamp(1.1rem, 2vw, 1.45rem);
              line-height: 1.36;
              color: #24434c;
              font-weight: 700;
            }}
            .cover .take {{
              color: rgba(248, 244, 236, 0.9);
            }}
            .lede {{
              max-width: 62ch;
              margin: 0 0 18px;
              font-size: 1rem;
              line-height: 1.62;
              color: var(--muted);
            }}
            .cover .lede {{
              color: rgba(248, 244, 236, 0.8);
            }}
            .hero-grid {{
              display: grid;
              grid-template-columns: minmax(0, 1.45fr) minmax(280px, 0.95fr);
              gap: 26px;
              align-items: end;
            }}
            .stats {{
              display: grid;
              grid-template-columns: repeat(2, minmax(0, 1fr));
              gap: 14px;
            }}
            .stat {{
              padding: 18px 18px 16px;
              border-radius: 22px;
              background: rgba(255, 255, 255, 0.1);
              border: 1px solid rgba(255, 255, 255, 0.14);
              backdrop-filter: blur(10px);
            }}
            .stat .value {{
              font-size: 2rem;
              font-weight: 800;
              line-height: 1;
            }}
            .stat .label {{
              margin-top: 8px;
              font-size: 0.92rem;
              line-height: 1.35;
              color: rgba(248, 244, 236, 0.78);
            }}
            .hero-note {{
              padding: 18px 20px;
              border-radius: 24px;
              background: rgba(0, 0, 0, 0.14);
              border: 1px solid rgba(255, 255, 255, 0.12);
              color: rgba(248, 244, 236, 0.82);
              line-height: 1.55;
            }}
            .grid {{
              display: grid;
              grid-template-columns: minmax(0, 1.08fr) minmax(300px, 0.92fr);
              gap: 24px;
              align-items: start;
            }}
            .cards {{
              display: grid;
              grid-template-columns: repeat(2, minmax(0, 1fr));
              gap: 14px;
            }}
            .card {{
              padding: 16px 18px;
              border-radius: 20px;
              background: linear-gradient(180deg, #fffdf9, #f8f2e9);
              border: 1px solid rgba(113, 92, 70, 0.16);
            }}
            .card h3 {{
              margin: 0 0 8px;
              font-size: 0.95rem;
              line-height: 1.35;
              color: var(--deep);
            }}
            .card p {{
              margin: 0;
              color: var(--muted);
              line-height: 1.5;
              font-size: 0.94rem;
            }}
            .metric-strip {{
              display: flex;
              flex-wrap: wrap;
              gap: 10px;
              margin: 18px 0 0;
            }}
            .metric {{
              padding: 10px 14px;
              border-radius: 999px;
              background: var(--mint);
              color: var(--deep);
              font-size: 0.86rem;
              font-weight: 700;
            }}
            .metric.alt {{
              background: var(--accent-soft);
            }}
            .note-box {{
              padding: 18px 20px;
              border-radius: 22px;
              background: linear-gradient(180deg, #f8f4ea, #f1e8db);
              border: 1px solid rgba(122, 96, 71, 0.14);
              line-height: 1.58;
              color: var(--muted);
            }}
            .callout {{
              padding: 16px 18px;
              border-radius: 20px;
              background: var(--mint);
              border: 1px solid rgba(91, 128, 114, 0.16);
              color: #29464f;
              line-height: 1.55;
            }}
            .callout.warn {{
              background: #f8ebdf;
              border-color: rgba(199, 127, 74, 0.18);
              color: #694124;
            }}
            .compact-list {{
              display: grid;
              gap: 10px;
            }}
            .compact-item {{
              padding: 12px 14px;
              border-radius: 16px;
              background: rgba(18, 52, 61, 0.05);
              line-height: 1.45;
            }}
            ul {{
              margin: 0;
              padding-left: 20px;
              line-height: 1.55;
            }}
            li {{
              margin: 0 0 8px;
            }}
            table {{
              width: 100%;
              border-collapse: collapse;
              font-size: 0.95rem;
              background: rgba(255, 255, 255, 0.66);
              border-radius: 18px;
              overflow: hidden;
            }}
            th, td {{
              padding: 12px 10px;
              text-align: left;
              vertical-align: top;
              border-bottom: 1px solid rgba(120, 97, 75, 0.14);
            }}
            th {{
              color: var(--deep);
              font-size: 0.8rem;
              font-weight: 800;
              letter-spacing: 0.08em;
              text-transform: uppercase;
              background: rgba(18, 52, 61, 0.05);
            }}
            tr:last-child td {{
              border-bottom: none;
            }}
            figure {{
              margin: 0;
            }}
            .figure-card {{
              padding: 16px;
              border-radius: 24px;
              background: linear-gradient(180deg, #fffdf9, #f8f2e9);
              border: 1px solid rgba(113, 92, 70, 0.16);
              transition: transform 180ms ease, box-shadow 180ms ease;
            }}
            .figure-card:hover {{
              transform: translateY(-3px);
              box-shadow: 0 18px 40px rgba(17, 42, 48, 0.12);
            }}
            .pipeline-figure {{
              margin-top: 6px;
            }}
            .pipeline-figure img {{
              width: 100%;
              max-height: 700px;
              object-fit: contain;
            }}
            .pipeline-figure figcaption {{
              max-width: none;
              margin-top: 14px;
            }}
            img {{
              display: block;
              width: 100%;
              border-radius: 18px;
              border: 1px solid rgba(112, 93, 74, 0.14);
              background: white;
            }}
            figcaption {{
              margin-top: 12px;
              font-size: 0.88rem;
              line-height: 1.5;
              color: var(--muted);
            }}
            .matrix-points {{
              display: grid;
              gap: 12px;
            }}
            .matrix-point {{
              padding: 14px 16px;
              border-radius: 18px;
              background: rgba(18, 52, 61, 0.05);
              border: 1px solid rgba(18, 52, 61, 0.08);
            }}
            .matrix-point strong {{
              color: var(--deep);
            }}
            .footer-tag {{
              margin-top: 18px;
              font-size: 0.82rem;
              letter-spacing: 0.08em;
              text-transform: uppercase;
              color: var(--muted);
            }}
            .appendix {{
              background:
                radial-gradient(circle at top right, rgba(199, 127, 74, 0.1), transparent 22rem),
                linear-gradient(180deg, #fffaf4, #f8f1e5);
            }}
            .appendix::before {{
              background: linear-gradient(90deg, var(--accent), #e2b487);
            }}
            @keyframes rise {{
              from {{
                opacity: 0;
                transform: translateY(16px);
              }}
              to {{
                opacity: 1;
                transform: translateY(0);
              }}
            }}
            @media (max-width: 1100px) {{
              .rail {{
                position: static;
                width: auto;
                margin: 18px 18px 0;
              }}
              .wrap {{
                margin-left: 0;
                padding-top: 18px;
              }}
            }}
            @media (max-width: 860px) {{
              .slide,
              .slide.cover {{
                min-height: auto;
              }}
              .hero-grid,
              .grid,
              .cards {{
                grid-template-columns: 1fr;
              }}
              .slide-head {{
                flex-direction: column;
                align-items: start;
              }}
              h1 {{
                max-width: none;
              }}
            }}
            @media print {{
              body {{
                background: white;
              }}
              .rail {{
                display: none;
              }}
              .wrap {{
                margin: 0;
                padding: 0;
              }}
              .slide {{
                min-height: 95vh;
                margin: 0;
                border-radius: 0;
                box-shadow: none;
                border: none;
                page-break-after: always;
              }}
            }}
          </style>
        </head>
        <body>
          <aside class="rail">
            <h1>Thesis deck</h1>
            <p>Main thesis readout with a short appendix benchmark.</p>
            <nav>
              <a href="#s1"><span class="index">1</span><span class="label">Thesis overview</span></a>
              <a href="#s2"><span class="index">2</span><span class="label">Question and rules</span></a>
              <a href="#s3"><span class="index">3</span><span class="label">Data and leakage</span></a>
              <a href="#s4"><span class="index">4</span><span class="label">Method arc</span></a>
              <a href="#s5"><span class="index">5</span><span class="label">Pipeline</span></a>
              <a href="#s6"><span class="index">6</span><span class="label">Results snapshot</span></a>
              <a href="#s7"><span class="index">7</span><span class="label">Family sensitivity</span></a>
              <a href="#s8"><span class="index">8</span><span class="label">Transcript sensitivity</span></a>
              <a href="#s9"><span class="index">9</span><span class="label">Main ordinal readout</span></a>
              <a href="#s10"><span class="index">10</span><span class="label">Bottom line</span></a>
              <a href="#s11"><span class="index">11</span><span class="label">Appendix benchmark</span></a>
            </nav>
          </aside>

          <main class="wrap">
            <section class="slide cover" id="s1">
              <div class="eyebrow">Slide 1 · Thesis overview</div>
              <div class="hero-grid">
                <div>
                  <h1>Predicting RIFL from parent-child transcripts</h1>
                  <div class="take">The thesis asks which representation and modeling level produce the strongest leakage-safe signal in the final combined dataset.</div>
                  <p class="lede">This presentation stays thesis-first: the main story is grouped family cross-validation on the cleaned combined CCM+KFP package, and the ordinal matrices are used to explain what the best saved models are actually getting right and wrong.</p>
                  <div class="metric-strip">
                    <div class="metric">Main regression: 0.4151 val MAE</div>
                    <div class="metric alt">Main ordinal: 0.3180 QWK</div>
                    <div class="metric">528 transcripts</div>
                    <div class="metric alt">314 families</div>
                  </div>
                </div>
                <div class="hero-note">
                  <strong>Core framing</strong><br>
                  We are not comparing arbitrary models in the abstract. We are asking which setup gives the most defensible RIFL prediction signal once family leakage, mixed transcript sources, and threshold interpretation are handled explicitly.
                </div>
              </div>
            </section>

            <section class="slide" id="s2">
              <div class="eyebrow">Slide 2 · Question and rules</div>
              <div class="slide-head">
                <div>
                  <h2>Same scale, different evaluation track</h2>
                  <div class="take">The thesis track and the appendix benchmark use the same underlying RIFL summary scale, but they should still be read as separate benchmarks.</div>
                </div>
                <div class="pill">Read before comparing</div>
              </div>
              <div class="grid">
                <div>
                  <div class="compact-list">
                    <div class="compact-item"><strong>Thesis track:</strong> `RIFL_Total`, grouped CV by family, main regression metric is validation MAE.</div>
                    <div class="compact-item"><strong>Ordinal thesis track:</strong> same grouped-CV package, reframed as low/medium/high and scored with QWK.</div>
                    <div class="compact-item"><strong>Supervisor appendix:</strong> `RIFL_avg`, fixed `317/74/71` split, retained as context only.</div>
                  </div>
                </div>
                <div class="cards">
                  <div class="card">
                    <h3>Scale clarification</h3>
                    <p>{SAME_SCALE_NOTE}</p>
                  </div>
                  <div class="card">
                    <h3>Why the appendix stays separate</h3>
                    <p>{COMPARABILITY_NOTE}</p>
                  </div>
                </div>
              </div>
            </section>

            <section class="slide" id="s3">
              <div class="eyebrow">Slide 3 · Data and leakage</div>
              <div class="slide-head">
                <div>
                  <h2>Grouped family CV was a requirement</h2>
                  <div class="take">The main data constraint is repeated family structure inside a small, heterogeneous transcript collection.</div>
                </div>
                <div class="pill">Methodological constraint</div>
              </div>
              <div class="grid">
                <div class="cards">
                  <div class="card">
                    <h3>Dataset scope</h3>
                    <p>The final thesis package contains <strong>528 transcripts across 314 families</strong> after cleaning, alignment, and usable-row filtering.</p>
                  </div>
                  <div class="card">
                    <h3>Leakage risk</h3>
                    <p>Multiple transcripts can belong to the same family, so random splits would leak family-specific information into validation folds.</p>
                  </div>
                  <div class="card">
                    <h3>Source heterogeneity</h3>
                    <p>The story combines CCM and KFP rather than relying only on legacy book-only CCM data.</p>
                  </div>
                  <div class="card">
                    <h3>Score nuance</h3>
                    <p>Some CCM Block rows use rounded summary scores, which reinforces the need for careful interpretation and conservative evaluation.</p>
                  </div>
                </div>
                <div class="note-box">
                  <strong>Practical conclusion</strong><br>
                  The grouped family CV harness is part of the thesis contribution. It is not just a convenience choice around model training; it is the mechanism that keeps the main leaderboard leakage-safe and defensible.
                </div>
              </div>
            </section>

            <section class="slide" id="s4">
              <div class="eyebrow">Slide 4 · Method arc</div>
              <div class="slide-head">
                <div>
                  <h2>The gains came from family-aware hybrid modeling</h2>
                </div>
                <div class="pill">Milestones + contrast</div>
              </div>
              <div class="grid">
                <div>
                  <table>
                    <tr><th>Stage</th><th>Score (MAE)</th><th>Why it matters</th></tr>
                    <tr><td>Combined numeric rerun</td><td>0.5280</td><td>Numeric-only transcript features remained clearly weaker on the combined data.</td></tr>
                    <tr><td>Targeted transcript rerun</td><td>0.4797</td><td>Even the screened transcript rerun stayed below the original transcript benchmark.</td></tr>
                    <tr><td>Combined transcript benchmark</td><td>0.4626</td><td>Best transcript regression baseline in the final grouped-CV package.</td></tr>
                    <tr><td>Family aggregation probe</td><td>0.4265</td><td>First clear lift from leaving transcript-level prediction.</td></tr>
                    <tr><td>Final targeted family sweep</td><td>0.4151</td><td>Best saved grouped-CV regression headline.</td></tr>
                    <tr><td>Legacy numeric baseline</td><td>0.3475</td><td>Early book-only CCM reference, not the final thesis regime.</td></tr>
                  </table>
                </div>
                <div class="cards">
                  <div class="card">
                    <h3>What did not win</h3>
                    <p>Frozen encoders by themselves were not enough, and transcript-only numeric reruns stayed weak on the cleaned combined data.</p>
                  </div>
                  <div class="card">
                    <h3>What helped</h3>
                    <p>Family aggregation plus longformer + numeric/proxy/meta hybrid features produced the main thesis gain.</p>
                  </div>
                </div>
              </div>
            </section>

            <section class="slide" id="s5">
              <div class="eyebrow">Slide 5 · Pipeline</div>
              <div class="slide-head">
                <div>
                  <h2>The architecture includes the evaluation harness</h2>
                  <div class="take">Inputs, feature routes, and grouped evaluation are all part of the final system story.</div>
                </div>
                <div class="pill">System view</div>
              </div>
              <figure class="figure-card pipeline-figure">
                <img src="architecture_pipeline.svg" alt="Architecture pipeline">
                <figcaption>Left-to-right view of data sources, cleaning and alignment, feature construction, grouped family cross-validation, and the final result outputs used in the deck.</figcaption>
              </figure>
            </section>

            <section class="slide" id="s6">
              <div class="eyebrow">Slide 6 · Results snapshot</div>
              <div class="slide-head">
                <div>
                  <h2>One regression headline, three ordinal readouts</h2>
                  <div class="take">The family hybrid regression model is the main thesis result, and the ordinal rows show what the signal looks like under categorical framing.</div>
                </div>
              </div>
              <div class="grid">
                <div>
                  <table>
                    <tr><th>Role</th><th>Task</th><th>Level</th><th>Score</th></tr>
                    <tr><td>Main headline</td><td>Regression</td><td>Family</td><td>0.4151 val MAE</td></tr>
                    <tr><td>Best family sensitivity (quantile bins)</td><td>Quantile 3-bin</td><td>Family</td><td>0.4189 QWK</td></tr>
                    <tr><td>Best transcript sensitivity (quantile bins)</td><td>Quantile 3-bin</td><td>Transcript</td><td>0.4108 QWK</td></tr>
                    <tr><td>Main transcript ordinal (fixed bins)</td><td>Fixed 3-bin</td><td>Transcript</td><td>0.3180 QWK</td></tr>
                  </table>
                </div>
                <div class="cards">
                  <div class="card">
                    <h3>Family quantile vs fixed-bin</h3>
                    <p><strong>{fmt(regression_vs_ordinal.loc["family", "quantile_3bin_qwk"])}</strong> versus <strong>{fmt(regression_vs_ordinal.loc["family", "fixed_3bin_qwk"])}</strong> QWK shows how much balanced classes help ordinal ranking.</p>
                  </div>
                  <div class="card">
                    <h3>Transcript quantile vs fixed-bin</h3>
                    <p><strong>{fmt(regression_vs_ordinal.loc["transcript", "quantile_3bin_qwk"])}</strong> versus <strong>{fmt(regression_vs_ordinal.loc["transcript", "fixed_3bin_qwk"])}</strong> QWK shows the same class-balance pattern at transcript level.</p>
                  </div>
                  <div class="card">
                    <h3>Main interpretation rule</h3>
                    <p>Compare MAE only against MAE rows and QWK only against QWK rows. The models are solving related but distinct tasks.</p>
                  </div>
                  <div class="card">
                    <h3>Why there are two transcript rows</h3>
                    <p>The quantile row is the best transcript sensitivity score when the classes are rebalanced. The fixed-bin row is the main transcript ordinal result because its thresholds stay fixed and easier to defend.</p>
                  </div>
                </div>
              </div>
            </section>

            <section class="slide" id="s7">
              <div class="eyebrow">Slide 7 · Family sensitivity</div>
              <div class="slide-head">
                <div>
                  <h2>Balanced classes unlock the strongest ordinal sensitivity result</h2>
                  <div class="take">The family quantile-bin matrix is the strongest saved ordinal run because the ranking problem becomes nearly balanced.</div>
                </div>
                <div class="pill">Sensitivity evidence</div>
              </div>
              <div class="grid">
                <figure class="figure-card">
                  <img src="cm_family_quantile.png" alt="Family quantile confusion matrix">
                  <figcaption>Family-level quantile binning produces almost perfectly balanced classes, which reduces majority-class distortion and improves overall ordinal agreement.</figcaption>
                </figure>
                <div class="matrix-points">
                  <div class="matrix-point"><strong>Model:</strong> `family_longformer_plus_numeric_proxy_meta` on family quantile 3-bin labels.</div>
                  <div class="matrix-point"><strong>QWK:</strong> {fmt(shortlist.loc["family_quantile_3bin", "primary_metric_value"])}.</div>
                  <div class="matrix-point"><strong>Balanced accuracy:</strong> {fmt(shortlist.loc["family_quantile_3bin", "balanced_accuracy_mean"])}.</div>
                  <div class="matrix-point"><strong>Macro F1:</strong> {fmt(shortlist.loc["family_quantile_3bin", "macro_f1_mean"])}.</div>
                  <div class="matrix-point"><strong>Thresholds:</strong> {friendly_thresholds(family_quantile["global_thresholds"])}.</div>
                  <div class="matrix-point"><strong>Class balance:</strong> {friendly_class_counts(family_quantile["global_class_counts"])}.</div>
                  <div class="matrix-point"><strong>Why not main ordinal?</strong> Thresholds vary by fold, so it is best presented as sensitivity support rather than the main threshold-based thesis readout.</div>
                </div>
              </div>
            </section>

            <section class="slide" id="s8">
              <div class="eyebrow">Slide 8 · Transcript sensitivity</div>
              <div class="slide-head">
                <div>
                  <h2>Transcript ordinal signal strengthens when class balance improves</h2>
                  <div class="take">The transcript quantile-bin result shows that imbalance, not only model capacity, is a major limiter in the categorical task.</div>
                </div>
                <div class="pill">Transcript quantile sensitivity</div>
              </div>
              <div class="grid">
                <figure class="figure-card">
                  <img src="cm_transcript_quantile.png" alt="Transcript quantile confusion matrix">
                  <figcaption>The transcript-level quantile matrix is useful because it shows the text signal is present and becomes much clearer once the low, medium, and high classes are better balanced.</figcaption>
                </figure>
                <div class="matrix-points">
                  <div class="matrix-point"><strong>Model:</strong> `longformer_plus_numeric_proxy_meta` on transcript quantile 3-bin labels.</div>
                  <div class="matrix-point"><strong>QWK:</strong> {fmt(shortlist.loc["transcript_quantile_3bin", "primary_metric_value"])}.</div>
                  <div class="matrix-point"><strong>Balanced accuracy:</strong> {fmt(shortlist.loc["transcript_quantile_3bin", "balanced_accuracy_mean"])}.</div>
                  <div class="matrix-point"><strong>Macro F1:</strong> {fmt(shortlist.loc["transcript_quantile_3bin", "macro_f1_mean"])}.</div>
                  <div class="matrix-point"><strong>Role in the deck:</strong> Strong transcript-level robustness evidence, but still sensitivity-only because thresholds vary by fold.</div>
                </div>
              </div>
            </section>

            <section class="slide" id="s9">
              <div class="eyebrow">Slide 9 · Main ordinal readout</div>
              <div class="slide-head">
                <div>
                  <h2>Fixed thresholds make this the main categorical interpretation</h2>
                  <div class="take">The transcript fixed-bin model is easier to defend because the cut points are stable and directly explainable.</div>
                </div>
                <div class="pill">Main ordinal story</div>
              </div>
              <div class="grid">
                <figure class="figure-card">
                  <img src="cm_transcript_fixed.png" alt="Transcript fixed confusion matrix">
                  <figcaption>The fixed-bin matrix shows the cost of stability: the low class is much smaller, so performance drops relative to the quantile runs even though the thresholds are cleaner to explain.</figcaption>
                </figure>
                <div class="matrix-points">
                  <div class="matrix-point"><strong>Model:</strong> `longformer_frozen` on transcript fixed 3-bin labels.</div>
                  <div class="matrix-point"><strong>QWK:</strong> {fmt(shortlist.loc["transcript_fixed_3bin", "primary_metric_value"])}.</div>
                  <div class="matrix-point"><strong>Balanced accuracy:</strong> {fmt(shortlist.loc["transcript_fixed_3bin", "balanced_accuracy_mean"])}.</div>
                  <div class="matrix-point"><strong>Macro F1:</strong> {fmt(shortlist.loc["transcript_fixed_3bin", "macro_f1_mean"])}.</div>
                  <div class="matrix-point"><strong>Stable thresholds:</strong> {friendly_thresholds(transcript_fixed["global_thresholds"])} with class balance {friendly_class_counts(transcript_fixed["global_class_counts"])}.</div>
                </div>
              </div>
            </section>

            <section class="slide" id="s10">
              <div class="eyebrow">Slide 10 · Bottom line</div>
              <div class="slide-head">
                <div>
                  <h2>Main Takeaways</h2>
                  <div class="take">Family-aware hybrid modeling helped most, and the fixed-bin transcript model provides the clearest ordinal interpretation.</div>
                </div>
                <div class="pill">Recommendation</div>
              </div>
              <div class="grid">
                <div class="cards">
                  <div class="card">
                    <h3>Main thesis headline</h3>
                    <p><strong>0.4151 val MAE</strong> from the family hybrid regression model is the clearest final result to lead with.</p>
                  </div>
                  <div class="card">
                    <h3>Main ordinal interpretation</h3>
                    <p><strong>0.3180 QWK</strong> from the transcript fixed-bin model is the most stable threshold-based readout.</p>
                  </div>
                  <div class="card">
                    <h3>What improved scores</h3>
                    <p>Family aggregation and hybrid longformer + numeric/proxy/meta features drove the main combined-data gains.</p>
                  </div>
                  <div class="card">
                    <h3>Best next step</h3>
                    <p>Collect more low-RIFL examples and test family-aware sequence models that can use transcript context without leakage.</p>
                  </div>
                </div>
                <div class="note-box">
                  <strong>Closing statement</strong><br>
                  The project did not simply find a model with a slightly better score. It clarified which evaluation setup is defensible, which feature combinations matter, and how the ordinal task changes once threshold stability and class balance are made explicit.
                </div>
              </div>
            </section>

            <section class="slide appendix" id="s11">
              <div class="eyebrow">Slide 11 · Appendix benchmark</div>
              <div class="slide-head">
                <div>
                  <h2>Useful context, not a replacement leaderboard</h2>
                  <div class="take">The appendix uses the same underlying RIFL summary scale, but it remains separate because it was built under a different benchmark design.</div>
                </div>
                <div class="pill">Appendix only</div>
              </div>
              <div class="grid">
                <div>
                  <table>
                    <tr><th>Item</th><th>Setup</th><th>Task</th><th>Score</th></tr>
                    <tr><td>Full-set benchmark</td><td>{short_representation(supervisor.loc[1, "representation"])}</td><td>Regression</td><td>{fmt(supervisor.loc[1, "primary_metric_value"])} test MAE</td></tr>
                    <tr><td>Action-subset benchmark</td><td>{short_representation(supervisor.loc[2, "representation"])}</td><td>Regression</td><td>{fmt(supervisor.loc[2, "primary_metric_value"])} test MAE</td></tr>
                    <tr><td>Attached-table classifier</td><td>{short_representation(supervisor.loc[3, "representation"])}</td><td>Classification</td><td>{fmt(supervisor.loc[3, "primary_metric_value"])} test QWK</td></tr>
                  </table>
                </div>
                <div class="cards">
                  <div class="card">
                    <h3>What stayed the same</h3>
                    <p>{SAME_SCALE_NOTE}</p>
                  </div>
                  <div class="card">
                    <h3>Why it is still separate</h3>
                    <p>{COMPARABILITY_NOTE}</p>
                  </div>
                </div>
              </div>
              <div class="footer-tag">Appendix context only · not part of the grouped-CV thesis leaderboard</div>
            </section>
          </main>
        </body>
        </html>
        """
    )


def write_csv(df: pd.DataFrame, name: str) -> None:
    df.to_csv(TARGET_DIR / name, index=False)


def copy_confusion_heatmaps() -> None:
    for source_name, target_name in CONFUSION_SOURCES.items():
        shutil.copy2(SOURCE_DIR / source_name, TARGET_DIR / target_name)


def main() -> None:
    shortlist = pd.read_csv(SHORTLIST_PATH)
    timeline = pd.read_csv(TIMELINE_PATH)
    regression_vs_ordinal = pd.read_csv(REGRESSION_VS_ORDINAL_PATH)
    supervisor_appendix = pd.read_csv(SUPERVISOR_APPENDIX_PATH)
    binning = pd.read_csv(BINNING_PATH)
    row_norms = {slug: pd.read_csv(path) for slug, path in ROW_NORM_PATHS.items()}

    methods_timeline = build_methods_timeline(timeline)
    top_results = build_top_results(shortlist)
    regression_vs_ordinal_table = build_regression_vs_ordinal(regression_vs_ordinal)
    supervisor_appendix_table = build_supervisor_appendix(supervisor_appendix)

    ensure_clean_target()

    write_csv(methods_timeline, "methods_timeline_table.csv")
    write_csv(top_results, "top_results_table.csv")
    write_csv(regression_vs_ordinal_table, "regression_vs_ordinal_table.csv")
    write_csv(supervisor_appendix_table, "supervisor_appendix_table.csv")

    (TARGET_DIR / "architecture_pipeline.svg").write_text(build_architecture_svg(), encoding="utf-8")
    (TARGET_DIR / "presentation_outline.md").write_text(
        build_outline(
            top_results=top_results,
            methods_timeline=methods_timeline,
            regression_vs_ordinal=regression_vs_ordinal_table,
            supervisor_appendix=supervisor_appendix_table,
            binning=binning,
        ),
        encoding="utf-8",
    )
    (TARGET_DIR / "md_general.md").write_text(
        build_md_general(
            shortlist_raw=shortlist,
            timeline_raw=timeline,
            regression_vs_ordinal_raw=regression_vs_ordinal,
            supervisor_appendix_raw=supervisor_appendix,
            binning=binning,
            row_norms=row_norms,
        ),
        encoding="utf-8",
    )
    (TARGET_DIR / "md_script.md").write_text(
        build_md_script(
            shortlist_raw=shortlist,
            binning=binning,
            row_norms=row_norms,
        ),
        encoding="utf-8",
    )
    (TARGET_DIR / "md_context.md").write_text(
        build_md_context(
            shortlist_raw=shortlist,
            timeline_raw=timeline,
            regression_vs_ordinal_raw=regression_vs_ordinal,
            supervisor_appendix_raw=supervisor_appendix,
            binning=binning,
        ),
        encoding="utf-8",
    )
    (TARGET_DIR / "claude_presentation_prompt.md").write_text(
        build_claude_presentation_prompt(),
        encoding="utf-8",
    )
    (TARGET_DIR / "supervisor_presentation_deck.md").write_text(
        build_supervisor_presentation_deck(
            shortlist_raw=shortlist,
            regression_vs_ordinal_raw=regression_vs_ordinal,
            supervisor_appendix_raw=supervisor_appendix,
            binning=binning,
        ),
        encoding="utf-8",
    )
    (TARGET_DIR / "supervisor_presentation_notes.md").write_text(
        build_supervisor_presentation_notes(),
        encoding="utf-8",
    )
    (TARGET_DIR / "supervisor_presentation.html").write_text(
        build_supervisor_presentation_html(
            shortlist_raw=shortlist,
            regression_vs_ordinal_raw=regression_vs_ordinal,
            supervisor_appendix_raw=supervisor_appendix,
            binning=binning,
        ),
        encoding="utf-8",
    )
    copy_confusion_heatmaps()

    expected_files = {
        "architecture_pipeline.svg",
        "claude_presentation_prompt.md",
        "cm_family_quantile.png",
        "cm_transcript_fixed.png",
        "cm_transcript_quantile.png",
        "md_context.md",
        "md_general.md",
        "md_script.md",
        "methods_timeline_table.csv",
        "presentation_outline.md",
        "regression_vs_ordinal_table.csv",
        "supervisor_appendix_table.csv",
        "supervisor_presentation.html",
        "supervisor_presentation_deck.md",
        "supervisor_presentation_notes.md",
        "top_results_table.csv",
    }
    actual_files = {path.name for path in TARGET_DIR.iterdir() if path.is_file()}
    if actual_files != expected_files:
        missing = sorted(expected_files - actual_files)
        extra = sorted(actual_files - expected_files)
        raise RuntimeError(f"Unexpected presentation folder contents. Missing={missing}, extra={extra}")

    for csv_name in [
        "methods_timeline_table.csv",
        "top_results_table.csv",
        "regression_vs_ordinal_table.csv",
        "supervisor_appendix_table.csv",
    ]:
        table = pd.read_csv(TARGET_DIR / csv_name)
        if table.shape[1] > 7:
            raise RuntimeError(f"{csv_name} has too many columns for presentation use: {table.shape[1]}")

    print("Created presentation-final pack:")
    for path in sorted(TARGET_DIR.iterdir()):
        print(f"- {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
