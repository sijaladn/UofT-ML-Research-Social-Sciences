#!/usr/bin/env python3
"""Build a thesis-first supervisor call pack from saved result artifacts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any
from textwrap import fill

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
SUPERVISOR_CALL_PACK_DIR = OUTPUTS / "supervisor_call_pack"

MASTER_PATH = OUTPUTS / "thesis_results_master.csv"
FINAL_CATALOG_PATH = OUTPUTS / "final_results_catalog_with_explanations.csv"
REGRESSION_ORDINAL_COMPARISON_PATH = OUTPUTS / "thesis_ccm_kfp_regression_vs_ordinal.csv"
ORDINAL_DIR = OUTPUTS / "ccm_kfp_ordinal"
SUPERVISOR_BENCHMARK_DIR = OUTPUTS / "supervisor_split_benchmark"

BENCHMARK_RESULTS_PATH = SUPERVISOR_BENCHMARK_DIR / "benchmark_results.csv"
ATTACHED_RESULTS_PATH = SUPERVISOR_BENCHMARK_DIR / "attached_table_reproduction_results.csv"
BINNING_NOTE_CSV_PATH = ORDINAL_DIR / "binning_thresholds_and_class_balance.csv"

LABEL_ORDER = ["low", "medium", "high"]
LABEL_INDEX = [0, 1, 2]

SHORTLIST_SPECS = [
    {
        "shortlist_order": 1,
        "slug": "combined_family_targeted_final_sweep",
        "package_role": "regression_headline",
        "story_status": "main",
        "story_note": "Current grouped-CV regression headline for the cleaned combined CCM+KFP dataset.",
        "primary_bucket": "my_data_ccm_and_kfp",
        "secondary_bucket": "combined_family_targeted_final_sweep",
        "analysis_family": "regression",
        "evaluation_level": "family",
        "representation": "family_longformer_plus_numeric_proxy_meta",
        "model_name": "ElasticNet",
    },
    {
        "shortlist_order": 2,
        "slug": "family_quantile_3bin",
        "package_role": "ordinal_matrix",
        "story_status": "sensitivity",
        "story_note": "Best saved ordinal QWK result; quantile-bin sensitivity run.",
        "primary_bucket": "my_data_ccm_and_kfp",
        "secondary_bucket": "combined_ordinal_quantile_3bin",
        "analysis_family": "ordinal_classification",
        "evaluation_level": "family",
        "representation": "family_longformer_plus_numeric_proxy_meta",
    },
    {
        "shortlist_order": 3,
        "slug": "transcript_quantile_3bin",
        "package_role": "ordinal_matrix",
        "story_status": "sensitivity",
        "story_note": "Second-best saved ordinal QWK result; transcript-level quantile-bin sensitivity run.",
        "primary_bucket": "my_data_ccm_and_kfp",
        "secondary_bucket": "combined_ordinal_quantile_3bin",
        "analysis_family": "ordinal_classification",
        "evaluation_level": "transcript",
        "representation": "longformer_plus_numeric_proxy_meta",
    },
    {
        "shortlist_order": 4,
        "slug": "transcript_fixed_3bin",
        "package_role": "ordinal_matrix",
        "story_status": "main",
        "story_note": "Main thesis fixed-bin ordinal result for the combined CCM+KFP dataset.",
        "primary_bucket": "my_data_ccm_and_kfp",
        "secondary_bucket": "combined_ordinal_fixed_3bin",
        "analysis_family": "ordinal_classification",
        "evaluation_level": "transcript",
        "representation": "longformer_frozen",
    },
]

TIMELINE_SPECS = [
    {
        "timeline_order": 1,
        "phase_group": "Legacy numeric baseline",
        "entry_label": "Legacy optimized CCM book-only numeric baseline",
        "source": "catalog",
        "filters": {
            "experiment_bundle": "legacy_optimized_book_family",
            "target": "RIFL_Total",
            "rank": 1,
            "candidate_name": "elasticnet_num",
        },
        "primary_metric_name": "val_mae_mean",
        "primary_metric_source": "val_mae_mean",
        "why_kind": "catalog_explanation",
    },
    {
        "timeline_order": 2,
        "phase_group": "Frozen encoder comparison",
        "entry_label": "Frozen encoder comparison winner",
        "source": "catalog",
        "filters": {
            "experiment_bundle": "legacy_frozen_encoder_book_family",
            "target": "RIFL_Total",
            "rank": 1,
            "candidate_name": "numeric_engineered",
        },
        "primary_metric_name": "val_mae_mean",
        "primary_metric_source": "val_mae_mean",
        "why_kind": "catalog_explanation",
    },
    {
        "timeline_order": 3,
        "phase_group": "Frozen encoder comparison",
        "entry_label": "Frozen encoder comparison best pure embedding",
        "source": "catalog_best",
        "filters": {
            "experiment_bundle": "legacy_frozen_encoder_book_family",
            "target": "RIFL_Total",
            "feature_family": "embedding",
        },
        "sort_by": ["val_mae_mean", "rank"],
        "ascending": [True, True],
        "primary_metric_name": "val_mae_mean",
        "primary_metric_source": "val_mae_mean",
        "why_text": "Best pure frozen-embedding row from the initial legacy feature comparison.",
    },
    {
        "timeline_order": 4,
        "phase_group": "RIFL item proxy",
        "entry_label": "RIFL item proxy winner",
        "source": "catalog",
        "filters": {
            "experiment_bundle": "legacy_rifl_item_proxy_book_family",
            "target": "RIFL_Total",
            "rank": 1,
        },
        "primary_metric_name": "val_mae_mean",
        "primary_metric_source": "val_mae_mean",
        "why_kind": "catalog_explanation",
    },
    {
        "timeline_order": 5,
        "phase_group": "Combined raw transcript slices",
        "entry_label": "Combined dyad-corrected raw transcript benchmark",
        "source": "master",
        "filters": {
            "primary_bucket": "my_data_ccm_and_kfp",
            "secondary_bucket": "raw_transcript_slices",
            "analysis_family": "regression",
            "evaluation_level": "transcript",
            "representation": "longformer_frozen",
        },
        "primary_metric_name": "val_mae_mean",
        "primary_metric_source": "primary_metric_value",
        "why_text": "Strongest saved transcript-level grouped-CV regression result before family aggregation became the main story.",
    },
    {
        "timeline_order": 6,
        "phase_group": "Combined numeric rerun",
        "entry_label": "Combined numeric rerun",
        "source": "master",
        "filters": {
            "primary_bucket": "my_data_ccm_and_kfp",
            "secondary_bucket": "combined_numeric_rerun",
            "analysis_family": "regression",
            "evaluation_level": "transcript",
            "representation": "numeric_engineered",
            "model_name": "elasticnet_num",
        },
        "primary_metric_name": "val_mae_mean",
        "primary_metric_source": "primary_metric_value",
        "why_text": "Numeric rerun on the dyad-corrected combined dataset confirmed that transcript-level numeric features still lagged the strongest embedding baseline.",
    },
    {
        "timeline_order": 7,
        "phase_group": "Family probe",
        "entry_label": "Family-level hybrid probe",
        "source": "master",
        "filters": {
            "primary_bucket": "my_data_ccm_and_kfp",
            "secondary_bucket": "combined_family_probe",
            "analysis_family": "regression",
            "evaluation_level": "family",
            "representation": "family_longformer_plus_numeric_proxy_meta",
        },
        "primary_metric_name": "val_mae_mean",
        "primary_metric_source": "primary_metric_value",
        "why_text": "Family aggregation plus hybrid longformer + numeric/proxy features delivered the first major combined-data improvement over the transcript benchmark.",
    },
    {
        "timeline_order": 8,
        "phase_group": "Final targeted family sweep",
        "entry_label": "Final targeted family sweep",
        "source": "master",
        "filters": {
            "primary_bucket": "my_data_ccm_and_kfp",
            "secondary_bucket": "combined_family_targeted_final_sweep",
            "analysis_family": "regression",
            "evaluation_level": "family",
            "representation": "family_longformer_plus_numeric_proxy_meta",
            "model_name": "ElasticNet",
        },
        "primary_metric_name": "val_mae_mean",
        "primary_metric_source": "primary_metric_value",
        "why_text": "Current combined grouped-CV regression headline; this superseded the earlier family probe result.",
    },
    {
        "timeline_order": 9,
        "phase_group": "Ordinal extension",
        "entry_label": "Family quantile-bin ordinal extension",
        "source": "master",
        "filters": {
            "primary_bucket": "my_data_ccm_and_kfp",
            "secondary_bucket": "combined_ordinal_quantile_3bin",
            "analysis_family": "ordinal_classification",
            "evaluation_level": "family",
            "representation": "family_longformer_plus_numeric_proxy_meta",
        },
        "primary_metric_name": "quadratic_weighted_kappa_mean",
        "primary_metric_source": "primary_metric_value",
        "why_text": "Best saved ordinal QWK result; quantile binning balanced the family classes and materially outperformed the fixed-bin family result.",
    },
    {
        "timeline_order": 10,
        "phase_group": "Ordinal extension",
        "entry_label": "Transcript quantile-bin ordinal extension",
        "source": "master",
        "filters": {
            "primary_bucket": "my_data_ccm_and_kfp",
            "secondary_bucket": "combined_ordinal_quantile_3bin",
            "analysis_family": "ordinal_classification",
            "evaluation_level": "transcript",
            "representation": "longformer_plus_numeric_proxy_meta",
        },
        "primary_metric_name": "quadratic_weighted_kappa_mean",
        "primary_metric_source": "primary_metric_value",
        "why_text": "Second-best saved ordinal QWK result and strongest transcript-level ordinal sensitivity run.",
    },
    {
        "timeline_order": 11,
        "phase_group": "Ordinal extension",
        "entry_label": "Transcript fixed-bin ordinal extension",
        "source": "master",
        "filters": {
            "primary_bucket": "my_data_ccm_and_kfp",
            "secondary_bucket": "combined_ordinal_fixed_3bin",
            "analysis_family": "ordinal_classification",
            "evaluation_level": "transcript",
            "representation": "longformer_frozen",
        },
        "primary_metric_name": "quadratic_weighted_kappa_mean",
        "primary_metric_source": "primary_metric_value",
        "why_text": "Main thesis fixed-bin ordinal result used for the headline fixed-threshold interpretation.",
    },
    {
        "timeline_order": 12,
        "phase_group": "Supervisor appendix",
        "entry_label": "Supervisor full-set fixed-split benchmark",
        "source": "benchmark",
        "filters": {
            "dataset_scope": "full_set",
            "representation_label": "provided_1024 top275_linear_svr",
            "model_family": "svr_rbf",
        },
        "primary_metric_name": "test_mae",
        "primary_metric_source": "test_mae",
        "why_text": "Best full-set fixed-split benchmark on the supervisor package; useful appendix context but not directly comparable to grouped-CV thesis results.",
    },
    {
        "timeline_order": 13,
        "phase_group": "Supervisor appendix",
        "entry_label": "Supervisor action-subset fixed-split benchmark",
        "source": "benchmark",
        "filters": {
            "dataset_scope": "ccm_book_action_subset",
            "representation_label": "my_distil + PCA",
            "model_family": "svr_rbf",
        },
        "primary_metric_name": "test_mae",
        "primary_metric_source": "test_mae",
        "why_text": "Best action-subset fixed-split benchmark; kept as appendix sensitivity context rather than a direct thesis comparison.",
    },
    {
        "timeline_order": 14,
        "phase_group": "Supervisor appendix",
        "entry_label": "Attached-table classifier reproduction",
        "source": "attached",
        "filters": {
            "table_model": "rbf_svm_cls",
        },
        "primary_metric_name": "tuned_test_qwk",
        "primary_metric_source": "tuned_test_qwk",
        "why_text": "Strongest tuned attached-table classifier reproduction on the supervisor split, evaluated on rounded labels.",
    },
]

MATRIX_SHEET_NAMES = {
    "family_quantile_3bin": ("fam_quant_counts", "fam_quant_rownorm"),
    "transcript_quantile_3bin": ("tx_quant_counts", "tx_quant_rownorm"),
    "transcript_fixed_3bin": ("tx_fixed_counts", "tx_fixed_rownorm"),
}

DISPLAY_LABELS = {
    "combined_family_targeted_final_sweep": "Combined family targeted final sweep",
    "family_quantile_3bin": "Family quantile 3-bin hybrid ordinal",
    "transcript_quantile_3bin": "Transcript quantile 3-bin hybrid ordinal",
    "transcript_fixed_3bin": "Transcript fixed 3-bin longformer ordinal",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(SUPERVISOR_CALL_PACK_DIR),
        help="Directory for the exported supervisor call package.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def to_repo_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return ROOT / path


def ensure_single_row(frame: pd.DataFrame, description: str) -> pd.Series:
    if len(frame) != 1:
        raise ValueError(f"Expected exactly one row for {description}, found {len(frame)}.")
    return frame.iloc[0]


def first_sentence(text: object) -> str:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    value = str(text).strip()
    if not value:
        return ""
    for token in [". ", "! ", "? "]:
        if token in value:
            return value.split(token, 1)[0].strip() + token.strip()
    return value


def clean_text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def metric_label(metric_name: str) -> str:
    mapping = {
        "val_mae_mean": "val MAE",
        "test_mae": "test MAE",
        "quadratic_weighted_kappa_mean": "QWK",
        "tuned_test_qwk": "test QWK",
        "balanced_accuracy_mean": "balanced accuracy",
        "macro_f1_mean": "macro F1",
        "tuned_test_balanced_accuracy": "test balanced accuracy",
        "tuned_test_macro_f1": "test macro F1",
    }
    return mapping.get(metric_name, metric_name)


def parse_json_like(value: object) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    return json.loads(text)


def json_to_display(value: object) -> str:
    parsed = parse_json_like(value)
    if parsed is None:
        return ""
    if isinstance(parsed, dict):
        return json.dumps(parsed, sort_keys=True)
    return str(parsed)


def thesis_scope_label(primary_bucket: str) -> str:
    mapping = {
        "my_data_ccm_and_kfp": "Combined CCM+KFP (grouped CV)",
        "my_data_ccm_book_only": "CCM book-only (grouped CV)",
        "my_data_ccm_book_and_block": "CCM book+block (grouped CV)",
        "supervisor_full_set": "Supervisor full set (fixed split)",
        "supervisor_ccm_book_action_subset": "Supervisor action subset (fixed split)",
    }
    return mapping.get(primary_bucket, primary_bucket)


def attach_prediction_paths(shortlist_df: pd.DataFrame) -> pd.DataFrame:
    prediction_map = {
        "family_quantile_3bin": ORDINAL_DIR / "family_quantile_3bin_predictions.csv",
        "transcript_quantile_3bin": ORDINAL_DIR / "transcript_quantile_3bin_predictions.csv",
        "transcript_fixed_3bin": ORDINAL_DIR / "transcript_fixed_3bin_predictions.csv",
    }
    summary_map = {
        "family_quantile_3bin": ORDINAL_DIR / "family_quantile_3bin_summary.json",
        "transcript_quantile_3bin": ORDINAL_DIR / "transcript_quantile_3bin_summary.json",
        "transcript_fixed_3bin": ORDINAL_DIR / "transcript_fixed_3bin_summary.json",
    }
    shortlist_df = shortlist_df.copy()
    shortlist_df["prediction_file"] = shortlist_df["slug"].map(
        lambda slug: str(prediction_map.get(slug, Path("")).relative_to(ROOT)) if slug in prediction_map else ""
    )
    shortlist_df["summary_file"] = shortlist_df["slug"].map(
        lambda slug: str(summary_map.get(slug, Path("")).relative_to(ROOT)) if slug in summary_map else ""
    )
    return shortlist_df


def build_shortlist_models(master_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for spec in SHORTLIST_SPECS:
        mask = pd.Series(True, index=master_df.index)
        for key, expected in spec.items():
            if key in {"shortlist_order", "slug", "package_role", "story_status", "story_note"}:
                continue
            mask &= master_df[key].eq(expected)
        source_row = ensure_single_row(master_df.loc[mask], spec["slug"])
        rows.append(
            {
                "shortlist_order": spec["shortlist_order"],
                "slug": spec["slug"],
                "display_label": DISPLAY_LABELS[spec["slug"]],
                "package_role": spec["package_role"],
                "story_status": spec["story_status"],
                "story_note": spec["story_note"],
                "dataset_scope": thesis_scope_label(str(source_row["primary_bucket"])),
                "target": clean_text(source_row["target"]),
                "evaluation_level": clean_text(source_row["evaluation_level"]),
                "label_scheme": clean_text(source_row["label_scheme"]),
                "representation": clean_text(source_row["representation"]),
                "model_head": clean_text(source_row["model_name"]),
                "candidate_name": clean_text(source_row["candidate_name"]),
                "primary_metric_name": clean_text(source_row["primary_metric_name"]),
                "primary_metric_label": metric_label(clean_text(source_row["primary_metric_name"])),
                "primary_metric_value": float(source_row["primary_metric_value"]),
                "balanced_accuracy_mean": source_row["balanced_accuracy_mean"],
                "macro_f1_mean": source_row["macro_f1_mean"],
                "rows": int(source_row["rows"]),
                "families": int(source_row["families"]),
                "source_file": clean_text(source_row["source_file"]),
                "notes": clean_text(source_row["notes"]),
            }
        )
    shortlist_df = pd.DataFrame(rows).sort_values("shortlist_order").reset_index(drop=True)
    return attach_prediction_paths(shortlist_df)


def select_best_frame(frame: pd.DataFrame, filters: dict[str, Any], sort_by: list[str], ascending: list[bool]) -> pd.Series:
    filtered = frame.copy()
    for key, expected in filters.items():
        filtered = filtered.loc[filtered[key].eq(expected)]
    if filtered.empty:
        raise ValueError(f"No rows matched filters: {filters}")
    filtered = filtered.sort_values(sort_by, ascending=ascending)
    return filtered.iloc[0]


def select_exact_frame(frame: pd.DataFrame, filters: dict[str, Any]) -> pd.Series:
    filtered = frame.copy()
    for key, expected in filters.items():
        filtered = filtered.loc[filtered[key].eq(expected)]
    return ensure_single_row(filtered, json.dumps(filters, sort_keys=True))


def build_timeline_entry(
    *,
    spec: dict[str, Any],
    final_catalog_df: pd.DataFrame,
    master_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    attached_df: pd.DataFrame,
) -> dict[str, Any]:
    source = spec["source"]
    if source == "catalog":
        row = select_exact_frame(final_catalog_df, spec["filters"])
        why_it_matters = first_sentence(row["explanation"]) if spec.get("why_kind") == "catalog_explanation" else clean_text(row.get("explanation", ""))
        representation = clean_text(row["candidate_name"])
        model_head = clean_text(row["model_head"])
        source_file = clean_text(row["source_file"])
        dataset_scope = f"{clean_text(row['dataset_scope'])} / {clean_text(row['source_mix'])} ({clean_text(row['evaluation_level'])})"
        value = float(row[spec["primary_metric_source"]])
        target = clean_text(row["target"])
    elif source == "catalog_best":
        row = select_best_frame(
            final_catalog_df,
            spec["filters"],
            sort_by=spec["sort_by"],
            ascending=spec["ascending"],
        )
        why_it_matters = clean_text(spec["why_text"])
        representation = clean_text(row["candidate_name"])
        model_head = clean_text(row["model_head"])
        source_file = clean_text(row["source_file"])
        dataset_scope = f"{clean_text(row['dataset_scope'])} / {clean_text(row['source_mix'])} ({clean_text(row['evaluation_level'])})"
        value = float(row[spec["primary_metric_source"]])
        target = clean_text(row["target"])
    elif source == "master":
        row = select_exact_frame(master_df, spec["filters"])
        why_it_matters = clean_text(spec["why_text"])
        representation = clean_text(row["representation"])
        model_head = clean_text(row["model_name"])
        source_file = clean_text(row["source_file"])
        dataset_scope = thesis_scope_label(clean_text(row["primary_bucket"]))
        value = float(row[spec["primary_metric_source"]])
        target = clean_text(row["target"])
    elif source == "benchmark":
        row = select_exact_frame(benchmark_df, spec["filters"])
        why_it_matters = clean_text(spec["why_text"])
        representation = clean_text(row["representation_label"])
        model_head = clean_text(row["best_candidate_name"])
        source_file = str(BENCHMARK_RESULTS_PATH.relative_to(ROOT))
        dataset_scope = f"Supervisor {clean_text(row['dataset_scope'])} (fixed split)"
        value = float(row[spec["primary_metric_source"]])
        target = "RIFL_avg"
    elif source == "attached":
        row = select_exact_frame(attached_df, spec["filters"])
        classifier_rows = attached_df.loc[
            ~attached_df["table_model"].isin(["svr_reg_round", "random_forest_reg_round", "ridge_reg_round", "normal_baseline"])
        ]
        strongest_qwk = float(classifier_rows["tuned_test_qwk"].max())
        if not math.isclose(float(row["tuned_test_qwk"]), strongest_qwk, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("Expected the selected attached-table classifier to be the strongest tuned classifier by QWK.")
        why_it_matters = clean_text(spec["why_text"])
        representation = clean_text(row["tuned_representation_label"])
        model_head = clean_text(row["tuned_candidate_name"])
        source_file = str(ATTACHED_RESULTS_PATH.relative_to(ROOT))
        dataset_scope = "Supervisor full set (attached-table rounded-label track)"
        value = float(row[spec["primary_metric_source"]])
        target = "Rounded RIFL_avg label"
    else:
        raise ValueError(f"Unsupported timeline source: {source}")

    return {
        "timeline_order": spec["timeline_order"],
        "phase_group": spec["phase_group"],
        "entry_label": spec["entry_label"],
        "dataset_scope": dataset_scope,
        "target": target,
        "representation": representation,
        "model_head": model_head,
        "primary_metric_name": spec["primary_metric_name"],
        "primary_metric_label": metric_label(spec["primary_metric_name"]),
        "primary_metric_value": value,
        "why_it_matters": why_it_matters,
        "source_file": source_file,
    }


def build_method_timeline(
    final_catalog_df: pd.DataFrame,
    master_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    attached_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = [
        build_timeline_entry(
            spec=spec,
            final_catalog_df=final_catalog_df,
            master_df=master_df,
            benchmark_df=benchmark_df,
            attached_df=attached_df,
        )
        for spec in TIMELINE_SPECS
    ]
    return pd.DataFrame(rows).sort_values("timeline_order").reset_index(drop=True)


def build_regression_vs_ordinal_table() -> pd.DataFrame:
    comparison_df = read_csv(REGRESSION_ORDINAL_COMPARISON_PATH).copy()
    comparison_df = comparison_df.rename(
        columns={
            "regression_representation": "regression_representation",
            "regression_model_family": "regression_model",
            "regression_val_mae_mean": "regression_val_mae",
            "fixed_3bin_representation": "fixed_3bin_representation",
            "fixed_3bin_qwk": "fixed_3bin_qwk",
            "fixed_3bin_balanced_accuracy": "fixed_3bin_balanced_accuracy",
            "fixed_3bin_macro_f1": "fixed_3bin_macro_f1",
            "quantile_3bin_representation": "quantile_3bin_representation",
            "quantile_3bin_qwk": "quantile_3bin_qwk",
            "quantile_3bin_balanced_accuracy": "quantile_3bin_balanced_accuracy",
            "quantile_3bin_macro_f1": "quantile_3bin_macro_f1",
        }
    )
    comparison_df["comparison_note"] = (
        "Regression val MAE and ordinal QWK are different tasks and should be compared within task, not across columns."
    )
    ordered_columns = [
        "dataset",
        "target",
        "evaluation_level",
        "grouping_note",
        "regression_representation",
        "regression_model",
        "regression_val_mae",
        "fixed_3bin_representation",
        "fixed_3bin_qwk",
        "fixed_3bin_balanced_accuracy",
        "fixed_3bin_macro_f1",
        "quantile_3bin_representation",
        "quantile_3bin_qwk",
        "quantile_3bin_balanced_accuracy",
        "quantile_3bin_macro_f1",
        "comparison_note",
        "regression_source_file",
        "fixed_3bin_source_file",
        "quantile_3bin_source_file",
    ]
    return comparison_df[ordered_columns].copy()


def build_supervisor_appendix(benchmark_df: pd.DataFrame, attached_df: pd.DataFrame) -> pd.DataFrame:
    full_set_row = select_exact_frame(
        benchmark_df,
        {
            "dataset_scope": "full_set",
            "representation_label": "provided_1024 top275_linear_svr",
            "model_family": "svr_rbf",
        },
    )
    action_subset_row = select_exact_frame(
        benchmark_df,
        {
            "dataset_scope": "ccm_book_action_subset",
            "representation_label": "my_distil + PCA",
            "model_family": "svr_rbf",
        },
    )
    classifier_row = select_exact_frame(attached_df, {"table_model": "rbf_svm_cls"})
    appendix_note = (
        "Fixed train/val/test supervisor results use the same underlying RIFL summary scale "
        "(named RIFL_avg in the supervisor package and RIFL_Total in the thesis package), "
        "but they come from a separate fixed-split benchmark package with different row coverage "
        "and are not directly comparable to grouped-CV thesis results."
    )

    rows = [
        {
            "appendix_order": 1,
            "appendix_section": "supervisor_fixed_split_regression",
            "display_label": "Best full-set fixed-split benchmark",
            "dataset_scope": "Supervisor full set",
            "target": "RIFL_avg",
            "representation": clean_text(full_set_row["representation_label"]),
            "model_family": clean_text(full_set_row["model_family"]),
            "best_candidate_name": clean_text(full_set_row["best_candidate_name"]),
            "primary_metric_name": "test_mae",
            "primary_metric_label": metric_label("test_mae"),
            "primary_metric_value": float(full_set_row["test_mae"]),
            "secondary_metric_name": "test_r2",
            "secondary_metric_value": float(full_set_row["test_r2"]),
            "balanced_accuracy": np.nan,
            "macro_f1": np.nan,
            "rows": int(full_set_row["coverage_rows"]),
            "train_rows": int(full_set_row["train_rows"]),
            "val_rows": int(full_set_row["val_rows"]),
            "test_rows": int(full_set_row["test_rows"]),
            "comparison_note": appendix_note,
            "source_file": str(BENCHMARK_RESULTS_PATH.relative_to(ROOT)),
        },
        {
            "appendix_order": 2,
            "appendix_section": "supervisor_fixed_split_regression",
            "display_label": "Best action-subset fixed-split benchmark",
            "dataset_scope": "Supervisor action subset",
            "target": "RIFL_avg",
            "representation": clean_text(action_subset_row["representation_label"]),
            "model_family": clean_text(action_subset_row["model_family"]),
            "best_candidate_name": clean_text(action_subset_row["best_candidate_name"]),
            "primary_metric_name": "test_mae",
            "primary_metric_label": metric_label("test_mae"),
            "primary_metric_value": float(action_subset_row["test_mae"]),
            "secondary_metric_name": "test_r2",
            "secondary_metric_value": float(action_subset_row["test_r2"]),
            "balanced_accuracy": np.nan,
            "macro_f1": np.nan,
            "rows": int(action_subset_row["coverage_rows"]),
            "train_rows": int(action_subset_row["train_rows"]),
            "val_rows": int(action_subset_row["val_rows"]),
            "test_rows": int(action_subset_row["test_rows"]),
            "comparison_note": appendix_note,
            "source_file": str(BENCHMARK_RESULTS_PATH.relative_to(ROOT)),
        },
        {
            "appendix_order": 3,
            "appendix_section": "supervisor_attached_table_classifier",
            "display_label": "Strongest attached-table classifier reproduction",
            "dataset_scope": "Supervisor full set",
            "target": "Rounded RIFL_avg label",
            "representation": clean_text(classifier_row["tuned_representation_label"]),
            "model_family": clean_text(classifier_row["table_model"]),
            "best_candidate_name": clean_text(classifier_row["tuned_candidate_name"]),
            "primary_metric_name": "test_qwk",
            "primary_metric_label": metric_label("tuned_test_qwk"),
            "primary_metric_value": float(classifier_row["tuned_test_qwk"]),
            "secondary_metric_name": "test_mae",
            "secondary_metric_value": float(classifier_row["tuned_test_mae"]),
            "balanced_accuracy": float(classifier_row["tuned_test_balanced_accuracy"]),
            "macro_f1": float(classifier_row["tuned_test_macro_f1"]),
            "rows": int(full_set_row["coverage_rows"]),
            "train_rows": int(full_set_row["train_rows"]),
            "val_rows": int(full_set_row["val_rows"]),
            "test_rows": int(full_set_row["test_rows"]),
            "comparison_note": appendix_note + " Attached-table rows additionally use rounded/clipped label evaluation.",
            "source_file": str(ATTACHED_RESULTS_PATH.relative_to(ROOT)),
        },
    ]
    return pd.DataFrame(rows).sort_values("appendix_order").reset_index(drop=True)


def build_binning_lookup(binning_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    key_map = {
        ("family", "quantile_3bin", "family_longformer_plus_numeric_proxy_meta"): "family_quantile_3bin",
        ("transcript", "quantile_3bin", "longformer_plus_numeric_proxy_meta"): "transcript_quantile_3bin",
        ("transcript", "fixed_3bin", "longformer_frozen"): "transcript_fixed_3bin",
    }
    for _, row in binning_df.iterrows():
        key = (
            clean_text(row["evaluation_level"]),
            clean_text(row["label_scheme"]),
            clean_text(row["feature_set"]),
        )
        if key not in key_map:
            continue
        slug = key_map[key]
        lookup[slug] = {
            "global_thresholds": parse_json_like(row["global_thresholds"]),
            "global_class_counts": parse_json_like(row["global_class_counts"]),
            "fold_thresholds": parse_json_like(row["fold_thresholds"]),
            "fold_train_class_counts": parse_json_like(row["fold_train_class_counts"]),
            "fold_val_class_counts": parse_json_like(row["fold_val_class_counts"]),
            "balanced_accuracy_mean": float(row["balanced_accuracy_mean"]),
            "macro_f1_mean": float(row["macro_f1_mean"]),
            "quadratic_weighted_kappa_mean": float(row["quadratic_weighted_kappa_mean"]),
            "source_file": clean_text(row["source_file"]),
        }
    missing = {spec["slug"] for spec in SHORTLIST_SPECS if spec["package_role"] == "ordinal_matrix"} - set(lookup)
    if missing:
        raise ValueError(f"Missing binning-note rows for: {sorted(missing)}")
    return lookup


def convert_numeric_class_keys_to_labels(counts: dict[str, Any] | None) -> dict[str, int]:
    if not counts:
        return {}
    output: dict[str, int] = {}
    for key, value in counts.items():
        try:
            label = LABEL_ORDER[int(key)]
        except (ValueError, IndexError):
            label = str(key)
        output[label] = int(value)
    return output


def counts_from_predictions(predictions_path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    prediction_df = read_csv(predictions_path)
    counts = confusion_matrix(prediction_df["target_class"], prediction_df["predicted_class"], labels=LABEL_INDEX)
    counts_df = pd.DataFrame(counts, index=LABEL_ORDER, columns=LABEL_ORDER)
    counts_df.index.name = "actual_label"
    row_support = prediction_df["target_label"].value_counts().to_dict()
    return counts_df, {label: int(row_support.get(label, 0)) for label in LABEL_ORDER}


def normalize_confusion_rows(counts_df: pd.DataFrame) -> pd.DataFrame:
    row_sums = counts_df.sum(axis=1).replace(0, np.nan)
    normalized = counts_df.div(row_sums, axis=0).fillna(0.0)
    normalized.index.name = "actual_label"
    return normalized


def matrix_note_text(metadata: dict[str, Any]) -> str:
    thresholds = metadata["global_thresholds"]
    class_counts = metadata["global_class_counts"]
    prediction_support = metadata["prediction_class_support"]
    base_note = (
        f"Global thresholds from binning note: {thresholds}. "
        f"Global class counts from binning note: {class_counts}. "
        f"Fold-wise class support in saved predictions: {prediction_support}."
    )
    if metadata["label_scheme"] == "quantile_3bin":
        base_note += " Quantile-bin predictions use fold-specific thresholds, so prediction support can differ from the global summary counts."
    return base_note


def plot_confusion_heatmap(
    *,
    counts_df: pd.DataFrame,
    normalized_df: pd.DataFrame,
    metadata: dict[str, Any],
    output_path: Path,
) -> None:
    annotation_df = normalized_df.copy()
    annotation = np.empty(annotation_df.shape, dtype=object)
    for row_idx, actual_label in enumerate(annotation_df.index):
        for col_idx, predicted_label in enumerate(annotation_df.columns):
            pct = float(annotation_df.loc[actual_label, predicted_label]) * 100.0
            count = int(counts_df.loc[actual_label, predicted_label])
            annotation[row_idx, col_idx] = f"{pct:.1f}%\n(n={count})"

    plt.figure(figsize=(7.5, 5.6))
    ax = sns.heatmap(
        normalized_df,
        annot=annotation,
        fmt="",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "Row-normalized share"},
        linewidths=0.5,
        linecolor="#d9d9d9",
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_title(
        f"{metadata['display_label']} | {metric_label('quadratic_weighted_kappa_mean')} {metadata['qwk']:.4f}",
        fontsize=11,
        pad=12,
    )
    footer = fill(matrix_note_text(metadata), width=110)
    plt.figtext(0.01, 0.01, footer, ha="left", va="bottom", fontsize=8)
    plt.tight_layout(rect=(0.0, 0.08, 1.0, 0.95))
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()


def build_confusion_artifacts(shortlist_df: pd.DataFrame, binning_lookup: dict[str, dict[str, Any]], output_dir: Path) -> list[dict[str, Any]]:
    ordinal_rows = shortlist_df.loc[shortlist_df["package_role"].eq("ordinal_matrix")].copy()
    artifacts: list[dict[str, Any]] = []
    expected_rows = {
        "family_quantile_3bin": 314,
        "transcript_quantile_3bin": 528,
        "transcript_fixed_3bin": 528,
    }
    for _, shortlist_row in ordinal_rows.iterrows():
        slug = clean_text(shortlist_row["slug"])
        prediction_path = to_repo_path(clean_text(shortlist_row["prediction_file"]))
        counts_df, prediction_support = counts_from_predictions(prediction_path)
        normalized_df = normalize_confusion_rows(counts_df)
        total_rows = int(counts_df.to_numpy().sum())
        if total_rows != expected_rows[slug]:
            raise ValueError(f"Confusion total for {slug} was {total_rows}, expected {expected_rows[slug]}.")
        if not np.allclose(normalized_df.sum(axis=1).to_numpy(), np.ones(len(normalized_df)), atol=1e-9):
            raise ValueError(f"Row-normalized confusion matrix did not sum to 1.0 for {slug}.")

        counts_path = output_dir / f"{slug}_confusion_counts.csv"
        row_norm_path = output_dir / f"{slug}_confusion_row_norm.csv"
        heatmap_path = output_dir / f"{slug}_confusion_heatmap.png"
        counts_df.to_csv(counts_path)
        normalized_df.to_csv(row_norm_path)

        note_row = binning_lookup[slug]
        metadata = {
            "slug": slug,
            "display_label": clean_text(shortlist_row["display_label"]),
            "story_status": clean_text(shortlist_row["story_status"]),
            "evaluation_level": clean_text(shortlist_row["evaluation_level"]),
            "label_scheme": clean_text(shortlist_row["label_scheme"]),
            "representation": clean_text(shortlist_row["representation"]),
            "qwk": float(shortlist_row["primary_metric_value"]),
            "balanced_accuracy": float(note_row["balanced_accuracy_mean"]),
            "macro_f1": float(note_row["macro_f1_mean"]),
            "expected_rows": expected_rows[slug],
            "actual_rows": total_rows,
            "global_thresholds": note_row["global_thresholds"],
            "global_class_counts": convert_numeric_class_keys_to_labels(note_row["global_class_counts"]),
            "prediction_class_support": prediction_support,
            "summary_source_file": note_row["source_file"],
            "prediction_source_file": str(prediction_path.relative_to(ROOT)),
            "counts_output_file": str(counts_path.relative_to(ROOT)),
            "row_norm_output_file": str(row_norm_path.relative_to(ROOT)),
            "heatmap_output_file": str(heatmap_path.relative_to(ROOT)),
        }
        plot_confusion_heatmap(
            counts_df=counts_df,
            normalized_df=normalized_df,
            metadata=metadata,
            output_path=heatmap_path,
        )
        artifacts.append(
            {
                "metadata": metadata,
                "counts_df": counts_df,
                "normalized_df": normalized_df,
            }
        )
    return artifacts


def write_matrix_sheet(
    writer: pd.ExcelWriter,
    *,
    sheet_name: str,
    metadata: dict[str, Any],
    matrix_df: pd.DataFrame,
) -> None:
    meta_rows = pd.DataFrame(
        {
            "field": [
                "display_label",
                "story_status",
                "evaluation_level",
                "label_scheme",
                "representation",
                "qwk",
                "balanced_accuracy",
                "macro_f1",
                "expected_rows",
                "actual_rows",
                "global_thresholds_note",
                "global_class_counts_note",
                "prediction_class_support",
                "note",
                "summary_source_file",
                "prediction_source_file",
            ],
            "value": [
                metadata["display_label"],
                metadata["story_status"],
                metadata["evaluation_level"],
                metadata["label_scheme"],
                metadata["representation"],
                metadata["qwk"],
                metadata["balanced_accuracy"],
                metadata["macro_f1"],
                metadata["expected_rows"],
                metadata["actual_rows"],
                json.dumps(metadata["global_thresholds"]),
                json.dumps(metadata["global_class_counts"], sort_keys=True),
                json.dumps(metadata["prediction_class_support"], sort_keys=True),
                matrix_note_text(metadata),
                metadata["summary_source_file"],
                metadata["prediction_source_file"],
            ],
        }
    )
    meta_rows.to_excel(writer, sheet_name=sheet_name, index=False, startrow=0)
    matrix_df.reset_index().to_excel(writer, sheet_name=sheet_name, index=False, startrow=len(meta_rows) + 2)


def write_workbook(
    *,
    output_path: Path,
    shortlist_df: pd.DataFrame,
    timeline_df: pd.DataFrame,
    regression_vs_ordinal_df: pd.DataFrame,
    supervisor_appendix_df: pd.DataFrame,
    matrix_artifacts: list[dict[str, Any]],
) -> None:
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        shortlist_df.to_excel(writer, sheet_name="shortlist_models", index=False)
        timeline_df.to_excel(writer, sheet_name="method_timeline", index=False)
        regression_vs_ordinal_df.to_excel(writer, sheet_name="regression_vs_ordinal", index=False)
        supervisor_appendix_df.to_excel(writer, sheet_name="supervisor_appendix", index=False)
        for artifact in matrix_artifacts:
            slug = artifact["metadata"]["slug"]
            counts_sheet, rownorm_sheet = MATRIX_SHEET_NAMES[slug]
            write_matrix_sheet(
                writer,
                sheet_name=counts_sheet,
                metadata=artifact["metadata"],
                matrix_df=artifact["counts_df"],
            )
            write_matrix_sheet(
                writer,
                sheet_name=rownorm_sheet,
                metadata=artifact["metadata"],
                matrix_df=artifact["normalized_df"],
            )


def build_call_brief(
    *,
    output_path: Path,
    shortlist_df: pd.DataFrame,
    timeline_df: pd.DataFrame,
    supervisor_appendix_df: pd.DataFrame,
) -> None:
    regression_row = shortlist_df.loc[shortlist_df["package_role"].eq("regression_headline")].iloc[0]
    family_quantile_row = shortlist_df.loc[shortlist_df["slug"].eq("family_quantile_3bin")].iloc[0]
    transcript_quantile_row = shortlist_df.loc[shortlist_df["slug"].eq("transcript_quantile_3bin")].iloc[0]
    transcript_fixed_row = shortlist_df.loc[shortlist_df["slug"].eq("transcript_fixed_3bin")].iloc[0]
    full_set_row = supervisor_appendix_df.loc[supervisor_appendix_df["appendix_order"].eq(1)].iloc[0]
    action_subset_row = supervisor_appendix_df.loc[supervisor_appendix_df["appendix_order"].eq(2)].iloc[0]
    classifier_row = supervisor_appendix_df.loc[supervisor_appendix_df["appendix_order"].eq(3)].iloc[0]

    lines = [
        "# Supervisor Call Brief",
        "",
        "## Main thesis story",
        "",
        (
            f"- Best current grouped-CV regression headline on the cleaned combined CCM+KFP dataset is "
            f"`{regression_row['representation']}` with `{regression_row['model_head']}` at "
            f"`{metric_label(str(regression_row['primary_metric_name']))} = {float(regression_row['primary_metric_value']):.4f}`."
        ),
        (
            f"- Best metric-ranked ordinal sensitivity run is the family quantile-bin model "
            f"(`QWK = {float(family_quantile_row['primary_metric_value']):.4f}`), followed by the transcript quantile-bin model "
            f"(`QWK = {float(transcript_quantile_row['primary_metric_value']):.4f}`)."
        ),
        (
            f"- Main thesis fixed-bin ordinal result is the transcript fixed-bin longformer model "
            f"(`QWK = {float(transcript_fixed_row['primary_metric_value']):.4f}`, "
            f"`balanced accuracy = {float(transcript_fixed_row['balanced_accuracy_mean']):.4f}`, "
            f"`macro F1 = {float(transcript_fixed_row['macro_f1_mean']):.4f}`)."
        ),
        "",
        "## What improved scores",
        "",
    ]

    key_labels = {
        "Legacy optimized CCM book-only numeric baseline",
        "Frozen encoder comparison winner",
        "RIFL item proxy winner",
        "Combined dyad-corrected raw transcript benchmark",
        "Combined numeric rerun",
        "Family-level hybrid probe",
        "Final targeted family sweep",
        "Family quantile-bin ordinal extension",
        "Transcript quantile-bin ordinal extension",
        "Transcript fixed-bin ordinal extension",
    }
    for _, row in timeline_df.loc[timeline_df["entry_label"].isin(key_labels)].iterrows():
        lines.append(
            (
                f"- {row['entry_label']}: `{row['primary_metric_label']} = {float(row['primary_metric_value']):.4f}`. "
                f"{row['why_it_matters']}"
            )
        )

    lines.extend(
        [
            "",
            "## Appendix-only context",
            "",
            (
                f"- Best supervisor full-set fixed-split benchmark: `{full_set_row['representation']}` with "
                f"`{full_set_row['best_candidate_name']}` at `test MAE = {float(full_set_row['primary_metric_value']):.4f}`."
            ),
            (
                f"- Best supervisor action-subset fixed-split benchmark: `{action_subset_row['representation']}` with "
                f"`{action_subset_row['best_candidate_name']}` at `test MAE = {float(action_subset_row['primary_metric_value']):.4f}`."
            ),
            (
                f"- Strongest attached-table classifier reproduction: `{classifier_row['best_candidate_name']}` with "
                f"`test QWK = {float(classifier_row['primary_metric_value']):.4f}`."
            ),
            "",
            "## Cautions",
            "",
            "- Grouped-CV thesis results and fixed-split supervisor results are reported in separate sections and should not be ranked on the same leaderboard.",
            "- Regression MAE and ordinal QWK answer different questions and should be compared within task, not across task types.",
            "- Quantile-bin confusion matrices are built from fold-wise thresholds, so prediction-level class support can differ from the global binning-note class counts.",
            "",
            "## Generated artifacts",
            "",
            "- `shortlist_models.csv`, `method_timeline.csv`, `combined_regression_vs_ordinal.csv`, and `supervisor_appendix.csv`",
            "- `supervisor_call_pack.xlsx` with one sheet per table / matrix",
            "- Three ordinal confusion-matrix CSV pairs plus three heatmap PNGs",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_outputs(
    *,
    output_dir: Path,
    shortlist_df: pd.DataFrame,
    regression_vs_ordinal_df: pd.DataFrame,
    supervisor_appendix_df: pd.DataFrame,
    matrix_artifacts: list[dict[str, Any]],
) -> None:
    expected_files = [
        output_dir / "call_brief.md",
        output_dir / "shortlist_models.csv",
        output_dir / "method_timeline.csv",
        output_dir / "combined_regression_vs_ordinal.csv",
        output_dir / "supervisor_appendix.csv",
        output_dir / "supervisor_call_pack.xlsx",
    ]
    for artifact in matrix_artifacts:
        expected_files.extend(
            [
                output_dir / Path(artifact["metadata"]["counts_output_file"]).name,
                output_dir / Path(artifact["metadata"]["row_norm_output_file"]).name,
                output_dir / Path(artifact["metadata"]["heatmap_output_file"]).name,
            ]
        )
    missing = [str(path) for path in expected_files if not path.exists()]
    if missing:
        raise ValueError(f"Expected output files were missing: {missing}")

    if len(shortlist_df) != 4:
        raise ValueError(f"Expected shortlist_models.csv to contain 4 rows, found {len(shortlist_df)}.")

    if set(shortlist_df.loc[shortlist_df["package_role"].eq("ordinal_matrix"), "story_status"]) != {"main", "sensitivity"}:
        raise ValueError("Expected ordinal shortlist rows to include both main and sensitivity labels.")

    if len(regression_vs_ordinal_df) != 2:
        raise ValueError(f"Expected combined_regression_vs_ordinal.csv to contain 2 rows, found {len(regression_vs_ordinal_df)}.")

    if len(supervisor_appendix_df) != 3:
        raise ValueError(f"Expected supervisor_appendix.csv to contain 3 rows, found {len(supervisor_appendix_df)}.")

    for artifact in matrix_artifacts:
        counts_sum = int(artifact["counts_df"].to_numpy().sum())
        expected_rows = int(artifact["metadata"]["expected_rows"])
        if counts_sum != expected_rows:
            raise ValueError(
                f"Confusion matrix sum mismatch for {artifact['metadata']['slug']}: {counts_sum} vs {expected_rows}."
            )
        row_sums = artifact["normalized_df"].sum(axis=1).to_numpy()
        if not np.allclose(row_sums, np.ones(len(row_sums)), atol=1e-9):
            raise ValueError(f"Row-normalized confusion matrix rows did not sum to 1.0 for {artifact['metadata']['slug']}.")
        if list(artifact["counts_df"].index) != LABEL_ORDER or list(artifact["counts_df"].columns) != LABEL_ORDER:
            raise ValueError(f"Unexpected label order in confusion matrix for {artifact['metadata']['slug']}.")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    master_df = read_csv(MASTER_PATH)
    final_catalog_df = read_csv(FINAL_CATALOG_PATH)
    benchmark_df = read_csv(BENCHMARK_RESULTS_PATH)
    attached_df = read_csv(ATTACHED_RESULTS_PATH)
    binning_df = read_csv(BINNING_NOTE_CSV_PATH)

    shortlist_df = build_shortlist_models(master_df)
    timeline_df = build_method_timeline(final_catalog_df, master_df, benchmark_df, attached_df)
    regression_vs_ordinal_df = build_regression_vs_ordinal_table()
    supervisor_appendix_df = build_supervisor_appendix(benchmark_df, attached_df)
    binning_lookup = build_binning_lookup(binning_df)
    matrix_artifacts = build_confusion_artifacts(shortlist_df, binning_lookup, output_dir)

    shortlist_path = output_dir / "shortlist_models.csv"
    timeline_path = output_dir / "method_timeline.csv"
    regression_vs_ordinal_path = output_dir / "combined_regression_vs_ordinal.csv"
    supervisor_appendix_path = output_dir / "supervisor_appendix.csv"
    workbook_path = output_dir / "supervisor_call_pack.xlsx"
    call_brief_path = output_dir / "call_brief.md"

    shortlist_df.to_csv(shortlist_path, index=False)
    timeline_df.to_csv(timeline_path, index=False)
    regression_vs_ordinal_df.to_csv(regression_vs_ordinal_path, index=False)
    supervisor_appendix_df.to_csv(supervisor_appendix_path, index=False)
    write_workbook(
        output_path=workbook_path,
        shortlist_df=shortlist_df,
        timeline_df=timeline_df,
        regression_vs_ordinal_df=regression_vs_ordinal_df,
        supervisor_appendix_df=supervisor_appendix_df,
        matrix_artifacts=matrix_artifacts,
    )
    build_call_brief(
        output_path=call_brief_path,
        shortlist_df=shortlist_df,
        timeline_df=timeline_df,
        supervisor_appendix_df=supervisor_appendix_df,
    )

    verify_outputs(
        output_dir=output_dir,
        shortlist_df=shortlist_df,
        regression_vs_ordinal_df=regression_vs_ordinal_df,
        supervisor_appendix_df=supervisor_appendix_df,
        matrix_artifacts=matrix_artifacts,
    )

    print("====================================================================")
    print("SUPERVISOR CALL PACK")
    print("====================================================================")
    print(f"Saved call brief: {call_brief_path}")
    print(f"Saved shortlist: {shortlist_path}")
    print(f"Saved method timeline: {timeline_path}")
    print(f"Saved regression vs ordinal table: {regression_vs_ordinal_path}")
    print(f"Saved supervisor appendix: {supervisor_appendix_path}")
    print(f"Saved workbook: {workbook_path}")
    for artifact in matrix_artifacts:
        print(f"Saved matrix counts: {output_dir / Path(artifact['metadata']['counts_output_file']).name}")
        print(f"Saved matrix row-norm: {output_dir / Path(artifact['metadata']['row_norm_output_file']).name}")
        print(f"Saved matrix heatmap: {output_dir / Path(artifact['metadata']['heatmap_output_file']).name}")


if __name__ == "__main__":
    main()
