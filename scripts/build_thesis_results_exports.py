from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
MASTER_PATH = OUTPUTS / "thesis_results_master.csv"
SUMMARY_PATH = OUTPUTS / "thesis_results_summary.csv"
GUIDE_PATH = OUTPUTS / "thesis_results_guide.md"
CCM_KFP_COMPARISON_PATH = OUTPUTS / "thesis_ccm_kfp_regression_vs_ordinal.csv"


PRIMARY_BUCKET_ORDER = {
    "my_data_ccm_book_only": 1,
    "my_data_ccm_book_and_block": 2,
    "my_data_ccm_and_kfp": 3,
    "supervisor_full_set": 4,
    "supervisor_ccm_book_action_subset": 5,
    "supporting_other_slices": 6,
}


STATUS_SUMMARY_INCLUSION = {
    "main": "main_summary",
    "supporting": "comparison_summary",
    "sensitivity": "comparison_summary",
    "partial": "detail_only",
    "screening": "detail_only",
}


MASTER_COLUMNS = [
    "data_owner",
    "primary_bucket",
    "secondary_bucket",
    "analysis_family",
    "result_status",
    "summary_inclusion",
    "comparison_group",
    "target",
    "split_protocol",
    "evaluation_level",
    "representation",
    "representation_category",
    "model_name",
    "model_family",
    "candidate_name",
    "feature_family",
    "experiment_bundle",
    "dataset_scope",
    "source_mix",
    "label_scheme",
    "pca_components",
    "requested_pca_components",
    "best_params",
    "primary_metric_name",
    "primary_metric_value",
    "primary_metric_direction",
    "val_mae_mean",
    "val_mae_std",
    "val_rmse_mean",
    "val_r2_mean",
    "train_mae_mean",
    "overfit_gap_mae_mean",
    "test_mae",
    "test_rmse",
    "test_r2",
    "quadratic_weighted_kappa_mean",
    "quadratic_weighted_kappa_std",
    "balanced_accuracy_mean",
    "balanced_accuracy_std",
    "macro_f1_mean",
    "macro_f1_std",
    "recall_low_mean",
    "recall_medium_mean",
    "recall_high_mean",
    "rows",
    "families",
    "coverage_rows",
    "train_rows",
    "val_rows",
    "test_rows",
    "selected_model_counts",
    "rank_within_group",
    "winner_within_group",
    "source_file",
    "notes",
]


def rel_path(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def safe_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return None
    return float(text)


def normalize_task(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper()


def normalize_cohort(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper()


def blank_row() -> dict[str, object]:
    return {column: "" for column in MASTER_COLUMNS}


def make_row(**kwargs: object) -> dict[str, object]:
    row = blank_row()
    row.update(kwargs)
    status = str(row.get("result_status") or "")
    if status and not row.get("summary_inclusion"):
        row["summary_inclusion"] = STATUS_SUMMARY_INCLUSION[status]
    return row


def infer_representation_category(name: str, feature_family: str = "", model_family: str = "") -> str:
    text = " ".join([name, feature_family, model_family]).lower()
    if any(token in text for token in ["provided_1024", "my_distil", "my_longformer"]):
        return "embedding"
    if "plus_numeric" in text or "hybrid" in text:
        return "hybrid"
    if "proxy" in text and "numeric" in text:
        return "hybrid"
    if "proxy" in text:
        return "proxy"
    if any(token in text for token in ["longformer", "distilbert", "sbert", "embedding"]):
        return "embedding"
    if "numeric" in text:
        return "numeric"
    if "ordinal" in text:
        return "ordinal"
    return feature_family or "other"


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_count_lookup() -> dict[str, dict[str, int]]:
    transcript_features = load_csv(OUTPUTS / "slice_rankings" / "transcript_features.csv")
    cohort = normalize_cohort(transcript_features["Cohort"])
    task = normalize_task(transcript_features["Task"])

    is_ccm = cohort.eq("CCM")
    is_kfp = cohort.eq("KFP")
    is_book = task.eq("BOOK")
    is_block = task.eq("BLOCK")

    def count_mask(mask: pd.Series) -> dict[str, int]:
        rows = transcript_features.loc[mask]
        return {
            "rows": int(mask.sum()),
            "families": int(rows["family_id_norm"].astype(str).nunique()),
        }

    counts = {
        "ccm_book_only": count_mask(is_ccm & is_book),
        "ccm_block_only": count_mask(is_ccm & is_block),
        "ccm_book_and_block": count_mask(is_ccm),
        "kfp_block_only": count_mask(is_kfp),
        "ccm_kfp_block_only": count_mask((is_ccm & is_block) | is_kfp),
        "ccm_kfp": count_mask(pd.Series(True, index=transcript_features.index)),
    }

    counts["ccm_block_bookstyle"] = counts["ccm_block_only"].copy()
    counts["kfp_block_bookstyle"] = counts["kfp_block_only"].copy()
    counts["ccm_kfp_block_bookstyle"] = counts["ccm_kfp_block_only"].copy()

    family_book_dataset = load_csv(OUTPUTS / "optimized" / "family_book_dataset.csv")
    counts["family_book_only"] = {
        "rows": int(len(family_book_dataset)),
        "families": int(family_book_dataset["family_id_norm"].astype(str).nunique()),
    }

    family_all_targets_dataset = load_csv(OUTPUTS / "ccm_kfp_family_all_targets" / "family_all_targets_dataset.csv")
    counts["family_ccm_kfp"] = {
        "rows": int(len(family_all_targets_dataset)),
        "families": int(family_all_targets_dataset["family_id_norm"].astype(str).nunique()),
    }

    supervisor_df = load_csv(OUTPUTS / "supervisor_split_benchmark" / "annotated_supervisor_split.csv")
    full_mask = pd.Series(True, index=supervisor_df.index)
    action_mask = (
        normalize_cohort(supervisor_df["Cohort"]).eq("CCM")
        & normalize_task(supervisor_df["task"]).eq("BOOK")
        & supervisor_df["legacy_has_action_description"].fillna(False).astype(bool)
    )
    counts["supervisor_full_set"] = {
        "rows": int(full_mask.sum()),
        "families": int(supervisor_df.loc[full_mask, "group_id"].astype(str).nunique()),
    }
    counts["supervisor_ccm_book_action_subset"] = {
        "rows": int(action_mask.sum()),
        "families": int(supervisor_df.loc[action_mask, "group_id"].astype(str).nunique()),
    }
    return counts


def slice_bucket(slice_name: str) -> str:
    mapping = {
        "ccm_book_only": "my_data_ccm_book_only",
        "ccm_book_and_block": "my_data_ccm_book_and_block",
        "ccm_kfp": "my_data_ccm_and_kfp",
    }
    return mapping.get(slice_name, "supporting_other_slices")


def slice_status(slice_name: str) -> str:
    return "main" if slice_name in {"ccm_book_only", "ccm_book_and_block", "ccm_kfp"} else "supporting"


def bucket_rows_and_families(count_lookup: dict[str, dict[str, int]], key: str) -> tuple[int | str, int | str]:
    counts = count_lookup.get(key, {})
    return counts.get("rows", ""), counts.get("families", "")


def load_legacy_optimized(count_lookup: dict[str, dict[str, int]]) -> list[dict[str, object]]:
    path = OUTPUTS / "optimized" / "model_summary.csv"
    rows_count, families = bucket_rows_and_families(count_lookup, "family_book_only")
    records: list[dict[str, object]] = []
    for raw in load_csv(path).to_dict(orient="records"):
        candidate = str(raw["model"])
        records.append(
            make_row(
                data_owner="my_data",
                primary_bucket="my_data_ccm_book_only",
                secondary_bucket="legacy_family_book_numeric",
                analysis_family="regression",
                result_status="main",
                comparison_group="my_data_ccm_book_only::regression::family",
                target="RIFL_Total",
                split_protocol="grouped_cv",
                evaluation_level="family",
                representation="numeric_engineered",
                representation_category="numeric",
                model_name=candidate,
                model_family=candidate,
                candidate_name=candidate,
                feature_family="numeric",
                experiment_bundle="legacy_optimized_book_family",
                dataset_scope="CCM",
                source_mix="original_book_only",
                primary_metric_name="val_mae_mean",
                primary_metric_value=raw["val_mae_mean"],
                primary_metric_direction="lower",
                val_mae_mean=raw["val_mae_mean"],
                val_mae_std=raw["val_mae_std"],
                val_rmse_mean=raw["val_rmse_mean"],
                val_r2_mean=raw["val_r2_mean"],
                train_mae_mean=raw["train_mae_mean"],
                overfit_gap_mae_mean=raw["overfit_gap_mae_mean"],
                rows=rows_count,
                families=families,
                source_file=rel_path(path),
                notes="Legacy CCM book-only family-level numeric optimization.",
            )
        )
    return records


def load_frozen_encoder(count_lookup: dict[str, dict[str, int]]) -> list[dict[str, object]]:
    path = OUTPUTS / "frozen_encoder" / "results.csv"
    rows_count, families = bucket_rows_and_families(count_lookup, "family_book_only")
    records: list[dict[str, object]] = []
    for raw in load_csv(path).to_dict(orient="records"):
        representation = str(raw["feature_set"])
        model_name = str(raw["model"])
        feature_family = str(raw["feature_type"])
        records.append(
            make_row(
                data_owner="my_data",
                primary_bucket="my_data_ccm_book_only",
                secondary_bucket="legacy_family_book_feature_compare",
                analysis_family="regression",
                result_status="supporting",
                comparison_group="my_data_ccm_book_only::regression::family",
                target="RIFL_Total",
                split_protocol="grouped_cv",
                evaluation_level="family",
                representation=representation,
                representation_category=infer_representation_category(representation, feature_family, model_name),
                model_name=model_name,
                model_family=model_name,
                candidate_name=representation,
                feature_family=feature_family,
                experiment_bundle="legacy_frozen_encoder_book_family",
                dataset_scope="CCM",
                source_mix="original_book_only",
                primary_metric_name="val_mae_mean",
                primary_metric_value=raw["outer_MAE_mean"],
                primary_metric_direction="lower",
                val_mae_mean=raw["outer_MAE_mean"],
                val_mae_std=raw["outer_MAE_std"],
                val_rmse_mean=raw["outer_RMSE_mean"],
                val_r2_mean=raw["outer_R2_mean"],
                overfit_gap_mae_mean=raw["overfit_gap_MAE"],
                selected_model_counts=raw["selected_model_counts"],
                rows=rows_count,
                families=families,
                source_file=rel_path(path),
                notes="Legacy CCM book-only family-level feature comparison.",
            )
        )
    return records


def load_rifl_item_proxy(count_lookup: dict[str, dict[str, int]]) -> list[dict[str, object]]:
    path = OUTPUTS / "rifl_item_proxy" / "results.csv"
    rows_count, families = bucket_rows_and_families(count_lookup, "family_book_only")
    records: list[dict[str, object]] = []
    for raw in load_csv(path).to_dict(orient="records"):
        representation = str(raw["feature_set"])
        model_name = str(raw["model"])
        records.append(
            make_row(
                data_owner="my_data",
                primary_bucket="my_data_ccm_book_only",
                secondary_bucket="legacy_family_book_rifl_proxy",
                analysis_family="regression",
                result_status="supporting",
                comparison_group="my_data_ccm_book_only::regression::family",
                target="RIFL_Total",
                split_protocol="grouped_cv",
                evaluation_level="family",
                representation=representation,
                representation_category=infer_representation_category(representation, "proxy", model_name),
                model_name=model_name,
                model_family=model_name,
                candidate_name=representation,
                feature_family="proxy",
                experiment_bundle="legacy_rifl_item_proxy_book_family",
                dataset_scope="CCM",
                source_mix="original_book_only",
                primary_metric_name="val_mae_mean",
                primary_metric_value=raw["outer_MAE_mean"],
                primary_metric_direction="lower",
                val_mae_mean=raw["outer_MAE_mean"],
                val_mae_std=raw["outer_MAE_std"],
                val_rmse_mean=raw["outer_RMSE_mean"],
                val_r2_mean=raw["outer_R2_mean"],
                overfit_gap_mae_mean=raw["overfit_gap_MAE"],
                selected_model_counts=raw["selected_model_counts"],
                rows=rows_count,
                families=families,
                source_file=rel_path(path),
                notes="Legacy CCM book-only family-level proxy feature comparison.",
            )
        )
    return records


def load_elasticnet_all_targets(count_lookup: dict[str, dict[str, int]]) -> list[dict[str, object]]:
    path = OUTPUTS / "elasticnet_frozen" / "elasticnet_frozen_all_targets_summary.csv"
    rows_count, families = bucket_rows_and_families(count_lookup, "family_book_only")
    records: list[dict[str, object]] = []
    for raw in load_csv(path).to_dict(orient="records"):
        representation = str(raw["feature_set"])
        model_name = str(raw["model"])
        feature_family = "embedding" if "frozen" in representation else "numeric"
        records.append(
            make_row(
                data_owner="my_data",
                primary_bucket="my_data_ccm_book_only",
                secondary_bucket="legacy_family_book_all_targets",
                analysis_family="regression",
                result_status="supporting",
                comparison_group=f"my_data_ccm_book_only::regression::all_targets::{raw['target']}",
                target=raw["target"],
                split_protocol="grouped_cv",
                evaluation_level="family",
                representation=representation,
                representation_category=infer_representation_category(representation, feature_family, model_name),
                model_name=model_name,
                model_family=model_name,
                candidate_name=representation,
                feature_family=feature_family,
                experiment_bundle="legacy_elasticnet_frozen_all_targets",
                dataset_scope="CCM",
                source_mix="original_book_only",
                primary_metric_name="val_mae_mean",
                primary_metric_value=raw["outer_MAE_mean"],
                primary_metric_direction="lower",
                val_mae_mean=raw["outer_MAE_mean"],
                val_mae_std=raw["outer_MAE_std"],
                val_rmse_mean=raw["outer_RMSE_mean"],
                val_r2_mean=raw["outer_R2_mean"],
                overfit_gap_mae_mean=raw["overfit_gap_MAE"],
                rows=rows_count,
                families=families,
                source_file=rel_path(path),
                notes="Legacy CCM book-only family-level all-target ElasticNet summary.",
            )
        )
    return records


def load_original_slices(count_lookup: dict[str, dict[str, int]]) -> list[dict[str, object]]:
    files = [
        OUTPUTS / "slice_rankings" / "ccm_book_only_leaderboard_all.csv",
        OUTPUTS / "slice_rankings" / "ccm_block_only_leaderboard_all.csv",
        OUTPUTS / "slice_rankings" / "ccm_book_and_block_leaderboard_all.csv",
        OUTPUTS / "slice_rankings" / "kfp_block_only_leaderboard_all.csv",
        OUTPUTS / "slice_rankings" / "ccm_kfp_block_only_leaderboard_all.csv",
        OUTPUTS / "slice_rankings" / "ccm_kfp_leaderboard_all.csv",
    ]
    records: list[dict[str, object]] = []
    for path in files:
        for raw in load_csv(path).to_dict(orient="records"):
            slice_name = str(raw["slice"])
            rows_count, families = bucket_rows_and_families(count_lookup, slice_name)
            records.append(
                make_row(
                    data_owner="my_data",
                    primary_bucket=slice_bucket(slice_name),
                    secondary_bucket="raw_transcript_slices",
                    analysis_family="regression",
                    result_status=slice_status(slice_name),
                    comparison_group=f"{slice_bucket(slice_name)}::regression::transcript",
                    target="RIFL_Total",
                    split_protocol="grouped_cv",
                    evaluation_level="transcript",
                    representation=str(raw["candidate"]),
                    representation_category=infer_representation_category(str(raw["candidate"]), str(raw["feature_type"]), str(raw["dominant_head"])),
                    model_name=str(raw["dominant_head"]),
                    model_family=str(raw["dominant_head"]),
                    candidate_name=str(raw["candidate"]),
                    feature_family=str(raw["feature_type"]),
                    experiment_bundle="original_raw_slice_rankings",
                    dataset_scope="CCM+KFP" if "kfp" in slice_name else ("KFP" if slice_name.startswith("kfp") else "CCM"),
                    source_mix="original_raw_transcripts",
                    primary_metric_name="val_mae_mean",
                    primary_metric_value=raw["val_mae_mean"],
                    primary_metric_direction="lower",
                    val_mae_mean=raw["val_mae_mean"],
                    val_mae_std=raw["val_mae_std"],
                    val_rmse_mean=raw["val_rmse_mean"],
                    val_r2_mean=raw["val_r2_mean"],
                    train_mae_mean=raw["train_mae_mean"],
                    overfit_gap_mae_mean=raw["overfit_gap_mae_mean"],
                    rows=rows_count,
                    families=families,
                    selected_model_counts=raw.get("selected_model_counts", ""),
                    source_file=rel_path(path),
                    notes=f"Raw transcript slice benchmark for {slice_name}.",
                )
            )
    return records


def load_bookstyle_variants(count_lookup: dict[str, dict[str, int]]) -> list[dict[str, object]]:
    configs = [
        (
            OUTPUTS / "block_to_book_style_experiment" / "all_slice_leaderboards.csv",
            "block_to_book_style_v1",
            "block_to_book_v1",
            "converted_block_bookstyle_v1",
        ),
        (
            OUTPUTS / "block_to_book_style_experiment_v2" / "all_slice_leaderboards.csv",
            "block_to_book_style_v2",
            "block_to_book_v2",
            "converted_block_bookstyle_v2",
        ),
    ]
    records: list[dict[str, object]] = []
    for path, bundle, secondary_bucket, source_mix in configs:
        for raw in load_csv(path).to_dict(orient="records"):
            slice_name = str(raw["slice"])
            rows_count, families = bucket_rows_and_families(count_lookup, slice_name)
            records.append(
                make_row(
                    data_owner="my_data",
                    primary_bucket="supporting_other_slices",
                    secondary_bucket=secondary_bucket,
                    analysis_family="regression",
                    result_status="sensitivity",
                    comparison_group=f"supporting_other_slices::regression::{secondary_bucket}",
                    target="RIFL_Total",
                    split_protocol="grouped_cv",
                    evaluation_level="transcript",
                    representation=str(raw["candidate"]),
                    representation_category=infer_representation_category(str(raw["candidate"]), str(raw["feature_type"]), str(raw["dominant_head"])),
                    model_name=str(raw["dominant_head"]),
                    model_family=str(raw["dominant_head"]),
                    candidate_name=str(raw["candidate"]),
                    feature_family=str(raw["feature_type"]),
                    experiment_bundle=bundle,
                    dataset_scope="CCM+KFP" if "kfp" in slice_name else ("KFP" if slice_name.startswith("kfp") else "CCM"),
                    source_mix=source_mix,
                    primary_metric_name="val_mae_mean",
                    primary_metric_value=raw["val_mae_mean"],
                    primary_metric_direction="lower",
                    val_mae_mean=raw["val_mae_mean"],
                    val_mae_std=raw["val_mae_std"],
                    val_rmse_mean=raw["val_rmse_mean"],
                    val_r2_mean=raw["val_r2_mean"],
                    train_mae_mean=raw["train_mae_mean"],
                    overfit_gap_mae_mean=raw["overfit_gap_mae_mean"],
                    rows=rows_count,
                    families=families,
                    selected_model_counts=raw.get("selected_model_counts", ""),
                    source_file=rel_path(path),
                    notes=f"Block-to-book conversion sensitivity run ({secondary_bucket}).",
                )
            )
    return records


def load_combined_top2(count_lookup: dict[str, dict[str, int]]) -> list[dict[str, object]]:
    path = OUTPUTS / "combined_top2_models" / "model_summary.csv"
    rows_count, families = bucket_rows_and_families(count_lookup, "ccm_kfp")
    records: list[dict[str, object]] = []
    for raw in load_csv(path).to_dict(orient="records"):
        candidate = str(raw["model"])
        records.append(
            make_row(
                data_owner="my_data",
                primary_bucket="my_data_ccm_and_kfp",
                secondary_bucket="combined_numeric_rerun",
                analysis_family="regression",
                result_status="main",
                comparison_group="my_data_ccm_and_kfp::regression::transcript",
                target="RIFL_Total",
                split_protocol="grouped_cv",
                evaluation_level="transcript",
                representation="numeric_engineered",
                representation_category="numeric",
                model_name=candidate,
                model_family=candidate,
                candidate_name=candidate,
                feature_family="numeric",
                experiment_bundle="combined_top2_numeric_rerun",
                dataset_scope="CCM+KFP",
                source_mix="usable_combined_transcript_rows",
                primary_metric_name="val_mae_mean",
                primary_metric_value=raw["val_mae_mean"],
                primary_metric_direction="lower",
                val_mae_mean=raw["val_mae_mean"],
                val_mae_std=raw["val_mae_std"],
                val_rmse_mean=raw["val_rmse_mean"],
                val_r2_mean=raw["val_r2_mean"],
                train_mae_mean=raw["train_mae_mean"],
                overfit_gap_mae_mean=raw["overfit_gap_mae_mean"],
                rows=rows_count,
                families=families,
                source_file=rel_path(path),
                notes="Dyad-corrected combined CCM+KFP transcript-level numeric rerun.",
            )
        )
    return records


def load_regime_screening(count_lookup: dict[str, dict[str, int]]) -> list[dict[str, object]]:
    path = OUTPUTS / "ccm_kfp_exhaustive_search" / "regime_screening.csv"
    rows_count, families = bucket_rows_and_families(count_lookup, "ccm_kfp")
    records: list[dict[str, object]] = []
    for raw in load_csv(path).to_dict(orient="records"):
        representation = str(raw["feature_set"])
        model_name = str(raw["dominant_model"])
        regime = str(raw["regime"])
        records.append(
            make_row(
                data_owner="my_data",
                primary_bucket="supporting_other_slices",
                secondary_bucket="combined_regime_screening",
                analysis_family="regression",
                result_status="screening",
                comparison_group="supporting_other_slices::regression::regime_screening",
                target="RIFL_Total",
                split_protocol="grouped_cv",
                evaluation_level="transcript",
                representation=representation,
                representation_category=infer_representation_category(representation, str(raw["feature_type"]), model_name),
                model_name=model_name,
                model_family=model_name,
                candidate_name=regime,
                feature_family=str(raw["feature_type"]),
                experiment_bundle="ccm_kfp_regime_screening",
                dataset_scope="CCM+KFP",
                source_mix=regime,
                primary_metric_name="val_mae_mean",
                primary_metric_value=raw["val_mae_mean"],
                primary_metric_direction="lower",
                val_mae_mean=raw["val_mae_mean"],
                val_mae_std=raw["val_mae_std"],
                val_rmse_mean=raw["val_rmse_mean"],
                val_r2_mean=raw["val_r2_mean"],
                overfit_gap_mae_mean=raw["overfit_gap_mae_mean"],
                rows=rows_count,
                families=families,
                selected_model_counts=raw.get("selected_model_counts", ""),
                source_file=rel_path(path),
                notes="Fast combined CCM+KFP regime screening table.",
            )
        )
    return records


def load_quick_best_transcript(count_lookup: dict[str, dict[str, int]]) -> list[dict[str, object]]:
    preferred_path = OUTPUTS / "ccm_kfp_quick_best" / "transcript_results.csv"
    fallback_path = OUTPUTS / "ccm_kfp_quick_best" / "transcript_partial_results.csv"
    path = preferred_path if preferred_path.exists() else fallback_path
    if not path.exists():
        return []
    rows_count, families = bucket_rows_and_families(count_lookup, "ccm_kfp")
    records: list[dict[str, object]] = []
    is_current_full_rerun = path == preferred_path
    for raw in load_csv(path).to_dict(orient="records"):
        representation = str(raw["feature_set"])
        model_name = str(raw["dominant_model"])
        records.append(
            make_row(
                data_owner="my_data",
                primary_bucket="my_data_ccm_and_kfp",
                secondary_bucket="combined_targeted_transcript" if is_current_full_rerun else "combined_targeted_transcript_partial",
                analysis_family="regression",
                result_status="main" if is_current_full_rerun else "partial",
                comparison_group="my_data_ccm_and_kfp::regression::transcript",
                target="RIFL_Total",
                split_protocol="grouped_cv",
                evaluation_level="transcript",
                representation=representation,
                representation_category=infer_representation_category(representation, "embedding", model_name),
                model_name=model_name,
                model_family=model_name,
                candidate_name=representation,
                feature_family="embedding_or_hybrid",
                experiment_bundle="ccm_kfp_transcript_targeted",
                dataset_scope="CCM+KFP",
                source_mix="ccm_v1__kfp_v1",
                primary_metric_name="val_mae_mean",
                primary_metric_value=raw["val_mae_mean"],
                primary_metric_direction="lower",
                val_mae_mean=raw["val_mae_mean"],
                val_rmse_mean=raw["val_rmse_mean"],
                val_r2_mean=raw["val_r2_mean"],
                rows=rows_count,
                families=families,
                source_file=rel_path(path),
                notes=(
                    "Fresh transcript-level rerun on the screened combined regime."
                    if is_current_full_rerun
                    else "Partial transcript-level rerun on the screened combined regime."
                ),
            )
        )
    return records


def load_family_probe(count_lookup: dict[str, dict[str, int]]) -> list[dict[str, object]]:
    preferred_path = OUTPUTS / "ccm_kfp_quick_best" / "family_results.csv"
    fallback_path = OUTPUTS / "ccm_kfp_family_probe" / "family_probe_results.csv"
    path = preferred_path if preferred_path.exists() else fallback_path
    if not path.exists():
        return []
    rows_count, families = bucket_rows_and_families(count_lookup, "family_ccm_kfp")
    records: list[dict[str, object]] = []
    for raw in load_csv(path).to_dict(orient="records"):
        representation = str(raw["feature_set"])
        model_name = str(raw["dominant_model"])
        records.append(
            make_row(
                data_owner="my_data",
                primary_bucket="my_data_ccm_and_kfp",
                secondary_bucket="combined_family_probe",
                analysis_family="regression",
                result_status="main",
                comparison_group="my_data_ccm_and_kfp::regression::family",
                target="RIFL_Total",
                split_protocol="grouped_cv",
                evaluation_level="family",
                representation=representation,
                representation_category=infer_representation_category(representation, "family_hybrid", model_name),
                model_name=model_name,
                model_family=model_name,
                candidate_name=representation,
                feature_family="family_hybrid",
                experiment_bundle="ccm_kfp_family_probe",
                dataset_scope="CCM+KFP",
                source_mix="ccm_v1__kfp_v1",
                primary_metric_name="val_mae_mean",
                primary_metric_value=raw["val_mae_mean"],
                primary_metric_direction="lower",
                val_mae_mean=raw["val_mae_mean"],
                val_mae_std=raw["val_mae_std"],
                val_rmse_mean=raw["val_rmse_mean"],
                val_r2_mean=raw["val_r2_mean"],
                train_mae_mean=raw["train_mae_mean"],
                rows=rows_count,
                families=families,
                selected_model_counts=raw.get("selected_model_counts", ""),
                source_file=rel_path(path),
                notes=(
                    "Fresh family-level quick-best rerun on the best current combined CCM+KFP regime."
                    if path == preferred_path
                    else "Family-level probe on the best current combined CCM+KFP regime."
                ),
            )
        )
    return records


def load_family_all_targets(count_lookup: dict[str, dict[str, int]]) -> list[dict[str, object]]:
    path = OUTPUTS / "ccm_kfp_family_all_targets" / "family_all_targets_summary.csv"
    rows_count, families = bucket_rows_and_families(count_lookup, "family_ccm_kfp")
    records: list[dict[str, object]] = []
    for raw in load_csv(path).to_dict(orient="records"):
        representation = str(raw["feature_set"])
        model_name = str(raw["dominant_model"])
        records.append(
            make_row(
                data_owner="my_data",
                primary_bucket="my_data_ccm_and_kfp",
                secondary_bucket="combined_family_all_targets",
                analysis_family="regression",
                result_status="main",
                comparison_group=f"my_data_ccm_and_kfp::regression::all_targets::{raw['target']}",
                target=raw["target"],
                split_protocol="grouped_cv",
                evaluation_level="family",
                representation=representation,
                representation_category=infer_representation_category(representation, "family_hybrid", model_name),
                model_name=model_name,
                model_family=model_name,
                candidate_name=representation,
                feature_family="family_hybrid",
                experiment_bundle="ccm_kfp_family_all_targets",
                dataset_scope="CCM+KFP",
                source_mix="ccm_v1__kfp_v1",
                primary_metric_name="val_mae_mean",
                primary_metric_value=raw["val_mae_mean"],
                primary_metric_direction="lower",
                val_mae_mean=raw["val_mae_mean"],
                val_mae_std=raw["val_mae_std"],
                val_rmse_mean=raw["val_rmse_mean"],
                val_r2_mean=raw["val_r2_mean"],
                train_mae_mean=raw["train_mae_mean"],
                rows=rows_count,
                families=families,
                selected_model_counts=raw.get("selected_model_counts", ""),
                source_file=rel_path(path),
                notes="All-target family-level extension of the current best combined family setup.",
            )
        )
    return records


def dominant_model_from_counts(value: object) -> str:
    text = str(value).strip()
    if not text:
        return ""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text
    if not isinstance(parsed, dict) or not parsed:
        return text
    return str(max(parsed.items(), key=lambda item: (item[1], item[0]))[0])


def load_final_targeted_sweeps(count_lookup: dict[str, dict[str, int]]) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []

    action_path = OUTPUTS / "final_targeted_sweeps" / "supervisor_action_subset_best_by_source.csv"
    if action_path.exists():
        bucket_rows, bucket_families = bucket_rows_and_families(count_lookup, "supervisor_ccm_book_action_subset")
        for raw in load_csv(action_path).to_dict(orient="records"):
            embedding_source = str(raw["embedding_source"])
            actual_pca = int(raw["pca_components"])
            representation = f"{embedding_source} + PCA" if actual_pca > 0 else f"{embedding_source} raw"
            records.append(
                make_row(
                    data_owner="supervisor",
                    primary_bucket="supervisor_ccm_book_action_subset",
                    secondary_bucket="supervisor_action_subset_targeted_sweep",
                    analysis_family="regression",
                    result_status="sensitivity",
                    comparison_group="supervisor_ccm_book_action_subset::regression::fixed_split",
                    target="RIFL_avg",
                    split_protocol="fixed_train_val_test",
                    evaluation_level="transcript",
                    representation=representation,
                    representation_category="embedding",
                    model_name=str(raw["candidate_name"]),
                    model_family=str(raw["model_family"]),
                    candidate_name=embedding_source,
                    feature_family="embedding",
                    experiment_bundle="final_targeted_action_subset_sweep",
                    dataset_scope="ccm_book_action_subset",
                    source_mix="supervisor_provided_split",
                    pca_components=actual_pca,
                    requested_pca_components=int(raw["requested_pca_components"]),
                    best_params=raw["best_params"],
                    primary_metric_name="test_mae",
                    primary_metric_value=raw["test_mae"],
                    primary_metric_direction="lower",
                    val_mae_mean=raw["val_mae"],
                    test_mae=raw["test_mae"],
                    test_rmse=raw["test_rmse"],
                    test_r2=raw["test_r2"],
                    rows=bucket_rows,
                    families=bucket_families,
                    coverage_rows=raw["coverage_rows"],
                    train_rows=raw["train_rows"],
                    val_rows=raw["val_rows"],
                    test_rows=raw["test_rows"],
                    source_file=rel_path(action_path),
                    notes="Final targeted action-subset sweep. Preserved as a sensitivity result because it did not beat the frozen benchmark headline.",
                )
            )

    family_path = OUTPUTS / "final_targeted_sweeps" / "combined_family_targeted_summary.csv"
    if family_path.exists():
        rows_count, families = bucket_rows_and_families(count_lookup, "family_ccm_kfp")
        for raw in load_csv(family_path).to_dict(orient="records"):
            dominant_model = dominant_model_from_counts(raw.get("selected_model_counts", ""))
            records.append(
                make_row(
                    data_owner="my_data",
                    primary_bucket="my_data_ccm_and_kfp",
                    secondary_bucket="combined_family_targeted_final_sweep",
                    analysis_family="regression",
                    result_status="main",
                    comparison_group="my_data_ccm_and_kfp::regression::family",
                    target="RIFL_Total",
                    split_protocol="grouped_cv",
                    evaluation_level="family",
                    representation=str(raw["feature_set"]),
                    representation_category=infer_representation_category(str(raw["feature_set"]), "family_hybrid", dominant_model),
                    model_name=dominant_model,
                    model_family=dominant_model,
                    candidate_name=str(raw["feature_set"]),
                    feature_family="family_hybrid",
                    experiment_bundle="final_targeted_family_sweep",
                    dataset_scope="CCM+KFP",
                    source_mix="ccm_v1__kfp_v1",
                    primary_metric_name="val_mae_mean",
                    primary_metric_value=raw["val_mae_mean"],
                    primary_metric_direction="lower",
                    val_mae_mean=raw["val_mae_mean"],
                    val_mae_std=raw["val_mae_std"],
                    val_rmse_mean=raw["val_rmse_mean"],
                    val_r2_mean=raw["val_r2_mean"],
                    train_mae_mean=raw["train_mae_mean"],
                    rows=rows_count,
                    families=families,
                    selected_model_counts=raw.get("selected_model_counts", ""),
                    source_file=rel_path(family_path),
                    notes="Final targeted family-level sweep on the dyad-corrected combined CCM+KFP dataset. This supersedes the earlier family headline result.",
                )
            )

    return records


def load_ordinal_summaries() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for path in sorted((OUTPUTS / "ccm_kfp_ordinal").glob("*_summary.json")):
        raw = load_json(path)
        label_scheme = str(raw["label_scheme"])
        evaluation_level = str(raw["evaluation_level"])
        representation = str(raw["feature_set"])
        records.append(
            make_row(
                data_owner="my_data",
                primary_bucket="my_data_ccm_and_kfp",
                secondary_bucket=f"combined_ordinal_{label_scheme}",
                analysis_family="ordinal_classification",
                result_status="main" if label_scheme == "fixed_3bin" else "sensitivity",
                comparison_group=f"my_data_ccm_and_kfp::ordinal::{label_scheme}",
                target="RIFL_Total",
                split_protocol="stratified_grouped_cv",
                evaluation_level=evaluation_level,
                representation=representation,
                representation_category=infer_representation_category(representation, "ordinal", "ordinal_logistic"),
                model_name=str(raw["winning_model_counts"]),
                model_family="ordinal_model_search",
                candidate_name=representation,
                feature_family="ordinal_features",
                experiment_bundle="ccm_kfp_ordinal",
                dataset_scope="CCM+KFP",
                source_mix=str(raw["regime"]),
                label_scheme=label_scheme,
                primary_metric_name="quadratic_weighted_kappa_mean",
                primary_metric_value=raw["quadratic_weighted_kappa_mean"],
                primary_metric_direction="higher",
                quadratic_weighted_kappa_mean=raw["quadratic_weighted_kappa_mean"],
                quadratic_weighted_kappa_std=raw["quadratic_weighted_kappa_std"],
                balanced_accuracy_mean=raw["balanced_accuracy_mean"],
                balanced_accuracy_std=raw["balanced_accuracy_std"],
                macro_f1_mean=raw["macro_f1_mean"],
                macro_f1_std=raw["macro_f1_std"],
                recall_low_mean=raw["recall_low_mean"],
                recall_medium_mean=raw["recall_medium_mean"],
                recall_high_mean=raw["recall_high_mean"],
                rows=raw["rows"],
                families=raw["families"],
                selected_model_counts=raw["winning_model_counts"],
                source_file=rel_path(path),
                notes="Ordinal classification extension on the cleaned combined CCM+KFP dataset.",
            )
        )
    return records


def load_supervisor_results(count_lookup: dict[str, dict[str, int]]) -> list[dict[str, object]]:
    path = OUTPUTS / "supervisor_split_benchmark" / "benchmark_results.csv"
    records: list[dict[str, object]] = []
    bucket_map = {
        "full_set": "supervisor_full_set",
        "ccm_book_action_subset": "supervisor_ccm_book_action_subset",
    }
    for raw in load_csv(path).to_dict(orient="records"):
        scope = str(raw["dataset_scope"])
        primary_bucket = bucket_map[scope]
        bucket_rows, bucket_families = bucket_rows_and_families(count_lookup, primary_bucket)
        embedding_source = str(raw["embedding_source"])
        actual_pca = int(raw["pca_components"])
        requested_pca = int(raw["requested_pca_components"])
        raw_representation_variant = raw.get("representation_variant")
        representation_variant = (
            str(raw_representation_variant).strip()
            if raw_representation_variant is not None and not pd.isna(raw_representation_variant)
            else ("pca" if actual_pca > 0 else "raw")
        )
        raw_representation_label = raw.get("representation_label")
        representation = (
            str(raw_representation_label).strip()
            if raw_representation_label is not None and not pd.isna(raw_representation_label)
            else (f"{embedding_source} + PCA" if actual_pca > 0 else f"{embedding_source} raw")
        )
        raw_feature_selector = raw.get("feature_selector")
        feature_selector = (
            str(raw_feature_selector).strip()
            if raw_feature_selector is not None and not pd.isna(raw_feature_selector)
            else ""
        )
        result_status = "sensitivity" if representation_variant == "pca" else "main"
        if feature_selector:
            note = "Supervisor fixed-split benchmark result using top-275 feature selection on the provided embeddings."
        elif actual_pca == 0:
            note = "Supervisor fixed-split full-grid benchmark result with the raw embedding representation."
        else:
            note = "Supervisor fixed-split full-grid benchmark sensitivity run using PCA-reduced embeddings."
        records.append(
            make_row(
                data_owner="supervisor",
                primary_bucket=primary_bucket,
                secondary_bucket=f"supervisor_fixed_split_{scope}",
                analysis_family="regression",
                result_status=result_status,
                comparison_group=f"{primary_bucket}::regression::fixed_split",
                target="RIFL_avg",
                split_protocol="fixed_train_val_test",
                evaluation_level="transcript",
                representation=representation,
                representation_category="embedding",
                model_name=str(raw["best_candidate_name"]),
                model_family=str(raw["model_family"]),
                candidate_name=embedding_source,
                feature_family="embedding",
                experiment_bundle="supervisor_split_benchmark",
                dataset_scope=scope,
                source_mix="supervisor_provided_split",
                pca_components=actual_pca,
                requested_pca_components=requested_pca,
                best_params=raw["best_params"],
                primary_metric_name="test_mae",
                primary_metric_value=raw["test_mae"],
                primary_metric_direction="lower",
                val_mae_mean=raw["val_mae"],
                test_mae=raw["test_mae"],
                test_rmse=raw["test_rmse"],
                test_r2=raw["test_r2"],
                rows=bucket_rows,
                families=bucket_families,
                coverage_rows=raw["coverage_rows"],
                train_rows=raw["train_rows"],
                val_rows=raw["val_rows"],
                test_rows=raw["test_rows"],
                source_file=rel_path(path),
                notes=note,
            )
        )
    return records


def finalize_master(rows: Iterable[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(list(rows), columns=MASTER_COLUMNS)
    if df.empty:
        return df

    def rank_group(group: pd.DataFrame) -> pd.DataFrame:
        metric_direction = str(group["primary_metric_direction"].iloc[0])
        ascending = metric_direction != "higher"
        metric = pd.to_numeric(group["primary_metric_value"], errors="coerce")
        sortable = group.assign(_metric=metric, _name=group["candidate_name"].astype(str))
        sortable = sortable.sort_values(["_metric", "_name"], ascending=[ascending, True], na_position="last").copy()
        sortable["rank_within_group"] = range(1, len(sortable) + 1)
        sortable["winner_within_group"] = sortable["rank_within_group"].eq(1)
        return sortable.drop(columns=["_metric", "_name"])

    ranked_groups = []
    for _, group in df.groupby("comparison_group", dropna=False, sort=False):
        ranked_groups.append(rank_group(group))
    df = pd.concat(ranked_groups, ignore_index=True)

    df["primary_bucket_order"] = df["primary_bucket"].map(PRIMARY_BUCKET_ORDER).fillna(99)
    df["status_order"] = df["result_status"].map(
        {"main": 1, "supporting": 2, "sensitivity": 3, "partial": 4, "screening": 5}
    ).fillna(99)
    df["target_order"] = df["target"].map(lambda value: 0 if value == "RIFL_Total" else (1 if value == "RIFL_avg" else 2))
    df = df.sort_values(
        ["primary_bucket_order", "analysis_family", "secondary_bucket", "status_order", "target_order", "rank_within_group", "candidate_name"],
        kind="stable",
    ).drop(columns=["primary_bucket_order", "status_order", "target_order"])
    return df


def select_best_row(df: pd.DataFrame, *, metric: str, direction: str, filters: dict[str, object]) -> pd.Series | None:
    subset = df.copy()
    for key, value in filters.items():
        if isinstance(value, (set, list, tuple)):
            subset = subset[subset[key].isin(value)]
        else:
            subset = subset[subset[key] == value]
    metric_values = pd.to_numeric(subset[metric], errors="coerce")
    subset = subset.loc[metric_values.notna()].copy()
    if subset.empty:
        return None
    subset["_metric"] = pd.to_numeric(subset[metric], errors="coerce")
    ascending = direction != "higher"
    subset = subset.sort_values(["_metric", "candidate_name"], ascending=[ascending, True], kind="stable")
    return subset.iloc[0]


def build_summary(master_df: pd.DataFrame) -> pd.DataFrame:
    summary_rows: list[dict[str, object]] = []

    def append_summary(summary_section: str, summary_label: str, summary_note: str, row: pd.Series | None) -> None:
        if row is None:
            return
        record = row.to_dict()
        record.pop("_metric", None)
        record["summary_section"] = summary_section
        record["summary_label"] = summary_label
        record["summary_note"] = summary_note
        summary_rows.append(record)

    my_buckets = [
        "my_data_ccm_book_only",
        "my_data_ccm_book_and_block",
        "my_data_ccm_and_kfp",
    ]
    supervisor_buckets = [
        "supervisor_full_set",
        "supervisor_ccm_book_action_subset",
    ]

    for bucket in my_buckets:
        append_summary(
            "best_current_main",
            bucket,
            "Best current regression result for this thesis bucket.",
            select_best_row(
                master_df,
                metric="val_mae_mean",
                direction="lower",
                filters={
                    "primary_bucket": bucket,
                    "analysis_family": "regression",
                    "target": "RIFL_Total",
                    "split_protocol": "grouped_cv",
                    "result_status": "main",
                },
            ),
        )

    for bucket in supervisor_buckets:
        append_summary(
            "best_current_main",
            bucket,
            "Best current supervisor fixed-split result for this scope.",
            select_best_row(
                master_df,
                metric="test_mae",
                direction="lower",
                filters={
                    "primary_bucket": bucket,
                    "analysis_family": "regression",
                    "target": "RIFL_avg",
                    "split_protocol": "fixed_train_val_test",
                    "result_status": {"main", "sensitivity"},
                },
            ),
        )

    for bucket in my_buckets:
        append_summary(
            "best_numeric_vs_embedding",
            f"{bucket}__numeric",
            "Best numeric-style regression result within this thesis bucket.",
            select_best_row(
                master_df,
                metric="val_mae_mean",
                direction="lower",
                filters={
                    "primary_bucket": bucket,
                    "analysis_family": "regression",
                    "target": "RIFL_Total",
                    "split_protocol": "grouped_cv",
                    "representation_category": "numeric",
                },
            ),
        )
        append_summary(
            "best_numeric_vs_embedding",
            f"{bucket}__embedding",
            "Best embedding-style regression result within this thesis bucket.",
            select_best_row(
                master_df,
                metric="val_mae_mean",
                direction="lower",
                filters={
                    "primary_bucket": bucket,
                    "analysis_family": "regression",
                    "target": "RIFL_Total",
                    "split_protocol": "grouped_cv",
                    "representation_category": "embedding",
                },
            ),
        )

    append_summary(
        "combined_ccm_kfp_regression",
        "best_family_level",
        "Best family-level combined CCM+KFP regression result.",
        select_best_row(
            master_df,
            metric="val_mae_mean",
            direction="lower",
            filters={
                "primary_bucket": "my_data_ccm_and_kfp",
                "analysis_family": "regression",
                "target": "RIFL_Total",
                "split_protocol": "grouped_cv",
                "evaluation_level": "family",
                "result_status": "main",
            },
        ),
    )
    append_summary(
        "combined_ccm_kfp_regression",
        "best_transcript_level",
        "Best transcript-level combined CCM+KFP regression result.",
        select_best_row(
            master_df,
            metric="val_mae_mean",
            direction="lower",
            filters={
                "primary_bucket": "my_data_ccm_and_kfp",
                "analysis_family": "regression",
                "target": "RIFL_Total",
                "split_protocol": "grouped_cv",
                "evaluation_level": "transcript",
                "result_status": "main",
            },
        ),
    )

    append_summary(
        "combined_ccm_kfp_ordinal",
        "best_fixed_3bin",
        "Best fixed-bin ordinal classification result on the combined CCM+KFP dataset.",
        select_best_row(
            master_df,
            metric="quadratic_weighted_kappa_mean",
            direction="higher",
            filters={
                "primary_bucket": "my_data_ccm_and_kfp",
                "analysis_family": "ordinal_classification",
                "label_scheme": "fixed_3bin",
            },
        ),
    )
    append_summary(
        "combined_ccm_kfp_ordinal",
        "best_quantile_3bin",
        "Best quantile-bin ordinal sensitivity result on the combined CCM+KFP dataset.",
        select_best_row(
            master_df,
            metric="quadratic_weighted_kappa_mean",
            direction="higher",
            filters={
                "primary_bucket": "my_data_ccm_and_kfp",
                "analysis_family": "ordinal_classification",
                "label_scheme": "quantile_3bin",
            },
        ),
    )

    summary_df = pd.DataFrame(summary_rows)
    if summary_df.empty:
        return summary_df

    summary_df["summary_section_order"] = summary_df["summary_section"].map(
        {
            "best_current_main": 1,
            "best_numeric_vs_embedding": 2,
            "combined_ccm_kfp_regression": 3,
            "combined_ccm_kfp_ordinal": 4,
        }
    ).fillna(99)
    summary_df["bucket_order"] = summary_df["primary_bucket"].map(PRIMARY_BUCKET_ORDER).fillna(99)
    summary_df = summary_df.sort_values(
        ["summary_section_order", "bucket_order", "summary_label"],
        kind="stable",
    ).drop(columns=["summary_section_order", "bucket_order"])
    return summary_df


def build_ccm_kfp_regression_vs_ordinal(master_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for evaluation_level in ["transcript", "family"]:
        regression_row = select_best_row(
            master_df,
            metric="val_mae_mean",
            direction="lower",
            filters={
                "primary_bucket": "my_data_ccm_and_kfp",
                "analysis_family": "regression",
                "target": "RIFL_Total",
                "split_protocol": "grouped_cv",
                "evaluation_level": evaluation_level,
                "result_status": "main",
            },
        )
        fixed_row = select_best_row(
            master_df,
            metric="quadratic_weighted_kappa_mean",
            direction="higher",
            filters={
                "primary_bucket": "my_data_ccm_and_kfp",
                "analysis_family": "ordinal_classification",
                "evaluation_level": evaluation_level,
                "label_scheme": "fixed_3bin",
            },
        )
        quantile_row = select_best_row(
            master_df,
            metric="quadratic_weighted_kappa_mean",
            direction="higher",
            filters={
                "primary_bucket": "my_data_ccm_and_kfp",
                "analysis_family": "ordinal_classification",
                "evaluation_level": evaluation_level,
                "label_scheme": "quantile_3bin",
            },
        )

        row: dict[str, object] = {
            "dataset": "dyad_corrected_combined_ccm_kfp",
            "target": "RIFL_Total",
            "evaluation_level": evaluation_level,
            "grouping_note": "family-grouped CV; KFP restricted to Dyad 3/4",
        }

        if regression_row is not None:
            regression = regression_row.to_dict()
            row.update(
                {
                    "regression_representation": regression["representation"],
                    "regression_model_family": regression["model_family"],
                    "regression_primary_metric": regression["primary_metric_name"],
                    "regression_primary_metric_value": regression["primary_metric_value"],
                    "regression_val_mae_mean": regression["val_mae_mean"],
                    "regression_val_rmse_mean": regression["val_rmse_mean"],
                    "regression_val_r2_mean": regression["val_r2_mean"],
                    "regression_source_file": regression["source_file"],
                }
            )

        if fixed_row is not None:
            fixed = fixed_row.to_dict()
            row.update(
                {
                    "fixed_3bin_representation": fixed["representation"],
                    "fixed_3bin_model_family": fixed["model_family"],
                    "fixed_3bin_qwk": fixed["quadratic_weighted_kappa_mean"],
                    "fixed_3bin_balanced_accuracy": fixed["balanced_accuracy_mean"],
                    "fixed_3bin_macro_f1": fixed["macro_f1_mean"],
                    "fixed_3bin_source_file": fixed["source_file"],
                }
            )

        if quantile_row is not None:
            quantile = quantile_row.to_dict()
            row.update(
                {
                    "quantile_3bin_representation": quantile["representation"],
                    "quantile_3bin_model_family": quantile["model_family"],
                    "quantile_3bin_qwk": quantile["quadratic_weighted_kappa_mean"],
                    "quantile_3bin_balanced_accuracy": quantile["balanced_accuracy_mean"],
                    "quantile_3bin_macro_f1": quantile["macro_f1_mean"],
                    "quantile_3bin_source_file": quantile["source_file"],
                }
            )

        rows.append(row)

    comparison_df = pd.DataFrame(rows)
    if comparison_df.empty:
        return comparison_df
    comparison_df["evaluation_order"] = comparison_df["evaluation_level"].map({"transcript": 1, "family": 2}).fillna(99)
    comparison_df = comparison_df.sort_values("evaluation_order").drop(columns=["evaluation_order"]).reset_index(drop=True)
    return comparison_df


def best_row_text(summary_df: pd.DataFrame, summary_label: str) -> str:
    subset = summary_df[summary_df["summary_label"] == summary_label]
    if subset.empty:
        return "No result found."
    row = subset.iloc[0]
    if row["analysis_family"] == "ordinal_classification":
        return (
            f"{row['evaluation_level']} level using {row['representation']} with "
            f"{row['primary_metric_name']}={float(row['primary_metric_value']):.4f}."
        )
    metric_value = safe_float(row["primary_metric_value"])
    metric_text = f"{metric_value:.4f}" if metric_value is not None else "NA"
    return (
        f"{row['evaluation_level']} level using {row['representation']} + {row['model_family']} "
        f"with {row['primary_metric_name']}={metric_text}."
    )


def build_guide(master_df: pd.DataFrame, summary_df: pd.DataFrame, count_lookup: dict[str, dict[str, int]]) -> str:
    supervisor_meta = load_json(OUTPUTS / "supervisor_split_benchmark" / "run_metadata.json")
    final_sweep_meta_path = OUTPUTS / "final_targeted_sweeps" / "final_targeted_sweeps_metadata.json"
    final_sweep_meta = load_json(final_sweep_meta_path) if final_sweep_meta_path.exists() else {}
    bucket_counts = (
        master_df.groupby("primary_bucket")
        .size()
        .sort_index()
        .to_dict()
    )

    lines = [
        "# Thesis Results Guide",
        "",
        "## Files",
        "",
        f"- `thesis_results_master.csv`: full results catalog built from the saved experiment outputs on disk ({len(master_df)} rows).",
        f"- `thesis_results_summary.csv`: compact comparison table ({len(summary_df)} rows).",
        "- `thesis_ccm_kfp_regression_vs_ordinal.csv`: side-by-side combined CCM+KFP comparison of regression MAE versus ordinal QWK.",
        "- `thesis_results_guide.md`: this reading guide.",
        "",
        "## Buckets",
        "",
        f"- `my_data_ccm_book_only`: legacy CCM book-only work. Result rows in master: {bucket_counts.get('my_data_ccm_book_only', 0)}. Data size: {count_lookup['family_book_only']['rows']} family rows.",
        f"- `my_data_ccm_book_and_block`: raw CCM transcript work with book and block together. Result rows in master: {bucket_counts.get('my_data_ccm_book_and_block', 0)}. Data size: {count_lookup['ccm_book_and_block']['rows']} transcript rows across {count_lookup['ccm_book_and_block']['families']} families.",
        f"- `my_data_ccm_and_kfp`: combined CCM+KFP work, including transcript regression, family aggregation, and ordinal classification. Result rows in master: {bucket_counts.get('my_data_ccm_and_kfp', 0)}. Main cleaned dataset size: {count_lookup['ccm_kfp']['rows']} transcript rows across {count_lookup['ccm_kfp']['families']} families.",
        f"- `supervisor_full_set`: supervisor split benchmark on all 462 provided rows. Result rows in master: {bucket_counts.get('supervisor_full_set', 0)}.",
        f"- `supervisor_ccm_book_action_subset`: supervisor action-description CCM book subset. Result rows in master: {bucket_counts.get('supervisor_ccm_book_action_subset', 0)}.",
        "- `supporting_other_slices`: extra block-only, converted-bookstyle, and regime-screening runs kept for completeness but excluded from the compact thesis story.",
        "",
        "## Status Labels",
        "",
        "- `main`: strongest thesis-facing runs to read first.",
        "- `supporting`: useful comparisons that add context but are not the main headline result.",
        "- `sensitivity`: alternative preprocessing or label choices that test robustness.",
        "- `partial`: incomplete targeted reruns kept as evidence, not as the final headline.",
        "- `screening`: fast regime screens used to decide what was worth rerunning.",
        "",
        "## Current Snapshot Takeaways",
        "",
        f"- Best current `my_data_ccm_book_only` regression result: {best_row_text(summary_df, 'my_data_ccm_book_only')}",
        f"- Best current `my_data_ccm_book_and_block` regression result: {best_row_text(summary_df, 'my_data_ccm_book_and_block')}",
        f"- Best current `my_data_ccm_and_kfp` regression result: {best_row_text(summary_df, 'my_data_ccm_and_kfp')}",
        f"- Best current supervisor full-set result: {best_row_text(summary_df, 'supervisor_full_set')}",
        f"- Best current supervisor action-subset result: {best_row_text(summary_df, 'supervisor_ccm_book_action_subset')}",
        f"- Best ordinal fixed-bin combined result: {best_row_text(summary_df, 'best_fixed_3bin')}",
        f"- Best ordinal quantile-bin combined result: {best_row_text(summary_df, 'best_quantile_3bin')}",
        "",
        "## Comparison Rules",
        "",
        "- Do not compare `RIFL_Total` grouped-CV rows directly against supervisor `RIFL_avg` fixed-split rows.",
        "- For grouped-CV regression rows, lower `val_mae_mean` is better.",
        "- For supervisor rows, lower `test_mae` is better because model selection already happened on the validation split.",
        "- For ordinal rows, higher `quadratic_weighted_kappa_mean` is better.",
        "",
        "## Final Sweep Notes",
        "",
    ]
    if final_sweep_meta:
        lines.extend(
            [
                "- A final targeted sweep was run after freezing the earlier thesis snapshot.",
                "- The combined family-level CCM+KFP result improved and is now reflected in the current summary.",
                "- The action-subset targeted sweep did not beat the frozen supervisor benchmark headline, so it is kept as a sensitivity result only.",
                "",
            ]
        )
    lines.extend(
        [
        "## Coverage Notes",
        "",
        f"- Supervisor package size: {supervisor_meta['rows']} rows with split counts {supervisor_meta['split_counts']}.",
        f"- Supervisor embedding coverage: {supervisor_meta['embedding_coverage']}.",
        "- QC and review-table files are not merged into the performance CSVs. They stay separate, and this export only summarizes model-result outputs.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    count_lookup = build_count_lookup()
    rows: list[dict[str, object]] = []
    rows.extend(load_legacy_optimized(count_lookup))
    rows.extend(load_frozen_encoder(count_lookup))
    rows.extend(load_rifl_item_proxy(count_lookup))
    rows.extend(load_elasticnet_all_targets(count_lookup))
    rows.extend(load_original_slices(count_lookup))
    rows.extend(load_bookstyle_variants(count_lookup))
    rows.extend(load_combined_top2(count_lookup))
    rows.extend(load_regime_screening(count_lookup))
    rows.extend(load_quick_best_transcript(count_lookup))
    rows.extend(load_family_probe(count_lookup))
    rows.extend(load_family_all_targets(count_lookup))
    rows.extend(load_final_targeted_sweeps(count_lookup))
    rows.extend(load_ordinal_summaries())
    rows.extend(load_supervisor_results(count_lookup))

    master_df = finalize_master(rows)
    summary_df = build_summary(master_df)
    comparison_df = build_ccm_kfp_regression_vs_ordinal(master_df)
    guide_text = build_guide(master_df, summary_df, count_lookup)

    master_df.to_csv(MASTER_PATH, index=False)
    summary_df.to_csv(SUMMARY_PATH, index=False)
    comparison_df.to_csv(CCM_KFP_COMPARISON_PATH, index=False)
    GUIDE_PATH.write_text(guide_text, encoding="utf-8")

    print(f"Wrote {len(master_df)} master rows to {rel_path(MASTER_PATH)}")
    print(f"Wrote {len(summary_df)} summary rows to {rel_path(SUMMARY_PATH)}")
    print(f"Wrote {len(comparison_df)} comparison rows to {rel_path(CCM_KFP_COMPARISON_PATH)}")
    print(f"Wrote guide to {rel_path(GUIDE_PATH)}")


if __name__ == "__main__":
    main()
