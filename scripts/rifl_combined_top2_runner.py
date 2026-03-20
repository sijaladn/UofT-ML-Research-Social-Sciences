#!/usr/bin/env python3
"""Evaluate Ridge and ElasticNet on the combined CCM+KFP transcript dataset."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rifl_baseline import RIFL_ITEM_COLS
from rifl_baseline import compute_target_with_fold_safe_imputation
from rifl_baseline import normalize_family_id
from rifl_baseline import normalize_transcription_key
from rifl_baseline import transcript_features_from_docx

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="joblib")

NUMERIC_FEATURES = [
    "word_count_total",
    "word_count_mom",
    "word_count_child",
    "word_ratio_mom",
    "word_ratio_child",
    "question_count_total",
    "question_count_mom",
    "question_count_child",
    "question_rate",
    "inaudible_count",
    "inaudible_rate",
    "turn_count",
    "mean_latency",
    "max_latency",
    "min_latency",
    "total_duration",
    "task_is_book",
]

PRIMARY_KFP_DYADS = {3, 4}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores-path",
        default="data/score_sheets/CCM_KFP_Combined_Dataset.xlsx",
        help="Path to the combined CCM+KFP workbook.",
    )
    parser.add_argument(
        "--scores-sheet",
        default="CCM+KFP DATASET",
        help="Worksheet containing the merged CCM+KFP rows.",
    )
    parser.add_argument(
        "--scores-header-row",
        type=int,
        default=1,
        help="Zero-based header row passed to pandas.",
    )
    parser.add_argument(
        "--ccm-docx-root",
        default="data/CCM_transcripts/root_docx",
        help="Recursive root for CCM DOCX transcripts.",
    )
    parser.add_argument(
        "--kfp-docx-root",
        default="data/kfp_transcripts/oise_time4_transcripts",
        help="Recursive root for KFP DOCX transcripts.",
    )
    parser.add_argument(
        "--features-cache",
        default="outputs/combined_top2_models/transcript_features.csv",
        help="Cache for transcript-level engineered features.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/combined_top2_models",
        help="Directory for fold metrics and summary outputs.",
    )
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=4)
    return parser.parse_args()


def load_combined_scores(args: argparse.Namespace) -> pd.DataFrame:
    raw = pd.read_excel(
        Path(args.scores_path),
        sheet_name=args.scores_sheet,
        header=args.scores_header_row,
    ).copy()

    usable = raw[raw["Availability"].astype(str).str.strip().str.lower() == "usable"].copy()

    ccm = usable[usable["Cohort"].astype(str).str.upper() == "CCM"].copy()
    ccm = ccm[ccm["Transcript_Name"].notna()].copy()
    ccm["Transcription File"] = ccm["Transcript_Name"].astype(str).str.strip()

    kfp = usable[usable["Cohort"].astype(str).str.upper() == "KFP"].copy()
    kfp = kfp[kfp["Dyad"].isin(PRIMARY_KFP_DYADS)].copy()
    kfp = kfp[kfp["sibnumber"].notna()].copy()
    kfp["ID"] = kfp["ID"].map(_normalize_id_text)
    kfp["Transcription File"] = kfp.apply(
        lambda row: f"{row['ID']}_S{int(row['sibnumber'])}_Block.docx",
        axis=1,
    )

    keep_cols = [
        "Full_ID_Name",
        "Cohort",
        "ID",
        "Task",
        "Dyad",
        "sibnumber",
        "Transcription File",
        "RIFL_Total",
        *RIFL_ITEM_COLS,
    ]
    combined = pd.concat([ccm[keep_cols], kfp[keep_cols]], ignore_index=True)
    combined["source_row_id"] = combined["Full_ID_Name"].astype(str)
    combined["ID"] = combined["ID"].map(_normalize_id_text)
    combined["family_id_norm"] = combined["ID"].map(normalize_family_id)
    combined = combined[combined["family_id_norm"].astype(str).str.len() > 0].copy()
    combined = combined.reset_index(drop=True)
    return combined


def _normalize_id_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def build_docx_index(roots: list[Path]) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    duplicates = set()

    for root in roots:
        if not root.exists():
            raise FileNotFoundError(f"Transcript root not found: {root}")
        for path in sorted(root.rglob("*.docx")):
            key = normalize_transcription_key(path.stem)
            current = mapping.get(key)
            if current is None:
                mapping[key] = path
                continue

            current_is_ts = current.name.lower().endswith("_ts.docx")
            new_is_ts = path.name.lower().endswith("_ts.docx")
            if current_is_ts and not new_is_ts:
                mapping[key] = path
                continue
            if current != path and current_is_ts == new_is_ts:
                duplicates.add(key)

    if duplicates:
        preview = ", ".join(sorted(duplicates)[:20])
        raise ValueError(f"Duplicate normalized DOCX keys detected: {preview}")
    return mapping


def build_features(frame: pd.DataFrame, ccm_root: Path, kfp_root: Path) -> pd.DataFrame:
    work = frame.copy()
    work["transcription_key_norm"] = work["Transcription File"].map(normalize_transcription_key)

    docx_index = build_docx_index([ccm_root, kfp_root])
    work["docx_path"] = work["transcription_key_norm"].map(docx_index.get)

    missing = work[work["docx_path"].isna()]["Transcription File"].tolist()
    if missing:
        preview = ", ".join(missing[:10])
        raise FileNotFoundError(
            f"Missing transcripts for {len(missing)} rows. Examples: {preview}"
        )

    records: list[dict[str, Any]] = []
    for row in work.itertuples(index=False):
        task_is_book = 1 if str(row.Task).strip().upper() == "BOOK" else 0
        records.append(transcript_features_from_docx(Path(row.docx_path), task_is_book=task_is_book))

    built = pd.concat([work.reset_index(drop=True), pd.DataFrame(records)], axis=1)
    return built


def load_or_build_features(args: argparse.Namespace) -> pd.DataFrame:
    scores = load_combined_scores(args)
    cache_path = Path(args.features_cache)

    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        frame = cached.merge(scores, on="source_row_id", how="inner", suffixes=("", "_score"))
        for col in ["Cohort", "ID", "Task", "Dyad", "sibnumber", "Transcription File", "RIFL_Total", *RIFL_ITEM_COLS]:
            score_col = f"{col}_score"
            if score_col in frame.columns:
                if col in frame.columns:
                    frame[col] = frame[score_col].combine_first(frame[col])
                else:
                    frame[col] = frame[score_col]
                frame = frame.drop(columns=[score_col])
    else:
        frame = build_features(
            frame=scores,
            ccm_root=Path(args.ccm_docx_root),
            kfp_root=Path(args.kfp_docx_root),
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        selected_cols = [
            "source_row_id",
            "Full_ID_Name",
            "Cohort",
            "ID",
            "Task",
            "Dyad",
            "sibnumber",
            "Transcription File",
            "transcription_key_norm",
            "family_id_norm",
            "canonical_sequence",
        ] + NUMERIC_FEATURES
        frame.loc[:, selected_cols].to_csv(cache_path, index=False)

    if "family_id_norm" not in frame.columns:
        frame["family_id_norm"] = frame["ID"].map(normalize_family_id)

    frame["canonical_sequence"] = frame["canonical_sequence"].fillna("").astype(str)
    frame = frame[frame["family_id_norm"].astype(str).str.len() > 0].copy()
    frame = frame.reset_index(drop=True)
    return frame


def model_specs() -> list[tuple[str, Pipeline, dict[str, list[Any]]]]:
    return [
        (
            "elasticnet_num",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", ElasticNet(max_iter=60000, random_state=42)),
                ]
            ),
            {
                "model__alpha": np.logspace(-4, 2, 7).tolist(),
                "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
            },
        ),
        (
            "ridge_num",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", Ridge(solver="auto")),
                ]
            ),
            {
                "model__alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0],
            },
        ),
    ]


def nested_group_cv_evaluate(
    frame: pd.DataFrame,
    outer_splits: int,
    inner_splits: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_cols = NUMERIC_FEATURES
    X = frame[feature_cols].to_numpy(dtype=float)
    groups = frame["family_id_norm"].to_numpy()

    if len(np.unique(groups)) < outer_splits:
        raise ValueError("Not enough unique families for requested outer CV splits.")

    outer_cv = GroupKFold(n_splits=outer_splits)
    fold_rows: list[dict[str, Any]] = []

    for model_name, pipeline, param_grid in model_specs():
        for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X, groups=groups), start=1):
            y_train, y_val, used_target_imputation = compute_target_with_fold_safe_imputation(
                frame, train_idx, val_idx
            )
            X_train = X[train_idx]
            X_val = X[val_idx]
            groups_train = groups[train_idx]

            search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                scoring="neg_mean_absolute_error",
                cv=GroupKFold(n_splits=inner_splits),
                n_jobs=1,
                refit=True,
                error_score="raise",
            )
            search.fit(X_train, y_train, groups=groups_train)
            best = search.best_estimator_

            train_pred = best.predict(X_train)
            val_pred = best.predict(X_val)

            train_mae = float(mean_absolute_error(y_train, train_pred))
            val_mae = float(mean_absolute_error(y_val, val_pred))
            val_rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))
            val_r2 = float(r2_score(y_val, val_pred))

            fold_rows.append(
                {
                    "model": model_name,
                    "fold": fold_idx,
                    "train_n": int(len(train_idx)),
                    "val_n": int(len(val_idx)),
                    "train_mae": train_mae,
                    "val_mae": val_mae,
                    "val_rmse": val_rmse,
                    "val_r2": val_r2,
                    "overfit_gap_mae": float(val_mae - train_mae),
                    "used_target_imputation": bool(used_target_imputation),
                    "best_params": json.dumps(_serialize_params(search.best_params_), sort_keys=True),
                }
            )

    fold_df = pd.DataFrame(fold_rows)
    summary_rows: list[dict[str, Any]] = []
    for model_name, group in fold_df.groupby("model", sort=False):
        summary_rows.append(
            {
                "model": model_name,
                "val_mae_mean": float(group["val_mae"].mean()),
                "val_mae_std": float(group["val_mae"].std(ddof=1)),
                "val_rmse_mean": float(group["val_rmse"].mean()),
                "val_r2_mean": float(group["val_r2"].mean()),
                "train_mae_mean": float(group["train_mae"].mean()),
                "overfit_gap_mae_mean": float(group["overfit_gap_mae"].mean()),
            }
        )
    summary_df = pd.DataFrame(summary_rows).sort_values("val_mae_mean").reset_index(drop=True)
    return fold_df, summary_df


def _serialize_params(params: dict[str, Any]) -> dict[str, Any]:
    serialized: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, np.floating):
            serialized[key] = float(value)
        elif isinstance(value, np.integer):
            serialized[key] = int(value)
        else:
            serialized[key] = value
    return serialized


def build_run_metadata(frame: pd.DataFrame) -> dict[str, Any]:
    task_counts = frame["Task"].astype(str).str.upper().value_counts().to_dict()
    cohort_counts = frame["Cohort"].astype(str).str.upper().value_counts().to_dict()
    family_counts = frame.groupby("Cohort")["family_id_norm"].nunique().to_dict()
    return {
        "rows_evaluated": int(len(frame)),
        "unique_families": int(frame["family_id_norm"].nunique()),
        "task_counts": task_counts,
        "cohort_counts": cohort_counts,
        "unique_families_by_cohort": {str(key): int(val) for key, val in family_counts.items()},
        "kfp_primary_dyads_only": True,
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = load_or_build_features(args)
    metadata = build_run_metadata(frame)
    fold_df, summary_df = nested_group_cv_evaluate(
        frame=frame,
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
    )

    frame.to_csv(output_dir / "transcript_dataset.csv", index=False)
    fold_df.to_csv(output_dir / "model_fold_metrics.csv", index=False)
    summary_df.to_csv(output_dir / "model_summary.csv", index=False)
    summary_df.head(2).to_csv(output_dir / "model_summary_top2.csv", index=False)
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)

    print("================================================================================")
    print("COMBINED CCM+KFP TOP-2 NUMERIC MODEL RESULTS")
    print("================================================================================")
    print(f"Rows evaluated: {metadata['rows_evaluated']}")
    print(f"Unique families: {metadata['unique_families']}")
    print(f"Cohorts: {metadata['cohort_counts']}")
    print(f"Tasks: {metadata['task_counts']}")
    print("KFP rows restricted to primary caregiver dyads: YES (Dyad 3/4)")
    print()
    print("Model summary (sorted by val_mae_mean):")
    print(summary_df.to_string(index=False))
    print()
    print(f"Saved transcript dataset: {output_dir / 'transcript_dataset.csv'}")
    print(f"Saved fold metrics: {output_dir / 'model_fold_metrics.csv'}")
    print(f"Saved summary: {output_dir / 'model_summary.csv'}")
    print(f"Saved top-2 summary: {output_dir / 'model_summary_top2.csv'}")
    print(f"Saved run metadata: {output_dir / 'run_metadata.json'}")


if __name__ == "__main__":
    main()
