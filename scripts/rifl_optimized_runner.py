#!/usr/bin/env python3
"""Optimized, leakage-safe traditional ML runner for RIFL_Total."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rifl_baseline import build_docx_index
from rifl_baseline import normalize_family_id
from rifl_baseline import normalize_transcription_key
from rifl_baseline import resolve_docx_path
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
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-path", default="data/score_sheets/Combined_Tracking_with_Scores.xlsx")
    parser.add_argument("--scores-sheet", default="Combined_Data")
    parser.add_argument("--docx-dir", default="data/transcripts/with_scores/Transcriptions_DOCX")
    parser.add_argument("--features-cache", default="outputs/baseline/transcript_features.csv")
    parser.add_argument("--output-dir", default="outputs/optimized")
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=4)
    return parser.parse_args()


def _build_features_from_docx(frame: pd.DataFrame, docx_dir: Path) -> pd.DataFrame:
    work = frame.copy()
    work["transcription_key_norm"] = work["Transcription File"].map(normalize_transcription_key)
    work["family_id_norm"] = work["ID"].map(normalize_family_id)

    docx_index = build_docx_index(docx_dir)
    work["docx_path"] = work["transcription_key_norm"].map(lambda key: resolve_docx_path(key, docx_index))

    missing_paths = work[work["docx_path"].isna()]["Transcription File"].tolist()
    if missing_paths:
        preview = ", ".join(missing_paths[:10])
        raise FileNotFoundError(
            f"Missing transcripts for {len(missing_paths)} rows. Examples: {preview}"
        )

    records: list[dict[str, Any]] = []
    for row in work.itertuples(index=False):
        task_is_book = 1 if str(row.Task).strip().upper() == "BOOK" else 0
        records.append(transcript_features_from_docx(Path(row.docx_path), task_is_book=task_is_book))
    feature_frame = pd.DataFrame(records)
    merged = pd.concat([work.reset_index(drop=True), feature_frame], axis=1)
    return merged


def load_or_build_features(args: argparse.Namespace) -> pd.DataFrame:
    scores_path = Path(args.scores_path)
    cache_path = Path(args.features_cache)
    docx_dir = Path(args.docx_dir)

    scores = pd.read_excel(scores_path, sheet_name=args.scores_sheet).copy()

    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        merged = cached.merge(
            scores[["Transcription File", "RIFL_Total", "Task", "ID"]],
            on="Transcription File",
            how="left",
            suffixes=("", "_score"),
        )
        if "family_id_norm" not in merged.columns:
            merged["family_id_norm"] = merged["ID"].map(normalize_family_id)
        # Keep canonical target/task columns from score sheet when available.
        if "Task_score" in merged.columns:
            merged["Task"] = merged["Task_score"].fillna(merged["Task"])
            merged = merged.drop(columns=["Task_score"])
        if "ID_score" in merged.columns:
            merged["ID"] = merged["ID_score"].fillna(merged["ID"])
            merged = merged.drop(columns=["ID_score"])
        if "RIFL_Total_score" in merged.columns:
            merged["RIFL_Total"] = merged["RIFL_Total_score"].fillna(merged["RIFL_Total"])
            merged = merged.drop(columns=["RIFL_Total_score"])
        return merged

    built = _build_features_from_docx(scores, docx_dir=docx_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    selected_cols = [
        "Transcription File",
        "ID",
        "Task",
        "family_id_norm",
        "canonical_sequence",
    ] + NUMERIC_FEATURES
    built.loc[:, selected_cols].to_csv(cache_path, index=False)
    return built


def build_book_family_dataset(transcript_df: pd.DataFrame) -> pd.DataFrame:
    data = transcript_df.copy()
    data["Task"] = data["Task"].astype(str).str.upper()
    data["family_id_norm"] = data["family_id_norm"].map(normalize_family_id)
    book = data[data["Task"] == "BOOK"].copy()
    if book.empty:
        raise ValueError("No BOOK transcripts found. Cannot run optimized family-level pipeline.")

    rows: list[dict[str, Any]] = []
    for fam_id, group in book.groupby("family_id_norm", sort=True):
        row: dict[str, Any] = {
            "family_id_norm": fam_id,
            "RIFL_Total": float(group["RIFL_Total"].mean()),
            "text_book": " ".join(group["canonical_sequence"].astype(str).tolist()),
            "book_transcript_count": int(len(group)),
        }
        for col in NUMERIC_FEATURES:
            row[col] = float(group[col].mean())
        rows.append(row)

    family_df = pd.DataFrame(rows)
    family_df = family_df[family_df["RIFL_Total"].notna()].reset_index(drop=True)

    duplicate_families = family_df["family_id_norm"].duplicated().sum()
    if duplicate_families != 0:
        raise AssertionError("Expected one row per family, found duplicates after aggregation.")
    return family_df


def model_specs(numeric_cols: list[str]) -> list[tuple[str, Pipeline, dict[str, list[Any]]]]:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    pre_num = ColumnTransformer(
        transformers=[("num", num_pipe, numeric_cols)],
        remainder="drop",
    )

    specs: list[tuple[str, Pipeline, dict[str, list[Any]]]] = [
        (
            "elasticnet_num",
            Pipeline(
                steps=[
                    ("pre", pre_num),
                    ("model", ElasticNet(max_iter=40000, random_state=42)),
                ]
            ),
            {
                "model__alpha": [0.03, 0.1, 0.3, 1.0],
                "model__l1_ratio": [0.1, 0.3, 0.5, 0.7],
            },
        ),
        (
            "ridge_num",
            Pipeline(
                steps=[
                    ("pre", pre_num),
                    ("model", Ridge(solver="lsqr")),
                ]
            ),
            {
                "model__alpha": [30.0, 100.0, 300.0],
            },
        ),
    ]
    return specs


def nested_group_cv_evaluate(
    family_df: pd.DataFrame,
    outer_splits: int,
    inner_splits: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric_cols = NUMERIC_FEATURES + ["book_transcript_count"]
    X = family_df[numeric_cols + ["text_book"]].copy()
    y = family_df["RIFL_Total"].to_numpy(dtype=float)
    if len(family_df) < outer_splits:
        raise ValueError("Not enough families for requested outer CV splits.")

    outer_cv = KFold(n_splits=outer_splits, shuffle=True, random_state=42)
    specs = model_specs(numeric_cols=numeric_cols)

    fold_rows: list[dict[str, Any]] = []

    for model_name, pipeline, param_grid in specs:
        for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X, y), start=1):
            inner_cv = KFold(n_splits=inner_splits, shuffle=True, random_state=42)
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                scoring="neg_mean_absolute_error",
                cv=inner_cv,
                n_jobs=1,
                refit=True,
                error_score="raise",
            )
            X_train = X.iloc[train_idx]
            y_train = y[train_idx]
            X_val = X.iloc[val_idx]
            y_val = y[val_idx]

            search.fit(X_train, y_train)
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
                    "best_params": json.dumps(search.best_params_, sort_keys=True),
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


def fit_best_full_model(
    family_df: pd.DataFrame,
    best_model_name: str,
    inner_splits: int,
) -> tuple[Pipeline, dict[str, Any], float]:
    numeric_cols = NUMERIC_FEATURES + ["book_transcript_count"]
    X = family_df[numeric_cols + ["text_book"]].copy()
    y = family_df["RIFL_Total"].to_numpy(dtype=float)
    spec_dict = {name: (pipeline, grid) for name, pipeline, grid in model_specs(numeric_cols)}
    if best_model_name not in spec_dict:
        raise KeyError(f"Unknown best model name: {best_model_name}")
    pipeline, param_grid = spec_dict[best_model_name]

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="neg_mean_absolute_error",
        cv=KFold(n_splits=inner_splits, shuffle=True, random_state=42),
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    search.fit(X, y)
    best_estimator: Pipeline = search.best_estimator_
    full_pred = best_estimator.predict(X)
    in_sample_mae = float(mean_absolute_error(y, full_pred))
    return best_estimator, search.best_params_, in_sample_mae


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    transcript_df = load_or_build_features(args)
    family_df = build_book_family_dataset(transcript_df)

    fold_df, summary_df = nested_group_cv_evaluate(
        family_df=family_df,
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
    )

    best_model_name = str(summary_df.iloc[0]["model"])
    best_estimator, best_full_params, in_sample_mae = fit_best_full_model(
        family_df=family_df,
        best_model_name=best_model_name,
        inner_splits=args.inner_splits,
    )
    # Keep a reference to avoid linter-style unused warnings and future extension.
    _ = best_estimator

    family_df.to_csv(output_dir / "family_book_dataset.csv", index=False)
    fold_df.to_csv(output_dir / "model_fold_metrics.csv", index=False)
    summary_df.to_csv(output_dir / "model_summary.csv", index=False)
    with (output_dir / "best_model_full_fit.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model": best_model_name,
                "best_params_full_data": best_full_params,
                "in_sample_mae_full_data": in_sample_mae,
            },
            f,
            indent=2,
            sort_keys=True,
        )

    print("================================================================================")
    print("RIFL OPTIMIZED RESULTS (BOOK-ONLY FAMILY LEVEL, NESTED GROUP CV)")
    print("================================================================================")
    print(f"Families evaluated: {len(family_df)}")
    print(f"Outer folds: {args.outer_splits} | Inner folds: {args.inner_splits}")
    print()
    print("Model summary (sorted by val_mae_mean):")
    print(summary_df.to_string(index=False))
    print()
    print(f"Best model: {best_model_name}")
    print(f"Best model full-data params: {json.dumps(best_full_params, sort_keys=True)}")
    print(f"Best model in-sample MAE (full data): {in_sample_mae:.4f}")
    print()
    print(f"Saved family dataset: {output_dir / 'family_book_dataset.csv'}")
    print(f"Saved fold metrics: {output_dir / 'model_fold_metrics.csv'}")
    print(f"Saved summary: {output_dir / 'model_summary.csv'}")
    print(f"Saved best model info: {output_dir / 'best_model_full_fit.json'}")


if __name__ == "__main__":
    main()
