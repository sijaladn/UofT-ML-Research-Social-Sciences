#!/usr/bin/env python3
"""ElasticNet-only nested GroupKFold evaluation for numeric/SBERT/DistilBERT.

Outputs two main result bundles:
1) RIFL_Total
2) Individual RIFL items (RIFL_1 ... RIFL_11)
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rifl_baseline import normalize_family_id

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning, message="Singular matrix in solving dual problem.*")

SEED = 42
RIFL_ITEM_COLS = [f"RIFL_{i}" for i in range(1, 12)]
TARGETS_ALL = ["RIFL_Total"] + RIFL_ITEM_COLS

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores-path",
        default="data/score_sheets/Combined_Tracking_with_Scores.xlsx",
    )
    parser.add_argument("--scores-sheet", default="Combined_Data")
    parser.add_argument(
        "--features-cache",
        default="outputs/baseline/transcript_features.csv",
    )
    parser.add_argument(
        "--sbert-cache",
        default="outputs/frozen_encoder/cache/sentence-transformers_all-MiniLM-L6-v2_embeddings.pkl",
    )
    parser.add_argument(
        "--distil-cache",
        default="outputs/frozen_encoder/cache/distilbert-base-uncased_embeddings.pkl",
    )
    parser.add_argument("--output-dir", default="outputs/elasticnet_frozen")
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=4)
    parser.add_argument("--n-jobs", type=int, default=4)
    return parser.parse_args()


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_embedding_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Embedding cache not found: {path}")
    with path.open("rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Embedding cache has invalid format: {path}")
    return payload


def load_dataset(
    scores_path: Path,
    scores_sheet: str,
    features_cache: Path,
) -> pd.DataFrame:
    if not features_cache.exists():
        raise FileNotFoundError(f"Features cache missing: {features_cache}")

    scores = pd.read_excel(scores_path, sheet_name=scores_sheet).copy()
    keep_cols = ["Transcription File", "ID", "Task", "RIFL_Total"] + RIFL_ITEM_COLS
    scores = scores.loc[:, keep_cols].copy()

    cached = pd.read_csv(features_cache)
    frame = cached.merge(scores, on="Transcription File", how="left", suffixes=("", "_score"))

    for col in ["ID", "Task", "RIFL_Total", *RIFL_ITEM_COLS]:
        score_col = f"{col}_score"
        if score_col in frame.columns:
            if col in frame.columns:
                frame[col] = frame[score_col].combine_first(frame[col])
            else:
                frame[col] = frame[score_col]
            frame = frame.drop(columns=[score_col])

    frame["family_id_norm"] = frame["ID"].map(normalize_family_id)
    frame = frame[frame["family_id_norm"].astype(str).str.len() > 0].reset_index(drop=True)
    if "transcription_key_norm" not in frame.columns:
        raise KeyError("Expected transcription_key_norm in features cache.")
    return frame


def embeddings_for_rows(frame: pd.DataFrame, cache: dict[str, dict[str, Any]]) -> np.ndarray:
    vectors: list[np.ndarray] = []
    missing: list[str] = []
    for key in frame["transcription_key_norm"].astype(str):
        entry = cache.get(key)
        if not entry or "vector" not in entry:
            missing.append(key)
            continue
        vectors.append(np.asarray(entry["vector"], dtype=np.float32))
    if missing:
        preview = ", ".join(missing[:10])
        raise KeyError(f"Missing embeddings for {len(missing)} keys. Examples: {preview}")
    return np.vstack(vectors)


def elasticnet_grid() -> dict[str, list[Any]]:
    return {
        "model__alpha": np.logspace(-4, 2, 7).tolist(),
        "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
    }


def target_with_fold_safe_imputation(
    frame: pd.DataFrame,
    target: str,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    train_vals = pd.to_numeric(frame.iloc[train_idx][target], errors="coerce")
    val_vals = pd.to_numeric(frame.iloc[val_idx][target], errors="coerce")
    train_mean = float(train_vals.mean(skipna=True))
    if np.isnan(train_mean):
        train_mean = 0.0
    y_train = train_vals.fillna(train_mean).to_numpy(dtype=float)
    y_val = val_vals.fillna(train_mean).to_numpy(dtype=float)
    return y_train, y_val


def nested_group_cv_elasticnet(
    frame: pd.DataFrame,
    X: np.ndarray,
    target: str,
    feature_set: str,
    outer_splits: int,
    inner_splits: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    groups = frame["family_id_norm"].to_numpy()
    outer_cv = GroupKFold(n_splits=outer_splits)
    rows: list[dict[str, Any]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X, groups=groups), start=1):
        y_train, y_val = target_with_fold_safe_imputation(frame, target, train_idx, val_idx)
        X_train = X[train_idx]
        X_val = X[val_idx]
        groups_train = groups[train_idx]

        pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", ElasticNet(max_iter=60000, random_state=SEED)),
            ]
        )
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=elasticnet_grid(),
            scoring="neg_mean_absolute_error",
            cv=GroupKFold(n_splits=inner_splits),
            n_jobs=n_jobs,
            refit=True,
            error_score=np.nan,
        )
        with parallel_backend("threading", n_jobs=n_jobs):
            search.fit(X_train, y_train, groups=groups_train)

        best = search.best_estimator_
        train_pred = best.predict(X_train)
        val_pred = best.predict(X_val)

        train_mae = float(mean_absolute_error(y_train, train_pred))
        val_mae = float(mean_absolute_error(y_val, val_pred))
        val_rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))
        val_r2 = float(r2_score(y_val, val_pred))

        params = {
            "alpha": float(search.best_params_["model__alpha"]),
            "l1_ratio": float(search.best_params_["model__l1_ratio"]),
        }
        rows.append(
            {
                "target": target,
                "feature_set": feature_set,
                "fold": fold_idx,
                "train_n": int(len(train_idx)),
                "val_n": int(len(val_idx)),
                "train_mae": train_mae,
                "val_mae": val_mae,
                "val_rmse": val_rmse,
                "val_r2": val_r2,
                "overfit_gap_mae": float(train_mae - val_mae),
                "best_params": json.dumps(params, sort_keys=True),
            }
        )

    fold_df = pd.DataFrame(rows)
    summary = {
        "target": target,
        "feature_set": feature_set,
        "model": "ElasticNet",
        "outer_MAE_mean": float(fold_df["val_mae"].mean()),
        "outer_MAE_std": float(fold_df["val_mae"].std(ddof=1)),
        "outer_RMSE_mean": float(fold_df["val_rmse"].mean()),
        "outer_R2_mean": float(fold_df["val_r2"].mean()),
        "overfit_gap_MAE": float(fold_df["overfit_gap_mae"].mean()),
    }
    return fold_df, summary


def write_markdown_summary(path: Path, total_df: pd.DataFrame, item_df: pd.DataFrame) -> None:
    best_total = total_df.sort_values("outer_MAE_mean").iloc[0]
    lines = [
        "# ElasticNet + Frozen Encoder Comparison",
        "",
        "Feature sets included:",
        "- numeric_engineered",
        "- sbert_frozen",
        "- distilbert_frozen",
        "",
        "Targets:",
        "- RIFL_Total",
        "- RIFL_1 ... RIFL_11",
        "",
        "## Best on RIFL_Total",
        f"- {best_total['feature_set']} | MAE={best_total['outer_MAE_mean']:.4f} +/- {best_total['outer_MAE_std']:.4f}",
        f"- RMSE={best_total['outer_RMSE_mean']:.4f} | R2={best_total['outer_R2_mean']:.4f}",
        "",
        "## RIFL_Total Table",
        "```text",
        total_df.to_string(index=False),
        "```",
        "",
        "## Individual Items (RIFL_1..RIFL_11) Table",
        "```text",
        item_df.to_string(index=False),
        "```",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(SEED)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = load_dataset(
        scores_path=Path(args.scores_path),
        scores_sheet=args.scores_sheet,
        features_cache=Path(args.features_cache),
    )

    numeric_X = frame[NUMERIC_FEATURES].to_numpy(dtype=np.float32)
    sbert_cache = load_embedding_cache(Path(args.sbert_cache))
    distil_cache = load_embedding_cache(Path(args.distil_cache))
    sbert_X = embeddings_for_rows(frame, sbert_cache)
    distil_X = embeddings_for_rows(frame, distil_cache)

    feature_sets = {
        "numeric_engineered": numeric_X,
        "sbert_frozen": sbert_X,
        "distilbert_frozen": distil_X,
    }

    all_fold_tables: list[pd.DataFrame] = []
    all_summaries: list[dict[str, Any]] = []

    for target in TARGETS_ALL:
        for name, X in feature_sets.items():
            print(f"[EVAL] target={target} feature_set={name} shape={X.shape}")
            folds, summary = nested_group_cv_elasticnet(
                frame=frame,
                X=X,
                target=target,
                feature_set=name,
                outer_splits=args.outer_splits,
                inner_splits=args.inner_splits,
                n_jobs=args.n_jobs,
            )
            all_fold_tables.append(folds)
            all_summaries.append(summary)
            print(
                f"[EVAL] target={target} feature_set={name} -> "
                f"MAE {summary['outer_MAE_mean']:.4f} +/- {summary['outer_MAE_std']:.4f}"
            )

    fold_df = pd.concat(all_fold_tables, ignore_index=True)
    summary_df = pd.DataFrame(all_summaries).sort_values(["target", "outer_MAE_mean"]).reset_index(drop=True)

    total_summary = summary_df[summary_df["target"] == "RIFL_Total"].sort_values("outer_MAE_mean").reset_index(drop=True)
    total_folds = fold_df[fold_df["target"] == "RIFL_Total"].copy()
    item_summary = summary_df[summary_df["target"] != "RIFL_Total"].copy()
    item_folds = fold_df[fold_df["target"] != "RIFL_Total"].copy()

    summary_df.to_csv(out_dir / "elasticnet_frozen_all_targets_summary.csv", index=False)
    fold_df.to_csv(out_dir / "elasticnet_frozen_all_targets_folds.csv", index=False)
    total_summary.to_csv(out_dir / "elasticnet_frozen_rifl_total_summary.csv", index=False)
    total_folds.to_csv(out_dir / "elasticnet_frozen_rifl_total_folds.csv", index=False)
    item_summary.to_csv(out_dir / "elasticnet_frozen_rifl_items_summary.csv", index=False)
    item_folds.to_csv(out_dir / "elasticnet_frozen_rifl_items_folds.csv", index=False)
    write_markdown_summary(
        out_dir / "elasticnet_frozen_results_summary.md",
        total_df=total_summary,
        item_df=item_summary,
    )

    print("\nSaved:")
    print(f"- {out_dir / 'elasticnet_frozen_rifl_total_summary.csv'}")
    print(f"- {out_dir / 'elasticnet_frozen_rifl_total_folds.csv'}")
    print(f"- {out_dir / 'elasticnet_frozen_rifl_items_summary.csv'}")
    print(f"- {out_dir / 'elasticnet_frozen_rifl_items_folds.csv'}")
    print(f"- {out_dir / 'elasticnet_frozen_all_targets_summary.csv'}")
    print(f"- {out_dir / 'elasticnet_frozen_all_targets_folds.csv'}")
    print(f"- {out_dir / 'elasticnet_frozen_results_summary.md'}")


if __name__ == "__main__":
    main()
