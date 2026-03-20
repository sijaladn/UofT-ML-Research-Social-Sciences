#!/usr/bin/env python3
"""Evaluate the winning family-level CCM+KFP setup on RIFL_Total and RIFL_1..RIFL_11."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import parallel_backend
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

from ccm_kfp_exhaustive_runner import build_family_feature_sets
from ccm_kfp_exhaustive_runner import build_family_frame
from ccm_kfp_exhaustive_runner import build_regimes
from ccm_kfp_exhaustive_runner import choose_device
from ccm_kfp_exhaustive_runner import compute_regime_embeddings
from ccm_kfp_exhaustive_runner import load_cached_frame
from ccm_kfp_exhaustive_runner import load_combined_scores
from ccm_kfp_exhaustive_runner import SEED
from ccm_kfp_exhaustive_runner import set_global_determinism
from rifl_baseline import RIFL_ITEM_COLS

TARGETS = ["RIFL_Total"] + RIFL_ITEM_COLS
FEATURE_SET = "family_longformer_plus_numeric_proxy_meta"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-path", default="data/score_sheets/CCM_KFP_Combined_Dataset.xlsx")
    parser.add_argument("--scores-sheet", default="CCM+KFP DATASET")
    parser.add_argument("--scores-header-row", type=int, default=1)
    parser.add_argument("--original-features-cache", default="outputs/slice_rankings/transcript_features.csv")
    parser.add_argument("--block-v1-features-cache", default="outputs/block_to_book_style_experiment/transcript_features.csv")
    parser.add_argument("--block-v2-features-cache", default="outputs/block_to_book_style_experiment_v2/transcript_features.csv")
    parser.add_argument("--cache-dir", default="outputs/ccm_kfp_exhaustive_search/cache")
    parser.add_argument("--output-dir", default="outputs/ccm_kfp_family_all_targets")
    parser.add_argument("--regime", default="ccm_v1__kfp_v1")
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=4)
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--distil-window", type=int, default=510)
    parser.add_argument("--distil-stride", type=int, default=128)
    parser.add_argument("--distil-window-batch-size", type=int, default=16)
    parser.add_argument("--longformer-window", type=int, default=4094)
    parser.add_argument("--longformer-stride", type=int, default=512)
    parser.add_argument("--longformer-window-batch-size", type=int, default=4)
    parser.add_argument("--force-recompute-embeddings", action="store_true")
    return parser.parse_args()


def small_param_grid() -> list[dict[str, list[Any]]]:
    return [
        {
            "model": [Ridge(solver="auto")],
            "model__alpha": [0.1, 1.0, 10.0],
        },
        {
            "model": [ElasticNet(max_iter=60000, random_state=SEED)],
            "model__alpha": [1e-3, 1e-2, 1e-1, 1.0],
            "model__l1_ratio": [0.1, 0.5, 0.9],
        },
    ]


def build_family_targets(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for fam_id, group in frame.groupby("family_id_norm", sort=True):
        row = {"family_id_norm": fam_id}
        row["RIFL_Total"] = float(pd.to_numeric(group["RIFL_Total"], errors="coerce").mean())
        for col in RIFL_ITEM_COLS:
            row[col] = float(pd.to_numeric(group[col], errors="coerce").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def eval_target(
    *,
    frame: pd.DataFrame,
    X: np.ndarray,
    target: str,
    outer_splits: int,
    inner_splits: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    groups = frame["family_id_norm"].to_numpy()
    y_all = pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=float)
    outer_cv = GroupKFold(n_splits=outer_splits)
    fold_rows: list[dict[str, Any]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X, groups=groups), start=1):
        y_train = y_all[train_idx].copy()
        y_val = y_all[val_idx].copy()
        train_mean = float(np.nanmean(y_train))
        if np.isnan(train_mean):
            train_mean = 0.0
        y_train = np.where(np.isnan(y_train), train_mean, y_train)
        y_val = np.where(np.isnan(y_val), train_mean, y_val)
        X_train = X[train_idx]
        X_val = X[val_idx]
        groups_train = groups[train_idx]

        pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler(with_mean=True)),
                ("model", Ridge()),
            ]
        )
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=small_param_grid(),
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
        model_name = type(best.named_steps["model"]).__name__

        fold_rows.append(
            {
                "target": target,
                "fold": fold_idx,
                "train_mae": float(mean_absolute_error(y_train, train_pred)),
                "val_mae": float(mean_absolute_error(y_val, val_pred)),
                "val_rmse": float(np.sqrt(mean_squared_error(y_val, val_pred))),
                "val_r2": float(r2_score(y_val, val_pred)),
                "selected_model": model_name,
                "best_params": json.dumps(
                    {
                        k: (
                            type(v).__name__
                            if k == "model"
                            else float(v)
                            if isinstance(v, (np.floating, float))
                            else v
                        )
                        for k, v in search.best_params_.items()
                    },
                    sort_keys=True,
                ),
            }
        )

    fold_df = pd.DataFrame(fold_rows)
    counts = fold_df["selected_model"].value_counts().to_dict()
    summary = {
        "target": target,
        "feature_set": FEATURE_SET,
        "dominant_model": max(counts, key=counts.get),
        "val_mae_mean": float(fold_df["val_mae"].mean()),
        "val_mae_std": float(fold_df["val_mae"].std(ddof=1)),
        "val_rmse_mean": float(fold_df["val_rmse"].mean()),
        "val_r2_mean": float(fold_df["val_r2"].mean()),
        "train_mae_mean": float(fold_df["train_mae"].mean()),
        "selected_model_counts": json.dumps(counts, sort_keys=True),
    }
    return fold_df, summary


def main() -> None:
    args = parse_args()
    set_global_determinism(SEED)

    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    print("====================================================================")
    print("CCM+KFP FAMILY ALL-TARGETS")
    print("====================================================================")
    print(f"Device: {device}")
    print(f"Regime: {args.regime}")
    print(f"Feature set: {FEATURE_SET}")
    print()

    scores = load_combined_scores(args)
    original_frame = load_cached_frame(Path(args.original_features_cache), scores)
    block_v1_frame = load_cached_frame(Path(args.block_v1_features_cache), scores)
    block_v2_frame = load_cached_frame(Path(args.block_v2_features_cache), scores)
    regimes = build_regimes(original_frame, block_v1_frame, block_v2_frame)
    transcript_frame = regimes[args.regime].copy()
    transcript_frame = transcript_frame.merge(
        scores[["source_row_id", "RIFL_Total", *RIFL_ITEM_COLS]],
        on="source_row_id",
        how="left",
        suffixes=("", "_score"),
    )
    for col in ["RIFL_Total", *RIFL_ITEM_COLS]:
        score_col = f"{col}_score"
        if score_col in transcript_frame.columns:
            if col in transcript_frame.columns:
                transcript_frame[col] = transcript_frame[score_col].combine_first(transcript_frame[col])
            else:
                transcript_frame[col] = transcript_frame[score_col]
            transcript_frame = transcript_frame.drop(columns=[score_col])

    family_frame = build_family_frame(transcript_frame)
    family_targets = build_family_targets(transcript_frame)
    family_frame = family_frame.merge(
        family_targets,
        on="family_id_norm",
        how="left",
        suffixes=("", "_target"),
    )
    if "RIFL_Total_target" in family_frame.columns:
        family_frame["RIFL_Total"] = family_frame["RIFL_Total_target"].combine_first(family_frame["RIFL_Total"])
        family_frame = family_frame.drop(columns=["RIFL_Total_target"])

    _, _, family_longformer = compute_regime_embeddings(
        regime_name=f"{args.regime}__family_probe",
        frame=family_frame,
        cache_dir=cache_dir,
        device=device,
        args=args,
    )
    feature_sets = build_family_feature_sets(family_frame, sbert=None, longformer=family_longformer)
    X = feature_sets[FEATURE_SET]

    summaries: list[dict[str, Any]] = []
    fold_tables: list[pd.DataFrame] = []
    for target in TARGETS:
        fold_df, summary = eval_target(
            frame=family_frame,
            X=X,
            target=target,
            outer_splits=args.outer_splits,
            inner_splits=args.inner_splits,
            n_jobs=args.n_jobs,
        )
        fold_tables.append(fold_df)
        summaries.append(summary)
        print(
            f"{target}: MAE={summary['val_mae_mean']:.4f} | RMSE={summary['val_rmse_mean']:.4f} | "
            f"R2={summary['val_r2_mean']:.4f} | model={summary['dominant_model']}"
        )

    summary_df = pd.DataFrame(summaries)
    target_order = {name: idx for idx, name in enumerate(TARGETS)}
    summary_df["target_order"] = summary_df["target"].map(target_order)
    summary_df = summary_df.sort_values("target_order").drop(columns=["target_order"]).reset_index(drop=True)
    folds_df = pd.concat(fold_tables, ignore_index=True)

    summary_df.to_csv(output_dir / "family_all_targets_summary.csv", index=False)
    folds_df.to_csv(output_dir / "family_all_targets_folds.csv", index=False)
    family_frame.to_csv(output_dir / "family_all_targets_dataset.csv", index=False)
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "regime": args.regime,
                "feature_set": FEATURE_SET,
                "targets": TARGETS,
            },
            fh,
            indent=2,
            sort_keys=True,
        )

    print()
    print(f"Saved summary: {output_dir / 'family_all_targets_summary.csv'}")
    print(f"Saved folds: {output_dir / 'family_all_targets_folds.csv'}")
    print(f"Saved dataset: {output_dir / 'family_all_targets_dataset.csv'}")


if __name__ == "__main__":
    main()
