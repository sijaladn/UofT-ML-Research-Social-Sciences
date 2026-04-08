#!/usr/bin/env python3
"""Compact best-shot search for CCM+KFP book+block with cached embeddings."""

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
from ccm_kfp_exhaustive_runner import build_proxy_df
from ccm_kfp_exhaustive_runner import build_regimes
from ccm_kfp_exhaustive_runner import choose_device
from ccm_kfp_exhaustive_runner import compute_regime_embeddings
from ccm_kfp_exhaustive_runner import load_cached_frame
from ccm_kfp_exhaustive_runner import load_combined_scores
from ccm_kfp_exhaustive_runner import NUMERIC_FEATURES
from ccm_kfp_exhaustive_runner import SEED
from ccm_kfp_exhaustive_runner import set_global_determinism

TRANSCRIPT_FEATURES = (
    "numeric_proxy_meta",
    "distilbert_frozen",
    "longformer_frozen",
    "longformer_plus_numeric_proxy_meta",
    "distilbert_plus_longformer_numeric_proxy_meta",
)
FAMILY_FEATURES = (
    "family_numeric_proxy_meta",
    "family_longformer_frozen",
    "family_longformer_plus_numeric_proxy_meta",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-path", default="data/score_sheets/CCM_KFP_Combined_Dataset.xlsx")
    parser.add_argument("--scores-sheet", default="CCM+KFP DATASET")
    parser.add_argument("--scores-header-row", type=int, default=1)
    parser.add_argument("--original-features-cache", default="outputs/slice_rankings/transcript_features.csv")
    parser.add_argument("--block-v1-features-cache", default="outputs/block_to_book_style_experiment/transcript_features.csv")
    parser.add_argument("--block-v2-features-cache", default="outputs/block_to_book_style_experiment_v2/transcript_features.csv")
    parser.add_argument("--output-dir", default="outputs/ccm_kfp_quick_best")
    parser.add_argument("--cache-dir", default="outputs/ccm_kfp_exhaustive_search/cache")
    parser.add_argument("--regime", default="ccm_v1__kfp_v1")
    parser.add_argument(
        "--transcript-features",
        nargs="*",
        default=list(TRANSCRIPT_FEATURES),
        choices=list(TRANSCRIPT_FEATURES),
    )
    parser.add_argument(
        "--family-features",
        nargs="*",
        default=list(FAMILY_FEATURES),
        choices=list(FAMILY_FEATURES),
    )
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


def small_param_grid() -> list[dict[str, Any]]:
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


def eval_small_nested(
    *,
    frame: pd.DataFrame,
    X: np.ndarray,
    feature_name: str,
    outer_splits: int,
    inner_splits: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    groups = frame["family_id_norm"].to_numpy()
    outer_cv = GroupKFold(n_splits=outer_splits)
    fold_rows: list[dict[str, Any]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X, groups=groups), start=1):
        y_train = frame.iloc[train_idx]["RIFL_Total"].to_numpy(dtype=float)
        y_val = frame.iloc[val_idx]["RIFL_Total"].to_numpy(dtype=float)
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
        train_mae = float(mean_absolute_error(y_train, train_pred))
        val_mae = float(mean_absolute_error(y_val, val_pred))
        val_rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))
        val_r2 = float(r2_score(y_val, val_pred))
        model_name = type(best.named_steps["model"]).__name__

        fold_rows.append(
            {
                "feature_set": feature_name,
                "fold": fold_idx,
                "train_mae": train_mae,
                "val_mae": val_mae,
                "val_rmse": val_rmse,
                "val_r2": val_r2,
                "selected_model": model_name,
                "best_params": json.dumps(
                    {
                        k: (type(v).__name__ if k == "model" else float(v) if isinstance(v, (np.floating, float)) else v)
                        for k, v in search.best_params_.items()
                    },
                    sort_keys=True,
                ),
            }
        )

    fold_df = pd.DataFrame(fold_rows)
    model_counts = fold_df["selected_model"].value_counts().to_dict()
    return fold_df, {
        "feature_set": feature_name,
        "dominant_model": max(model_counts, key=model_counts.get),
        "val_mae_mean": float(fold_df["val_mae"].mean()),
        "val_mae_std": float(fold_df["val_mae"].std(ddof=1)),
        "val_rmse_mean": float(fold_df["val_rmse"].mean()),
        "val_r2_mean": float(fold_df["val_r2"].mean()),
        "train_mae_mean": float(fold_df["train_mae"].mean()),
        "selected_model_counts": json.dumps(model_counts, sort_keys=True),
    }


def main() -> None:
    args = parse_args()
    set_global_determinism(SEED)

    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    print("====================================================================")
    print("CCM+KFP QUICK BEST-SHOT")
    print("====================================================================")
    print(f"Device: {device}")
    print(f"Regime: {args.regime}")
    print(f"Transcript feature sets: {list(args.transcript_features)}")
    print(f"Family feature sets: {list(args.family_features)}")
    print()

    scores = load_combined_scores(args)
    original_frame = load_cached_frame(Path(args.original_features_cache), scores)
    block_v1_frame = load_cached_frame(Path(args.block_v1_features_cache), scores)
    block_v2_frame = load_cached_frame(Path(args.block_v2_features_cache), scores)
    regimes = build_regimes(original_frame, block_v1_frame, block_v2_frame)
    frame = regimes[args.regime].copy()

    sbert, distil, longformer = compute_regime_embeddings(
        regime_name=args.regime,
        frame=frame,
        cache_dir=cache_dir,
        device=device,
        args=args,
    )
    proxy_df = build_proxy_df(frame)
    numeric_meta = frame[NUMERIC_FEATURES + ["cohort_is_kfp"]].to_numpy(dtype=np.float32)
    numeric_proxy_meta = np.hstack([numeric_meta, proxy_df.to_numpy(dtype=np.float32)])
    transcript_feature_sets = {
        "numeric_proxy_meta": numeric_proxy_meta,
        "distilbert_frozen": distil,
        "longformer_frozen": longformer,
        "longformer_plus_numeric_proxy_meta": np.hstack([longformer, numeric_proxy_meta]),
        "distilbert_plus_longformer_numeric_proxy_meta": np.hstack([distil, longformer, numeric_proxy_meta]),
    }

    transcript_summaries = []
    transcript_folds = {}
    print("[Transcript]")
    for name in args.transcript_features:
        fold_df, summary = eval_small_nested(
            frame=frame,
            X=transcript_feature_sets[name],
            feature_name=name,
            outer_splits=args.outer_splits,
            inner_splits=args.inner_splits,
            n_jobs=args.n_jobs,
        )
        transcript_summaries.append(summary)
        transcript_folds[name] = fold_df
        print(
            f"  {name}: MAE={summary['val_mae_mean']:.4f} | RMSE={summary['val_rmse_mean']:.4f} | "
            f"R2={summary['val_r2_mean']:.4f} | model={summary['dominant_model']}"
        )

    transcript_df = pd.DataFrame(transcript_summaries).sort_values("val_mae_mean").reset_index(drop=True)
    transcript_df.to_csv(output_dir / "transcript_results.csv", index=False)
    for name, fold_df in transcript_folds.items():
        fold_df.to_csv(output_dir / f"transcript_{name}_folds.csv", index=False)

    family_frame = build_family_frame(frame)
    _, _, family_longformer = compute_regime_embeddings(
        regime_name=f"{args.regime}__family",
        frame=family_frame,
        cache_dir=cache_dir,
        device=device,
        args=args,
    )
    family_feature_sets = build_family_feature_sets(family_frame, sbert=None, longformer=family_longformer)

    family_summaries = []
    family_folds = {}
    print()
    print("[Family]")
    for name in args.family_features:
        fold_df, summary = eval_small_nested(
            frame=family_frame,
            X=family_feature_sets[name],
            feature_name=name,
            outer_splits=args.outer_splits,
            inner_splits=args.inner_splits,
            n_jobs=args.n_jobs,
        )
        family_summaries.append(summary)
        family_folds[name] = fold_df
        print(
            f"  {name}: MAE={summary['val_mae_mean']:.4f} | RMSE={summary['val_rmse_mean']:.4f} | "
            f"R2={summary['val_r2_mean']:.4f} | model={summary['dominant_model']}"
        )

    family_df = pd.DataFrame(family_summaries).sort_values("val_mae_mean").reset_index(drop=True)
    family_df.to_csv(output_dir / "family_results.csv", index=False)
    family_frame.to_csv(output_dir / "family_dataset.csv", index=False)
    for name, fold_df in family_folds.items():
        fold_df.to_csv(output_dir / f"family_{name}_folds.csv", index=False)

    best_transcript = transcript_df.iloc[0].to_dict()
    best_family = family_df.iloc[0].to_dict()
    best_overall = best_family if float(best_family["val_mae_mean"]) < float(best_transcript["val_mae_mean"]) else best_transcript

    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "regime": args.regime,
                "best_transcript": best_transcript,
                "best_family": best_family,
                "best_overall": best_overall,
            },
            fh,
            indent=2,
            sort_keys=True,
        )

    print()
    print("Best overall:")
    print(json.dumps(best_overall, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
