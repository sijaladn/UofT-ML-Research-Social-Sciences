#!/usr/bin/env python3
"""Broader ordinal/binning search on the dyad-corrected combined CCM+KFP dataset."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.svm import SVR

from ccm_kfp_exhaustive_runner import build_deep_feature_sets
from ccm_kfp_exhaustive_runner import build_family_feature_sets
from ccm_kfp_exhaustive_runner import build_family_frame
from ccm_kfp_exhaustive_runner import build_regimes
from ccm_kfp_exhaustive_runner import choose_device
from ccm_kfp_exhaustive_runner import compute_regime_embeddings
from ccm_kfp_exhaustive_runner import load_cached_frame
from ccm_kfp_exhaustive_runner import set_global_determinism
from ccm_kfp_exhaustive_runner import SEED
from ccm_kfp_ordinal_runner import apply_thresholds
from ccm_kfp_ordinal_runner import assert_all_classes_present
from ccm_kfp_ordinal_runner import classification_metrics
from ccm_kfp_ordinal_runner import CumulativeOrdinalLogistic
from ccm_kfp_ordinal_runner import effective_split_count
from ccm_kfp_ordinal_runner import fit_thresholds
from ccm_kfp_ordinal_runner import FIXED_THRESHOLDS
from ccm_kfp_ordinal_runner import LABEL_NAMES
from ccm_kfp_ordinal_runner import load_scores_frame
from ccm_kfp_ordinal_runner import provisional_stratification_labels
from combined_ccm_kfp_dataset import DEFAULT_COMBINED_SCORES_HEADER_ROW
from combined_ccm_kfp_dataset import DEFAULT_COMBINED_SCORES_PATH
from combined_ccm_kfp_dataset import DEFAULT_COMBINED_SCORES_SHEET
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

DEFAULT_TRANSCRIPT_FEATURE_SETS = (
    "numeric_proxy_meta",
    "distilbert_frozen",
    "longformer_frozen",
    "distilbert_plus_numeric_proxy_meta",
    "longformer_plus_numeric_proxy_meta",
    "distilbert_plus_longformer_numeric_proxy_meta",
)
DEFAULT_FAMILY_FEATURE_SETS = (
    "family_numeric_proxy_meta",
    "family_longformer_frozen",
    "family_longformer_plus_numeric_proxy_meta",
)
LABEL_SCHEMES = ("fixed_3bin", "quantile_3bin")
EVALUATION_LEVELS = ("transcript", "family")


class CandidateSpec(NamedTuple):
    candidate_name: str
    estimator: Any
    params: dict[str, Any]
    target_type: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-path", default=str(DEFAULT_COMBINED_SCORES_PATH))
    parser.add_argument("--scores-sheet", default=DEFAULT_COMBINED_SCORES_SHEET)
    parser.add_argument("--scores-header-row", type=int, default=DEFAULT_COMBINED_SCORES_HEADER_ROW)
    parser.add_argument(
        "--cleaned-dataset-csv",
        default="outputs/combined_dataset_audit/final_combined_dataset.csv",
    )
    parser.add_argument("--original-features-cache", default="outputs/slice_rankings/transcript_features.csv")
    parser.add_argument("--block-v1-features-cache", default="outputs/block_to_book_style_experiment/transcript_features.csv")
    parser.add_argument("--block-v2-features-cache", default="outputs/block_to_book_style_experiment_v2/transcript_features.csv")
    parser.add_argument("--cache-dir", default="outputs/ccm_kfp_exhaustive_search/cache")
    parser.add_argument("--output-dir", default="outputs/ccm_kfp_ordinal_exhaustive")
    parser.add_argument("--canonical-output-dir", default="outputs/ccm_kfp_ordinal")
    parser.add_argument("--regime", default="ccm_v1__kfp_v1")
    parser.add_argument("--screen-outer-splits", type=int, default=3)
    parser.add_argument("--screen-inner-splits", type=int, default=2)
    parser.add_argument("--deep-outer-splits", type=int, default=5)
    parser.add_argument("--deep-inner-splits", type=int, default=4)
    parser.add_argument("--top-feature-sets", type=int, default=1)
    parser.add_argument(
        "--transcript-feature-sets",
        nargs="*",
        default=list(DEFAULT_TRANSCRIPT_FEATURE_SETS),
    )
    parser.add_argument(
        "--family-feature-sets",
        nargs="*",
        default=list(DEFAULT_FAMILY_FEATURE_SETS),
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--distil-window", type=int, default=510)
    parser.add_argument("--distil-stride", type=int, default=128)
    parser.add_argument("--distil-window-batch-size", type=int, default=16)
    parser.add_argument("--longformer-window", type=int, default=4094)
    parser.add_argument("--longformer-stride", type=int, default=512)
    parser.add_argument("--longformer-window-batch-size", type=int, default=4)
    parser.add_argument("--force-recompute-embeddings", action="store_true")
    return parser.parse_args()


def serialize_params(params: dict[str, Any]) -> str:
    serialized: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, np.floating):
            serialized[key] = float(value)
        elif isinstance(value, np.integer):
            serialized[key] = int(value)
        else:
            serialized[key] = value
    return json.dumps(serialized, sort_keys=True)


def regressor_to_labels(predictions: np.ndarray, thresholds: tuple[float, float]) -> np.ndarray:
    return apply_thresholds(np.asarray(predictions, dtype=float), thresholds)


def build_pipeline(model: Any) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=True)),
            ("model", model),
        ]
    )


def screen_candidates() -> list[CandidateSpec]:
    return [
        CandidateSpec(
            "ordinal_logistic(C=1.0)",
            CumulativeOrdinalLogistic(C=1.0, max_iter=2000, class_weight="balanced"),
            {"model_family": "ordinal_logistic", "C": 1.0},
            "classification",
        ),
        CandidateSpec(
            "multinomial_logistic(C=1.0)",
            LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"),
            {"model_family": "multinomial_logistic", "C": 1.0},
            "classification",
        ),
        CandidateSpec(
            "svc_rbf(C=1.0,gamma=scale)",
            SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced"),
            {"model_family": "svc_rbf", "C": 1.0, "gamma": "scale"},
            "classification",
        ),
        CandidateSpec(
            "rf_cls(depth=16)",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=16,
                min_samples_leaf=1,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=-1,
            ),
            {"model_family": "rf_cls", "n_estimators": 300, "max_depth": 16},
            "classification",
        ),
        CandidateSpec(
            "extra_trees_cls(depth=16)",
            ExtraTreesClassifier(
                n_estimators=300,
                max_depth=16,
                min_samples_leaf=1,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            ),
            {"model_family": "extra_trees_cls", "n_estimators": 300, "max_depth": 16},
            "classification",
        ),
        CandidateSpec(
            "ridge_reg_bin(alpha=1.0)",
            Ridge(alpha=1.0),
            {"model_family": "ridge_reg_bin", "alpha": 1.0},
            "regression_to_bin",
        ),
        CandidateSpec(
            "elasticnet_reg_bin(alpha=0.01,l1_ratio=0.5)",
            ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=50000, random_state=SEED),
            {"model_family": "elasticnet_reg_bin", "alpha": 0.01, "l1_ratio": 0.5},
            "regression_to_bin",
        ),
        CandidateSpec(
            "svr_rbf_reg_bin(C=1.0,epsilon=0.05,gamma=scale)",
            SVR(C=1.0, epsilon=0.05, gamma="scale", kernel="rbf"),
            {"model_family": "svr_rbf_reg_bin", "C": 1.0, "epsilon": 0.05, "gamma": "scale"},
            "regression_to_bin",
        ),
        CandidateSpec(
            "rf_reg_bin(depth=16)",
            RandomForestRegressor(
                n_estimators=300,
                max_depth=16,
                min_samples_leaf=1,
                random_state=SEED,
                n_jobs=-1,
            ),
            {"model_family": "rf_reg_bin", "n_estimators": 300, "max_depth": 16},
            "regression_to_bin",
        ),
        CandidateSpec(
            "extra_trees_reg_bin(depth=16)",
            ExtraTreesRegressor(
                n_estimators=300,
                max_depth=16,
                min_samples_leaf=1,
                random_state=SEED,
                n_jobs=-1,
            ),
            {"model_family": "extra_trees_reg_bin", "n_estimators": 300, "max_depth": 16},
            "regression_to_bin",
        ),
    ]


def deep_candidates() -> list[CandidateSpec]:
    candidates: list[CandidateSpec] = []
    for c_value in [0.25, 1.0, 4.0]:
        candidates.append(
            CandidateSpec(
                f"ordinal_logistic(C={c_value})",
                CumulativeOrdinalLogistic(C=c_value, max_iter=2500, class_weight="balanced"),
                {"model_family": "ordinal_logistic", "C": c_value},
                "classification",
            )
        )
        candidates.append(
            CandidateSpec(
                f"multinomial_logistic(C={c_value})",
                LogisticRegression(C=c_value, max_iter=3000, class_weight="balanced"),
                {"model_family": "multinomial_logistic", "C": c_value},
                "classification",
            )
        )
    for c_value in [0.5, 1.0, 4.0]:
        for gamma in ["scale", 0.01]:
            candidates.append(
                CandidateSpec(
                    f"svc_rbf(C={c_value},gamma={gamma})",
                    SVC(C=c_value, kernel="rbf", gamma=gamma, class_weight="balanced"),
                    {"model_family": "svc_rbf", "C": c_value, "gamma": gamma},
                    "classification",
                )
            )
    for n_estimators in [300, 600]:
        for max_depth in [8, None]:
            candidates.append(
                CandidateSpec(
                    f"rf_cls(n_estimators={n_estimators},max_depth={max_depth})",
                    RandomForestClassifier(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        min_samples_leaf=1,
                        class_weight="balanced_subsample",
                        random_state=SEED,
                        n_jobs=-1,
                    ),
                    {"model_family": "rf_cls", "n_estimators": n_estimators, "max_depth": max_depth},
                    "classification",
                )
            )
            candidates.append(
                CandidateSpec(
                    f"extra_trees_cls(n_estimators={n_estimators},max_depth={max_depth})",
                    ExtraTreesClassifier(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        min_samples_leaf=1,
                        class_weight="balanced",
                        random_state=SEED,
                        n_jobs=-1,
                    ),
                    {"model_family": "extra_trees_cls", "n_estimators": n_estimators, "max_depth": max_depth},
                    "classification",
                )
            )
    for alpha in [0.1, 1.0, 10.0, 100.0]:
        candidates.append(
            CandidateSpec(
                f"ridge_reg_bin(alpha={alpha})",
                Ridge(alpha=alpha),
                {"model_family": "ridge_reg_bin", "alpha": alpha},
                "regression_to_bin",
            )
        )
    for alpha in [0.001, 0.01, 0.1, 1.0]:
        candidates.append(
            CandidateSpec(
                f"elasticnet_reg_bin(alpha={alpha},l1_ratio=0.1)",
                ElasticNet(alpha=alpha, l1_ratio=0.1, max_iter=50000, random_state=SEED),
                {"model_family": "elasticnet_reg_bin", "alpha": alpha, "l1_ratio": 0.1},
                "regression_to_bin",
            )
        )
    for c_value in [0.5, 1.0, 4.0]:
        for epsilon in [0.01, 0.05]:
            for gamma in ["scale", 0.01]:
                candidates.append(
                    CandidateSpec(
                        f"svr_rbf_reg_bin(C={c_value},epsilon={epsilon},gamma={gamma})",
                        SVR(C=c_value, epsilon=epsilon, gamma=gamma, kernel="rbf"),
                        {
                            "model_family": "svr_rbf_reg_bin",
                            "C": c_value,
                            "epsilon": epsilon,
                            "gamma": gamma,
                        },
                        "regression_to_bin",
                    )
                )
    for n_estimators in [300, 600]:
        for max_depth in [8, None]:
            candidates.append(
                CandidateSpec(
                    f"rf_reg_bin(n_estimators={n_estimators},max_depth={max_depth})",
                    RandomForestRegressor(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        min_samples_leaf=1,
                        random_state=SEED,
                        n_jobs=-1,
                    ),
                    {"model_family": "rf_reg_bin", "n_estimators": n_estimators, "max_depth": max_depth},
                    "regression_to_bin",
                )
            )
            candidates.append(
                CandidateSpec(
                    f"extra_trees_reg_bin(n_estimators={n_estimators},max_depth={max_depth})",
                    ExtraTreesRegressor(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        min_samples_leaf=1,
                        random_state=SEED,
                        n_jobs=-1,
                    ),
                    {"model_family": "extra_trees_reg_bin", "n_estimators": n_estimators, "max_depth": max_depth},
                    "regression_to_bin",
                )
            )
    candidates.append(
        CandidateSpec(
            "dummy_prior_cls",
            DummyClassifier(strategy="prior"),
            {"model_family": "dummy_prior_cls"},
            "classification",
        )
    )
    return candidates


def evaluate_candidate(
    *,
    X_train: np.ndarray,
    y_train_labels: np.ndarray,
    y_train_continuous: np.ndarray,
    X_val: np.ndarray,
    y_val_labels: np.ndarray,
    candidate: CandidateSpec,
    thresholds: tuple[float, float],
) -> dict[str, Any]:
    pipeline = build_pipeline(candidate.estimator)
    fit_target = y_train_labels if candidate.target_type == "classification" else y_train_continuous
    with parallel_backend("threading", n_jobs=1):
        pipeline.fit(X_train, fit_target)
    raw_pred = pipeline.predict(X_val)
    pred_labels = raw_pred.astype(int) if candidate.target_type == "classification" else regressor_to_labels(raw_pred, thresholds)
    metrics = classification_metrics(y_val_labels, pred_labels)
    metrics["pipeline"] = pipeline
    return metrics


def nested_cv_for_candidates(
    *,
    frame: pd.DataFrame,
    X: np.ndarray,
    label_scheme: str,
    outer_splits: int,
    inner_splits: int,
    candidates: list[CandidateSpec],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    groups = frame["family_id_norm"].astype(str).to_numpy()
    y_continuous = pd.to_numeric(frame["RIFL_Total"], errors="coerce").to_numpy(dtype=float)
    strat_labels = provisional_stratification_labels(y_continuous, label_scheme)
    resolved_outer_splits = effective_split_count(strat_labels, groups, outer_splits)
    outer_cv = StratifiedGroupKFold(n_splits=resolved_outer_splits, shuffle=True, random_state=SEED)

    fold_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    prediction_rows: list[pd.DataFrame] = []

    for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X, strat_labels, groups), start=1):
        X_train = X[train_idx]
        X_val = X[val_idx]
        y_train_cont = y_continuous[train_idx]
        y_val_cont = y_continuous[val_idx]
        groups_train = groups[train_idx]

        thresholds = fit_thresholds(y_train_cont, label_scheme)
        y_train = apply_thresholds(y_train_cont, thresholds)
        y_val = apply_thresholds(y_val_cont, thresholds)
        assert_all_classes_present(y_train, context=f"Outer train fold {fold_idx}")
        assert_all_classes_present(y_val, context=f"Outer validation fold {fold_idx}")

        resolved_inner_splits = effective_split_count(y_train, groups_train, inner_splits)
        inner_cv = StratifiedGroupKFold(
            n_splits=resolved_inner_splits,
            shuffle=True,
            random_state=SEED + fold_idx,
        )

        candidate_summaries: list[dict[str, Any]] = []
        for candidate in candidates:
            inner_qwk: list[float] = []
            inner_balanced: list[float] = []
            inner_macro_f1: list[float] = []
            for inner_fold_idx, (inner_train_idx, inner_val_idx) in enumerate(
                inner_cv.split(X_train, y_train, groups_train),
                start=1,
            ):
                X_inner_train = X_train[inner_train_idx]
                X_inner_val = X_train[inner_val_idx]
                y_inner_train_cont = y_train_cont[inner_train_idx]
                y_inner_val_cont = y_train_cont[inner_val_idx]

                inner_thresholds = fit_thresholds(y_inner_train_cont, label_scheme)
                y_inner_train = apply_thresholds(y_inner_train_cont, inner_thresholds)
                y_inner_val = apply_thresholds(y_inner_val_cont, inner_thresholds)
                assert_all_classes_present(y_inner_train, context=f"Inner train fold {fold_idx}.{inner_fold_idx}")
                assert_all_classes_present(y_inner_val, context=f"Inner validation fold {fold_idx}.{inner_fold_idx}")

                metrics = evaluate_candidate(
                    X_train=X_inner_train,
                    y_train_labels=y_inner_train,
                    y_train_continuous=y_inner_train_cont,
                    X_val=X_inner_val,
                    y_val_labels=y_inner_val,
                    candidate=candidate,
                    thresholds=inner_thresholds,
                )
                inner_qwk.append(float(metrics["quadratic_weighted_kappa"]))
                inner_balanced.append(float(metrics["balanced_accuracy"]))
                inner_macro_f1.append(float(metrics["macro_f1"]))

            candidate_rows.append(
                {
                    "outer_fold": fold_idx,
                    "candidate_name": candidate.candidate_name,
                    "best_params": serialize_params(candidate.params),
                    "target_type": candidate.target_type,
                    "inner_mean_quadratic_weighted_kappa": float(np.mean(inner_qwk)),
                    "inner_mean_balanced_accuracy": float(np.mean(inner_balanced)),
                    "inner_mean_macro_f1": float(np.mean(inner_macro_f1)),
                }
            )
            candidate_summaries.append(
                {
                    "candidate": candidate,
                    "mean_qwk": float(np.mean(inner_qwk)),
                    "mean_balanced_accuracy": float(np.mean(inner_balanced)),
                    "mean_macro_f1": float(np.mean(inner_macro_f1)),
                }
            )

        best_candidate = max(
            candidate_summaries,
            key=lambda row: (
                row["mean_qwk"],
                row["mean_balanced_accuracy"],
                row["mean_macro_f1"],
                row["candidate"].candidate_name,
            ),
        )["candidate"]

        final_metrics = evaluate_candidate(
            X_train=X_train,
            y_train_labels=y_train,
            y_train_continuous=y_train_cont,
            X_val=X_val,
            y_val_labels=y_val,
            candidate=best_candidate,
            thresholds=thresholds,
        )
        final_pipeline = final_metrics.pop("pipeline")
        final_raw_pred = final_pipeline.predict(X_val)
        final_pred_labels = (
            final_raw_pred.astype(int)
            if best_candidate.target_type == "classification"
            else regressor_to_labels(final_raw_pred, thresholds)
        )

        fold_rows.append(
            {
                "fold": fold_idx,
                "label_scheme": label_scheme,
                "thresholds": json.dumps([float(value) for value in thresholds]),
                "outer_train_class_counts": json.dumps(pd.Series(y_train).value_counts().sort_index().to_dict()),
                "outer_val_class_counts": json.dumps(pd.Series(y_val).value_counts().sort_index().to_dict()),
                "best_candidate_name": best_candidate.candidate_name,
                "best_params": serialize_params(best_candidate.params),
                "best_target_type": best_candidate.target_type,
                "resolved_outer_splits": resolved_outer_splits,
                "resolved_inner_splits": resolved_inner_splits,
                **final_metrics,
            }
        )

        fold_frame = frame.iloc[val_idx].copy()
        fold_frame["fold"] = fold_idx
        fold_frame["label_scheme"] = label_scheme
        fold_frame["thresholds"] = json.dumps([float(value) for value in thresholds])
        fold_frame["target_class"] = y_val
        fold_frame["predicted_class"] = final_pred_labels
        fold_frame["target_label"] = fold_frame["target_class"].map(lambda idx: LABEL_NAMES[int(idx)])
        fold_frame["predicted_label"] = fold_frame["predicted_class"].map(lambda idx: LABEL_NAMES[int(idx)])
        prediction_rows.append(
            fold_frame[
                [
                    "fold",
                    "label_scheme",
                    "thresholds",
                    "family_id_norm",
                    "RIFL_Total",
                    "target_class",
                    "predicted_class",
                    "target_label",
                    "predicted_label",
                ]
            ]
        )

    fold_df = pd.DataFrame(fold_rows)
    candidate_df = pd.DataFrame(candidate_rows)
    prediction_df = pd.concat(prediction_rows, ignore_index=True)
    global_thresholds = fit_thresholds(y_continuous, label_scheme)
    global_labels = apply_thresholds(y_continuous, global_thresholds)
    summary = {
        "rows": int(len(frame)),
        "families": int(frame["family_id_norm"].nunique()),
        "label_scheme": label_scheme,
        "label_names": list(LABEL_NAMES),
        "fixed_thresholds_reference": [float(value) for value in FIXED_THRESHOLDS],
        "global_thresholds": [float(value) for value in global_thresholds],
        "global_class_counts": {
            str(int(label)): int(count)
            for label, count in pd.Series(global_labels).value_counts().sort_index().items()
        },
        "fold_thresholds": [json.loads(value) for value in fold_df["thresholds"].astype(str)],
        "fold_train_class_counts": [json.loads(value) for value in fold_df["outer_train_class_counts"].astype(str)],
        "fold_val_class_counts": [json.loads(value) for value in fold_df["outer_val_class_counts"].astype(str)],
        "resolved_outer_splits": int(fold_df["resolved_outer_splits"].iloc[0]),
        "resolved_inner_splits": int(fold_df["resolved_inner_splits"].mode().iloc[0]),
        "quadratic_weighted_kappa_mean": float(fold_df["quadratic_weighted_kappa"].mean()),
        "quadratic_weighted_kappa_std": float(fold_df["quadratic_weighted_kappa"].std(ddof=1)),
        "balanced_accuracy_mean": float(fold_df["balanced_accuracy"].mean()),
        "balanced_accuracy_std": float(fold_df["balanced_accuracy"].std(ddof=1)),
        "macro_f1_mean": float(fold_df["macro_f1"].mean()),
        "macro_f1_std": float(fold_df["macro_f1"].std(ddof=1)),
        "recall_low_mean": float(fold_df["recall_low"].mean()),
        "recall_medium_mean": float(fold_df["recall_medium"].mean()),
        "recall_high_mean": float(fold_df["recall_high"].mean()),
        "winning_model_counts": json.dumps(
            fold_df["best_candidate_name"].value_counts().sort_index().to_dict(),
            sort_keys=True,
        ),
        "winning_target_type_counts": json.dumps(
            fold_df["best_target_type"].value_counts().sort_index().to_dict(),
            sort_keys=True,
        ),
    }
    return fold_df, candidate_df, prediction_df, summary


def load_feature_sets_for_level(
    *,
    args: argparse.Namespace,
    evaluation_level: str,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    scores = load_scores_frame(args)
    original_frame = load_cached_frame(Path(args.original_features_cache), scores)
    block_v1_frame = load_cached_frame(Path(args.block_v1_features_cache), scores)
    block_v2_frame = load_cached_frame(Path(args.block_v2_features_cache), scores)
    regimes = build_regimes(
        original_frame=original_frame,
        block_v1_frame=block_v1_frame,
        block_v2_frame=block_v2_frame,
    )
    if args.regime not in regimes:
        raise ValueError(f"Unknown regime '{args.regime}'. Available: {sorted(regimes)}")

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    regime_frame = regimes[args.regime].copy()

    if evaluation_level == "transcript":
        sbert, distil, longformer = compute_regime_embeddings(
            regime_name=args.regime,
            frame=regime_frame,
            cache_dir=cache_dir,
            device=device,
            args=args,
        )
        feature_sets = build_deep_feature_sets(regime_frame, sbert=sbert, distil=distil, longformer=longformer)
        chosen = {name: feature_sets[name] for name in args.transcript_feature_sets if name in feature_sets}
        return regime_frame, chosen

    family_frame = build_family_frame(regime_frame)
    family_sbert, _, family_longformer = compute_regime_embeddings(
        regime_name=f"{args.regime}__family_probe",
        frame=family_frame,
        cache_dir=cache_dir,
        device=device,
        args=args,
    )
    family_feature_sets = build_family_feature_sets(
        family_frame,
        sbert=family_sbert,
        longformer=family_longformer,
    )
    chosen = {name: family_feature_sets[name] for name in args.family_feature_sets if name in family_feature_sets}
    return family_frame, chosen


def load_previous_summary(canonical_output_dir: Path, prefix: str) -> dict[str, Any] | None:
    summary_path = canonical_output_dir / f"{prefix}_summary.json"
    if not summary_path.exists():
        return None
    with summary_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_run_artifacts(
    *,
    output_dir: Path,
    prefix: str,
    evaluation_level: str,
    feature_set: str,
    regime: str,
    fold_df: pd.DataFrame,
    candidate_df: pd.DataFrame,
    prediction_df: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    fold_path = output_dir / f"{prefix}_fold_metrics.csv"
    candidate_path = output_dir / f"{prefix}_candidate_metrics.csv"
    prediction_path = output_dir / f"{prefix}_predictions.csv"
    summary_path = output_dir / f"{prefix}_summary.json"

    fold_out = fold_df.copy()
    candidate_out = candidate_df.copy()
    prediction_out = prediction_df.copy()
    fold_out.insert(0, "evaluation_level", evaluation_level)
    fold_out.insert(1, "regime", regime)
    fold_out.insert(2, "feature_set", feature_set)
    candidate_out.insert(0, "evaluation_level", evaluation_level)
    candidate_out.insert(1, "regime", regime)
    candidate_out.insert(2, "feature_set", feature_set)
    prediction_out.insert(0, "evaluation_level", evaluation_level)
    prediction_out.insert(1, "regime", regime)
    prediction_out.insert(2, "feature_set", feature_set)

    fold_out.to_csv(fold_path, index=False)
    candidate_out.to_csv(candidate_path, index=False)
    prediction_out.to_csv(prediction_path, index=False)

    metadata = {
        "evaluation_level": evaluation_level,
        "feature_set": feature_set,
        "regime": regime,
        **summary,
    }
    summary_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_global_determinism(SEED)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    canonical_output_dir = Path(args.canonical_output_dir)
    canonical_output_dir.mkdir(parents=True, exist_ok=True)

    screening_rows: list[dict[str, Any]] = []
    deep_rows: list[dict[str, Any]] = []
    best_rows: list[dict[str, Any]] = []

    screen_candidate_specs = screen_candidates()
    deep_candidate_specs = deep_candidates()

    for evaluation_level in EVALUATION_LEVELS:
        frame, feature_sets = load_feature_sets_for_level(args=args, evaluation_level=evaluation_level)
        if not feature_sets:
            raise ValueError(f"No feature sets available for {evaluation_level}.")

        for label_scheme in LABEL_SCHEMES:
            for feature_set_name, X in feature_sets.items():
                _, _, _, screen_summary = nested_cv_for_candidates(
                    frame=frame,
                    X=np.asarray(X, dtype=np.float32),
                    label_scheme=label_scheme,
                    outer_splits=args.screen_outer_splits,
                    inner_splits=args.screen_inner_splits,
                    candidates=screen_candidate_specs,
                )
                screening_rows.append(
                    {
                        "evaluation_level": evaluation_level,
                        "label_scheme": label_scheme,
                        "feature_set": feature_set_name,
                        "quadratic_weighted_kappa_mean": screen_summary["quadratic_weighted_kappa_mean"],
                        "balanced_accuracy_mean": screen_summary["balanced_accuracy_mean"],
                        "macro_f1_mean": screen_summary["macro_f1_mean"],
                    }
                )

            screening_df = pd.DataFrame(screening_rows)
            shortlisted = (
                screening_df.loc[
                    screening_df["evaluation_level"].eq(evaluation_level)
                    & screening_df["label_scheme"].eq(label_scheme)
                ]
                .sort_values(
                    ["quadratic_weighted_kappa_mean", "balanced_accuracy_mean", "macro_f1_mean", "feature_set"],
                    ascending=[False, False, False, True],
                )
                .head(args.top_feature_sets)
            )

            for feature_set_name in shortlisted["feature_set"].tolist():
                X = np.asarray(feature_sets[feature_set_name], dtype=np.float32)
                fold_df, candidate_df, prediction_df, deep_summary = nested_cv_for_candidates(
                    frame=frame,
                    X=X,
                    label_scheme=label_scheme,
                    outer_splits=args.deep_outer_splits,
                    inner_splits=args.deep_inner_splits,
                    candidates=deep_candidate_specs,
                )
                deep_rows.append(
                    {
                        "evaluation_level": evaluation_level,
                        "label_scheme": label_scheme,
                        "feature_set": feature_set_name,
                        "quadratic_weighted_kappa_mean": deep_summary["quadratic_weighted_kappa_mean"],
                        "balanced_accuracy_mean": deep_summary["balanced_accuracy_mean"],
                        "macro_f1_mean": deep_summary["macro_f1_mean"],
                        "winning_model_counts": deep_summary["winning_model_counts"],
                        "winning_target_type_counts": deep_summary["winning_target_type_counts"],
                    }
                )

                combo_prefix = f"{evaluation_level}_{label_scheme}__{feature_set_name}"
                save_run_artifacts(
                    output_dir=output_dir,
                    prefix=combo_prefix,
                    evaluation_level=evaluation_level,
                    feature_set=feature_set_name,
                    regime=args.regime,
                    fold_df=fold_df,
                    candidate_df=candidate_df,
                    prediction_df=prediction_df,
                    summary=deep_summary,
                )

            deep_df = pd.DataFrame(deep_rows)
            combo_best = (
                deep_df.loc[
                    deep_df["evaluation_level"].eq(evaluation_level)
                    & deep_df["label_scheme"].eq(label_scheme)
                ]
                .sort_values(
                    ["quadratic_weighted_kappa_mean", "balanced_accuracy_mean", "macro_f1_mean", "feature_set"],
                    ascending=[False, False, False, True],
                )
                .iloc[0]
                .to_dict()
            )
            prefix = f"{evaluation_level}_{label_scheme}"
            previous_summary = load_previous_summary(canonical_output_dir, prefix)
            source_prefix = f"{prefix}__{combo_best['feature_set']}"
            for suffix in ["fold_metrics.csv", "candidate_metrics.csv", "predictions.csv", "summary.json"]:
                src = output_dir / f"{source_prefix}_{suffix}"
                dst = canonical_output_dir / f"{prefix}_{suffix}"
                dst.write_bytes(src.read_bytes())

            best_rows.append(
                {
                    "evaluation_level": evaluation_level,
                    "label_scheme": label_scheme,
                    "feature_set": combo_best["feature_set"],
                    "quadratic_weighted_kappa_mean": combo_best["quadratic_weighted_kappa_mean"],
                    "balanced_accuracy_mean": combo_best["balanced_accuracy_mean"],
                    "macro_f1_mean": combo_best["macro_f1_mean"],
                    "previous_quadratic_weighted_kappa_mean": (
                        previous_summary.get("quadratic_weighted_kappa_mean") if previous_summary else np.nan
                    ),
                    "qwk_delta_vs_previous": (
                        combo_best["quadratic_weighted_kappa_mean"]
                        - float(previous_summary.get("quadratic_weighted_kappa_mean"))
                        if previous_summary and previous_summary.get("quadratic_weighted_kappa_mean") is not None
                        else np.nan
                    ),
                    "winning_model_counts": combo_best["winning_model_counts"],
                    "winning_target_type_counts": combo_best["winning_target_type_counts"],
                }
            )

    screening_df = pd.DataFrame(screening_rows).sort_values(
        ["evaluation_level", "label_scheme", "quadratic_weighted_kappa_mean", "balanced_accuracy_mean"],
        ascending=[True, True, False, False],
    ).reset_index(drop=True)
    deep_df = pd.DataFrame(deep_rows).sort_values(
        ["evaluation_level", "label_scheme", "quadratic_weighted_kappa_mean", "balanced_accuracy_mean"],
        ascending=[True, True, False, False],
    ).reset_index(drop=True)
    best_df = pd.DataFrame(best_rows).sort_values(
        ["evaluation_level", "label_scheme"], ascending=[True, True]
    ).reset_index(drop=True)

    screening_df.to_csv(output_dir / "screening_results.csv", index=False)
    deep_df.to_csv(output_dir / "deep_results.csv", index=False)
    best_df.to_csv(output_dir / "best_results.csv", index=False)

    summary_md_lines = [
        "# CCM+KFP Ordinal Exhaustive Search",
        "",
        "## Best Results",
        "",
    ]
    try:
        summary_md_lines.append(best_df.to_markdown(index=False))
    except Exception:
        summary_md_lines.extend(["```text", best_df.to_string(index=False), "```"])
    (output_dir / "summary.md").write_text("\n".join(summary_md_lines) + "\n", encoding="utf-8")

    print("====================================================================")
    print("CCM+KFP ORDINAL EXHAUSTIVE SEARCH")
    print("====================================================================")
    print(best_df.to_string(index=False))
    print()
    print(f"Saved screening results: {output_dir / 'screening_results.csv'}")
    print(f"Saved deep results: {output_dir / 'deep_results.csv'}")
    print(f"Saved best results: {output_dir / 'best_results.csv'}")
    print(f"Saved summary: {output_dir / 'summary.md'}")
    print(f"Updated canonical ordinal outputs in: {canonical_output_dir}")


if __name__ == "__main__":
    main()
