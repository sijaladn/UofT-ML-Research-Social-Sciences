#!/usr/bin/env python3
"""Ordinal classification experiments on the dyad-corrected combined CCM+KFP dataset."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.base import BaseEstimator
from sklearn.base import ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from sklearn.metrics import recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ccm_kfp_exhaustive_runner import build_deep_feature_sets
from ccm_kfp_exhaustive_runner import build_family_feature_sets
from ccm_kfp_exhaustive_runner import build_family_frame
from ccm_kfp_exhaustive_runner import build_regimes
from ccm_kfp_exhaustive_runner import choose_device
from ccm_kfp_exhaustive_runner import compute_regime_embeddings
from ccm_kfp_exhaustive_runner import load_cached_frame
from ccm_kfp_exhaustive_runner import set_global_determinism
from ccm_kfp_exhaustive_runner import SEED
from combined_ccm_kfp_dataset import DEFAULT_COMBINED_SCORES_HEADER_ROW
from combined_ccm_kfp_dataset import DEFAULT_COMBINED_SCORES_PATH
from combined_ccm_kfp_dataset import DEFAULT_COMBINED_SCORES_SHEET
from combined_ccm_kfp_dataset import load_combined_dataset

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

LABEL_NAMES = ("low", "medium", "high")
FIXED_THRESHOLDS = (2.5, 4.0)
TRANSCRIPT_FALLBACK_FEATURE_SET = "longformer_plus_numeric_proxy_meta"
FAMILY_FALLBACK_FEATURE_SET = "family_longformer_plus_numeric_proxy_meta"


class CumulativeOrdinalLogistic(BaseEstimator, ClassifierMixin):
    """Cumulative-threshold ordinal classifier built from balanced logistic heads."""

    def __init__(
        self,
        *,
        C: float = 1.0,
        max_iter: int = 2000,
        class_weight: str | dict[int, float] | None = "balanced",
        solver: str = "lbfgs",
    ) -> None:
        self.C = C
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.solver = solver

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CumulativeOrdinalLogistic":
        y_array = np.asarray(y, dtype=int)
        classes = np.unique(y_array)
        if len(classes) < 3:
            raise ValueError("CumulativeOrdinalLogistic requires at least 3 ordered classes.")
        if not np.array_equal(classes, np.arange(len(classes))):
            raise ValueError("Ordinal classes must be encoded as consecutive integers starting at 0.")

        self.classes_ = classes
        self.models_: list[LogisticRegression] = []
        for threshold in range(len(classes) - 1):
            binary_target = (y_array > threshold).astype(int)
            if len(np.unique(binary_target)) < 2:
                raise ValueError(
                    f"Binary target for threshold {threshold} is degenerate; cannot fit ordinal model."
                )
            model = LogisticRegression(
                C=self.C,
                max_iter=self.max_iter,
                class_weight=self.class_weight,
                solver=self.solver,
            )
            model.fit(X, binary_target)
            self.models_.append(model)
        return self

    def _cumulative_probabilities(self, X: np.ndarray) -> np.ndarray:
        cumulative = np.column_stack([model.predict_proba(X)[:, 1] for model in self.models_])
        for idx in range(1, cumulative.shape[1]):
            cumulative[:, idx] = np.minimum(cumulative[:, idx - 1], cumulative[:, idx])
        return np.clip(cumulative, 0.0, 1.0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        cumulative = self._cumulative_probabilities(X)
        probabilities = np.zeros((X.shape[0], len(self.classes_)), dtype=float)
        probabilities[:, 0] = 1.0 - cumulative[:, 0]
        for idx in range(1, len(self.classes_) - 1):
            probabilities[:, idx] = cumulative[:, idx - 1] - cumulative[:, idx]
        probabilities[:, -1] = cumulative[:, -1]
        probabilities = np.clip(probabilities, 0.0, 1.0)
        row_sums = probabilities.sum(axis=1, keepdims=True)
        probabilities = np.divide(
            probabilities,
            row_sums,
            out=np.full_like(probabilities, 1.0 / len(self.classes_)),
            where=row_sums > 0,
        )
        return probabilities

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-path", default=str(DEFAULT_COMBINED_SCORES_PATH))
    parser.add_argument("--scores-sheet", default=DEFAULT_COMBINED_SCORES_SHEET)
    parser.add_argument("--scores-header-row", type=int, default=DEFAULT_COMBINED_SCORES_HEADER_ROW)
    parser.add_argument(
        "--cleaned-dataset-csv",
        default="outputs/combined_dataset_audit/final_combined_dataset.csv",
        help="Optional cleaned combined dataset from the audit script.",
    )
    parser.add_argument("--original-features-cache", default="outputs/slice_rankings/transcript_features.csv")
    parser.add_argument("--block-v1-features-cache", default="outputs/block_to_book_style_experiment/transcript_features.csv")
    parser.add_argument("--block-v2-features-cache", default="outputs/block_to_book_style_experiment_v2/transcript_features.csv")
    parser.add_argument("--cache-dir", default="outputs/ccm_kfp_exhaustive_search/cache")
    parser.add_argument("--output-dir", default="outputs/ccm_kfp_ordinal")
    parser.add_argument("--regime", default="ccm_v1__kfp_v1")
    parser.add_argument(
        "--evaluation-level",
        default="family",
        choices=["transcript", "family"],
    )
    parser.add_argument(
        "--label-scheme",
        default="fixed_3bin",
        choices=["fixed_3bin", "quantile_3bin"],
    )
    parser.add_argument(
        "--feature-set",
        default="",
        help="Optional feature set override. Defaults to metadata-backed best feature set per level.",
    )
    parser.add_argument(
        "--metadata-path",
        default="outputs/ccm_kfp_targeted_search/run_metadata.json",
        help="Metadata file used to resolve the best feature set when --feature-set is omitted.",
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


def load_scores_frame(args: argparse.Namespace) -> pd.DataFrame:
    cleaned_path = Path(args.cleaned_dataset_csv)
    if cleaned_path.exists():
        return pd.read_csv(cleaned_path)
    return load_combined_dataset(
        scores_path=args.scores_path,
        sheet_name=args.scores_sheet,
        header_row=args.scores_header_row,
    )


def resolve_feature_set(args: argparse.Namespace) -> str:
    if args.feature_set:
        return args.feature_set
    metadata_path = Path(args.metadata_path)
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as fh:
            metadata = json.load(fh)
        key = "best_family" if args.evaluation_level == "family" else "best_transcript"
        payload = metadata.get(key) or {}
        feature_set = str(payload.get("feature_set") or "").strip()
        if feature_set:
            return feature_set
    return FAMILY_FALLBACK_FEATURE_SET if args.evaluation_level == "family" else TRANSCRIPT_FALLBACK_FEATURE_SET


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


def model_candidates() -> list[tuple[str, Any, dict[str, Any]]]:
    candidates: list[tuple[str, Any, dict[str, Any]]] = []
    for c_value in [0.25, 1.0, 4.0]:
        params = {"C": c_value, "max_iter": 2000, "class_weight": "balanced"}
        candidates.append(
            (
                f"ordinal_logistic(C={c_value})",
                CumulativeOrdinalLogistic(C=c_value, max_iter=2000, class_weight="balanced"),
                {"model_family": "ordinal_logistic", **params},
            )
        )
    for c_value in [0.25, 1.0, 4.0]:
        params = {"C": c_value, "max_iter": 2000, "class_weight": "balanced"}
        candidates.append(
            (
                f"multinomial_logistic(C={c_value})",
                LogisticRegression(
                    C=c_value,
                    max_iter=2000,
                    class_weight="balanced",
                ),
                {"model_family": "multinomial_logistic", **params},
            )
        )
    for c_value in [0.5, 1.0, 4.0]:
        params = {"C": c_value, "kernel": "linear", "class_weight": "balanced"}
        candidates.append(
            (
                f"svc_linear(C={c_value})",
                SVC(C=c_value, kernel="linear", class_weight="balanced"),
                {"model_family": "svc_linear", **params},
            )
        )
    for c_value in [0.5, 1.0, 4.0]:
        for gamma in ["scale", 0.01, 0.1]:
            params = {"C": c_value, "kernel": "rbf", "gamma": gamma, "class_weight": "balanced"}
            candidates.append(
                (
                    f"svc_rbf(C={c_value},gamma={gamma})",
                    SVC(C=c_value, kernel="rbf", gamma=gamma, class_weight="balanced"),
                    {"model_family": "svc_rbf", **params},
                )
            )
    return candidates


def provisional_stratification_labels(values: np.ndarray, label_scheme: str) -> np.ndarray:
    if label_scheme == "fixed_3bin":
        return apply_thresholds(values, FIXED_THRESHOLDS)
    labels = pd.qcut(values, q=3, labels=False, duplicates="drop")
    if pd.Series(labels).nunique() != 3:
        raise ValueError("Global quantile stratification did not produce 3 classes.")
    return np.asarray(labels, dtype=int)


def fit_thresholds(values: np.ndarray, label_scheme: str) -> tuple[float, float]:
    if label_scheme == "fixed_3bin":
        return FIXED_THRESHOLDS
    threshold_1, threshold_2 = np.quantile(values, [1 / 3, 2 / 3])
    thresholds = (float(threshold_1), float(threshold_2))
    if not thresholds[0] < thresholds[1]:
        raise ValueError(
            f"Quantile thresholds are not strictly ordered: {thresholds[0]:.4f}, {thresholds[1]:.4f}"
        )
    return thresholds


def apply_thresholds(values: np.ndarray, thresholds: tuple[float, float]) -> np.ndarray:
    return np.digitize(values, bins=np.asarray(thresholds, dtype=float), right=False).astype(int)


def assert_all_classes_present(labels: np.ndarray, *, context: str) -> None:
    unique_labels = sorted(np.unique(labels).tolist())
    if unique_labels != [0, 1, 2]:
        raise ValueError(f"{context} is missing one or more classes: observed {unique_labels}")


def effective_split_count(labels: np.ndarray, groups: np.ndarray, requested: int) -> int:
    label_counts = pd.Series(labels).value_counts()
    if label_counts.empty:
        raise ValueError("Cannot determine cross-validation splits without labels.")
    max_splits = min(int(label_counts.min()), int(pd.Series(groups).nunique()))
    if max_splits < 2:
        raise ValueError("Need at least 2 valid stratified group splits.")
    return min(requested, max_splits)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    conf = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    per_class_recall = recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "quadratic_weighted_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_low": float(per_class_recall[0]),
        "recall_medium": float(per_class_recall[1]),
        "recall_high": float(per_class_recall[2]),
        "confusion_matrix": json.dumps(conf.tolist()),
    }


def evaluate_candidate(
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    estimator: Any,
) -> dict[str, Any]:
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=True)),
            ("model", estimator),
        ]
    )
    with parallel_backend("threading", n_jobs=1):
        pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_val)
    metrics = classification_metrics(y_val, predictions)
    metrics["pipeline"] = pipeline
    return metrics


def nested_ordinal_cv(
    *,
    frame: pd.DataFrame,
    X: np.ndarray,
    label_scheme: str,
    outer_splits: int,
    inner_splits: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    groups = frame["family_id_norm"].astype(str).to_numpy()
    y_continuous = pd.to_numeric(frame["RIFL_Total"], errors="coerce").to_numpy(dtype=float)
    strat_labels = provisional_stratification_labels(y_continuous, label_scheme)
    resolved_outer_splits = effective_split_count(strat_labels, groups, outer_splits)

    outer_cv = StratifiedGroupKFold(
        n_splits=resolved_outer_splits,
        shuffle=True,
        random_state=SEED,
    )

    fold_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []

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
        for candidate_name, estimator, params in model_candidates():
            inner_scores: list[float] = []
            inner_balanced: list[float] = []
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
                    y_train=y_inner_train,
                    X_val=X_inner_val,
                    y_val=y_inner_val,
                    estimator=estimator,
                )
                inner_scores.append(float(metrics["quadratic_weighted_kappa"]))
                inner_balanced.append(float(metrics["balanced_accuracy"]))

            mean_qwk = float(np.mean(inner_scores))
            mean_balanced_accuracy = float(np.mean(inner_balanced))
            candidate_rows.append(
                {
                    "outer_fold": fold_idx,
                    "candidate_name": candidate_name,
                    "best_params": serialize_params(params),
                    "inner_mean_quadratic_weighted_kappa": mean_qwk,
                    "inner_mean_balanced_accuracy": mean_balanced_accuracy,
                }
            )
            candidate_summaries.append(
                {
                    "candidate_name": candidate_name,
                    "estimator": estimator,
                    "params": params,
                    "mean_qwk": mean_qwk,
                    "mean_balanced_accuracy": mean_balanced_accuracy,
                }
            )

        best_candidate = max(
            candidate_summaries,
            key=lambda row: (row["mean_qwk"], row["mean_balanced_accuracy"], row["candidate_name"]),
        )

        final_metrics = evaluate_candidate(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            estimator=best_candidate["estimator"],
        )
        final_pipeline = final_metrics.pop("pipeline")
        final_predictions = final_pipeline.predict(X_val)

        fold_rows.append(
            {
                "fold": fold_idx,
                "label_scheme": label_scheme,
                "thresholds": json.dumps([float(value) for value in thresholds]),
                "outer_train_class_counts": json.dumps(pd.Series(y_train).value_counts().sort_index().to_dict()),
                "outer_val_class_counts": json.dumps(pd.Series(y_val).value_counts().sort_index().to_dict()),
                "best_candidate_name": best_candidate["candidate_name"],
                "best_params": serialize_params(best_candidate["params"]),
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
        fold_frame["predicted_class"] = final_predictions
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
    summary_df = pd.DataFrame(
        [
            {
                "label_scheme": label_scheme,
                "quadratic_weighted_kappa_mean": float(fold_df["quadratic_weighted_kappa"].mean()),
                "quadratic_weighted_kappa_std": float(fold_df["quadratic_weighted_kappa"].std(ddof=1)),
                "balanced_accuracy_mean": float(fold_df["balanced_accuracy"].mean()),
                "balanced_accuracy_std": float(fold_df["balanced_accuracy"].std(ddof=1)),
                "macro_f1_mean": float(fold_df["macro_f1"].mean()),
                "macro_f1_std": float(fold_df["macro_f1"].std(ddof=1)),
                "recall_low_mean": float(fold_df["recall_low"].mean()),
                "recall_medium_mean": float(fold_df["recall_medium"].mean()),
                "recall_high_mean": float(fold_df["recall_high"].mean()),
                "resolved_outer_splits": int(fold_df["resolved_outer_splits"].iloc[0]),
                "resolved_inner_splits": int(fold_df["resolved_inner_splits"].mode().iloc[0]),
                "winning_model_counts": json.dumps(
                    fold_df["best_candidate_name"].value_counts().sort_index().to_dict(),
                    sort_keys=True,
                ),
            }
        ]
    )
    global_thresholds = fit_thresholds(y_continuous, label_scheme)
    global_labels = apply_thresholds(y_continuous, global_thresholds)
    metadata = {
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
        "resolved_outer_splits": int(summary_df["resolved_outer_splits"].iloc[0]),
        "resolved_inner_splits": int(summary_df["resolved_inner_splits"].iloc[0]),
    }
    return fold_df, candidate_df, prediction_df, summary_df.iloc[0].to_dict() | metadata


def prepare_feature_matrix(args: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray, str]:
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

    feature_set = resolve_feature_set(args)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    regime_frame = regimes[args.regime].copy()

    if args.evaluation_level == "transcript":
        sbert, distil, longformer = compute_regime_embeddings(
            regime_name=args.regime,
            frame=regime_frame,
            cache_dir=cache_dir,
            device=device,
            args=args,
        )
        feature_sets = build_deep_feature_sets(regime_frame, sbert=sbert, distil=distil, longformer=longformer)
        if feature_set not in feature_sets:
            raise ValueError(f"Transcript feature set '{feature_set}' not available. Choices: {sorted(feature_sets)}")
        return regime_frame, feature_sets[feature_set], feature_set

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
    if feature_set not in family_feature_sets:
        raise ValueError(f"Family feature set '{feature_set}' not available. Choices: {sorted(family_feature_sets)}")
    return family_frame, family_feature_sets[feature_set], feature_set


def main() -> None:
    args = parse_args()
    set_global_determinism(SEED)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame, X, feature_set = prepare_feature_matrix(args)
    fold_df, candidate_df, prediction_df, summary = nested_ordinal_cv(
        frame=frame,
        X=X.astype(np.float32),
        label_scheme=args.label_scheme,
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
    )

    prefix = f"{args.evaluation_level}_{args.label_scheme}"
    fold_path = output_dir / f"{prefix}_fold_metrics.csv"
    candidate_path = output_dir / f"{prefix}_candidate_metrics.csv"
    prediction_path = output_dir / f"{prefix}_predictions.csv"
    summary_path = output_dir / f"{prefix}_summary.json"

    fold_df.insert(0, "evaluation_level", args.evaluation_level)
    fold_df.insert(1, "regime", args.regime)
    fold_df.insert(2, "feature_set", feature_set)
    candidate_df.insert(0, "evaluation_level", args.evaluation_level)
    candidate_df.insert(1, "regime", args.regime)
    candidate_df.insert(2, "feature_set", feature_set)
    prediction_df.insert(0, "evaluation_level", args.evaluation_level)
    prediction_df.insert(1, "regime", args.regime)
    prediction_df.insert(2, "feature_set", feature_set)

    fold_df.to_csv(fold_path, index=False)
    candidate_df.to_csv(candidate_path, index=False)
    prediction_df.to_csv(prediction_path, index=False)

    metadata = {
        "evaluation_level": args.evaluation_level,
        "feature_set": feature_set,
        "regime": args.regime,
        "label_scheme": args.label_scheme,
        "scores_source": args.cleaned_dataset_csv if Path(args.cleaned_dataset_csv).exists() else args.scores_path,
        **summary,
    }
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)

    print("====================================================================")
    print("CCM+KFP ORDINAL CLASSIFICATION")
    print("====================================================================")
    print(f"Evaluation level: {args.evaluation_level}")
    print(f"Regime: {args.regime}")
    print(f"Feature set: {feature_set}")
    print(f"Label scheme: {args.label_scheme}")
    print(f"Quadratic weighted kappa: {metadata['quadratic_weighted_kappa_mean']:.4f} +/- {metadata['quadratic_weighted_kappa_std']:.4f}")
    print(f"Balanced accuracy: {metadata['balanced_accuracy_mean']:.4f}")
    print(f"Macro F1: {metadata['macro_f1_mean']:.4f}")
    print()
    print(f"Saved fold metrics: {fold_path}")
    print(f"Saved candidate metrics: {candidate_path}")
    print(f"Saved predictions: {prediction_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
