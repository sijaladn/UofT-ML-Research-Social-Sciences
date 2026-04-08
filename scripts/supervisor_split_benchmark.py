#!/usr/bin/env python3
"""Run fixed train/val/test benchmarks on the supervisor-provided split package."""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import f1_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.svm import LinearSVR
from sklearn.svm import SVC
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from frozen_encoder_linear_baselines import choose_device
from frozen_encoder_linear_baselines import clean_for_embedding
from frozen_encoder_linear_baselines import set_global_determinism
from rifl_slice_rankings_runner import build_transformer_embeddings
from supervisor_split_utils import DEFAULT_CCM_DOCX_ROOT
from supervisor_split_utils import DEFAULT_COMBINED_SCORES_HEADER_ROW
from supervisor_split_utils import DEFAULT_COMBINED_SCORES_PATH
from supervisor_split_utils import DEFAULT_COMBINED_SCORES_SHEET
from supervisor_split_utils import DEFAULT_KFP_DOCX_ROOT
from supervisor_split_utils import DEFAULT_SLICE_FEATURES_CACHE
from supervisor_split_utils import DEFAULT_SUPERVISOR_SPLIT_CSV
from supervisor_split_utils import attach_legacy_features
from supervisor_split_utils import load_previous_quality_lookup
from supervisor_split_utils import load_supervisor_split_frame

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

SEED = 42
DISTIL_MODEL_NAME = "distilbert-base-uncased"
LONGFORMER_MODEL_NAME = "allenai/longformer-base-4096"

DISPLAY_EMBEDDING_SOURCES = ("provided_1024", "my_distil", "my_longformer")
EMBEDDING_SOURCE_CHOICES = DISPLAY_EMBEDDING_SOURCES
MODEL_FAMILIES = ("ridge", "elasticnet", "svr_linear", "svr_rbf", "mlp")
FEATURE_SELECTOR_CHOICES = ("tree", "rf", "linear_svr")
TABLE_MODEL_ORDER = (
    "svr_reg_round",
    "random_forest_reg_round",
    "extra_trees_cls",
    "rbf_svm_cls",
    "random_forest_cls",
    "logreg_cls",
    "linear_svm_cls",
    "ridge_reg_round",
    "normal_baseline",
)
TABLE_LABELS = np.array([1, 2, 3, 4, 5], dtype=int)
DEFAULT_ATTACHED_TABLE_PATH = Path("New data/res_table_0320 (1).md")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--supervisor-split-csv",
        default=str(DEFAULT_SUPERVISOR_SPLIT_CSV),
        help="Path to the supervisor-provided split CSV.",
    )
    parser.add_argument(
        "--scores-path",
        default=str(DEFAULT_COMBINED_SCORES_PATH),
        help="Path to the combined CCM+KFP workbook for prior QC columns.",
    )
    parser.add_argument(
        "--scores-sheet",
        default=DEFAULT_COMBINED_SCORES_SHEET,
        help="Worksheet containing the combined CCM+KFP rows.",
    )
    parser.add_argument(
        "--scores-header-row",
        type=int,
        default=DEFAULT_COMBINED_SCORES_HEADER_ROW,
        help="Zero-based header row for the combined workbook.",
    )
    parser.add_argument(
        "--slice-features-cache",
        default=str(DEFAULT_SLICE_FEATURES_CACHE),
        help="Existing slice-ranking feature cache with canonical sequences.",
    )
    parser.add_argument(
        "--ccm-docx-root",
        default=str(DEFAULT_CCM_DOCX_ROOT),
        help="Recursive root for CCM DOCX transcripts.",
    )
    parser.add_argument(
        "--kfp-docx-root",
        default=str(DEFAULT_KFP_DOCX_ROOT),
        help="Recursive root for KFP DOCX transcripts.",
    )
    parser.add_argument(
        "--cache-dir",
        default="outputs/slice_rankings/cache",
        help="Transformer embedding cache directory to reuse and backfill.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/supervisor_split_benchmark",
        help="Directory for benchmark outputs.",
    )
    parser.add_argument(
        "--target-col",
        default="RIFL_avg",
        help="Primary target column from the supervisor split CSV.",
    )
    parser.add_argument(
        "--embedding-sources",
        nargs="*",
        default=list(DISPLAY_EMBEDDING_SOURCES),
        choices=list(EMBEDDING_SOURCE_CHOICES),
        help="Embedding sources to evaluate.",
    )
    parser.add_argument(
        "--model-families",
        nargs="*",
        default=list(MODEL_FAMILIES),
        choices=list(MODEL_FAMILIES),
        help="Model families to tune per source.",
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=275,
        help="Requested PCA components for the reduced representation variant.",
    )
    parser.add_argument(
        "--feature-selectors",
        nargs="*",
        default=[],
        choices=list(FEATURE_SELECTOR_CHOICES),
        help="Optional top-k feature selectors to run for provided_1024 only.",
    )
    parser.add_argument(
        "--top-k-features",
        type=int,
        default=275,
        help="Number of embedding dimensions to keep for feature-selection variants.",
    )
    parser.add_argument(
        "--matched-action-comparison",
        action="store_true",
        help="Export a matched-model action-subset comparison on the shared row intersection.",
    )
    parser.add_argument(
        "--archive-manifest",
        default="outputs/supervisor_split_benchmark/archive_table_recovery_manifest.json",
        help="Optional archive recovery manifest used to annotate missing-table status.",
    )
    parser.add_argument(
        "--attached-table-path",
        default="",
        help="Optional markdown results table to reproduce directly on the supervisor split.",
    )
    parser.add_argument(
        "--skip-action-subset",
        action="store_true",
        help="Skip the CCM book action-description subset benchmarks.",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--distil-window", type=int, default=510)
    parser.add_argument("--distil-stride", type=int, default=128)
    parser.add_argument("--distil-window-batch-size", type=int, default=16)
    parser.add_argument("--longformer-window", type=int, default=4094)
    parser.add_argument("--longformer-stride", type=int, default=512)
    parser.add_argument("--longformer-window-batch-size", type=int, default=4)
    parser.add_argument("--force-recompute-embeddings", action="store_true")
    args = parser.parse_args()
    return args


def serialize_params(params: dict[str, Any]) -> str:
    serializable: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, np.floating):
            serializable[key] = float(value)
        elif isinstance(value, np.integer):
            serializable[key] = int(value)
        elif isinstance(value, tuple):
            serializable[key] = list(value)
        else:
            serializable[key] = value
    return json.dumps(serializable, sort_keys=True)


def model_candidates(family: str) -> list[tuple[str, Any, dict[str, Any]]]:
    candidates: list[tuple[str, Any, dict[str, Any]]] = []
    if family == "ridge":
        for alpha in [0.1, 1.0, 10.0]:
            params = {"alpha": alpha}
            candidates.append((f"Ridge(alpha={alpha})", Ridge(alpha=alpha), params))
        return candidates
    if family == "elasticnet":
        for alpha in [1e-3, 1e-2, 1e-1]:
            for l1_ratio in [0.1, 0.5, 0.9]:
                params = {"alpha": alpha, "l1_ratio": l1_ratio, "max_iter": 50000}
                candidates.append(
                    (
                        f"ElasticNet(alpha={alpha},l1_ratio={l1_ratio})",
                        ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=50000, random_state=SEED),
                        params,
                    )
                )
        return candidates
    if family == "svr_linear":
        for c_value in [1.0, 3.0, 10.0]:
            for epsilon in [0.05, 0.1, 0.2]:
                params = {"C": c_value, "epsilon": epsilon, "kernel": "linear"}
                candidates.append(
                    (
                        f"SVR-linear(C={c_value},epsilon={epsilon})",
                        SVR(kernel="linear", C=c_value, epsilon=epsilon),
                        params,
                    )
                )
        return candidates
    if family == "svr_rbf":
        for c_value in [1.0, 3.0, 10.0, 30.0]:
            for epsilon in [0.05, 0.1, 0.2]:
                for gamma in ["scale", 0.01, 0.1]:
                    params = {"C": c_value, "epsilon": epsilon, "gamma": gamma, "kernel": "rbf"}
                    candidates.append(
                        (
                            f"SVR-rbf(C={c_value},epsilon={epsilon},gamma={gamma})",
                            SVR(kernel="rbf", C=c_value, epsilon=epsilon, gamma=gamma),
                            params,
                        )
                    )
        return candidates
    if family == "mlp":
        for hidden_layer_sizes in [(64,), (128,), (64, 32)]:
            for alpha in [1e-5, 1e-4]:
                for learning_rate_init in [1e-4, 1e-3]:
                    params = {
                        "hidden_layer_sizes": hidden_layer_sizes,
                        "alpha": alpha,
                        "learning_rate_init": learning_rate_init,
                        "early_stopping": True,
                        "max_iter": 1500,
                    }
                    candidates.append(
                        (
                            "MLP(hidden_layer_sizes="
                            f"{hidden_layer_sizes},alpha={alpha},learning_rate_init={learning_rate_init})",
                            MLPRegressor(
                                hidden_layer_sizes=hidden_layer_sizes,
                                alpha=alpha,
                                learning_rate_init=learning_rate_init,
                                early_stopping=True,
                                max_iter=1500,
                                random_state=SEED,
                            ),
                            params,
                        )
                    )
        return candidates
    raise ValueError(f"Unsupported model family: {family}")


def build_pipeline(model: Any, *, pca_components: int) -> Pipeline:
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if pca_components > 0:
        steps.append(("pca", PCA(n_components=pca_components, random_state=SEED)))
    steps.append(("model", model))
    return Pipeline(steps=steps)


def round_half_up_labels(values: np.ndarray | pd.Series | list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return np.clip(np.floor(array + 0.5), TABLE_LABELS.min(), TABLE_LABELS.max()).astype(int)


def parse_attached_table_markdown(path: str | Path) -> pd.DataFrame:
    table_path = Path(path)
    markdown = table_path.read_text(encoding="utf-8")
    raw_rows: list[list[str]] = []
    for line in markdown.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        raw_rows.append([cell.strip() for cell in stripped.strip("|").split("|")])

    if len(raw_rows) < 3:
        raise ValueError(f"Could not parse a markdown table from {table_path}.")

    header = raw_rows[0]
    body_rows = raw_rows[2:]
    frame = pd.DataFrame(body_rows, columns=header)
    if header and header[0] == "":
        frame = frame.drop(columns=[""])

    frame = frame.rename(
        columns={
            "model": "table_model",
            "qwk": "reported_qwk",
            "mae": "reported_mae",
            "within_1": "reported_within_1",
            "accuracy": "reported_accuracy",
            "balanced_accuracy": "reported_balanced_accuracy",
            "macro_f1": "reported_macro_f1",
        }
    )
    required_columns = [
        "table_model",
        "split",
        "reported_qwk",
        "reported_mae",
        "reported_within_1",
        "reported_accuracy",
        "reported_balanced_accuracy",
        "reported_macro_f1",
    ]
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Attached table is missing required columns: {missing}")

    for column in required_columns[2:]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame["table_model"] = frame["table_model"].astype(str).str.strip()
    frame["split"] = frame["split"].astype(str).str.strip().str.lower()
    frame = frame[required_columns].copy()
    frame["table_model"] = pd.Categorical(frame["table_model"], categories=TABLE_MODEL_ORDER, ordered=True)
    frame = frame.sort_values(["table_model", "split"]).reset_index(drop=True)
    frame["table_model"] = frame["table_model"].astype(str)
    return frame


def table_model_kind(table_model: str) -> str:
    if table_model.endswith("_reg_round"):
        return "regression_round"
    return "classification"


def table_default_candidate(table_model: str) -> tuple[str, Any, dict[str, Any]]:
    if table_model == "svr_reg_round":
        params = {"kernel": "rbf", "C": 1.0, "epsilon": 0.1, "gamma": "scale"}
        return ("SVR-rbf(default)", SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale"), params)
    if table_model == "random_forest_reg_round":
        params = {"n_estimators": 100, "random_state": SEED}
        return (
            "RandomForestRegressor(default)",
            RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1),
            params,
        )
    if table_model == "ridge_reg_round":
        params = {"alpha": 1.0}
        return ("Ridge(default)", Ridge(alpha=1.0), params)
    if table_model == "extra_trees_cls":
        params = {"n_estimators": 100, "random_state": SEED}
        return (
            "ExtraTreesClassifier(default)",
            ExtraTreesClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
            params,
        )
    if table_model == "rbf_svm_cls":
        params = {"kernel": "rbf", "C": 1.0, "gamma": "scale", "class_weight": None}
        return ("SVC-rbf(default)", SVC(kernel="rbf", C=1.0, gamma="scale"), params)
    if table_model == "random_forest_cls":
        params = {"n_estimators": 100, "random_state": SEED}
        return (
            "RandomForestClassifier(default)",
            RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
            params,
        )
    if table_model == "logreg_cls":
        params = {"C": 1.0, "class_weight": None, "max_iter": 5000}
        return (
            "LogisticRegression(default)",
            LogisticRegression(C=1.0, max_iter=5000, random_state=SEED),
            params,
        )
    if table_model == "linear_svm_cls":
        params = {"C": 1.0, "class_weight": None}
        return (
            "LinearSVC(default)",
            LinearSVC(C=1.0, class_weight=None, max_iter=20000, random_state=SEED),
            params,
        )
    if table_model == "normal_baseline":
        params = {"strategy": "prior"}
        return (
            "DummyClassifier(strategy=prior)",
            DummyClassifier(strategy="prior"),
            params,
        )
    raise ValueError(f"Unsupported table model: {table_model}")


def table_model_candidates(table_model: str) -> list[tuple[str, Any, dict[str, Any]]]:
    candidates: list[tuple[str, Any, dict[str, Any]]] = []
    if table_model == "svr_reg_round":
        for c_value in [0.5, 1.0, 3.0, 10.0, 30.0]:
            for epsilon in [0.01, 0.05, 0.1, 0.2]:
                for gamma in ["scale", 0.01, 0.1]:
                    params = {"kernel": "rbf", "C": c_value, "epsilon": epsilon, "gamma": gamma}
                    candidates.append(
                        (
                            f"SVR-rbf(C={c_value},epsilon={epsilon},gamma={gamma})",
                            SVR(kernel="rbf", C=c_value, epsilon=epsilon, gamma=gamma),
                            params,
                        )
                    )
        return candidates
    if table_model == "random_forest_reg_round":
        for n_estimators in [300, 600]:
            for max_depth in [None, 8, 16]:
                for min_samples_leaf in [1, 2, 5]:
                    for max_features in ["sqrt", 0.5]:
                        params = {
                            "n_estimators": n_estimators,
                            "max_depth": max_depth,
                            "min_samples_leaf": min_samples_leaf,
                            "max_features": max_features,
                            "random_state": SEED,
                        }
                        candidates.append(
                            (
                                "RandomForestRegressor("
                                f"n_estimators={n_estimators},max_depth={max_depth},"
                                f"min_samples_leaf={min_samples_leaf},max_features={max_features})",
                                RandomForestRegressor(
                                    n_estimators=n_estimators,
                                    max_depth=max_depth,
                                    min_samples_leaf=min_samples_leaf,
                                    max_features=max_features,
                                    random_state=SEED,
                                    n_jobs=-1,
                                ),
                                params,
                            )
                        )
        return candidates
    if table_model == "ridge_reg_round":
        for alpha in [0.1, 1.0, 10.0, 100.0]:
            params = {"alpha": alpha}
            candidates.append((f"Ridge(alpha={alpha})", Ridge(alpha=alpha), params))
        return candidates
    if table_model == "extra_trees_cls":
        for n_estimators in [300, 600]:
            for max_depth in [None, 8, 16]:
                for min_samples_leaf in [1, 2, 5]:
                    for max_features in ["sqrt", 0.5]:
                        for class_weight in [None, "balanced"]:
                            params = {
                                "n_estimators": n_estimators,
                                "max_depth": max_depth,
                                "min_samples_leaf": min_samples_leaf,
                                "max_features": max_features,
                                "class_weight": class_weight,
                                "random_state": SEED,
                            }
                            candidates.append(
                                (
                                    "ExtraTreesClassifier("
                                    f"n_estimators={n_estimators},max_depth={max_depth},"
                                    f"min_samples_leaf={min_samples_leaf},max_features={max_features},"
                                    f"class_weight={class_weight})",
                                    ExtraTreesClassifier(
                                        n_estimators=n_estimators,
                                        max_depth=max_depth,
                                        min_samples_leaf=min_samples_leaf,
                                        max_features=max_features,
                                        class_weight=class_weight,
                                        random_state=SEED,
                                        n_jobs=-1,
                                    ),
                                    params,
                                )
                            )
        return candidates
    if table_model == "rbf_svm_cls":
        for c_value in [0.5, 1.0, 3.0, 10.0, 30.0]:
            for gamma in ["scale", 0.01, 0.1]:
                for class_weight in [None, "balanced"]:
                    params = {
                        "kernel": "rbf",
                        "C": c_value,
                        "gamma": gamma,
                        "class_weight": class_weight,
                    }
                    candidates.append(
                        (
                            f"SVC-rbf(C={c_value},gamma={gamma},class_weight={class_weight})",
                            SVC(kernel="rbf", C=c_value, gamma=gamma, class_weight=class_weight),
                            params,
                        )
                    )
        return candidates
    if table_model == "random_forest_cls":
        for n_estimators in [300, 600]:
            for max_depth in [None, 8, 16]:
                for min_samples_leaf in [1, 2, 5]:
                    for max_features in ["sqrt", 0.5]:
                        for class_weight in [None, "balanced_subsample"]:
                            params = {
                                "n_estimators": n_estimators,
                                "max_depth": max_depth,
                                "min_samples_leaf": min_samples_leaf,
                                "max_features": max_features,
                                "class_weight": class_weight,
                                "random_state": SEED,
                            }
                            candidates.append(
                                (
                                    "RandomForestClassifier("
                                    f"n_estimators={n_estimators},max_depth={max_depth},"
                                    f"min_samples_leaf={min_samples_leaf},max_features={max_features},"
                                    f"class_weight={class_weight})",
                                    RandomForestClassifier(
                                        n_estimators=n_estimators,
                                        max_depth=max_depth,
                                        min_samples_leaf=min_samples_leaf,
                                        max_features=max_features,
                                        class_weight=class_weight,
                                        random_state=SEED,
                                        n_jobs=-1,
                                    ),
                                    params,
                                )
                            )
        return candidates
    if table_model == "logreg_cls":
        for c_value in [0.1, 1.0, 4.0, 10.0]:
            for class_weight in [None, "balanced"]:
                params = {"C": c_value, "class_weight": class_weight, "max_iter": 5000}
                candidates.append(
                    (
                        f"LogisticRegression(C={c_value},class_weight={class_weight})",
                        LogisticRegression(
                            C=c_value,
                            class_weight=class_weight,
                            max_iter=5000,
                            random_state=SEED,
                        ),
                        params,
                    )
                )
        return candidates
    if table_model == "linear_svm_cls":
        for c_value in [0.1, 1.0, 4.0, 10.0]:
            for class_weight in [None, "balanced"]:
                params = {"C": c_value, "class_weight": class_weight}
                candidates.append(
                    (
                        f"LinearSVC(C={c_value},class_weight={class_weight})",
                        LinearSVC(
                            C=c_value,
                            class_weight=class_weight,
                            max_iter=20000,
                            random_state=SEED,
                        ),
                        params,
                    )
                )
        return candidates
    if table_model == "normal_baseline":
        name, estimator, params = table_default_candidate(table_model)
        return [(name, estimator, params)]
    raise ValueError(f"Unsupported table model: {table_model}")


def compute_table_metrics(
    *,
    y_true_continuous: np.ndarray,
    y_true_labels: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, Any]:
    predicted_labels = round_half_up_labels(predictions)
    return {
        "predicted_labels": predicted_labels,
        "mae": float(mean_absolute_error(y_true_continuous, predicted_labels.astype(float))),
        "qwk": float(
            cohen_kappa_score(
                y_true_labels,
                predicted_labels,
                labels=TABLE_LABELS.tolist(),
                weights="quadratic",
            )
        ),
        "within_1": float(np.mean(np.abs(predicted_labels - y_true_labels) <= 1)),
        "accuracy": float(accuracy_score(y_true_labels, predicted_labels)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_labels, predicted_labels)),
        "macro_f1": float(
            f1_score(
                y_true_labels,
                predicted_labels,
                labels=TABLE_LABELS.tolist(),
                average="macro",
                zero_division=0,
            )
        ),
    }


def evaluate_table_candidates(
    *,
    table_model: str,
    candidates: list[tuple[str, Any, dict[str, Any]]],
    X_train: np.ndarray,
    y_train_continuous: np.ndarray,
    X_val: np.ndarray,
    y_val_continuous: np.ndarray,
    X_test: np.ndarray,
    y_test_continuous: np.ndarray,
    requested_pca_components: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    actual_pca_components = 0
    if requested_pca_components > 0:
        actual_pca_components = min(
            requested_pca_components,
            X_train.shape[0] - 1,
            X_train.shape[1],
        )
        if actual_pca_components < 1:
            actual_pca_components = 0

    y_train_labels = round_half_up_labels(y_train_continuous)
    y_val_labels = round_half_up_labels(y_val_continuous)
    y_test_labels = round_half_up_labels(y_test_continuous)
    fit_target = y_train_continuous if table_model_kind(table_model) == "regression_round" else y_train_labels

    candidate_rows: list[dict[str, Any]] = []
    for candidate_name, estimator, params in candidates:
        pipeline = build_pipeline(estimator, pca_components=actual_pca_components)
        pipeline.fit(X_train, fit_target)
        val_pred = pipeline.predict(X_val)
        test_pred = pipeline.predict(X_test)
        val_metrics = compute_table_metrics(
            y_true_continuous=y_val_continuous,
            y_true_labels=y_val_labels,
            predictions=val_pred,
        )
        test_metrics = compute_table_metrics(
            y_true_continuous=y_test_continuous,
            y_true_labels=y_test_labels,
            predictions=test_pred,
        )
        candidate_rows.append(
            {
                "table_model": table_model,
                "candidate_name": candidate_name,
                "requested_pca_components": int(requested_pca_components),
                "pca_components": int(actual_pca_components),
                "best_params": serialize_params(params),
                "training_target_type": "continuous"
                if table_model_kind(table_model) == "regression_round"
                else "rounded_label",
                "val_mae": float(val_metrics["mae"]),
                "val_qwk": float(val_metrics["qwk"]),
                "val_within_1": float(val_metrics["within_1"]),
                "val_accuracy": float(val_metrics["accuracy"]),
                "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
                "val_macro_f1": float(val_metrics["macro_f1"]),
                "test_mae": float(test_metrics["mae"]),
                "test_qwk": float(test_metrics["qwk"]),
                "test_within_1": float(test_metrics["within_1"]),
                "test_accuracy": float(test_metrics["accuracy"]),
                "test_balanced_accuracy": float(test_metrics["balanced_accuracy"]),
                "test_macro_f1": float(test_metrics["macro_f1"]),
            }
        )

    candidate_df = pd.DataFrame(candidate_rows).sort_values(
        ["val_mae", "val_qwk", "test_mae", "candidate_name"],
        ascending=[True, False, True, True],
    ).reset_index(drop=True)
    best_row = candidate_df.iloc[0]
    return best_row.to_dict(), candidate_df


def table_representation_variant_name(*, variant_name: str, pca_components: int) -> str:
    if variant_name == "pca":
        return f"pca_{pca_components}"
    return variant_name


def evaluate_model_family(
    *,
    family: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    requested_pca_components: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    actual_pca_components = 0
    if requested_pca_components > 0:
        actual_pca_components = min(
            requested_pca_components,
            X_train.shape[0] - 1,
            X_train.shape[1],
        )
        if actual_pca_components < 1:
            actual_pca_components = 0

    candidate_rows: list[dict[str, Any]] = []
    for candidate_name, estimator, params in model_candidates(family):
        pipeline = build_pipeline(estimator, pca_components=actual_pca_components)
        pipeline.fit(X_train, y_train)
        val_pred = pipeline.predict(X_val)
        test_pred = pipeline.predict(X_test)
        candidate_rows.append(
            {
                "candidate_name": candidate_name,
                "model_family": family,
                "requested_pca_components": int(requested_pca_components),
                "pca_components": int(actual_pca_components),
                "best_params": serialize_params(params),
                "val_mae": float(mean_absolute_error(y_val, val_pred)),
                "test_mae": float(mean_absolute_error(y_test, test_pred)),
                "test_rmse": float(np.sqrt(mean_squared_error(y_test, test_pred))),
                "test_r2": float(r2_score(y_test, test_pred)),
            }
        )

    candidate_df = pd.DataFrame(candidate_rows).sort_values(
        ["val_mae", "test_mae", "candidate_name"]
    ).reset_index(drop=True)
    best_row = candidate_df.iloc[0]
    return best_row.to_dict(), candidate_df


def rowset_signature(frame: pd.DataFrame) -> str:
    payload = "\n".join(
        f"{simple_key}|{split}|{row_id}"
        for simple_key, split, row_id in frame[["simple_key", "split", "supervisor_row_id"]]
        .sort_values(["split", "simple_key", "supervisor_row_id"])
        .itertuples(index=False)
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def fit_feature_selector(
    *,
    selector_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    safe_top_k = min(top_k, X_train.shape[1])
    if safe_top_k < 1:
        raise ValueError("Feature selection requires at least one feature.")

    if selector_name == "tree":
        selector = DecisionTreeRegressor(
            random_state=SEED,
            max_depth=8,
            min_samples_leaf=5,
        )
        selector.fit(X_train, y_train)
        scores = np.asarray(selector.feature_importances_, dtype=float)
    elif selector_name == "rf":
        selector = RandomForestRegressor(
            n_estimators=300,
            random_state=SEED,
            min_samples_leaf=2,
            n_jobs=-1,
        )
        selector.fit(X_train, y_train)
        scores = np.asarray(selector.feature_importances_, dtype=float)
    elif selector_name == "linear_svr":
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
        selector = LinearSVR(C=1.0, epsilon=0.0, max_iter=10000, random_state=SEED)
        selector.fit(X_scaled, y_train)
        scores = np.abs(np.asarray(selector.coef_, dtype=float)).reshape(-1)
    else:
        raise ValueError(f"Unsupported feature selector: {selector_name}")

    if scores.shape[0] != X_train.shape[1]:
        raise ValueError(
            f"Selector '{selector_name}' produced {scores.shape[0]} scores for {X_train.shape[1]} features."
        )
    if not np.isfinite(scores).all() or np.allclose(scores, 0.0):
        scores = np.var(X_train, axis=0)

    ranked = np.argsort(-scores, kind="mergesort")[:safe_top_k]
    selected_indices = np.sort(ranked)
    return selected_indices.astype(int), scores.astype(float)


def build_representation_variants(
    *,
    source_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    scoped_matrix: np.ndarray,
    pca_components: int,
    feature_selectors: list[str],
    top_k_features: int,
) -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = [
        {
            "representation_variant": "raw",
            "representation_label": f"{source_name} raw",
            "feature_selector": "",
            "selected_feature_count": int(scoped_matrix.shape[1]),
            "selected_feature_indices": "",
            "requested_pca_components": 0,
            "matrix": scoped_matrix,
        },
        {
            "representation_variant": "pca",
            "representation_label": f"{source_name} + PCA",
            "feature_selector": "",
            "selected_feature_count": int(scoped_matrix.shape[1]),
            "selected_feature_indices": "",
            "requested_pca_components": int(pca_components),
            "matrix": scoped_matrix,
        },
    ]
    if source_name != "provided_1024":
        return variants

    for selector_name in feature_selectors:
        selected_indices, _ = fit_feature_selector(
            selector_name=selector_name,
            X_train=X_train,
            y_train=y_train,
            top_k=top_k_features,
        )
        variants.append(
            {
                "representation_variant": f"top{len(selected_indices)}_{selector_name}",
                "representation_label": f"{source_name} top{len(selected_indices)}_{selector_name}",
                "feature_selector": selector_name,
                "selected_feature_count": int(len(selected_indices)),
                "selected_feature_indices": json.dumps(selected_indices.tolist()),
                "requested_pca_components": 0,
                "matrix": scoped_matrix[:, selected_indices],
            }
        )
    return variants


def build_matched_action_comparison(candidate_results_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if candidate_results_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    action_df = candidate_results_df.loc[
        candidate_results_df["dataset_scope"].eq("ccm_book_action_subset")
        & candidate_results_df["representation_variant"].isin(["raw", "pca"])
    ].copy()
    if action_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    key_cols = [
        "dataset_scope",
        "representation_variant",
        "requested_pca_components",
        "pca_components",
        "model_family",
        "candidate_name",
        "best_params",
    ]
    required_sources = ["provided_1024", "my_distil", "my_longformer"]
    matched_rows: list[dict[str, Any]] = []

    for key_values, group in action_df.groupby(key_cols, sort=False):
        sources_present = sorted(group["embedding_source"].unique().tolist())
        if sources_present != sorted(required_sources):
            continue
        if group["rowset_signature"].nunique() != 1:
            continue
        by_source = {row["embedding_source"]: row for row in group.to_dict(orient="records")}
        provided_row = by_source["provided_1024"]
        distil_row = by_source["my_distil"]
        longformer_row = by_source["my_longformer"]
        matched_rows.append(
            {
                "dataset_scope": provided_row["dataset_scope"],
                "representation_variant": provided_row["representation_variant"],
                "requested_pca_components": int(provided_row["requested_pca_components"]),
                "pca_components": int(provided_row["pca_components"]),
                "model_family": provided_row["model_family"],
                "candidate_name": provided_row["candidate_name"],
                "best_params": provided_row["best_params"],
                "coverage_rows": int(provided_row["coverage_rows"]),
                "train_rows": int(provided_row["train_rows"]),
                "val_rows": int(provided_row["val_rows"]),
                "test_rows": int(provided_row["test_rows"]),
                "rowset_signature": provided_row["rowset_signature"],
                "provided_val_mae": float(provided_row["val_mae"]),
                "provided_test_mae": float(provided_row["test_mae"]),
                "my_distil_val_mae": float(distil_row["val_mae"]),
                "my_distil_test_mae": float(distil_row["test_mae"]),
                "my_longformer_val_mae": float(longformer_row["val_mae"]),
                "my_longformer_test_mae": float(longformer_row["test_mae"]),
                "my_distil_delta_vs_provided": float(distil_row["test_mae"]) - float(provided_row["test_mae"]),
                "my_longformer_delta_vs_provided": float(longformer_row["test_mae"]) - float(provided_row["test_mae"]),
                "best_source_by_test_mae": min(
                    {
                        "provided_1024": float(provided_row["test_mae"]),
                        "my_distil": float(distil_row["test_mae"]),
                        "my_longformer": float(longformer_row["test_mae"]),
                    }.items(),
                    key=lambda item: (item[1], item[0]),
                )[0],
            }
        )

    matched_df = pd.DataFrame(matched_rows)
    if matched_df.empty:
        return matched_df, pd.DataFrame()
    matched_df = matched_df.sort_values(
        ["representation_variant", "provided_test_mae", "model_family", "candidate_name"]
    ).reset_index(drop=True)

    summary_rows: list[dict[str, Any]] = []
    for variant, group in matched_df.groupby("representation_variant", sort=False):
        summary_rows.append(
            {
                "representation_variant": variant,
                "matched_configurations": int(len(group)),
                "my_distil_beats_provided_count": int((group["my_distil_delta_vs_provided"] < 0).sum()),
                "my_longformer_beats_provided_count": int((group["my_longformer_delta_vs_provided"] < 0).sum()),
                "my_distil_mean_delta_vs_provided": float(group["my_distil_delta_vs_provided"].mean()),
                "my_longformer_mean_delta_vs_provided": float(group["my_longformer_delta_vs_provided"].mean()),
                "my_distil_best_source_count": int(group["best_source_by_test_mae"].eq("my_distil").sum()),
                "my_longformer_best_source_count": int(group["best_source_by_test_mae"].eq("my_longformer").sum()),
                "provided_best_source_count": int(group["best_source_by_test_mae"].eq("provided_1024").sum()),
            }
        )
    summary_df = pd.DataFrame(summary_rows).sort_values("representation_variant").reset_index(drop=True)
    return matched_df, summary_df


def load_archive_manifest(path: str | Path) -> dict[str, Any] | None:
    manifest_path = Path(path)
    if not manifest_path.exists():
        return None
    with manifest_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def build_attached_table_summary(
    *,
    reference_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
) -> str:
    lines = [
        "# Attached Table Reproduction",
        "",
        "- Continuous target: `RIFL_avg`.",
        "- Rounded label target: nearest integer with half-up rounding, clipped to `1..5`.",
        "- `mae` uses rounded/clipped predictions against the original continuous score.",
        "- `qwk`, `within_1`, `accuracy`, `balanced_accuracy`, and `macro_f1` use rounded labels.",
        "",
    ]
    if reference_df.empty:
        lines.append("No attached-table reference was provided.")
        return "\n".join(lines) + "\n"

    lines.append("## Reference Table")
    lines.append("")
    try:
        lines.append(reference_df.to_markdown(index=False))
    except Exception:
        lines.append("```text")
        lines.append(reference_df.to_string(index=False))
        lines.append("```")
    lines.append("")

    lines.append("## Local Comparison")
    lines.append("")
    if comparison_df.empty:
        lines.append("No local reproduction results were generated.")
        return "\n".join(lines) + "\n"

    display_columns = [
        "table_model",
        "reported_mae",
        "untuned_test_mae",
        "tuned_test_mae",
        "reported_qwk",
        "untuned_test_qwk",
        "tuned_test_qwk",
        "tuned_representation_variant",
        "tuned_candidate_name",
        "tuned_beats_reported_mae",
        "tuned_beats_reported_qwk",
    ]
    available_columns = [column for column in display_columns if column in comparison_df.columns]
    display_df = comparison_df[available_columns].copy()
    try:
        lines.append(display_df.to_markdown(index=False))
    except Exception:
        lines.append("```text")
        lines.append(display_df.to_string(index=False))
        lines.append("```")
    lines.append("")
    return "\n".join(lines) + "\n"


def run_attached_table_benchmark(
    *,
    reference_df: pd.DataFrame,
    provided_frame: pd.DataFrame,
    provided_matrix: np.ndarray,
    pca_components: int,
    top_k_features: int,
    feature_selectors: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    full_frame = provided_frame.copy().reset_index(drop=True)
    train_mask = full_frame["split"].eq("train").to_numpy()
    val_mask = full_frame["split"].eq("val").to_numpy()
    test_mask = full_frame["split"].eq("test").to_numpy()
    if not train_mask.any() or not val_mask.any() or not test_mask.any():
        raise ValueError("Attached-table benchmark requires non-empty train, val, and test splits.")

    y_train_continuous = full_frame.loc[train_mask, "target"].to_numpy(dtype=float)
    y_val_continuous = full_frame.loc[val_mask, "target"].to_numpy(dtype=float)
    y_test_continuous = full_frame.loc[test_mask, "target"].to_numpy(dtype=float)
    shared_signature = rowset_signature(full_frame)

    selector_list = feature_selectors or list(FEATURE_SELECTOR_CHOICES)
    representation_variants = build_representation_variants(
        source_name="provided_1024",
        X_train=provided_matrix[train_mask],
        y_train=y_train_continuous,
        scoped_matrix=provided_matrix,
        pca_components=pca_components,
        feature_selectors=selector_list,
        top_k_features=top_k_features,
    )

    candidate_frames: list[pd.DataFrame] = []
    result_rows: list[dict[str, Any]] = []

    raw_variant = next(variant for variant in representation_variants if variant["representation_variant"] == "raw")
    raw_matrix = np.asarray(raw_variant["matrix"], dtype=np.float64)

    for table_model in reference_df["table_model"].tolist():
        untuned_name, untuned_estimator, untuned_params = table_default_candidate(table_model)
        untuned_best, untuned_candidate_df = evaluate_table_candidates(
            table_model=table_model,
            candidates=[(untuned_name, untuned_estimator, untuned_params)],
            X_train=raw_matrix[train_mask],
            y_train_continuous=y_train_continuous,
            X_val=raw_matrix[val_mask],
            y_val_continuous=y_val_continuous,
            X_test=raw_matrix[test_mask],
            y_test_continuous=y_test_continuous,
            requested_pca_components=0,
        )
        untuned_candidate_df = untuned_candidate_df.copy()
        untuned_candidate_df.insert(1, "search_mode", "untuned_raw")
        untuned_candidate_df.insert(2, "representation_variant", "raw")
        untuned_candidate_df.insert(3, "representation_label", "provided_1024 raw")
        untuned_candidate_df.insert(4, "feature_selector", "")
        untuned_candidate_df.insert(5, "selected_feature_count", int(raw_matrix.shape[1]))
        untuned_candidate_df.insert(6, "selected_feature_indices", "")
        untuned_candidate_df.insert(7, "coverage_rows", int(len(full_frame)))
        untuned_candidate_df.insert(8, "train_rows", int(train_mask.sum()))
        untuned_candidate_df.insert(9, "val_rows", int(val_mask.sum()))
        untuned_candidate_df.insert(10, "test_rows", int(test_mask.sum()))
        untuned_candidate_df.insert(11, "rowset_signature", shared_signature)
        candidate_frames.append(untuned_candidate_df)

        if table_model == "normal_baseline":
            tuned_candidate_df = untuned_candidate_df.copy()
            tuned_candidate_df["search_mode"] = "baseline"
            tuned_best = tuned_candidate_df.iloc[0].to_dict()
        else:
            tuned_variant_rows: list[pd.DataFrame] = []
            for variant in representation_variants:
                variant_matrix = np.asarray(variant["matrix"], dtype=np.float64)
                _, candidate_df = evaluate_table_candidates(
                    table_model=table_model,
                    candidates=table_model_candidates(table_model),
                    X_train=variant_matrix[train_mask],
                    y_train_continuous=y_train_continuous,
                    X_val=variant_matrix[val_mask],
                    y_val_continuous=y_val_continuous,
                    X_test=variant_matrix[test_mask],
                    y_test_continuous=y_test_continuous,
                    requested_pca_components=int(variant["requested_pca_components"]),
                )
                candidate_df = candidate_df.copy()
                candidate_df.insert(1, "search_mode", "tuned")
                candidate_df.insert(
                    2,
                    "representation_variant",
                    table_representation_variant_name(
                        variant_name=str(variant["representation_variant"]),
                        pca_components=int(candidate_df["pca_components"].iloc[0]),
                    ),
                )
                candidate_df.insert(
                    3,
                    "representation_label",
                    f"provided_1024 + PCA({int(candidate_df['pca_components'].iloc[0])})"
                    if str(variant["representation_variant"]) == "pca"
                    else str(variant["representation_label"]),
                )
                candidate_df.insert(4, "feature_selector", str(variant["feature_selector"]))
                candidate_df.insert(5, "selected_feature_count", int(variant["selected_feature_count"]))
                candidate_df.insert(6, "selected_feature_indices", str(variant["selected_feature_indices"]))
                candidate_df.insert(7, "coverage_rows", int(len(full_frame)))
                candidate_df.insert(8, "train_rows", int(train_mask.sum()))
                candidate_df.insert(9, "val_rows", int(val_mask.sum()))
                candidate_df.insert(10, "test_rows", int(test_mask.sum()))
                candidate_df.insert(11, "rowset_signature", shared_signature)
                tuned_variant_rows.append(candidate_df)
                candidate_frames.append(candidate_df)

            tuned_candidate_df = pd.concat(tuned_variant_rows, ignore_index=True).sort_values(
                ["val_mae", "val_qwk", "test_mae", "candidate_name"],
                ascending=[True, False, True, True],
            ).reset_index(drop=True)
            tuned_best = tuned_candidate_df.iloc[0].to_dict()

        result_rows.append(
            {
                "table_model": table_model,
                "untuned_representation_variant": "raw",
                "untuned_representation_label": "provided_1024 raw",
                "untuned_candidate_name": str(untuned_best["candidate_name"]),
                "untuned_best_params": str(untuned_best["best_params"]),
                "untuned_training_target_type": str(untuned_best["training_target_type"]),
                "untuned_val_mae": float(untuned_best["val_mae"]),
                "untuned_val_qwk": float(untuned_best["val_qwk"]),
                "untuned_test_mae": float(untuned_best["test_mae"]),
                "untuned_test_qwk": float(untuned_best["test_qwk"]),
                "untuned_test_within_1": float(untuned_best["test_within_1"]),
                "untuned_test_accuracy": float(untuned_best["test_accuracy"]),
                "untuned_test_balanced_accuracy": float(untuned_best["test_balanced_accuracy"]),
                "untuned_test_macro_f1": float(untuned_best["test_macro_f1"]),
                "tuned_representation_variant": str(tuned_best["representation_variant"]),
                "tuned_representation_label": str(tuned_best["representation_label"]),
                "tuned_feature_selector": str(tuned_best["feature_selector"]),
                "tuned_selected_feature_count": int(tuned_best["selected_feature_count"]),
                "tuned_pca_components": int(tuned_best["pca_components"]),
                "tuned_candidate_name": str(tuned_best["candidate_name"]),
                "tuned_best_params": str(tuned_best["best_params"]),
                "tuned_training_target_type": str(tuned_best["training_target_type"]),
                "tuned_val_mae": float(tuned_best["val_mae"]),
                "tuned_val_qwk": float(tuned_best["val_qwk"]),
                "tuned_test_mae": float(tuned_best["test_mae"]),
                "tuned_test_qwk": float(tuned_best["test_qwk"]),
                "tuned_test_within_1": float(tuned_best["test_within_1"]),
                "tuned_test_accuracy": float(tuned_best["test_accuracy"]),
                "tuned_test_balanced_accuracy": float(tuned_best["test_balanced_accuracy"]),
                "tuned_test_macro_f1": float(tuned_best["test_macro_f1"]),
            }
        )

    candidates_df = pd.concat(candidate_frames, ignore_index=True).reset_index(drop=True)
    results_df = pd.DataFrame(result_rows)
    comparison_df = reference_df.merge(results_df, on="table_model", how="left", validate="one_to_one")
    comparison_df["untuned_delta_mae_vs_reported"] = comparison_df["untuned_test_mae"] - comparison_df["reported_mae"]
    comparison_df["tuned_delta_mae_vs_reported"] = comparison_df["tuned_test_mae"] - comparison_df["reported_mae"]
    comparison_df["untuned_delta_qwk_vs_reported"] = comparison_df["untuned_test_qwk"] - comparison_df["reported_qwk"]
    comparison_df["tuned_delta_qwk_vs_reported"] = comparison_df["tuned_test_qwk"] - comparison_df["reported_qwk"]
    comparison_df["untuned_delta_accuracy_vs_reported"] = comparison_df["untuned_test_accuracy"] - comparison_df["reported_accuracy"]
    comparison_df["tuned_delta_accuracy_vs_reported"] = comparison_df["tuned_test_accuracy"] - comparison_df["reported_accuracy"]
    comparison_df["untuned_delta_balanced_accuracy_vs_reported"] = (
        comparison_df["untuned_test_balanced_accuracy"] - comparison_df["reported_balanced_accuracy"]
    )
    comparison_df["tuned_delta_balanced_accuracy_vs_reported"] = (
        comparison_df["tuned_test_balanced_accuracy"] - comparison_df["reported_balanced_accuracy"]
    )
    comparison_df["untuned_delta_macro_f1_vs_reported"] = comparison_df["untuned_test_macro_f1"] - comparison_df["reported_macro_f1"]
    comparison_df["tuned_delta_macro_f1_vs_reported"] = comparison_df["tuned_test_macro_f1"] - comparison_df["reported_macro_f1"]
    comparison_df["untuned_beats_reported_mae"] = comparison_df["untuned_test_mae"] < comparison_df["reported_mae"]
    comparison_df["tuned_beats_reported_mae"] = comparison_df["tuned_test_mae"] < comparison_df["reported_mae"]
    comparison_df["untuned_beats_reported_qwk"] = comparison_df["untuned_test_qwk"] > comparison_df["reported_qwk"]
    comparison_df["tuned_beats_reported_qwk"] = comparison_df["tuned_test_qwk"] > comparison_df["reported_qwk"]
    comparison_df["mapping_note"] = np.where(
        comparison_df["table_model"].eq("normal_baseline"),
        "Mapped locally to DummyClassifier(strategy='prior').",
        "",
    )
    return candidates_df, results_df, comparison_df


def build_attached_table_comparison(
    *,
    manifest: dict[str, Any] | None,
    results_df: pd.DataFrame,
) -> pd.DataFrame:
    baseline = None
    full_set = results_df.loc[results_df["dataset_scope"].eq("full_set")].copy()
    if not full_set.empty:
        baseline = full_set.sort_values(["test_mae", "val_mae", "representation_label"]).iloc[0]

    baseline_label = ""
    baseline_test_mae = ""
    if baseline is not None:
        baseline_label = f"{baseline['representation_label']} | {baseline['best_candidate_name']}"
        baseline_test_mae = float(baseline["test_mae"])

    if not manifest:
        return pd.DataFrame(
            [
                {
                    "archive_status": "manifest_missing",
                    "candidate_table_path": "",
                    "run_status": "blocked_missing_manifest",
                    "baseline_label": baseline_label,
                    "baseline_test_mae": baseline_test_mae,
                    "note": "Archive recovery manifest not found.",
                }
            ]
        )

    candidate_paths = manifest.get("candidate_table_paths") or []
    if not candidate_paths:
        return pd.DataFrame(
            [
                {
                    "archive_status": manifest.get("status", "unknown"),
                    "candidate_table_path": "",
                    "run_status": "blocked_missing_table",
                    "baseline_label": baseline_label,
                    "baseline_test_mae": baseline_test_mae,
                    "note": manifest.get("note", "No table file was recovered from the archive."),
                }
            ]
        )

    return pd.DataFrame(
        [
            {
                "archive_status": manifest.get("status", "unknown"),
                "candidate_table_path": path,
                "run_status": "pending_table_parse",
                "baseline_label": baseline_label,
                "baseline_test_mae": baseline_test_mae,
                "note": "Potential table-like file recovered but not yet parsed into comparable model rows.",
            }
            for path in candidate_paths
        ]
    )


def load_provided_embeddings(frame: pd.DataFrame) -> np.ndarray:
    vectors = [
        np.load(Path(path)).astype(np.float64)
        for path in frame["provided_embedding_path_abs"].astype(str)
    ]
    return np.vstack(vectors)


def build_transformer_source(
    *,
    frame: pd.DataFrame,
    source_name: str,
    model_name: str,
    cache_dir: Path,
    device: torch.device,
    window_size: int,
    stride: int,
    window_batch_size: int,
    force_recompute: bool,
) -> tuple[pd.DataFrame, np.ndarray]:
    covered = frame[frame["legacy_embedding_coverage"]].copy().reset_index(drop=True)
    if covered.empty:
        return covered, np.empty((0, 0), dtype=np.float64)
    ids = covered["legacy_transcription_key_norm"].astype(str).tolist()
    texts = covered["legacy_canonical_sequence"].map(clean_for_embedding).astype(str).tolist()
    matrix = build_transformer_embeddings(
        ids=ids,
        texts=texts,
        cache_dir=cache_dir,
        model_name=model_name,
        device=device,
        window_size=window_size,
        stride=stride,
        window_batch_size=window_batch_size,
        force_recompute=force_recompute,
        label=source_name,
    )
    return covered, matrix.astype(np.float64)


def build_dataset_scopes(frame: pd.DataFrame, *, skip_action_subset: bool) -> dict[str, pd.Series]:
    scopes = {"full_set": pd.Series(True, index=frame.index)}
    if not skip_action_subset:
        scopes["ccm_book_action_subset"] = (
            frame["Cohort"].astype(str).str.upper().eq("CCM")
            & frame["task"].astype(str).str.upper().eq("BOOK")
            & frame["legacy_has_action_description"]
        )
    return scopes


def build_summary_markdown(
    results_df: pd.DataFrame,
    coverage_rows: list[dict[str, Any]],
    *,
    attached_table_comparison_df: pd.DataFrame | None = None,
) -> str:
    lines: list[str] = []
    lines.append("# Supervisor Split Benchmark")
    lines.append("")
    lines.append("## Coverage")
    coverage_df = pd.DataFrame(coverage_rows).sort_values("embedding_source").reset_index(drop=True)
    try:
        lines.append(coverage_df.to_markdown(index=False))
    except Exception:
        lines.append("```text")
        lines.append(coverage_df.to_string(index=False))
        lines.append("```")
    lines.append("")

    for scope_name, scope_df in results_df.groupby("dataset_scope", sort=False):
        lines.append(f"## {scope_name}")
        sort_cols = [column for column in ["embedding_source", "representation_variant", "val_mae", "test_mae"] if column in scope_df.columns]
        try:
            lines.append(
                scope_df.sort_values(sort_cols).to_markdown(index=False)
            )
        except Exception:
            lines.append("```text")
            lines.append(scope_df.sort_values(sort_cols).to_string(index=False))
            lines.append("```")
        lines.append("")

    if attached_table_comparison_df is not None and not attached_table_comparison_df.empty:
        lines.append("## Attached Table Reproduction")
        lines.append("")
        if "table_model" in attached_table_comparison_df.columns:
            display_columns = [
                "table_model",
                "reported_mae",
                "untuned_test_mae",
                "tuned_test_mae",
                "reported_qwk",
                "untuned_test_qwk",
                "tuned_test_qwk",
                "tuned_representation_variant",
                "tuned_candidate_name",
                "tuned_beats_reported_mae",
                "tuned_beats_reported_qwk",
            ]
            available_columns = [
                column for column in display_columns if column in attached_table_comparison_df.columns
            ]
            display_df = attached_table_comparison_df[available_columns].copy()
        else:
            display_df = attached_table_comparison_df.copy()
        try:
            lines.append(display_df.to_markdown(index=False))
        except Exception:
            lines.append("```text")
            lines.append(display_df.to_string(index=False))
            lines.append("```")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    set_global_determinism(SEED)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    supervisor = load_supervisor_split_frame(args.supervisor_split_csv)
    supervisor = supervisor.merge(
        load_previous_quality_lookup(
            scores_path=args.scores_path,
            sheet_name=args.scores_sheet,
            header_row=args.scores_header_row,
        ),
        on="simple_key",
        how="left",
        validate="one_to_one",
    )
    supervisor = attach_legacy_features(
        supervisor,
        slice_features_path=args.slice_features_cache,
        ccm_docx_root=args.ccm_docx_root,
        kfp_docx_root=args.kfp_docx_root,
    )
    supervisor["target"] = pd.to_numeric(supervisor[args.target_col], errors="coerce")

    if supervisor["target"].isna().any():
        missing_targets = supervisor.loc[supervisor["target"].isna(), "simple_key"].tolist()
        preview = ", ".join(missing_targets[:10])
        raise ValueError(f"Missing target values for {len(missing_targets)} rows. Examples: {preview}")

    annotated_path = output_dir / "annotated_supervisor_split.csv"
    supervisor.to_csv(annotated_path, index=False)

    source_payloads: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    coverage_rows: list[dict[str, Any]] = []

    if "provided_1024" in args.embedding_sources:
        provided_frame = supervisor.copy().reset_index(drop=True)
        source_payloads["provided_1024"] = (provided_frame, load_provided_embeddings(provided_frame))
        coverage_rows.append(
            {
                "embedding_source": "provided_1024",
                "covered_rows": int(len(provided_frame)),
                "total_rows": int(len(supervisor)),
                "missing_rows": int(len(supervisor) - len(provided_frame)),
            }
        )

    if "my_distil" in args.embedding_sources:
        distil_frame, distil_matrix = build_transformer_source(
            frame=supervisor,
            source_name="Supervisor DistilBERT",
            model_name=DISTIL_MODEL_NAME,
            cache_dir=cache_dir,
            device=device,
            window_size=args.distil_window,
            stride=args.distil_stride,
            window_batch_size=args.distil_window_batch_size,
            force_recompute=args.force_recompute_embeddings,
        )
        source_payloads["my_distil"] = (distil_frame, distil_matrix)
        coverage_rows.append(
            {
                "embedding_source": "my_distil",
                "covered_rows": int(len(distil_frame)),
                "total_rows": int(len(supervisor)),
                "missing_rows": int(len(supervisor) - len(distil_frame)),
            }
        )

    if "my_longformer" in args.embedding_sources:
        longformer_frame, longformer_matrix = build_transformer_source(
            frame=supervisor,
            source_name="Supervisor Longformer",
            model_name=LONGFORMER_MODEL_NAME,
            cache_dir=cache_dir,
            device=device,
            window_size=args.longformer_window,
            stride=args.longformer_stride,
            window_batch_size=args.longformer_window_batch_size,
            force_recompute=args.force_recompute_embeddings,
        )
        source_payloads["my_longformer"] = (longformer_frame, longformer_matrix)
        coverage_rows.append(
            {
                "embedding_source": "my_longformer",
                "covered_rows": int(len(longformer_frame)),
                "total_rows": int(len(supervisor)),
                "missing_rows": int(len(supervisor) - len(longformer_frame)),
            }
        )

    best_rows: list[dict[str, Any]] = []
    candidate_frames: list[pd.DataFrame] = []

    for source_name, (source_frame, source_matrix) in source_payloads.items():
        scopes = build_dataset_scopes(source_frame, skip_action_subset=args.skip_action_subset)
        for scope_name, scope_mask in scopes.items():
            scoped_frame = source_frame.loc[scope_mask].copy().reset_index(drop=True)
            if scoped_frame.empty:
                continue
            scoped_indices = source_frame.index[scope_mask].to_numpy()
            scoped_matrix = source_matrix[scoped_indices]

            train_mask = scoped_frame["split"].eq("train").to_numpy()
            val_mask = scoped_frame["split"].eq("val").to_numpy()
            test_mask = scoped_frame["split"].eq("test").to_numpy()
            if not train_mask.any() or not val_mask.any() or not test_mask.any():
                continue

            X_train = scoped_matrix[train_mask]
            X_val = scoped_matrix[val_mask]
            X_test = scoped_matrix[test_mask]
            y_train = scoped_frame.loc[train_mask, "target"].to_numpy(dtype=float)
            y_val = scoped_frame.loc[val_mask, "target"].to_numpy(dtype=float)
            y_test = scoped_frame.loc[test_mask, "target"].to_numpy(dtype=float)
            shared_rowset_signature = rowset_signature(scoped_frame)
            representation_variants = build_representation_variants(
                source_name=source_name,
                X_train=X_train,
                y_train=y_train,
                scoped_matrix=scoped_matrix,
                pca_components=args.pca_components,
                feature_selectors=list(args.feature_selectors),
                top_k_features=args.top_k_features,
            )

            for variant in representation_variants:
                variant_matrix = np.asarray(variant["matrix"], dtype=np.float64)
                X_train_variant = variant_matrix[train_mask]
                X_val_variant = variant_matrix[val_mask]
                X_test_variant = variant_matrix[test_mask]
                for family in args.model_families:
                    best_row, candidate_df = evaluate_model_family(
                        family=family,
                        X_train=X_train_variant,
                        y_train=y_train,
                        X_val=X_val_variant,
                        y_val=y_val,
                        X_test=X_test_variant,
                        y_test=y_test,
                        requested_pca_components=int(variant["requested_pca_components"]),
                    )
                    best_rows.append(
                        {
                            "dataset_scope": scope_name,
                            "embedding_source": source_name,
                            "representation_variant": str(variant["representation_variant"]),
                            "representation_label": str(variant["representation_label"]),
                            "feature_selector": str(variant["feature_selector"]),
                            "selected_feature_count": int(variant["selected_feature_count"]),
                            "selected_feature_indices": str(variant["selected_feature_indices"]),
                            "model_family": family,
                            "pca_components": int(best_row["pca_components"]),
                            "requested_pca_components": int(best_row["requested_pca_components"]),
                            "coverage_rows": int(len(scoped_frame)),
                            "train_rows": int(train_mask.sum()),
                            "val_rows": int(val_mask.sum()),
                            "test_rows": int(test_mask.sum()),
                            "rowset_signature": shared_rowset_signature,
                            "best_candidate_name": str(best_row["candidate_name"]),
                            "best_params": str(best_row["best_params"]),
                            "val_mae": float(best_row["val_mae"]),
                            "test_mae": float(best_row["test_mae"]),
                            "test_rmse": float(best_row["test_rmse"]),
                            "test_r2": float(best_row["test_r2"]),
                        }
                    )
                    candidate_df = candidate_df.copy()
                    candidate_df.insert(0, "dataset_scope", scope_name)
                    candidate_df.insert(1, "embedding_source", source_name)
                    candidate_df.insert(2, "representation_variant", str(variant["representation_variant"]))
                    candidate_df.insert(3, "representation_label", str(variant["representation_label"]))
                    candidate_df.insert(4, "feature_selector", str(variant["feature_selector"]))
                    candidate_df.insert(5, "selected_feature_count", int(variant["selected_feature_count"]))
                    candidate_df.insert(6, "selected_feature_indices", str(variant["selected_feature_indices"]))
                    candidate_df.insert(7, "coverage_rows", int(len(scoped_frame)))
                    candidate_df.insert(8, "train_rows", int(train_mask.sum()))
                    candidate_df.insert(9, "val_rows", int(val_mask.sum()))
                    candidate_df.insert(10, "test_rows", int(test_mask.sum()))
                    candidate_df.insert(11, "rowset_signature", shared_rowset_signature)
                    candidate_frames.append(candidate_df)

    results_df = pd.DataFrame(best_rows).sort_values(
        ["dataset_scope", "embedding_source", "representation_variant", "val_mae", "test_mae"]
    ).reset_index(drop=True)
    candidate_results_df = pd.concat(candidate_frames, ignore_index=True)
    feature_selection_results_df = results_df.loc[
        results_df["feature_selector"].astype(str).str.len().gt(0)
    ].copy()
    matched_comparison_df = pd.DataFrame()
    matched_summary_df = pd.DataFrame()
    if args.matched_action_comparison and not args.skip_action_subset:
        matched_comparison_df, matched_summary_df = build_matched_action_comparison(candidate_results_df)
    archive_manifest = load_archive_manifest(args.archive_manifest)
    attached_table_reference_df = pd.DataFrame()
    attached_table_candidates_df = pd.DataFrame()
    attached_table_results_df = pd.DataFrame()
    attached_table_summary_text = ""

    attached_table_path_arg = args.attached_table_path.strip()
    if attached_table_path_arg:
        attached_table_path = Path(attached_table_path_arg)
        attached_table_reference_df = parse_attached_table_markdown(attached_table_path)
        if "provided_1024" not in source_payloads:
            raise ValueError("Attached-table reproduction requires provided_1024 in --embedding-sources.")
        provided_frame, provided_matrix = source_payloads["provided_1024"]
        attached_table_candidates_df, attached_table_results_df, attached_table_comparison_df = run_attached_table_benchmark(
            reference_df=attached_table_reference_df,
            provided_frame=provided_frame,
            provided_matrix=provided_matrix,
            pca_components=args.pca_components,
            top_k_features=args.top_k_features,
            feature_selectors=list(args.feature_selectors),
        )
        attached_table_summary_text = build_attached_table_summary(
            reference_df=attached_table_reference_df,
            comparison_df=attached_table_comparison_df,
        )
    else:
        attached_table_comparison_df = build_attached_table_comparison(
            manifest=archive_manifest,
            results_df=results_df,
        )
        attached_table_summary_text = build_attached_table_summary(
            reference_df=attached_table_reference_df,
            comparison_df=attached_table_comparison_df,
        )

    results_path = output_dir / "benchmark_results.csv"
    candidate_path = output_dir / "candidate_results.csv"
    feature_selection_path = output_dir / "feature_selection_results.csv"
    attached_table_reference_path = output_dir / "attached_table_reference.csv"
    attached_table_candidates_path = output_dir / "attached_table_reproduction_candidates.csv"
    attached_table_results_path = output_dir / "attached_table_reproduction_results.csv"
    attached_table_path = output_dir / "attached_table_model_comparison.csv"
    attached_table_summary_path = output_dir / "attached_table_reproduction_summary.md"
    matched_action_path = output_dir / "action_subset_matched_model_comparison.csv"
    matched_action_summary_path = output_dir / "action_subset_matched_model_summary.csv"
    summary_path = output_dir / "benchmark_summary.md"
    metadata_path = output_dir / "run_metadata.json"

    results_df.to_csv(results_path, index=False)
    candidate_results_df.to_csv(candidate_path, index=False)
    feature_selection_results_df.to_csv(feature_selection_path, index=False)
    attached_table_reference_df.to_csv(attached_table_reference_path, index=False)
    attached_table_candidates_df.to_csv(attached_table_candidates_path, index=False)
    attached_table_results_df.to_csv(attached_table_results_path, index=False)
    attached_table_comparison_df.to_csv(attached_table_path, index=False)
    matched_comparison_df.to_csv(matched_action_path, index=False)
    matched_summary_df.to_csv(matched_action_summary_path, index=False)
    attached_table_summary_path.write_text(attached_table_summary_text, encoding="utf-8")
    summary_path.write_text(
        build_summary_markdown(
            results_df,
            coverage_rows,
            attached_table_comparison_df=attached_table_comparison_df,
        ),
        encoding="utf-8",
    )

    metadata = {
        "rows": int(len(supervisor)),
        "split_counts": {
            key: int(value) for key, value in supervisor["split"].value_counts().sort_index().items()
        },
        "cohort_counts": {
            key: int(value) for key, value in supervisor["Cohort"].value_counts().sort_index().items()
        },
        "embedding_coverage": coverage_rows,
        "device": str(device),
        "target_col": args.target_col,
        "feature_selectors": list(args.feature_selectors),
        "top_k_features": int(args.top_k_features),
        "archive_manifest": str(args.archive_manifest),
        "archive_manifest_status": (archive_manifest or {}).get("status", "manifest_missing"),
        "attached_table_path": attached_table_path_arg,
        "attached_table_rows": int(len(attached_table_reference_df)),
    }
    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)

    print("====================================================================")
    print("SUPERVISOR SPLIT BENCHMARK")
    print("====================================================================")
    print(f"Rows: {metadata['rows']}")
    print(f"Splits: {metadata['split_counts']}")
    print(f"Cohorts: {metadata['cohort_counts']}")
    print(f"Embedding coverage: {coverage_rows}")
    print()
    print("Best results:")
    print(results_df.to_string(index=False))
    print()
    print(f"Saved annotated split: {annotated_path}")
    print(f"Saved results: {results_path}")
    print(f"Saved candidate results: {candidate_path}")
    print(f"Saved feature-selection results: {feature_selection_path}")
    print(f"Saved attached-table reference: {attached_table_reference_path}")
    print(f"Saved attached-table candidates: {attached_table_candidates_path}")
    print(f"Saved attached-table results: {attached_table_results_path}")
    print(f"Saved attached-table comparison: {attached_table_path}")
    print(f"Saved attached-table summary: {attached_table_summary_path}")
    print(f"Saved matched action comparison: {matched_action_path}")
    print(f"Saved matched action summary: {matched_action_summary_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved metadata: {metadata_path}")


if __name__ == "__main__":
    main()
