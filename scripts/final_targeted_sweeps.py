#!/usr/bin/env python3
"""Run a final targeted sweep on the supervisor action subset and combined family setup."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.decomposition import PCA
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
from sklearn.svm import SVR

from ccm_kfp_exhaustive_runner import build_family_feature_sets
from ccm_kfp_exhaustive_runner import build_family_frame
from ccm_kfp_exhaustive_runner import build_regimes
from ccm_kfp_exhaustive_runner import choose_device
from ccm_kfp_exhaustive_runner import load_cached_frame
from ccm_kfp_exhaustive_runner import load_combined_scores
from ccm_kfp_exhaustive_runner import SEED
from ccm_kfp_exhaustive_runner import set_global_determinism
from supervisor_split_benchmark import DISTIL_MODEL_NAME
from supervisor_split_benchmark import LONGFORMER_MODEL_NAME
from supervisor_split_benchmark import build_transformer_source
from supervisor_split_benchmark import load_provided_embeddings
from supervisor_split_utils import attach_legacy_features
from supervisor_split_utils import DEFAULT_CCM_DOCX_ROOT
from supervisor_split_utils import DEFAULT_COMBINED_SCORES_HEADER_ROW
from supervisor_split_utils import DEFAULT_COMBINED_SCORES_PATH
from supervisor_split_utils import DEFAULT_COMBINED_SCORES_SHEET
from supervisor_split_utils import DEFAULT_KFP_DOCX_ROOT
from supervisor_split_utils import DEFAULT_SLICE_FEATURES_CACHE
from supervisor_split_utils import DEFAULT_SUPERVISOR_SPLIT_CSV
from supervisor_split_utils import load_previous_quality_lookup
from supervisor_split_utils import load_supervisor_split_frame
from rifl_slice_rankings_runner import build_transformer_embeddings


ACTION_EMBEDDING_SOURCES = ("provided_1024", "my_distil", "my_longformer")
ACTION_PCA_REQUESTS = (0, 64, 117)
FAMILY_PCA_REQUESTS = (0, 64, 128)
FAMILY_FEATURE_SET = "family_longformer_plus_numeric_proxy_meta"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="outputs/final_targeted_sweeps",
        help="Directory for targeted sweep outputs.",
    )
    parser.add_argument(
        "--supervisor-split-csv",
        default=str(DEFAULT_SUPERVISOR_SPLIT_CSV),
        help="Supervisor fixed-split CSV.",
    )
    parser.add_argument(
        "--scores-path",
        default=str(DEFAULT_COMBINED_SCORES_PATH),
        help="Combined CCM+KFP workbook.",
    )
    parser.add_argument(
        "--scores-sheet",
        default=DEFAULT_COMBINED_SCORES_SHEET,
        help="Worksheet containing the combined rows.",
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
        help="Slice-ranking feature cache used to recover canonical transcripts.",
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
        "--supervisor-cache-dir",
        default="outputs/slice_rankings/cache",
        help="Embedding cache root for the supervisor benchmark sweep.",
    )
    parser.add_argument(
        "--combined-cache-dir",
        default="outputs/ccm_kfp_exhaustive_search/cache",
        help="Embedding cache root for the combined family sweep.",
    )
    parser.add_argument(
        "--original-features-cache",
        default="outputs/slice_rankings/transcript_features.csv",
        help="Original transcript feature cache.",
    )
    parser.add_argument(
        "--block-v1-features-cache",
        default="outputs/block_to_book_style_experiment/transcript_features.csv",
        help="Block override v1 feature cache.",
    )
    parser.add_argument(
        "--block-v2-features-cache",
        default="outputs/block_to_book_style_experiment_v2/transcript_features.csv",
        help="Block override v2 feature cache.",
    )
    parser.add_argument(
        "--regime",
        default="ccm_v1__kfp_v1",
        help="Combined regime to use for the family-level sweep.",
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
    parser.add_argument("--skip-action-sweep", action="store_true")
    parser.add_argument("--skip-family-sweep", action="store_true")
    return parser.parse_args()


def make_regression_pipeline(model: Any, *, actual_pca_components: int) -> Pipeline:
    steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if actual_pca_components > 0:
        steps.append(("pca", PCA(n_components=actual_pca_components, random_state=SEED)))
    steps.append(("model", model))
    return Pipeline(steps=steps)


def actual_pca_components(requested_pca: int, X_train: np.ndarray) -> int:
    if requested_pca <= 0:
        return 0
    actual = min(requested_pca, X_train.shape[0] - 1, X_train.shape[1])
    return max(int(actual), 0)


def serialize_best_params(params: dict[str, Any]) -> str:
    serializable: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, np.floating):
            serializable[key] = float(value)
        elif isinstance(value, np.integer):
            serializable[key] = int(value)
        elif isinstance(value, tuple):
            serializable[key] = list(value)
        elif hasattr(value, "__class__") and key == "model":
            serializable[key] = type(value).__name__
        else:
            serializable[key] = value
    return json.dumps(serializable, sort_keys=True)


def action_candidate_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    for alpha in [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]:
        for l1_ratio in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
            params = {"alpha": alpha, "l1_ratio": l1_ratio, "max_iter": 60000}
            specs.append(
                {
                    "model_family": "elasticnet",
                    "candidate_name": f"ElasticNet(alpha={alpha},l1_ratio={l1_ratio})",
                    "estimator": ElasticNet(
                        alpha=alpha,
                        l1_ratio=l1_ratio,
                        max_iter=60000,
                        random_state=SEED,
                    ),
                    "params": params,
                }
            )

    for alpha in [1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0]:
        specs.append(
            {
                "model_family": "ridge",
                "candidate_name": f"Ridge(alpha={alpha})",
                "estimator": Ridge(alpha=alpha),
                "params": {"alpha": alpha},
            }
        )

    for c_value in [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0]:
        for epsilon in [0.02, 0.05, 0.1, 0.2]:
            params = {"C": c_value, "epsilon": epsilon, "kernel": "linear"}
            specs.append(
                {
                    "model_family": "svr_linear",
                    "candidate_name": f"SVR-linear(C={c_value},epsilon={epsilon})",
                    "estimator": SVR(kernel="linear", C=c_value, epsilon=epsilon),
                    "params": params,
                }
            )

    for c_value in [1.0, 2.0, 3.0, 5.0, 8.0, 10.0]:
        for epsilon in [0.02, 0.05, 0.1, 0.2]:
            for gamma in ["scale", 0.005, 0.01, 0.02, 0.05]:
                params = {"C": c_value, "epsilon": epsilon, "gamma": gamma, "kernel": "rbf"}
                specs.append(
                    {
                        "model_family": "svr_rbf",
                        "candidate_name": f"SVR-rbf(C={c_value},epsilon={epsilon},gamma={gamma})",
                        "estimator": SVR(kernel="rbf", C=c_value, epsilon=epsilon, gamma=gamma),
                        "params": params,
                    }
                )

    return specs


def family_param_grid() -> list[dict[str, Any]]:
    ridge_alphas = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0, 100.0]
    enet_alphas = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
    return [
        {
            "model": [Ridge(solver="auto")],
            "model__alpha": ridge_alphas,
        },
        {
            "model": [ElasticNet(max_iter=60000, random_state=SEED)],
            "model__alpha": enet_alphas,
            "model__l1_ratio": [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95],
        },
    ]


def build_supervisor_frame(args: argparse.Namespace) -> pd.DataFrame:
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
    supervisor["target"] = pd.to_numeric(supervisor["RIFL_avg"], errors="coerce")
    return supervisor


def action_scope_mask(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["Cohort"].astype(str).str.upper().eq("CCM")
        & frame["task"].astype(str).str.upper().eq("BOOK")
        & frame["legacy_has_action_description"].fillna(False).astype(bool)
    )


def run_action_subset_sweep(
    args: argparse.Namespace,
    *,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    supervisor = build_supervisor_frame(args)
    device = choose_device(args.device)
    cache_dir = Path(args.supervisor_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    source_payloads: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    source_payloads["provided_1024"] = (supervisor.copy().reset_index(drop=True), load_provided_embeddings(supervisor))

    distil_frame, distil_matrix = build_transformer_source(
        frame=supervisor,
        source_name="Final Sweep DistilBERT",
        model_name=DISTIL_MODEL_NAME,
        cache_dir=cache_dir,
        device=device,
        window_size=args.distil_window,
        stride=args.distil_stride,
        window_batch_size=args.distil_window_batch_size,
        force_recompute=args.force_recompute_embeddings,
    )
    source_payloads["my_distil"] = (distil_frame, distil_matrix)

    longformer_frame, longformer_matrix = build_transformer_source(
        frame=supervisor,
        source_name="Final Sweep Longformer",
        model_name=LONGFORMER_MODEL_NAME,
        cache_dir=cache_dir,
        device=device,
        window_size=args.longformer_window,
        stride=args.longformer_stride,
        window_batch_size=args.longformer_window_batch_size,
        force_recompute=args.force_recompute_embeddings,
    )
    source_payloads["my_longformer"] = (longformer_frame, longformer_matrix)

    candidate_rows: list[dict[str, Any]] = []
    best_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    candidate_specs = action_candidate_specs()
    print(
        "Action-subset sweep: "
        f"{len(candidate_specs)} model candidates x {len(ACTION_PCA_REQUESTS)} PCA settings "
        f"x {len(ACTION_EMBEDDING_SOURCES)} embedding sources"
    )

    for source_name in ACTION_EMBEDDING_SOURCES:
        source_frame, source_matrix = source_payloads[source_name]
        scoped_mask = action_scope_mask(source_frame)
        scoped_frame = source_frame.loc[scoped_mask].copy().reset_index(drop=True)
        scoped_indices = source_frame.index[scoped_mask].to_numpy()
        scoped_matrix = source_matrix[scoped_indices]
        if scoped_frame.empty:
            continue
        print(
            f"  - action subset source={source_name} rows={len(scoped_frame)} "
            f"(train={int(scoped_frame['split'].eq('train').sum())}, "
            f"val={int(scoped_frame['split'].eq('val').sum())}, "
            f"test={int(scoped_frame['split'].eq('test').sum())})"
        )

        coverage_rows.append(
            {
                "embedding_source": source_name,
                "coverage_rows": int(len(scoped_frame)),
                "train_rows": int(scoped_frame["split"].eq("train").sum()),
                "val_rows": int(scoped_frame["split"].eq("val").sum()),
                "test_rows": int(scoped_frame["split"].eq("test").sum()),
            }
        )

        train_mask = scoped_frame["split"].eq("train").to_numpy()
        val_mask = scoped_frame["split"].eq("val").to_numpy()
        test_mask = scoped_frame["split"].eq("test").to_numpy()

        X_train = scoped_matrix[train_mask]
        X_val = scoped_matrix[val_mask]
        X_test = scoped_matrix[test_mask]
        y_train = scoped_frame.loc[train_mask, "target"].to_numpy(dtype=float)
        y_val = scoped_frame.loc[val_mask, "target"].to_numpy(dtype=float)
        y_test = scoped_frame.loc[test_mask, "target"].to_numpy(dtype=float)
        source_start_idx = len(candidate_rows)

        for requested_pca in ACTION_PCA_REQUESTS:
            actual_pca = actual_pca_components(requested_pca, X_train)
            if requested_pca > 0 and actual_pca == 0:
                continue

            for spec in candidate_specs:
                pipeline = make_regression_pipeline(spec["estimator"], actual_pca_components=actual_pca)
                pipeline.fit(X_train, y_train)
                val_pred = pipeline.predict(X_val)
                test_pred = pipeline.predict(X_test)
                candidate_rows.append(
                    {
                        "dataset_scope": "ccm_book_action_subset",
                        "embedding_source": source_name,
                        "model_family": spec["model_family"],
                        "candidate_name": spec["candidate_name"],
                        "requested_pca_components": int(requested_pca),
                        "pca_components": int(actual_pca),
                        "coverage_rows": int(len(scoped_frame)),
                        "train_rows": int(train_mask.sum()),
                        "val_rows": int(val_mask.sum()),
                        "test_rows": int(test_mask.sum()),
                        "best_params": serialize_best_params(spec["params"]),
                        "val_mae": float(mean_absolute_error(y_val, val_pred)),
                        "test_mae": float(mean_absolute_error(y_test, test_pred)),
                        "test_rmse": float(np.sqrt(mean_squared_error(y_test, test_pred))),
                        "test_r2": float(r2_score(y_test, test_pred)),
                    }
                )
        source_candidates = pd.DataFrame(candidate_rows[source_start_idx:])
        source_best = source_candidates.sort_values(["val_mae", "test_mae", "candidate_name"]).iloc[0]
        print(
            f"    best so far for {source_name}: {source_best['model_family']} "
            f"(PCA={int(source_best['pca_components'])}) | "
            f"val_mae={float(source_best['val_mae']):.4f} | "
            f"test_mae={float(source_best['test_mae']):.4f}"
        )

    candidates_df = pd.DataFrame(candidate_rows).sort_values(
        ["embedding_source", "val_mae", "test_mae", "candidate_name"],
        kind="stable",
    ).reset_index(drop=True)

    for source_name, group in candidates_df.groupby("embedding_source", sort=False):
        best_rows.append(group.iloc[0].to_dict())
    best_df = pd.DataFrame(best_rows).sort_values(["val_mae", "test_mae"]).reset_index(drop=True)

    coverage_df = pd.DataFrame(coverage_rows).sort_values("embedding_source").reset_index(drop=True)
    coverage_df.to_csv(output_dir / "supervisor_action_subset_coverage.csv", index=False)
    candidates_df.to_csv(output_dir / "supervisor_action_subset_candidate_results.csv", index=False)
    best_df.to_csv(output_dir / "supervisor_action_subset_best_by_source.csv", index=False)

    metadata = {
        "dataset_scope": "ccm_book_action_subset",
        "embedding_sources": list(ACTION_EMBEDDING_SOURCES),
        "pca_requests": list(ACTION_PCA_REQUESTS),
        "candidate_count": int(len(candidates_df)),
        "best_overall": best_df.iloc[0].to_dict() if not best_df.empty else {},
    }
    return candidates_df, best_df, metadata


def run_family_targeted_sweep(
    args: argparse.Namespace,
    *,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    scores = load_combined_scores(args)
    original_frame = load_cached_frame(Path(args.original_features_cache), scores)
    block_v1_frame = load_cached_frame(Path(args.block_v1_features_cache), scores)
    block_v2_frame = load_cached_frame(Path(args.block_v2_features_cache), scores)
    regimes = build_regimes(original_frame, block_v1_frame, block_v2_frame)
    transcript_frame = regimes[args.regime].copy()
    family_frame = build_family_frame(transcript_frame)

    device = choose_device(args.device)
    family_ids = family_frame["family_id_norm"].astype(str).map(lambda value: f"family::{value}").tolist()
    family_texts = family_frame["embedding_text"].astype(str).tolist()
    combined_cache_dir = Path(args.combined_cache_dir) / f"{args.regime}__family"
    combined_cache_dir.mkdir(parents=True, exist_ok=True)
    print("Family-level sweep: loading cached Longformer family embeddings")
    family_longformer = build_transformer_embeddings(
        ids=family_ids,
        texts=family_texts,
        cache_dir=combined_cache_dir,
        model_name=LONGFORMER_MODEL_NAME,
        device=device,
        window_size=args.longformer_window,
        stride=args.longformer_stride,
        window_batch_size=args.longformer_window_batch_size,
        force_recompute=args.force_recompute_embeddings,
        label=f"Longformer:{args.regime}__family_targeted",
    )
    feature_sets = build_family_feature_sets(family_frame, sbert=None, longformer=family_longformer)
    X = feature_sets[FAMILY_FEATURE_SET]
    groups = family_frame["family_id_norm"].to_numpy()
    y_all = pd.to_numeric(family_frame["RIFL_Total"], errors="coerce").to_numpy(dtype=float)

    outer_cv = GroupKFold(n_splits=args.outer_splits)
    fold_rows: list[dict[str, Any]] = []
    inner_rows: list[dict[str, Any]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X, groups=groups), start=1):
        X_train = X[train_idx]
        X_val = X[val_idx]
        y_train = y_all[train_idx].copy()
        y_val = y_all[val_idx].copy()
        groups_train = groups[train_idx]

        train_mean = float(np.nanmean(y_train))
        if np.isnan(train_mean):
            train_mean = 0.0
        y_train = np.where(np.isnan(y_train), train_mean, y_train)
        y_val = np.where(np.isnan(y_val), train_mean, y_val)

        best_search: GridSearchCV | None = None
        best_requested_pca = 0
        best_actual_pca = 0
        best_inner_mae = np.inf

        for requested_pca in FAMILY_PCA_REQUESTS:
            actual_pca = actual_pca_components(requested_pca, X_train)
            if requested_pca > 0 and actual_pca == 0:
                continue
            print(
                f"  - family fold {fold_idx}/{args.outer_splits}: "
                f"trying PCA={actual_pca if actual_pca > 0 else 0}"
            )

            pipeline = make_regression_pipeline(Ridge(), actual_pca_components=actual_pca)
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=family_param_grid(),
                scoring="neg_mean_absolute_error",
                cv=GroupKFold(n_splits=args.inner_splits),
                n_jobs=args.n_jobs,
                refit=True,
                error_score=np.nan,
            )
            with parallel_backend("threading", n_jobs=args.n_jobs):
                search.fit(X_train, y_train, groups=groups_train)

            inner_mae = float(-search.best_score_)
            params_text = serialize_best_params(search.best_params_)
            model_name = type(search.best_estimator_.named_steps["model"]).__name__
            inner_rows.append(
                {
                    "fold": fold_idx,
                    "requested_pca_components": int(requested_pca),
                    "pca_components": int(actual_pca),
                    "inner_val_mae": inner_mae,
                    "selected_model": model_name,
                    "best_params": params_text,
                }
            )

            if inner_mae < best_inner_mae:
                best_search = search
                best_requested_pca = requested_pca
                best_actual_pca = actual_pca
                best_inner_mae = inner_mae

        if best_search is None:
            raise RuntimeError(f"No valid search result for outer fold {fold_idx}.")

        best = best_search.best_estimator_
        train_pred = best.predict(X_train)
        val_pred = best.predict(X_val)
        selected_model = type(best.named_steps["model"]).__name__

        fold_rows.append(
            {
                "fold": fold_idx,
                "feature_set": FAMILY_FEATURE_SET,
                "requested_pca_components": int(best_requested_pca),
                "pca_components": int(best_actual_pca),
                "inner_val_mae": float(best_inner_mae),
                "train_mae": float(mean_absolute_error(y_train, train_pred)),
                "val_mae": float(mean_absolute_error(y_val, val_pred)),
                "val_rmse": float(np.sqrt(mean_squared_error(y_val, val_pred))),
                "val_r2": float(r2_score(y_val, val_pred)),
                "selected_model": selected_model,
                "best_params": serialize_best_params(best_search.best_params_),
            }
        )
        print(
            f"  - family fold {fold_idx}/{args.outer_splits}: "
            f"selected {selected_model} with PCA={best_actual_pca if best_actual_pca > 0 else 0} | "
            f"val_mae={float(mean_absolute_error(y_val, val_pred)):.4f}"
        )

    fold_df = pd.DataFrame(fold_rows)
    inner_df = pd.DataFrame(inner_rows)
    summary = {
        "dataset_scope": "combined_family_level",
        "target": "RIFL_Total",
        "feature_set": FAMILY_FEATURE_SET,
        "rows": int(len(family_frame)),
        "families": int(family_frame["family_id_norm"].nunique()),
        "val_mae_mean": float(fold_df["val_mae"].mean()),
        "val_mae_std": float(fold_df["val_mae"].std(ddof=1)),
        "val_rmse_mean": float(fold_df["val_rmse"].mean()),
        "val_r2_mean": float(fold_df["val_r2"].mean()),
        "train_mae_mean": float(fold_df["train_mae"].mean()),
        "selected_model_counts": json.dumps(fold_df["selected_model"].value_counts().to_dict(), sort_keys=True),
        "selected_pca_counts": json.dumps(fold_df["pca_components"].value_counts().to_dict(), sort_keys=True),
    }
    summary_df = pd.DataFrame([summary])

    fold_df.to_csv(output_dir / "combined_family_targeted_fold_metrics.csv", index=False)
    inner_df.to_csv(output_dir / "combined_family_targeted_inner_search.csv", index=False)
    summary_df.to_csv(output_dir / "combined_family_targeted_summary.csv", index=False)
    return fold_df, summary_df, summary


def load_frozen_baselines() -> dict[str, Any]:
    baselines: dict[str, Any] = {}

    supervisor_path = Path("outputs/supervisor_split_benchmark/benchmark_results.csv")
    if supervisor_path.exists():
        supervisor = pd.read_csv(supervisor_path)
        subset = supervisor[supervisor["dataset_scope"].eq("ccm_book_action_subset")].copy()
        if not subset.empty:
            baselines["supervisor_action_best_test"] = subset.sort_values(["test_mae", "val_mae"]).iloc[0].to_dict()

    family_path = Path("outputs/ccm_kfp_family_all_targets/family_all_targets_summary.csv")
    if family_path.exists():
        family = pd.read_csv(family_path)
        rifl_total = family[family["target"].eq("RIFL_Total")].copy()
        if not rifl_total.empty:
            baselines["combined_family_best"] = rifl_total.sort_values(["val_mae_mean"]).iloc[0].to_dict()

    return baselines


def write_summary_markdown(
    *,
    output_dir: Path,
    action_best_df: pd.DataFrame,
    action_meta: dict[str, Any],
    family_summary: dict[str, Any],
    baselines: dict[str, Any],
) -> None:
    lines: list[str] = []
    lines.append("# Final Targeted Sweeps")
    lines.append("")
    lines.append("## Scope")
    lines.append("- Frozen baseline outputs were preserved before running these targeted sweeps.")
    lines.append("- Supervisor sweep: CCM Book action subset only, using the fixed train/val/test split.")
    lines.append("- Combined sweep: family-level CCM+KFP on the dyad-corrected combined dataset, target `RIFL_Total`.")
    lines.append("")

    lines.append("## Supervisor Action Subset")
    if action_best_df.empty:
        lines.append("- No valid action-subset results were produced.")
    else:
        overall = action_best_df.sort_values(["val_mae", "test_mae"]).iloc[0]
        lines.append(
            "- Best validation-selected action-subset result: "
            f"{overall['embedding_source']} + {overall['model_family']} "
            f"(PCA={int(overall['pca_components'])}) with val_mae={float(overall['val_mae']):.4f} "
            f"and test_mae={float(overall['test_mae']):.4f}."
        )
        for row in action_best_df.itertuples(index=False):
            lines.append(
                f"- Best for {row.embedding_source}: {row.model_family}, "
                f"PCA={int(row.pca_components)}, val_mae={float(row.val_mae):.4f}, "
                f"test_mae={float(row.test_mae):.4f}."
            )
        frozen = baselines.get("supervisor_action_best_test")
        if frozen:
            lines.append(
                "- Frozen benchmark reference: "
                f"{frozen['embedding_source']} + {frozen['model_family']} "
                f"(PCA={int(frozen['pca_components'])}) with test_mae={float(frozen['test_mae']):.4f}."
            )
    lines.append("")

    lines.append("## Combined Family-Level CCM+KFP")
    if family_summary:
        lines.append(
            "- Targeted family sweep result: "
            f"feature_set={family_summary['feature_set']}, val_mae_mean={float(family_summary['val_mae_mean']):.4f}, "
            f"val_rmse_mean={float(family_summary['val_rmse_mean']):.4f}, val_r2_mean={float(family_summary['val_r2_mean']):.4f}."
        )
        lines.append(f"- Selected model counts across outer folds: {family_summary['selected_model_counts']}.")
        lines.append(f"- Selected PCA counts across outer folds: {family_summary['selected_pca_counts']}.")
    else:
        lines.append("- Family-level sweep was not run in this invocation.")
    frozen_family = baselines.get("combined_family_best")
    if frozen_family:
        lines.append(
            "- Frozen family-level reference: "
            f"feature_set={frozen_family['feature_set']}, val_mae_mean={float(frozen_family['val_mae_mean']):.4f}."
        )
    lines.append("")

    lines.append("## Files")
    lines.append("- `supervisor_action_subset_candidate_results.csv`")
    lines.append("- `supervisor_action_subset_best_by_source.csv`")
    lines.append("- `combined_family_targeted_inner_search.csv`")
    lines.append("- `combined_family_targeted_fold_metrics.csv`")
    lines.append("- `combined_family_targeted_summary.csv`")

    (output_dir / "final_targeted_sweeps_summary.md").write_text("\n".join(lines), encoding="utf-8")


def load_existing_action_outputs(output_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    best_path = output_dir / "supervisor_action_subset_best_by_source.csv"
    candidates_path = output_dir / "supervisor_action_subset_candidate_results.csv"
    if not best_path.exists():
        return pd.DataFrame(), {}
    best_df = pd.read_csv(best_path)
    meta: dict[str, Any] = {"loaded_from_disk": True}
    if candidates_path.exists():
        candidates_df = pd.read_csv(candidates_path)
        meta["candidate_count"] = int(len(candidates_df))
    return best_df, meta


def load_existing_family_summary(output_dir: Path) -> dict[str, Any]:
    summary_path = output_dir / "combined_family_targeted_summary.csv"
    if not summary_path.exists():
        return {}
    summary_df = pd.read_csv(summary_path)
    if summary_df.empty:
        return {}
    return summary_df.iloc[0].to_dict()


def main() -> None:
    args = parse_args()
    set_global_determinism(SEED)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    baselines = load_frozen_baselines()
    action_best_df = pd.DataFrame()
    action_meta: dict[str, Any] = {}
    family_summary: dict[str, Any] = {}

    if args.skip_action_sweep:
        action_best_df, action_meta = load_existing_action_outputs(output_dir)
    else:
        _, action_best_df, action_meta = run_action_subset_sweep(args, output_dir=output_dir)

    if args.skip_family_sweep:
        family_summary = load_existing_family_summary(output_dir)
    else:
        _, _, family_summary = run_family_targeted_sweep(args, output_dir=output_dir)

    metadata = {
        "seed": SEED,
        "action_subset": action_meta,
        "combined_family": family_summary,
        "frozen_baselines": baselines,
    }
    with (output_dir / "final_targeted_sweeps_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)

    write_summary_markdown(
        output_dir=output_dir,
        action_best_df=action_best_df,
        action_meta=action_meta,
        family_summary=family_summary,
        baselines=baselines,
    )

    print("====================================================================")
    print("FINAL TARGETED SWEEPS")
    print("====================================================================")
    if not action_best_df.empty:
        best_action = action_best_df.sort_values(["val_mae", "test_mae"]).iloc[0]
        print(
            "Best action-subset result: "
            f"{best_action['embedding_source']} | {best_action['model_family']} | "
            f"PCA={int(best_action['pca_components'])} | val_mae={float(best_action['val_mae']):.4f} | "
            f"test_mae={float(best_action['test_mae']):.4f}"
        )
    if family_summary:
        print(
            "Combined family-level result: "
            f"val_mae_mean={float(family_summary['val_mae_mean']):.4f} | "
            f"val_rmse_mean={float(family_summary['val_rmse_mean']):.4f} | "
            f"val_r2_mean={float(family_summary['val_r2_mean']):.4f}"
        )
    print()
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
