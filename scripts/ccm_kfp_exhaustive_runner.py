#!/usr/bin/env python3
"""Exhaustive best-effort search for combined CCM+KFP book+block RIFL_Total prediction."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from frozen_encoder_linear_baselines import build_dynamics_features
from frozen_encoder_linear_baselines import build_liwc_proxy_features
from frozen_encoder_linear_baselines import choose_device
from frozen_encoder_linear_baselines import clean_for_embedding
from frozen_encoder_linear_baselines import nested_group_cv_linear
from frozen_encoder_linear_baselines import set_global_determinism
from rifl_combined_top2_runner import NUMERIC_FEATURES
from rifl_combined_top2_runner import _normalize_id_text
from rifl_combined_top2_runner import load_combined_scores
from rifl_item_proxy_runner import build_item_proxy_features
from rifl_slice_rankings_runner import DISTIL_MODEL_NAME
from rifl_slice_rankings_runner import LONGFORMER_MODEL_NAME
from rifl_slice_rankings_runner import build_transformer_embeddings

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

SEED = 42
SCREEN_FEATURE_SETS = (
    "numeric_meta",
    "numeric_proxy_meta",
    "numeric_proxy_dynamics_meta",
)
DEEP_FEATURE_SETS = (
    "numeric_meta",
    "numeric_proxy_meta",
    "distilbert_frozen",
    "longformer_frozen",
    "distilbert_plus_numeric_proxy_meta",
    "longformer_plus_numeric_proxy_meta",
    "distilbert_plus_dynamics_meta",
    "longformer_plus_dynamics_meta",
    "distilbert_plus_liwc_meta",
    "longformer_plus_liwc_meta",
    "distilbert_plus_longformer_numeric_proxy_meta",
)
FAMILY_FEATURE_SETS = (
    "family_numeric_meta",
    "family_numeric_proxy_meta",
    "family_longformer_frozen",
    "family_longformer_plus_numeric_proxy_meta",
)
OVERRIDE_COLS = ["canonical_sequence"] + NUMERIC_FEATURES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-path", default="data/score_sheets/CCM_KFP_Combined_Dataset.xlsx")
    parser.add_argument("--scores-sheet", default="CCM+KFP DATASET")
    parser.add_argument("--scores-header-row", type=int, default=1)
    parser.add_argument("--original-features-cache", default="outputs/slice_rankings/transcript_features.csv")
    parser.add_argument("--block-v1-features-cache", default="outputs/block_to_book_style_experiment/transcript_features.csv")
    parser.add_argument("--block-v2-features-cache", default="outputs/block_to_book_style_experiment_v2/transcript_features.csv")
    parser.add_argument("--output-dir", default="outputs/ccm_kfp_exhaustive_search")
    parser.add_argument("--cache-dir", default="outputs/ccm_kfp_exhaustive_search/cache")
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=4)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--top-regimes", type=int, default=2)
    parser.add_argument("--distil-window", type=int, default=510)
    parser.add_argument("--distil-stride", type=int, default=128)
    parser.add_argument("--distil-window-batch-size", type=int, default=16)
    parser.add_argument("--longformer-window", type=int, default=4094)
    parser.add_argument("--longformer-stride", type=int, default=512)
    parser.add_argument("--longformer-window-batch-size", type=int, default=4)
    parser.add_argument("--force-recompute-embeddings", action="store_true")
    return parser.parse_args()


def load_cached_frame(cache_path: Path, scores: pd.DataFrame) -> pd.DataFrame:
    cached = pd.read_csv(cache_path)
    frame = cached.merge(
        scores[
            [
                "source_row_id",
                "Full_ID_Name",
                "Cohort",
                "ID",
                "Task",
                "Dyad",
                "sibnumber",
                "Transcription File",
                "RIFL_Total",
            ]
        ],
        on="source_row_id",
        how="inner",
        suffixes=("", "_score"),
    )
    for col in ["Full_ID_Name", "Cohort", "ID", "Task", "Dyad", "sibnumber", "Transcription File", "RIFL_Total"]:
        score_col = f"{col}_score"
        if score_col in frame.columns:
            if col in frame.columns:
                frame[col] = frame[score_col].combine_first(frame[col])
            else:
                frame[col] = frame[score_col]
            frame = frame.drop(columns=[score_col])
    frame["ID"] = frame["ID"].map(_normalize_id_text)
    frame["canonical_sequence"] = frame["canonical_sequence"].fillna("").astype(str)
    frame = frame[frame["family_id_norm"].astype(str).str.len() > 0].copy()
    frame = frame.reset_index(drop=True)
    return frame


def make_regime_name(ccm_mode: str, kfp_mode: str) -> str:
    return f"ccm_{ccm_mode}__kfp_{kfp_mode}"


def apply_overrides(
    base_frame: pd.DataFrame,
    override_frame: pd.DataFrame | None,
    cohort_name: str,
) -> pd.DataFrame:
    if override_frame is None:
        return base_frame
    out = base_frame.copy()
    override_lookup = override_frame.set_index("source_row_id")[OVERRIDE_COLS]
    mask = (
        out["Task"].astype(str).str.upper().eq("BLOCK")
        & out["Cohort"].astype(str).str.upper().eq(cohort_name.upper())
        & out["source_row_id"].isin(override_lookup.index)
    )
    row_ids = out.loc[mask, "source_row_id"]
    for col in OVERRIDE_COLS:
        out.loc[mask, col] = row_ids.map(override_lookup[col])
    return out


def build_regimes(
    original_frame: pd.DataFrame,
    block_v1_frame: pd.DataFrame,
    block_v2_frame: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    ccm_options = {
        "orig": None,
        "v1": block_v1_frame[block_v1_frame["Cohort"].astype(str).str.upper() == "CCM"].copy(),
        "v2": block_v2_frame[block_v2_frame["Cohort"].astype(str).str.upper() == "CCM"].copy(),
    }
    kfp_options = {
        "orig": None,
        "v1": block_v1_frame[block_v1_frame["Cohort"].astype(str).str.upper() == "KFP"].copy(),
        "v2": block_v2_frame[block_v2_frame["Cohort"].astype(str).str.upper() == "KFP"].copy(),
    }

    regimes: dict[str, pd.DataFrame] = {}
    for ccm_mode, ccm_override in ccm_options.items():
        for kfp_mode, kfp_override in kfp_options.items():
            name = make_regime_name(ccm_mode, kfp_mode)
            frame = apply_overrides(original_frame, ccm_override, cohort_name="CCM")
            frame = apply_overrides(frame, kfp_override, cohort_name="KFP")
            frame = frame.reset_index(drop=True)
            frame["embedding_text"] = frame["canonical_sequence"].map(clean_for_embedding)
            frame["cohort_is_kfp"] = (
                frame["Cohort"].astype(str).str.upper().eq("KFP").astype(float)
            )
            regimes[name] = frame
    return regimes


def build_proxy_df(frame: pd.DataFrame) -> pd.DataFrame:
    rows = [build_item_proxy_features(text) for text in frame["canonical_sequence"].tolist()]
    return pd.DataFrame(rows)


def build_screen_feature_sets(frame: pd.DataFrame, proxy_df: pd.DataFrame) -> dict[str, np.ndarray]:
    numeric_meta = frame[NUMERIC_FEATURES + ["cohort_is_kfp"]].to_numpy(dtype=np.float32)
    proxy_mat = proxy_df.to_numpy(dtype=np.float32)
    dynamics_mat = build_dynamics_features(frame["canonical_sequence"].tolist()).to_numpy(dtype=np.float32)
    return {
        "numeric_meta": numeric_meta,
        "numeric_proxy_meta": np.hstack([numeric_meta, proxy_mat]),
        "numeric_proxy_dynamics_meta": np.hstack([numeric_meta, proxy_mat, dynamics_mat]),
    }


def evaluate_feature_sets(
    *,
    frame: pd.DataFrame,
    feature_sets: dict[str, np.ndarray],
    feature_type: str,
    outer_splits: int,
    inner_splits: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    summary_rows: list[dict[str, Any]] = []
    fold_outputs: dict[str, pd.DataFrame] = {}

    for feature_name, matrix in feature_sets.items():
        fold_df, summary = nested_group_cv_linear(
            frame=frame.reset_index(drop=True),
            X=matrix.astype(np.float32),
            feature_set_name=feature_name,
            feature_type=feature_type,
            outer_splits=outer_splits,
            inner_splits=inner_splits,
            n_jobs=n_jobs,
        )
        fold_outputs[feature_name] = fold_df
        summary_rows.append(
            {
                "feature_set": feature_name,
                "feature_type": feature_type,
                "dominant_model": str(summary["model"]),
                "val_mae_mean": float(summary["outer_MAE_mean"]),
                "val_mae_std": float(summary["outer_MAE_std"]),
                "val_rmse_mean": float(summary["outer_RMSE_mean"]),
                "val_r2_mean": float(summary["outer_R2_mean"]),
                "overfit_gap_mae_mean": float(summary["overfit_gap_MAE"]),
                "selected_model_counts": str(summary["selected_model_counts"]),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("val_mae_mean").reset_index(drop=True)
    return summary_df, fold_outputs


def pick_top_regimes(screen_df: pd.DataFrame, top_n: int) -> list[str]:
    best_by_regime = (
        screen_df.sort_values("val_mae_mean")
        .groupby("regime", sort=False)
        .head(1)
        .sort_values("val_mae_mean")
        .reset_index(drop=True)
    )
    return best_by_regime["regime"].head(top_n).tolist()


def build_deep_feature_sets(
    frame: pd.DataFrame,
    sbert: np.ndarray | None,
    distil: np.ndarray,
    longformer: np.ndarray,
) -> dict[str, np.ndarray]:
    numeric_meta = frame[NUMERIC_FEATURES + ["cohort_is_kfp"]].to_numpy(dtype=np.float32)
    proxy_mat = build_proxy_df(frame).to_numpy(dtype=np.float32)
    dynamics_mat = build_dynamics_features(frame["canonical_sequence"].tolist()).to_numpy(dtype=np.float32)
    liwc_mat = build_liwc_proxy_features(frame["embedding_text"].tolist()).to_numpy(dtype=np.float32)
    numeric_proxy_meta = np.hstack([numeric_meta, proxy_mat])

    feature_sets = {
        "numeric_meta": numeric_meta,
        "numeric_proxy_meta": numeric_proxy_meta,
        "distilbert_frozen": distil,
        "longformer_frozen": longformer,
        "distilbert_plus_numeric_proxy_meta": np.hstack([distil, numeric_proxy_meta]),
        "longformer_plus_numeric_proxy_meta": np.hstack([longformer, numeric_proxy_meta]),
        "distilbert_plus_dynamics_meta": np.hstack([distil, dynamics_mat, numeric_meta]),
        "longformer_plus_dynamics_meta": np.hstack([longformer, dynamics_mat, numeric_meta]),
        "distilbert_plus_liwc_meta": np.hstack([distil, liwc_mat, numeric_meta]),
        "longformer_plus_liwc_meta": np.hstack([longformer, liwc_mat, numeric_meta]),
        "distilbert_plus_longformer_numeric_proxy_meta": np.hstack([distil, longformer, numeric_proxy_meta]),
    }
    return feature_sets


def compute_regime_embeddings(
    *,
    regime_name: str,
    frame: pd.DataFrame,
    cache_dir: Path,
    device: Any,
    args: argparse.Namespace,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    if "source_row_id" in frame.columns:
        ids = frame["source_row_id"].astype(str).tolist()
    else:
        ids = frame["family_id_norm"].astype(str).map(lambda x: f"family::{x}").tolist()
    texts = frame["embedding_text"].astype(str).tolist()
    regime_cache_dir = cache_dir / regime_name
    regime_cache_dir.mkdir(parents=True, exist_ok=True)

    sbert = None
    distil = build_transformer_embeddings(
        ids=ids,
        texts=texts,
        cache_dir=regime_cache_dir,
        model_name=DISTIL_MODEL_NAME,
        device=device,
        window_size=args.distil_window,
        stride=args.distil_stride,
        window_batch_size=args.distil_window_batch_size,
        force_recompute=args.force_recompute_embeddings,
        label=f"DistilBERT:{regime_name}",
    )
    longformer = build_transformer_embeddings(
        ids=ids,
        texts=texts,
        cache_dir=regime_cache_dir,
        model_name=LONGFORMER_MODEL_NAME,
        device=device,
        window_size=args.longformer_window,
        stride=args.longformer_stride,
        window_batch_size=args.longformer_window_batch_size,
        force_recompute=args.force_recompute_embeddings,
        label=f"Longformer:{regime_name}",
    )
    return sbert, distil, longformer


def build_family_frame(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work["Task"] = work["Task"].astype(str).str.upper()
    rows: list[dict[str, Any]] = []
    for fam_id, group in work.groupby("family_id_norm", sort=True):
        ordered = group.assign(task_order=np.where(group["Task"].eq("BOOK"), 0, 1)).sort_values(
            ["task_order", "Transcription File"]
        )
        row: dict[str, Any] = {
            "family_id_norm": fam_id,
            "RIFL_Total": float(group["RIFL_Total"].mean()),
            "canonical_sequence": " ".join(ordered["canonical_sequence"].astype(str).tolist()),
            "cohort_is_kfp": float(group["Cohort"].astype(str).str.upper().eq("KFP").max()),
            "family_transcript_count": float(len(group)),
            "family_book_count": float(group["Task"].eq("BOOK").sum()),
            "family_block_count": float(group["Task"].eq("BLOCK").sum()),
        }
        for col in NUMERIC_FEATURES:
            row[f"{col}_mean"] = float(group[col].mean())
        rows.append(row)
    family = pd.DataFrame(rows).reset_index(drop=True)
    family["embedding_text"] = family["canonical_sequence"].map(clean_for_embedding)
    return family


def build_family_feature_sets(
    frame: pd.DataFrame,
    sbert: np.ndarray | None,
    longformer: np.ndarray,
) -> dict[str, np.ndarray]:
    numeric_cols = [f"{col}_mean" for col in NUMERIC_FEATURES] + [
        "cohort_is_kfp",
        "family_transcript_count",
        "family_book_count",
        "family_block_count",
    ]
    numeric_meta = frame[numeric_cols].to_numpy(dtype=np.float32)
    proxy_mat = pd.DataFrame(
        [build_item_proxy_features(text) for text in frame["canonical_sequence"].tolist()]
    ).to_numpy(dtype=np.float32)
    numeric_proxy_meta = np.hstack([numeric_meta, proxy_mat])
    feature_sets = {
        "family_numeric_meta": numeric_meta,
        "family_numeric_proxy_meta": numeric_proxy_meta,
        "family_longformer_frozen": longformer,
        "family_longformer_plus_numeric_proxy_meta": np.hstack([longformer, numeric_proxy_meta]),
    }
    return feature_sets


def save_fold_outputs(fold_outputs: dict[str, pd.DataFrame], out_dir: Path, prefix: str) -> None:
    for feature_name, fold_df in fold_outputs.items():
        fold_df.to_csv(out_dir / f"{prefix}_{feature_name}_folds.csv", index=False)


def main() -> None:
    args = parse_args()
    set_global_determinism(SEED)

    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    print("====================================================================")
    print("CCM+KFP EXHAUSTIVE BEST-SEARCH (BOOK + BLOCK)")
    print("====================================================================")
    print(f"Device: {device}")
    print(f"Seed: {SEED}")
    print()

    scores = load_combined_scores(args)
    original_frame = load_cached_frame(Path(args.original_features_cache), scores)
    block_v1_frame = load_cached_frame(Path(args.block_v1_features_cache), scores)
    block_v2_frame = load_cached_frame(Path(args.block_v2_features_cache), scores)

    regimes = build_regimes(
        original_frame=original_frame,
        block_v1_frame=block_v1_frame,
        block_v2_frame=block_v2_frame,
    )

    screening_rows: list[pd.DataFrame] = []
    screening_best_rows: list[dict[str, Any]] = []

    print("[1/3] Screening transcript-source regimes with numeric/proxy candidates")
    for regime_name, frame in regimes.items():
        proxy_df = build_proxy_df(frame)
        screen_sets = build_screen_feature_sets(frame, proxy_df)
        summary_df, fold_outputs = evaluate_feature_sets(
            frame=frame,
            feature_sets=screen_sets,
            feature_type="screen",
            outer_splits=args.outer_splits,
            inner_splits=args.inner_splits,
            n_jobs=args.n_jobs,
        )
        summary_df.insert(0, "regime", regime_name)
        summary_df.to_csv(output_dir / f"{regime_name}_screen_summary.csv", index=False)
        save_fold_outputs(fold_outputs, output_dir, prefix=f"{regime_name}_screen")
        screening_rows.append(summary_df)
        best = summary_df.iloc[0].to_dict()
        screening_best_rows.append(best)
        print(
            f"  - {regime_name}: best={best['feature_set']} | "
            f"MAE={float(best['val_mae_mean']):.4f} | RMSE={float(best['val_rmse_mean']):.4f} | "
            f"R2={float(best['val_r2_mean']):.4f}"
        )

    screening_df = pd.concat(screening_rows, ignore_index=True).sort_values(
        ["val_mae_mean", "val_rmse_mean"]
    ).reset_index(drop=True)
    screening_df.to_csv(output_dir / "regime_screening.csv", index=False)
    top_regimes = pick_top_regimes(screening_df, top_n=args.top_regimes)
    print()
    print("Top regimes selected for deep search:", ", ".join(top_regimes))
    print()

    print("[2/3] Running embedding and hybrid feature search on top regimes")
    transcript_result_rows: list[pd.DataFrame] = []
    best_transcript_rows: list[dict[str, Any]] = []
    best_regime_name = top_regimes[0]
    best_regime_frame = regimes[best_regime_name]

    for regime_name in top_regimes:
        frame = regimes[regime_name]
        print(f"  - embeddings for {regime_name}")
        sbert, distil, longformer = compute_regime_embeddings(
            regime_name=regime_name,
            frame=frame,
            cache_dir=cache_dir,
            device=device,
            args=args,
        )
        feature_sets = build_deep_feature_sets(frame, sbert=sbert, distil=distil, longformer=longformer)
        feature_sets = {name: feature_sets[name] for name in DEEP_FEATURE_SETS if name in feature_sets}
        summary_df, fold_outputs = evaluate_feature_sets(
            frame=frame,
            feature_sets=feature_sets,
            feature_type="transcript",
            outer_splits=args.outer_splits,
            inner_splits=args.inner_splits,
            n_jobs=args.n_jobs,
        )
        summary_df.insert(0, "regime", regime_name)
        summary_df.to_csv(output_dir / f"{regime_name}_transcript_summary.csv", index=False)
        save_fold_outputs(fold_outputs, output_dir, prefix=f"{regime_name}_transcript")
        transcript_result_rows.append(summary_df)
        best = summary_df.iloc[0].to_dict()
        best_transcript_rows.append(best)
        print(
            f"    best={best['feature_set']} | MAE={float(best['val_mae_mean']):.4f} | "
            f"RMSE={float(best['val_rmse_mean']):.4f} | R2={float(best['val_r2_mean']):.4f}"
        )
        if float(best["val_mae_mean"]) < float(min(r["val_mae_mean"] for r in best_transcript_rows)):
            best_regime_name = regime_name
            best_regime_frame = frame

    transcript_results_df = pd.concat(transcript_result_rows, ignore_index=True).sort_values(
        ["val_mae_mean", "val_rmse_mean"]
    ).reset_index(drop=True)
    transcript_results_df.to_csv(output_dir / "transcript_results.csv", index=False)

    best_transcript = transcript_results_df.iloc[0].to_dict()
    best_regime_name = str(best_transcript["regime"])
    best_regime_frame = regimes[best_regime_name]
    print()
    print(
        f"Best transcript-level candidate: regime={best_regime_name} | "
        f"feature_set={best_transcript['feature_set']} | MAE={float(best_transcript['val_mae_mean']):.4f}"
    )
    print()

    print("[3/3] Testing family-level aggregation on the best transcript regime")
    family_frame = build_family_frame(best_regime_frame)
    family_sbert, _, family_longformer = compute_regime_embeddings(
        regime_name=f"{best_regime_name}__family",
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
    family_feature_sets = {
        name: family_feature_sets[name] for name in FAMILY_FEATURE_SETS if name in family_feature_sets
    }
    family_summary_df, family_fold_outputs = evaluate_feature_sets(
        frame=family_frame,
        feature_sets=family_feature_sets,
        feature_type="family",
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
        n_jobs=args.n_jobs,
    )
    family_summary_df.insert(0, "regime", best_regime_name)
    family_summary_df.to_csv(output_dir / "family_results.csv", index=False)
    family_frame.to_csv(output_dir / "family_dataset.csv", index=False)
    save_fold_outputs(family_fold_outputs, output_dir, prefix="family")

    best_family = family_summary_df.iloc[0].to_dict()
    best_overall = best_family if float(best_family["val_mae_mean"]) < float(best_transcript["val_mae_mean"]) else best_transcript

    metadata = {
        "device": str(device),
        "rows_transcript_level": int(len(original_frame)),
        "families_transcript_level": int(original_frame["family_id_norm"].nunique()),
        "screen_feature_sets": list(SCREEN_FEATURE_SETS),
        "deep_feature_sets": list(DEEP_FEATURE_SETS),
        "family_feature_sets": list(FAMILY_FEATURE_SETS),
        "top_regimes": top_regimes,
        "best_transcript": best_transcript,
        "best_family": best_family,
        "best_overall": best_overall,
    }
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)

    print("====================================================================")
    print("BEST SEARCH COMPLETE")
    print("====================================================================")
    print(json.dumps(best_overall, indent=2, sort_keys=True))
    print()
    print(f"Saved screening: {output_dir / 'regime_screening.csv'}")
    print(f"Saved transcript results: {output_dir / 'transcript_results.csv'}")
    print(f"Saved family results: {output_dir / 'family_results.csv'}")
    print(f"Saved metadata: {output_dir / 'run_metadata.json'}")


if __name__ == "__main__":
    main()
