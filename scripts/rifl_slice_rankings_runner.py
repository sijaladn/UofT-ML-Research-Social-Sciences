#!/usr/bin/env python3
"""Run ranked slice-level comparisons for numeric, DistilBERT, and Longformer baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel
from transformers import AutoTokenizer

from frozen_encoder_linear_baselines import choose_device
from frozen_encoder_linear_baselines import clean_for_embedding
from frozen_encoder_linear_baselines import distil_window_embeddings
from frozen_encoder_linear_baselines import load_embedding_cache
from frozen_encoder_linear_baselines import model_cache_path
from frozen_encoder_linear_baselines import nested_group_cv_linear
from frozen_encoder_linear_baselines import save_embedding_cache
from frozen_encoder_linear_baselines import set_global_determinism
from frozen_encoder_linear_baselines import text_sha1
from rifl_combined_top2_runner import load_or_build_features
from rifl_combined_top2_runner import nested_group_cv_evaluate

SEED = 42
DISTIL_MODEL_NAME = "distilbert-base-uncased"
LONGFORMER_MODEL_NAME = "allenai/longformer-base-4096"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores-path",
        default="data/score_sheets/CCM_KFP_Combined_Dataset.xlsx",
    )
    parser.add_argument(
        "--scores-sheet",
        default="CCM+KFP DATASET",
    )
    parser.add_argument("--scores-header-row", type=int, default=1)
    parser.add_argument("--ccm-docx-root", default="data/CCM_transcripts/root_docx")
    parser.add_argument("--kfp-docx-root", default="data/kfp_transcripts/oise_time4_transcripts")
    parser.add_argument(
        "--features-cache",
        default="outputs/slice_rankings/transcript_features.csv",
    )
    parser.add_argument("--output-dir", default="outputs/slice_rankings")
    parser.add_argument("--cache-dir", default="outputs/slice_rankings/cache")
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=4)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--distil-window", type=int, default=510)
    parser.add_argument("--distil-stride", type=int, default=128)
    parser.add_argument("--distil-window-batch-size", type=int, default=16)
    parser.add_argument("--longformer-window", type=int, default=4094)
    parser.add_argument("--longformer-stride", type=int, default=512)
    parser.add_argument("--longformer-window-batch-size", type=int, default=4)
    parser.add_argument(
        "--slices",
        nargs="*",
        default=None,
        help="Optional subset of slice names to run.",
    )
    parser.add_argument("--force-recompute-embeddings", action="store_true")
    return parser.parse_args()


def build_transformer_embeddings(
    *,
    ids: list[str],
    texts: list[str],
    cache_dir: Path,
    model_name: str,
    device: torch.device,
    window_size: int,
    stride: int,
    window_batch_size: int,
    force_recompute: bool,
    label: str,
) -> np.ndarray:
    cache_path = model_cache_path(cache_dir, model_name)
    cache = {} if force_recompute else load_embedding_cache(cache_path)
    needed: list[tuple[str, str, str]] = []

    for tid, text in zip(ids, texts):
        sha1 = text_sha1(text)
        entry = cache.get(tid)
        if not entry or entry.get("sha1") != sha1:
            needed.append((tid, text, sha1))

    if needed:
        print(f"[{label}] Computing {len(needed)} uncached transcript embeddings...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModel.from_pretrained(model_name, local_files_only=True)
        model.to(device)
        model.eval()
        for idx, (tid, text, sha1) in enumerate(needed, start=1):
            vec = distil_window_embeddings(
                model=model,
                tokenizer=tokenizer,
                text=text,
                device=device,
                window_size=window_size,
                stride=stride,
                window_batch_size=window_batch_size,
            )
            cache[tid] = {"sha1": sha1, "vector": vec}
            if idx % 10 == 0 or idx == len(needed):
                print(f"[{label}] {idx}/{len(needed)} complete")
        save_embedding_cache(cache_path, cache)
        print(f"[{label}] Cache saved: {cache_path}")
    else:
        print(f"[{label}] All embeddings loaded from cache.")

    return np.vstack([np.asarray(cache[tid]["vector"], dtype=np.float32) for tid in ids])


def make_slice_masks(frame: pd.DataFrame) -> dict[str, pd.Series]:
    cohort = frame["Cohort"].astype(str).str.upper()
    task = frame["Task"].astype(str).str.upper()
    is_ccm = cohort == "CCM"
    is_kfp = cohort == "KFP"
    is_book = task == "BOOK"
    is_block = task == "BLOCK"

    return {
        "ccm_book_only": is_ccm & is_book,
        "ccm_block_only": is_ccm & is_block,
        "ccm_book_and_block": is_ccm,
        "ccm_kfp": is_ccm | is_kfp,
        "ccm_kfp_block_only": (is_ccm & is_block) | is_kfp,
    }


def numeric_summary_rows(summary_df: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    head_map = {
        "elasticnet_num": "ElasticNet",
        "ridge_num": "Ridge",
    }
    for row in summary_df.itertuples(index=False):
        rows.append(
            {
                "candidate": row.model,
                "dominant_head": head_map.get(row.model, row.model),
                "feature_type": "numeric",
                "val_mae_mean": float(row.val_mae_mean),
                "val_mae_std": float(row.val_mae_std),
                "val_rmse_mean": float(row.val_rmse_mean),
                "val_r2_mean": float(row.val_r2_mean),
                "train_mae_mean": float(row.train_mae_mean),
                "overfit_gap_mae_mean": float(row.overfit_gap_mae_mean),
                "selected_model_counts": "",
            }
        )
    return rows


def embedding_summary_row(
    *,
    candidate: str,
    dominant_head: str,
    selected_model_counts: str,
    fold_df: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "candidate": candidate,
        "dominant_head": dominant_head,
        "feature_type": "embedding",
        "val_mae_mean": float(fold_df["val_mae"].mean()),
        "val_mae_std": float(fold_df["val_mae"].std(ddof=1)),
        "val_rmse_mean": float(fold_df["val_rmse"].mean()),
        "val_r2_mean": float(fold_df["val_r2"].mean()),
        "train_mae_mean": float(fold_df["train_mae"].mean()),
        "overfit_gap_mae_mean": float((fold_df["val_mae"] - fold_df["train_mae"]).mean()),
        "selected_model_counts": selected_model_counts,
    }


def run_slice(
    *,
    slice_name: str,
    frame: pd.DataFrame,
    distil_embeddings: np.ndarray,
    longformer_embeddings: np.ndarray,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    subset = frame.copy().reset_index(drop=True)
    print(f"  - running numeric top-2 for {slice_name}")
    numeric_fold_df, numeric_summary_df = nested_group_cv_evaluate(
        frame=subset,
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
    )

    print(f"  - running distilbert_frozen for {slice_name}")
    distil_fold_df, distil_summary = nested_group_cv_linear(
        frame=subset,
        X=distil_embeddings.astype(np.float32),
        feature_set_name="distilbert_frozen",
        feature_type="embedding",
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
        n_jobs=args.n_jobs,
    )
    print(f"  - running longformer_frozen for {slice_name}")
    longformer_fold_df, longformer_summary = nested_group_cv_linear(
        frame=subset,
        X=longformer_embeddings.astype(np.float32),
        feature_set_name="longformer_frozen",
        feature_type="embedding",
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
        n_jobs=args.n_jobs,
    )

    rows = numeric_summary_rows(numeric_summary_df)
    rows.append(
        embedding_summary_row(
            candidate="distilbert_frozen",
            dominant_head=str(distil_summary["model"]),
            selected_model_counts=str(distil_summary["selected_model_counts"]),
            fold_df=distil_fold_df,
        )
    )
    rows.append(
        embedding_summary_row(
            candidate="longformer_frozen",
            dominant_head=str(longformer_summary["model"]),
            selected_model_counts=str(longformer_summary["selected_model_counts"]),
            fold_df=longformer_fold_df,
        )
    )

    leaderboard = pd.DataFrame(rows).sort_values("val_mae_mean").reset_index(drop=True)
    leaderboard.insert(0, "rank", np.arange(1, len(leaderboard) + 1))
    leaderboard.insert(0, "slice", slice_name)

    fold_outputs = {
        "numeric": numeric_fold_df,
        "distilbert": distil_fold_df,
        "longformer": longformer_fold_df,
    }
    return leaderboard, fold_outputs


def main() -> None:
    args = parse_args()
    set_global_determinism(SEED)

    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    print("====================================================================")
    print("SLICE-LEVEL RANKINGS: NUMERIC + DISTILBERT + LONGFORMER")
    print("====================================================================")
    print(f"Device: {device}")
    print(f"Seed: {SEED}")
    print()

    frame = load_or_build_features(args).reset_index(drop=True)
    frame["embedding_text"] = frame["canonical_sequence"].fillna("").astype(str).map(clean_for_embedding)

    ids = frame["transcription_key_norm"].astype(str).tolist()
    texts = frame["embedding_text"].astype(str).tolist()

    print(f"Full standardized frame: {len(frame)} rows | {frame['family_id_norm'].nunique()} families")
    print(f"Cohorts: {frame['Cohort'].astype(str).str.upper().value_counts().to_dict()}")
    print(f"Tasks: {frame['Task'].astype(str).str.upper().value_counts().to_dict()}")
    print()

    distil_embeddings = build_transformer_embeddings(
        ids=ids,
        texts=texts,
        cache_dir=cache_dir,
        model_name=DISTIL_MODEL_NAME,
        device=device,
        window_size=args.distil_window,
        stride=args.distil_stride,
        window_batch_size=args.distil_window_batch_size,
        force_recompute=args.force_recompute_embeddings,
        label="DistilBERT",
    )
    print(f"[DistilBERT] Matrix shape: {distil_embeddings.shape}")

    longformer_embeddings = build_transformer_embeddings(
        ids=ids,
        texts=texts,
        cache_dir=cache_dir,
        model_name=LONGFORMER_MODEL_NAME,
        device=device,
        window_size=args.longformer_window,
        stride=args.longformer_stride,
        window_batch_size=args.longformer_window_batch_size,
        force_recompute=args.force_recompute_embeddings,
        label="Longformer",
    )
    print(f"[Longformer] Matrix shape: {longformer_embeddings.shape}")
    print()

    slice_masks = make_slice_masks(frame)
    if args.slices:
        requested = set(args.slices)
        unknown = requested.difference(slice_masks)
        if unknown:
            unknown_list = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown slice names requested: {unknown_list}")
        slice_masks = {name: mask for name, mask in slice_masks.items() if name in requested}
    all_leaderboards: list[pd.DataFrame] = []

    for slice_name, mask in slice_masks.items():
        subset = frame.loc[mask].copy()
        subset = subset.reset_index(drop=True)
        subset_indices = frame.index[mask].to_numpy()
        subset_distil = distil_embeddings[subset_indices]
        subset_longformer = longformer_embeddings[subset_indices]

        print(f"[SLICE] {slice_name} | rows={len(subset)} | families={subset['family_id_norm'].nunique()}")
        leaderboard, fold_outputs = run_slice(
            slice_name=slice_name,
            frame=subset,
            distil_embeddings=subset_distil,
            longformer_embeddings=subset_longformer,
            args=args,
        )
        leaderboard.to_csv(output_dir / f"{slice_name}_leaderboard_all.csv", index=False)
        leaderboard.head(2).to_csv(output_dir / f"{slice_name}_leaderboard_top2.csv", index=False)
        fold_outputs["numeric"].to_csv(output_dir / f"{slice_name}_numeric_folds.csv", index=False)
        fold_outputs["distilbert"].to_csv(output_dir / f"{slice_name}_distilbert_folds.csv", index=False)
        fold_outputs["longformer"].to_csv(output_dir / f"{slice_name}_longformer_folds.csv", index=False)
        all_leaderboards.append(leaderboard)
        print(leaderboard.to_string(index=False))
        print()

    combined = pd.concat(all_leaderboards, ignore_index=True)
    combined.to_csv(output_dir / "all_slice_leaderboards.csv", index=False)

    metadata = {
        "rows_evaluated_full_frame": int(len(frame)),
        "unique_families_full_frame": int(frame["family_id_norm"].nunique()),
        "slice_rows": {name: int(mask.sum()) for name, mask in slice_masks.items()},
        "slice_families": {
            name: int(frame.loc[mask, "family_id_norm"].nunique()) for name, mask in slice_masks.items()
        },
        "device": str(device),
    }
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)

    print("Saved combined leaderboard:", output_dir / "all_slice_leaderboards.csv")
    print("Saved metadata:", output_dir / "run_metadata.json")


if __name__ == "__main__":
    main()
