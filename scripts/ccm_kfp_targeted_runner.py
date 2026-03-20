#!/usr/bin/env python3
"""Targeted best-run for combined CCM+KFP book+block using the strongest transcript-source regimes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ccm_kfp_exhaustive_runner import build_deep_feature_sets
from ccm_kfp_exhaustive_runner import build_family_feature_sets
from ccm_kfp_exhaustive_runner import build_family_frame
from ccm_kfp_exhaustive_runner import build_regimes
from ccm_kfp_exhaustive_runner import choose_device
from ccm_kfp_exhaustive_runner import compute_regime_embeddings
from ccm_kfp_exhaustive_runner import evaluate_feature_sets
from ccm_kfp_exhaustive_runner import load_cached_frame
from ccm_kfp_exhaustive_runner import load_combined_scores
from ccm_kfp_exhaustive_runner import save_fold_outputs
from ccm_kfp_exhaustive_runner import set_global_determinism
from ccm_kfp_exhaustive_runner import SEED

TARGET_TRANSCRIPT_FEATURES = (
    "numeric_proxy_meta",
    "distilbert_frozen",
    "longformer_frozen",
    "distilbert_plus_numeric_proxy_meta",
    "longformer_plus_numeric_proxy_meta",
    "longformer_plus_dynamics_meta",
    "longformer_plus_liwc_meta",
    "distilbert_plus_longformer_numeric_proxy_meta",
)
TARGET_FAMILY_FEATURES = (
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
    parser.add_argument("--output-dir", default="outputs/ccm_kfp_targeted_search")
    parser.add_argument("--cache-dir", default="outputs/ccm_kfp_exhaustive_search/cache")
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=4)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--regimes",
        nargs="*",
        default=["ccm_v1__kfp_v1", "ccm_v2__kfp_v1"],
    )
    parser.add_argument("--distil-window", type=int, default=510)
    parser.add_argument("--distil-stride", type=int, default=128)
    parser.add_argument("--distil-window-batch-size", type=int, default=16)
    parser.add_argument("--longformer-window", type=int, default=4094)
    parser.add_argument("--longformer-stride", type=int, default=512)
    parser.add_argument("--longformer-window-batch-size", type=int, default=4)
    parser.add_argument("--force-recompute-embeddings", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_determinism(SEED)

    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    print("====================================================================")
    print("CCM+KFP TARGETED BEST-RUN (BOOK + BLOCK)")
    print("====================================================================")
    print(f"Device: {device}")
    print(f"Seed: {SEED}")
    print(f"Regimes: {', '.join(args.regimes)}")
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

    transcript_rows: list[pd.DataFrame] = []
    for regime_name in args.regimes:
        frame = regimes[regime_name]
        print(f"[TRANSCRIPT] {regime_name}")
        sbert, distil, longformer = compute_regime_embeddings(
            regime_name=regime_name,
            frame=frame,
            cache_dir=cache_dir,
            device=device,
            args=args,
        )
        feature_sets = build_deep_feature_sets(frame, sbert=sbert, distil=distil, longformer=longformer)
        feature_sets = {name: feature_sets[name] for name in TARGET_TRANSCRIPT_FEATURES if name in feature_sets}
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
        transcript_rows.append(summary_df)
        best = summary_df.iloc[0]
        print(
            f"  best={best['feature_set']} | MAE={float(best['val_mae_mean']):.4f} | "
            f"RMSE={float(best['val_rmse_mean']):.4f} | R2={float(best['val_r2_mean']):.4f}"
        )
        print()

    transcript_results = pd.concat(transcript_rows, ignore_index=True).sort_values(
        ["val_mae_mean", "val_rmse_mean"]
    ).reset_index(drop=True)
    transcript_results.to_csv(output_dir / "transcript_results.csv", index=False)
    best_transcript = transcript_results.iloc[0].to_dict()
    best_regime_name = str(best_transcript["regime"])
    best_regime_frame = regimes[best_regime_name]

    print(f"Best transcript regime: {best_regime_name}")
    print(f"Best transcript feature set: {best_transcript['feature_set']}")
    print()

    family_frame = build_family_frame(best_regime_frame)
    _, _, family_longformer = compute_regime_embeddings(
        regime_name=f"{best_regime_name}__family",
        frame=family_frame,
        cache_dir=cache_dir,
        device=device,
        args=args,
    )
    family_feature_sets = build_family_feature_sets(
        family_frame,
        sbert=None,
        longformer=family_longformer,
    )
    family_feature_sets = {
        name: family_feature_sets[name] for name in TARGET_FAMILY_FEATURES if name in family_feature_sets
    }
    family_summary, family_folds = evaluate_feature_sets(
        frame=family_frame,
        feature_sets=family_feature_sets,
        feature_type="family",
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
        n_jobs=args.n_jobs,
    )
    family_summary.insert(0, "regime", best_regime_name)
    family_summary.to_csv(output_dir / "family_results.csv", index=False)
    family_frame.to_csv(output_dir / "family_dataset.csv", index=False)
    save_fold_outputs(family_folds, output_dir, prefix="family")

    best_family = family_summary.iloc[0].to_dict()
    best_overall = best_family if float(best_family["val_mae_mean"]) < float(best_transcript["val_mae_mean"]) else best_transcript

    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "best_transcript": best_transcript,
                "best_family": best_family,
                "best_overall": best_overall,
                "regimes": args.regimes,
                "target_transcript_features": list(TARGET_TRANSCRIPT_FEATURES),
                "target_family_features": list(TARGET_FAMILY_FEATURES),
            },
            fh,
            indent=2,
            sort_keys=True,
        )

    print("====================================================================")
    print("TARGETED SEARCH COMPLETE")
    print("====================================================================")
    print(json.dumps(best_overall, indent=2, sort_keys=True))
    print()
    print(f"Saved transcript results: {output_dir / 'transcript_results.csv'}")
    print(f"Saved family results: {output_dir / 'family_results.csv'}")
    print(f"Saved metadata: {output_dir / 'run_metadata.json'}")


if __name__ == "__main__":
    main()
