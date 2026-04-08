#!/usr/bin/env python3
"""Run the attached-table reproduction benchmark without rerunning the full supervisor grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from frozen_encoder_linear_baselines import set_global_determinism
from supervisor_split_benchmark import build_attached_table_summary
from supervisor_split_benchmark import build_summary_markdown
from supervisor_split_benchmark import DEFAULT_ATTACHED_TABLE_PATH
from supervisor_split_benchmark import FEATURE_SELECTOR_CHOICES
from supervisor_split_benchmark import load_provided_embeddings
from supervisor_split_benchmark import parse_attached_table_markdown
from supervisor_split_benchmark import run_attached_table_benchmark
from supervisor_split_benchmark import SEED
from supervisor_split_utils import DEFAULT_SUPERVISOR_SPLIT_CSV
from supervisor_split_utils import load_supervisor_split_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--supervisor-split-csv",
        default=str(DEFAULT_SUPERVISOR_SPLIT_CSV),
        help="Path to the supervisor-provided split CSV.",
    )
    parser.add_argument(
        "--attached-table-path",
        default=str(DEFAULT_ATTACHED_TABLE_PATH),
        help="Markdown results table to reproduce on the supervisor split.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/supervisor_split_benchmark",
        help="Directory where supervisor benchmark artifacts are stored.",
    )
    parser.add_argument(
        "--target-col",
        default="RIFL_avg",
        help="Continuous supervisor target column.",
    )
    parser.add_argument(
        "--pca-components",
        type=int,
        default=275,
        help="Requested PCA dimension for the table reproduction track.",
    )
    parser.add_argument(
        "--top-k-features",
        type=int,
        default=275,
        help="Top-k feature count for selector-based variants.",
    )
    parser.add_argument(
        "--feature-selectors",
        nargs="*",
        default=list(FEATURE_SELECTOR_CHOICES),
        choices=list(FEATURE_SELECTOR_CHOICES),
        help="Feature selectors used for the top-k variants.",
    )
    return parser.parse_args()


def load_existing_coverage_rows(output_dir: Path) -> list[dict[str, Any]]:
    metadata_path = output_dir / "run_metadata.json"
    if metadata_path.exists():
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        coverage_rows = payload.get("embedding_coverage") or []
        if coverage_rows:
            return coverage_rows
    return []


def main() -> None:
    args = parse_args()
    set_global_determinism(SEED)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    supervisor = load_supervisor_split_frame(args.supervisor_split_csv)
    supervisor["target"] = pd.to_numeric(supervisor[args.target_col], errors="coerce")
    if supervisor["target"].isna().any():
        raise ValueError(f"Missing target values in {args.target_col}.")

    reference_df = parse_attached_table_markdown(args.attached_table_path)
    provided_matrix = load_provided_embeddings(supervisor)
    candidates_df, results_df, comparison_df = run_attached_table_benchmark(
        reference_df=reference_df,
        provided_frame=supervisor,
        provided_matrix=provided_matrix,
        pca_components=args.pca_components,
        top_k_features=args.top_k_features,
        feature_selectors=list(args.feature_selectors),
    )

    reference_path = output_dir / "attached_table_reference.csv"
    candidates_path = output_dir / "attached_table_reproduction_candidates.csv"
    results_path = output_dir / "attached_table_reproduction_results.csv"
    comparison_path = output_dir / "attached_table_model_comparison.csv"
    summary_path = output_dir / "attached_table_reproduction_summary.md"

    reference_df.to_csv(reference_path, index=False)
    candidates_df.to_csv(candidates_path, index=False)
    results_df.to_csv(results_path, index=False)
    comparison_df.to_csv(comparison_path, index=False)
    summary_path.write_text(
        build_attached_table_summary(reference_df=reference_df, comparison_df=comparison_df),
        encoding="utf-8",
    )

    benchmark_results_path = output_dir / "benchmark_results.csv"
    benchmark_summary_path = output_dir / "benchmark_summary.md"
    if benchmark_results_path.exists():
        benchmark_results_df = pd.read_csv(benchmark_results_path)
        coverage_rows = load_existing_coverage_rows(output_dir)
        benchmark_summary_path.write_text(
            build_summary_markdown(
                benchmark_results_df,
                coverage_rows,
                attached_table_comparison_df=comparison_df,
            ),
            encoding="utf-8",
        )

    metadata_path = output_dir / "run_metadata.json"
    metadata: dict[str, Any] = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["attached_table_path"] = str(args.attached_table_path)
    metadata["attached_table_rows"] = int(len(reference_df))
    metadata["attached_table_feature_selectors"] = list(args.feature_selectors)
    metadata["attached_table_pca_components"] = int(args.pca_components)
    metadata["attached_table_top_k_features"] = int(args.top_k_features)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    print("====================================================================")
    print("ATTACHED TABLE REPRODUCTION")
    print("====================================================================")
    print(f"Saved reference: {reference_path}")
    print(f"Saved candidates: {candidates_path}")
    print(f"Saved results: {results_path}")
    print(f"Saved comparison: {comparison_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Updated benchmark summary: {benchmark_summary_path}")
    print(f"Updated metadata: {metadata_path}")


if __name__ == "__main__":
    main()
