#!/usr/bin/env python3
"""Build the supervisor review table with prior QC and recalculated word counts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from supervisor_split_utils import DEFAULT_COMBINED_SCORES_HEADER_ROW
from supervisor_split_utils import DEFAULT_COMBINED_SCORES_PATH
from supervisor_split_utils import DEFAULT_COMBINED_SCORES_SHEET
from supervisor_split_utils import DEFAULT_SUPERVISOR_SPLIT_CSV
from supervisor_split_utils import LOW_WORD_THRESHOLD
from supervisor_split_utils import load_previous_quality_lookup
from supervisor_split_utils import load_supervisor_split_frame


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
        help="Path to the combined CCM+KFP workbook with prior QC labels.",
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
        "--output-dir",
        default="outputs/supervisor_split_benchmark",
        help="Directory for the review table outputs.",
    )
    return parser.parse_args()


def compute_qc_alignment(row: pd.Series) -> str:
    previous_is_normal = bool(row["previous_is_normal"])
    new_is_normal = not bool(row["new_low_word_lt100"])
    if previous_is_normal and new_is_normal:
        return "agree_normal"
    if (not previous_is_normal) and (not new_is_normal):
        return "agree_flagged"
    if (not previous_is_normal) and new_is_normal:
        return "old_flag_only"
    return "new_flag_only"


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    supervisor = load_supervisor_split_frame(args.supervisor_split_csv)
    previous_qc = load_previous_quality_lookup(
        scores_path=args.scores_path,
        sheet_name=args.scores_sheet,
        header_row=args.scores_header_row,
    )

    review = supervisor.merge(previous_qc, on="simple_key", how="left", validate="one_to_one")
    if len(review) != len(supervisor):
        raise ValueError(
            f"Review table row count changed after QC merge: {len(review)} vs {len(supervisor)}"
        )
    if review["previous_availability"].isna().any():
        missing = review.loc[review["previous_availability"].isna(), "simple_key"].tolist()
        preview = ", ".join(missing[:10])
        raise ValueError(f"Missing prior QC for {len(missing)} rows. Examples: {preview}")

    review["new_is_normal_by_word_count"] = ~review["new_low_word_lt100"]
    review["qc_alignment"] = review.apply(compute_qc_alignment, axis=1)
    review["word_count_delta"] = review["new_word_count"] - pd.to_numeric(
        review["previous_word_count"],
        errors="coerce",
    )

    ordered = review[
        [
            "supervisor_row_id",
            "index",
            "Cohort",
            "task",
            "split",
            "group_id",
            "ccm_id",
            "kfp_famid",
            "kfp_sibnumber",
            "simple_key",
            "transcript_file_name",
            "transcript_path",
            "provided_embedding_file_name",
            "RIFL_avg",
            "new_word_count",
            "new_low_word_lt100",
            "new_is_normal_by_word_count",
            "previous_availability",
            "previous_is_normal",
            "previous_reason",
            "previous_word_count",
            "word_count_delta",
            "qc_alignment",
        ]
    ].copy()

    csv_path = output_dir / "supervisor_review_table.csv"
    xlsx_path = output_dir / "supervisor_review_table.xlsx"
    metadata_path = output_dir / "supervisor_review_table_metadata.json"

    ordered.to_csv(csv_path, index=False)
    ordered.to_excel(xlsx_path, index=False)

    metadata = {
        "rows": int(len(ordered)),
        "split_counts": {key: int(value) for key, value in ordered["split"].value_counts().sort_index().items()},
        "cohort_counts": {
            key: int(value) for key, value in ordered["Cohort"].value_counts().sort_index().items()
        },
        "previous_availability_counts": {
            key: int(value)
            for key, value in ordered["previous_availability"].value_counts(dropna=False).sort_index().items()
        },
        "qc_alignment_counts": {
            key: int(value)
            for key, value in ordered["qc_alignment"].value_counts(dropna=False).sort_index().items()
        },
        "low_word_threshold": LOW_WORD_THRESHOLD,
        "low_word_count_rows": int(ordered["new_low_word_lt100"].sum()),
    }
    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)

    print("====================================================================")
    print("SUPERVISOR REVIEW TABLE")
    print("====================================================================")
    print(f"Rows: {metadata['rows']}")
    print(f"Splits: {metadata['split_counts']}")
    print(f"Cohorts: {metadata['cohort_counts']}")
    print(f"Previous availability: {metadata['previous_availability_counts']}")
    print(f"QC alignment: {metadata['qc_alignment_counts']}")
    print(f"Low-word threshold: < {LOW_WORD_THRESHOLD}")
    print(f"Low-word rows from new transcripts: {metadata['low_word_count_rows']}")
    print()
    print(f"Saved CSV: {csv_path}")
    print(f"Saved Excel: {xlsx_path}")
    print(f"Saved metadata: {metadata_path}")


if __name__ == "__main__":
    main()
