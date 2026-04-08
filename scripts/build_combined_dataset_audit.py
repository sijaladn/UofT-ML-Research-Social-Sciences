#!/usr/bin/env python3
"""Build an audited, dyad-corrected combined CCM+KFP dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from combined_ccm_kfp_dataset import DEFAULT_CCM_DOCX_ROOT
from combined_ccm_kfp_dataset import DEFAULT_COMBINED_SCORES_HEADER_ROW
from combined_ccm_kfp_dataset import DEFAULT_COMBINED_SCORES_PATH
from combined_ccm_kfp_dataset import DEFAULT_COMBINED_SCORES_SHEET
from combined_ccm_kfp_dataset import DEFAULT_KFP_DOCX_ROOT
from combined_ccm_kfp_dataset import PRIMARY_KFP_DYADS
from combined_ccm_kfp_dataset import attach_transcript_resolution
from combined_ccm_kfp_dataset import load_combined_dataset
from combined_ccm_kfp_dataset import load_combined_workbook_frame
from combined_ccm_kfp_dataset import normalize_sibnumber


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-path", default=str(DEFAULT_COMBINED_SCORES_PATH))
    parser.add_argument("--scores-sheet", default=DEFAULT_COMBINED_SCORES_SHEET)
    parser.add_argument("--scores-header-row", type=int, default=DEFAULT_COMBINED_SCORES_HEADER_ROW)
    parser.add_argument("--ccm-docx-root", default=str(DEFAULT_CCM_DOCX_ROOT))
    parser.add_argument("--kfp-docx-root", default=str(DEFAULT_KFP_DOCX_ROOT))
    parser.add_argument(
        "--primary-dyads",
        nargs="*",
        type=int,
        default=list(PRIMARY_KFP_DYADS),
        help="KFP dyads to retain in the final modeling dataset.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/combined_dataset_audit",
        help="Directory for the cleaned dataset and audit tables.",
    )
    return parser.parse_args()


def build_kfp_transcript_lookup(kfp_root: Path) -> dict[str, set[int]]:
    lookup: dict[str, set[int]] = {}
    for family_dir in sorted(kfp_root.iterdir()):
        if not family_dir.is_dir():
            continue
        siblings: set[int] = set()
        for path in family_dir.glob("*_Block.docx"):
            if path.name.endswith("_ts.docx"):
                continue
            stem = path.stem
            if "_S" not in stem:
                continue
            suffix = stem.split("_S", maxsplit=1)[1]
            sibling = normalize_sibnumber(suffix.split("_", maxsplit=1)[0])
            if sibling is not None:
                siblings.add(sibling)
        lookup[family_dir.name] = siblings
    return lookup


def build_kfp_family_audit(raw_audit: pd.DataFrame, final_dataset: pd.DataFrame, kfp_root: Path) -> pd.DataFrame:
    raw_kfp = raw_audit[raw_audit["Cohort"].eq("KFP")].copy()
    usable_kfp = raw_kfp[raw_kfp["is_usable"]].copy()
    primary_kfp = final_dataset[final_dataset["Cohort"].eq("KFP")].copy()
    transcript_lookup = build_kfp_transcript_lookup(kfp_root)
    family_ids = sorted(
        set(usable_kfp["ID"].dropna().astype(str))
        | set(primary_kfp["ID"].dropna().astype(str))
    )

    rows: list[dict[str, object]] = []
    for family_id in family_ids:
        raw_family = raw_kfp[raw_kfp["ID"].astype(str) == family_id]
        usable_family = usable_kfp[usable_kfp["ID"].astype(str) == family_id]
        primary_family = primary_kfp[primary_kfp["ID"].astype(str) == family_id]
        workbook_siblings = sorted(
            pd.to_numeric(usable_family["sibnumber_norm"], errors="coerce").dropna().astype(int).unique().tolist()
        )
        usable_siblings = sorted(
            pd.to_numeric(usable_family["sibnumber_norm"], errors="coerce").dropna().astype(int).unique().tolist()
        )
        primary_siblings = sorted(
            pd.to_numeric(primary_family["sibnumber"], errors="coerce").dropna().astype(int).unique().tolist()
        )
        transcript_siblings = sorted(transcript_lookup.get(family_id, set()))

        workbook_limited = len(workbook_siblings) < 2
        primary_incomplete = len(primary_siblings) < 2
        transcript_incomplete = len(transcript_siblings) < 2

        if workbook_limited and transcript_incomplete:
            status = "workbook_limited_and_transcript_folder_incomplete"
        elif workbook_limited:
            status = "workbook_limited"
        elif primary_incomplete and transcript_incomplete:
            status = "primary_pair_incomplete_and_transcript_folder_incomplete"
        elif primary_incomplete:
            status = "primary_pair_incomplete"
        else:
            status = "complete_primary_pair"

        rows.append(
            {
                "ID": family_id,
                "workbook_row_count": int(len(raw_family)),
                "usable_row_count": int(len(usable_family)),
                "primary_final_row_count": int(len(primary_family)),
                "workbook_siblings": json.dumps(workbook_siblings),
                "usable_siblings": json.dumps(usable_siblings),
                "primary_final_siblings": json.dumps(primary_siblings),
                "transcript_folder_siblings": json.dumps(transcript_siblings),
                "workbook_has_s1": 1 in workbook_siblings,
                "workbook_has_s2": 2 in workbook_siblings,
                "primary_final_has_s1": 1 in primary_siblings,
                "primary_final_has_s2": 2 in primary_siblings,
                "transcript_folder_has_s1": 1 in transcript_siblings,
                "transcript_folder_has_s2": 2 in transcript_siblings,
                "is_workbook_limited": workbook_limited,
                "is_primary_pair_incomplete": primary_incomplete,
                "is_transcript_folder_incomplete": transcript_incomplete,
                "family_audit_status": status,
            }
        )

    return pd.DataFrame(rows).sort_values("ID").reset_index(drop=True)


def main() -> None:
    args = parse_args()
    primary_dyads = tuple(sorted(set(args.primary_dyads)))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_combined_workbook_frame(
        scores_path=args.scores_path,
        sheet_name=args.scores_sheet,
        header_row=args.scores_header_row,
        primary_kfp_dyads=primary_dyads,
    )
    raw_audit = attach_transcript_resolution(
        raw,
        ccm_docx_root=args.ccm_docx_root,
        kfp_docx_root=args.kfp_docx_root,
    )
    raw_audit["audit_status"] = raw_audit["included_in_final_dataset"].map(
        lambda value: "included_in_final_dataset" if value else "excluded"
    )

    final_dataset = load_combined_dataset(
        scores_path=args.scores_path,
        sheet_name=args.scores_sheet,
        header_row=args.scores_header_row,
        primary_kfp_dyads=primary_dyads,
        ccm_docx_root=args.ccm_docx_root,
        kfp_docx_root=args.kfp_docx_root,
        require_transcripts=False,
        include_audit_columns=True,
    )

    ccm_duplicates = int(final_dataset[final_dataset["Cohort"].eq("CCM")]["final_dataset_key"].duplicated().sum())
    kfp_duplicates = int(final_dataset[final_dataset["Cohort"].eq("KFP")]["final_dataset_key"].duplicated().sum())
    missing_final_transcripts = int((~final_dataset["transcript_exists"]).sum())

    family_audit = build_kfp_family_audit(raw_audit, final_dataset, Path(args.kfp_docx_root))

    audit_csv = output_dir / "combined_workbook_audit.csv"
    final_csv = output_dir / "final_combined_dataset.csv"
    family_csv = output_dir / "kfp_family_audit.csv"
    summary_json = output_dir / "combined_dataset_audit_summary.json"

    audit_cols = [
        "raw_workbook_row_id",
        "source_row_id",
        "Full_ID_Name",
        "Cohort",
        "ID",
        "Task",
        "Dyad",
        "sibnumber",
        "Availability",
        "Reason",
        "Transcription File",
        "simple_key",
        "stable_row_key",
        "final_dataset_key",
        "is_usable",
        "is_primary_kfp_dyad",
        "included_in_final_dataset",
        "exclusion_reason",
        "transcript_exists",
        "transcript_resolution_reason",
        "docx_path",
        "audit_status",
    ]
    raw_audit.loc[:, [column for column in audit_cols if column in raw_audit.columns]].to_csv(audit_csv, index=False)
    final_dataset.to_csv(final_csv, index=False)
    family_audit.to_csv(family_csv, index=False)

    summary = {
        "raw_workbook_rows": int(len(raw)),
        "raw_usable_rows": int(raw["is_usable"].sum()),
        "final_cleaned_rows": int(len(final_dataset)),
        "final_cohort_counts": {
            key: int(value) for key, value in final_dataset["Cohort"].value_counts().sort_index().items()
        },
        "final_kfp_dyad_counts": {
            str(int(key)): int(value)
            for key, value in final_dataset[final_dataset["Cohort"].eq("KFP")]["Dyad"].value_counts().sort_index().items()
        },
        "final_missing_transcripts": missing_final_transcripts,
        "duplicate_final_ccm_keys": ccm_duplicates,
        "duplicate_final_kfp_keys": kfp_duplicates,
        "kfp_workbook_limited_families": int(family_audit["is_workbook_limited"].sum()),
        "kfp_primary_incomplete_families": int(family_audit["is_primary_pair_incomplete"].sum()),
        "kfp_transcript_folder_incomplete_families": int(family_audit["is_transcript_folder_incomplete"].sum()),
        "kfp_transcript_folder_exception_ids": family_audit.loc[
            family_audit["is_transcript_folder_incomplete"], "ID"
        ].astype(str).tolist(),
        "kfp_family_status_counts": {
            key: int(value)
            for key, value in family_audit["family_audit_status"].value_counts().sort_index().items()
        },
        "primary_dyads": list(primary_dyads),
    }
    with summary_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)

    if ccm_duplicates or kfp_duplicates:
        raise ValueError(
            f"Final dataset key collisions detected: CCM={ccm_duplicates}, KFP={kfp_duplicates}"
        )
    if missing_final_transcripts:
        raise FileNotFoundError(f"Missing transcripts for {missing_final_transcripts} final dataset rows.")

    print("====================================================================")
    print("COMBINED DATASET AUDIT")
    print("====================================================================")
    print(f"Raw workbook rows: {summary['raw_workbook_rows']}")
    print(f"Raw usable rows: {summary['raw_usable_rows']}")
    print(f"Final cleaned rows: {summary['final_cleaned_rows']}")
    print(f"Final cohort counts: {summary['final_cohort_counts']}")
    print(f"Final KFP dyads: {summary['final_kfp_dyad_counts']}")
    print(f"Workbook-limited KFP families: {summary['kfp_workbook_limited_families']}")
    print(f"Transcript-folder exceptions: {summary['kfp_transcript_folder_exception_ids']}")
    print()
    print(f"Saved row audit: {audit_csv}")
    print(f"Saved final dataset: {final_csv}")
    print(f"Saved family audit: {family_csv}")
    print(f"Saved summary: {summary_json}")


if __name__ == "__main__":
    main()
