#!/usr/bin/env python3
"""Inspect the encrypted supervisor archive and record whether a table attachment exists."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


TABLE_FILE_SUFFIXES = (".csv", ".xlsx", ".xls", ".pdf", ".png", ".jpg", ".jpeg", ".md", ".txt")
NON_TABLE_PREFIXES = (
    "data_260323/032026/train/transcript/",
    "data_260323/032026/train/transcript_emb/",
    "data_260323/032026/val/transcript/",
    "data_260323/032026/val/transcript_emb/",
    "data_260323/032026/test/transcript/",
    "data_260323/032026/test/transcript_emb/",
)
TABLE_NAME_HINTS = ("table", "result", "compare", "benchmark", "model", "summary", "leaderboard")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-path", default="New data/data_260323_v2_Tonly.7z")
    parser.add_argument("--password", required=True)
    parser.add_argument("--output-dir", default="outputs/supervisor_split_benchmark")
    return parser.parse_args()


def classify_entries(names: list[str]) -> tuple[list[str], list[str]]:
    table_like: list[str] = []
    candidate_tables: list[str] = []
    for name in names:
        lower = name.lower()
        if lower.endswith(TABLE_FILE_SUFFIXES):
            table_like.append(name)
            if not lower.startswith(NON_TABLE_PREFIXES):
                if any(hint in Path(lower).name for hint in TABLE_NAME_HINTS) or Path(lower).suffix.lower() in {
                    ".xlsx",
                    ".xls",
                    ".pdf",
                    ".png",
                    ".jpg",
                    ".jpeg",
                }:
                    candidate_tables.append(name)
    return table_like, candidate_tables


def main() -> None:
    args = parse_args()
    try:
        import py7zr
    except ImportError as exc:  # pragma: no cover - environment specific
        raise SystemExit(
            "py7zr is required for archive inspection. Run this script with an environment that has py7zr."
        ) from exc

    archive_path = Path(args.archive_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with py7zr.SevenZipFile(archive_path, mode="r", password=args.password) as archive:
        names = archive.getnames()

    table_like_entries, candidate_tables = classify_entries(names)
    status = "table_found" if candidate_tables else "no_table_found_in_archive"

    manifest = {
        "archive_path": str(archive_path),
        "status": status,
        "archive_entry_count": len(names),
        "table_like_entry_count": len(table_like_entries),
        "candidate_table_count": len(candidate_tables),
        "candidate_table_paths": candidate_tables,
        "all_table_like_entries": table_like_entries,
        "note": (
            "No comparison table was present in the encrypted archive; only the split CSV and transcript files were found."
            if not candidate_tables
            else "Potential table-like files were found in the encrypted archive."
        ),
    }

    manifest_path = output_dir / "archive_table_recovery_manifest.json"
    inventory_path = output_dir / "archive_table_recovery_inventory.txt"
    note_path = output_dir / "archive_table_recovery_note.md"
    comparison_path = output_dir / "attached_table_model_comparison.csv"

    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    inventory_path.write_text("\n".join(names) + "\n", encoding="utf-8")

    note_lines = [
        "# Archive Table Recovery",
        "",
        f"- Archive: `{archive_path}`",
        f"- Status: `{status}`",
        f"- Archive entries: `{len(names)}`",
        f"- Table-like entries: `{len(table_like_entries)}`",
        f"- Candidate table files: `{len(candidate_tables)}`",
        "",
    ]
    if candidate_tables:
        note_lines.append("## Candidate Table Files")
        note_lines.append("")
        note_lines.extend(f"- `{path}`" for path in candidate_tables)
    else:
        note_lines.append(
            "The archive contains the supervisor split CSV plus transcript and embedding files only; "
            "no additional comparison table or benchmark attachment is present."
        )
    note_path.write_text("\n".join(note_lines) + "\n", encoding="utf-8")

    with comparison_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "archive_status",
                "archive_entry_count",
                "table_like_entry_count",
                "candidate_table_count",
                "candidate_table_path",
                "run_status",
                "note",
            ],
        )
        writer.writeheader()
        if candidate_tables:
            for path in candidate_tables:
                writer.writerow(
                    {
                        "archive_status": status,
                        "archive_entry_count": len(names),
                        "table_like_entry_count": len(table_like_entries),
                        "candidate_table_count": len(candidate_tables),
                        "candidate_table_path": path,
                        "run_status": "pending_table_parse",
                        "note": "Potential table-like file found; no parsed model rows yet.",
                    }
                )
        else:
            writer.writerow(
                {
                    "archive_status": status,
                    "archive_entry_count": len(names),
                    "table_like_entry_count": len(table_like_entries),
                    "candidate_table_count": len(candidate_tables),
                    "candidate_table_path": "",
                    "run_status": "blocked_missing_table",
                    "note": manifest["note"],
                }
            )

    print("====================================================================")
    print("SUPERVISOR ARCHIVE RECOVERY")
    print("====================================================================")
    print(f"Archive: {archive_path}")
    print(f"Status: {status}")
    print(f"Archive entries: {len(names)}")
    print(f"Table-like entries: {len(table_like_entries)}")
    print(f"Candidate tables: {len(candidate_tables)}")
    print(f"Saved manifest: {manifest_path}")
    print(f"Saved inventory: {inventory_path}")
    print(f"Saved note: {note_path}")
    print(f"Saved comparison stub: {comparison_path}")


if __name__ == "__main__":
    main()
