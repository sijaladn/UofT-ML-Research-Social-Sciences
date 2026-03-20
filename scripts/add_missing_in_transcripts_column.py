#!/usr/bin/env python3
"""Update transcript-derived columns in Cognitive_Sensitivity_Time4 workbooks."""

from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Iterable

from openpyxl import load_workbook


TRANSCRIPT_FILENAME_RE = re.compile(
    r"^(?P<famid>[^_/]+)_S(?P<sib>[12])_Block(?:_ts)?\.docx$",
    re.IGNORECASE,
)
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
DOCX_XML_NAMESPACE = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def normalize_famid(value: object) -> str | None:
    """Normalize Excel family id values to match transcript folder/file naming."""
    if value is None:
        return None

    if isinstance(value, (int, float)):
        try:
            if float(value).is_integer():
                return str(int(value))
        except (TypeError, ValueError):
            pass

    famid = str(value).strip()
    if not famid:
        return None

    if famid.endswith(".0"):
        maybe_int = famid[:-2]
        if maybe_int.isdigit():
            return maybe_int
    return famid


def normalize_sibnumber(value: object) -> int | None:
    if value is None:
        return None
    try:
        sib = int(float(value))
    except (TypeError, ValueError):
        return None
    return sib if sib in (1, 2) else None


def transcript_file_map(transcripts_root: Path) -> dict[tuple[str, int], Path]:
    """Map (famid, sib) -> transcript file path.

    If both *_Block.docx and *_Block_ts.docx exist, prefer *_Block.docx.
    """
    pairs: dict[tuple[str, int], Path] = {}
    for filepath in transcripts_root.rglob("*.docx"):
        match = TRANSCRIPT_FILENAME_RE.match(filepath.name)
        if not match:
            continue
        key = (match.group("famid"), int(match.group("sib")))
        current = pairs.get(key)
        if current is None:
            pairs[key] = filepath
            continue

        current_is_ts = current.name.lower().endswith("_ts.docx")
        new_is_ts = filepath.name.lower().endswith("_ts.docx")
        if current_is_ts and not new_is_ts:
            pairs[key] = filepath
    return pairs


def docx_word_count(docx_path: Path) -> int:
    with zipfile.ZipFile(docx_path) as zf:
        xml = zf.read("word/document.xml")

    root = ET.fromstring(xml)
    text_parts = []
    for node in root.findall(".//w:t", DOCX_XML_NAMESPACE):
        if node.text:
            text_parts.append(node.text)
    joined_text = " ".join(text_parts)
    return len(WORD_RE.findall(joined_text))


def find_column_index(headers: Iterable[object], target: str) -> int | None:
    target_norm = target.strip().lower()
    for idx, value in enumerate(headers, start=1):
        if value is None:
            continue
        if str(value).strip().lower() == target_norm:
            return idx
    return None


def update_workbook(
    workbook_path: Path,
    sheet_name: str,
    transcript_files: dict[tuple[str, int], Path],
    transcript_word_counts: dict[tuple[str, int], int | None],
) -> tuple[int, int, int]:
    wb = load_workbook(workbook_path)
    if sheet_name not in wb.sheetnames:
        raise ValueError(
            f"Sheet '{sheet_name}' not found in {workbook_path}. "
            f"Available sheets: {wb.sheetnames}"
        )

    ws = wb[sheet_name]
    headers = [ws.cell(row=1, column=col).value for col in range(1, ws.max_column + 1)]

    famid_col = find_column_index(headers, "famid")
    sib_col = find_column_index(headers, "sibnumber")
    if famid_col is None or sib_col is None:
        raise ValueError(
            f"Could not find required columns famid/sibnumber in {workbook_path}::{sheet_name}."
        )

    missing_col = find_column_index(headers, "missing_in_transcripts_folder")
    if missing_col is None:
        missing_col = ws.max_column + 1
        ws.cell(row=1, column=missing_col, value="missing_in_transcripts_folder")

    headers = [ws.cell(row=1, column=col).value for col in range(1, ws.max_column + 1)]
    word_count_col = find_column_index(headers, "word_count")
    if word_count_col is None:
        word_count_col = ws.max_column + 1
        ws.cell(row=1, column=word_count_col, value="word_count")

    missing_count = 0
    with_word_count = 0
    total_rows = 0
    for row_idx in range(2, ws.max_row + 1):
        famid = normalize_famid(ws.cell(row=row_idx, column=famid_col).value)
        sibnumber = normalize_sibnumber(ws.cell(row=row_idx, column=sib_col).value)
        pair = (famid, sibnumber) if famid and sibnumber else None
        is_missing = not (pair and pair in transcript_files)
        ws.cell(row=row_idx, column=missing_col, value=is_missing)

        count_value = transcript_word_counts.get(pair) if pair else None
        ws.cell(row=row_idx, column=word_count_col, value=count_value)

        total_rows += 1
        if is_missing:
            missing_count += 1
        if count_value is not None:
            with_word_count += 1

    wb.save(workbook_path)
    return total_rows, missing_count, with_word_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Populate missing_in_transcripts_folder using transcript availability by "
            "famid + sibnumber."
        )
    )
    parser.add_argument(
        "--workbook",
        action="append",
        required=True,
        help="Workbook path to update (can be passed multiple times).",
    )
    parser.add_argument(
        "--sheet",
        default="forJess_famid_sorted_T4_MC_Scaf",
        help="Worksheet name to update.",
    )
    parser.add_argument(
        "--transcripts-root",
        default="data/kfp_transcripts/oise_time4_transcripts",
        help="Root directory containing transcript files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    transcripts_root = Path(args.transcripts_root)
    if not transcripts_root.exists():
        raise FileNotFoundError(f"Transcript root not found: {transcripts_root}")

    transcript_files = transcript_file_map(transcripts_root)
    if not transcript_files:
        raise RuntimeError(
            f"No transcript matches found under {transcripts_root}. "
            "Check path/pattern before writing workbook."
        )

    transcript_word_counts: dict[tuple[str, int], int | None] = {}
    failed_count = 0
    for pair, path in transcript_files.items():
        try:
            transcript_word_counts[pair] = docx_word_count(path)
        except (KeyError, ET.ParseError, OSError, zipfile.BadZipFile):
            transcript_word_counts[pair] = None
            failed_count += 1

    for workbook in args.workbook:
        workbook_path = Path(workbook)
        total_rows, missing_count, with_word_count = update_workbook(
            workbook_path=workbook_path,
            sheet_name=args.sheet,
            transcript_files=transcript_files,
            transcript_word_counts=transcript_word_counts,
        )
        print(
            f"{workbook_path}: updated {total_rows} rows; "
            f"missing_in_transcripts_folder=True for {missing_count} rows; "
            f"word_count populated for {with_word_count} rows."
        )
    if failed_count:
        print(f"Warning: failed to read {failed_count} transcript files for word count.")


if __name__ == "__main__":
    main()
