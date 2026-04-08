#!/usr/bin/env python3
"""Shared utilities for the supervisor-provided split benchmark package."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from combined_ccm_kfp_dataset import build_docx_index
from combined_ccm_kfp_dataset import filter_primary_qc_rows
from combined_ccm_kfp_dataset import load_combined_workbook_frame
from rifl_baseline import normalize_transcription_key
from rifl_baseline import transcript_features_from_docx

DEFAULT_SUPERVISOR_SPLIT_CSV = Path("New data/data_260323/all_with_split_260320_relPath.csv")
DEFAULT_COMBINED_SCORES_PATH = Path("data/score_sheets/CCM_KFP_Combined_Dataset.xlsx")
DEFAULT_COMBINED_SCORES_SHEET = "CCM+KFP DATASET"
DEFAULT_COMBINED_SCORES_HEADER_ROW = 1
DEFAULT_SLICE_FEATURES_CACHE = Path("outputs/slice_rankings/transcript_features.csv")
DEFAULT_CCM_DOCX_ROOT = Path("data/CCM_transcripts/root_docx")
DEFAULT_KFP_DOCX_ROOT = Path("data/kfp_transcripts/oise_time4_transcripts")

LOW_WORD_THRESHOLD = 100

_SUPERVISOR_NAME_RE = re.compile(r"idx\d+_(ccm|kfp)_(.+?)_S(\d)_(Book|Block)$", re.IGNORECASE)
_NUMERIC_SUFFIX_RE = re.compile(r"^(\d+)([A-Z]*)$")


def normalize_id_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text.upper().replace(" ", "").replace("-", "")


def normalize_task_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip().upper()


def normalize_cohort_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip().upper()


def ccm_zero_padded_id(value: object) -> str:
    raw = normalize_id_text(value)
    match = _NUMERIC_SUFFIX_RE.match(raw)
    if not match:
        return raw
    number, suffix = match.groups()
    return f"{int(number):03d}{suffix}"


def supervisor_simple_key_from_row(row: pd.Series | dict[str, Any]) -> str:
    cohort = normalize_cohort_text(row["Cohort"])
    task = normalize_task_text(row["task"])
    if cohort == "CCM":
        return f"{normalize_id_text(row['ccm_id'])}_{task}"
    famid = normalize_id_text(row["kfp_famid"])
    sib = normalize_id_text(row["kfp_sibnumber"])
    if famid and sib:
        return f"{famid}_S{sib}_{task}"
    return ""


def legacy_transcription_key_from_row(row: pd.Series | dict[str, Any]) -> str:
    cohort = normalize_cohort_text(row["Cohort"])
    task = normalize_task_text(row["task"])
    if cohort == "CCM":
        return normalize_transcription_key(f"{ccm_zero_padded_id(row['ccm_id'])}_{task}")
    famid = normalize_id_text(row["kfp_famid"])
    sib = normalize_id_text(row["kfp_sibnumber"])
    if famid and sib:
        return normalize_transcription_key(f"{famid}_S{sib}_{task}")
    return ""


def supervisor_name_to_legacy_key(transcript_path: object) -> str:
    name = Path(str(transcript_path)).name.replace(".txt", "")
    match = _SUPERVISOR_NAME_RE.match(name)
    if not match:
        raise ValueError(f"Unexpected supervisor transcript name: {name}")
    cohort, raw_id, sib, task = match.groups()
    if cohort.upper() == "CCM":
        return normalize_transcription_key(f"{ccm_zero_padded_id(raw_id)}_{task}")
    return normalize_transcription_key(f"{normalize_id_text(raw_id)}_S{sib}_{task}")


def supervisor_simple_key_from_name(transcript_path: object) -> str:
    name = Path(str(transcript_path)).name.replace(".txt", "")
    match = _SUPERVISOR_NAME_RE.match(name)
    if not match:
        raise ValueError(f"Unexpected supervisor transcript name: {name}")
    cohort, raw_id, sib, task = match.groups()
    task = task.upper()
    if cohort.upper() == "CCM":
        return f"{normalize_id_text(raw_id)}_{task}"
    return f"{normalize_id_text(raw_id)}_S{sib}_{task}"


def resolve_package_path(package_root: Path, rel_path: object) -> Path:
    rel_text = str(rel_path).strip()
    if rel_text.startswith("data/"):
        rel_text = rel_text[len("data/") :]
    return package_root / rel_text


def transcript_word_count(path: Path) -> int:
    return len(path.read_text(encoding="utf-8", errors="ignore").split())


def load_supervisor_split_frame(csv_path: str | Path = DEFAULT_SUPERVISOR_SPLIT_CSV) -> pd.DataFrame:
    csv_path = Path(csv_path)
    package_root = csv_path.parent
    frame = pd.read_csv(csv_path).copy()
    frame["supervisor_row_id"] = np.arange(len(frame), dtype=int)
    frame["package_root"] = str(package_root)
    frame["split"] = frame["split"].astype(str).str.strip().str.lower()
    frame["task"] = frame["task"].astype(str).str.strip().str.title()
    frame["Cohort"] = frame["Cohort"].astype(str).str.strip().str.upper()
    frame["simple_key"] = frame.apply(supervisor_simple_key_from_row, axis=1)
    frame["legacy_transcription_key_norm"] = frame.apply(legacy_transcription_key_from_row, axis=1)
    frame["transcript_path_abs"] = frame["transcript_path"].map(
        lambda rel: str(resolve_package_path(package_root, rel))
    )
    frame["provided_embedding_path_abs"] = frame["transcript_path"].map(
        lambda rel: str(resolve_package_path(package_root, str(rel).replace("/transcript/", "/transcript_emb/").replace(".txt", ".npy")))
    )
    frame["transcript_file_name"] = frame["transcript_path"].map(lambda value: Path(str(value)).name)
    frame["provided_embedding_file_name"] = frame["provided_embedding_path_abs"].map(
        lambda value: Path(str(value)).name
    )
    frame["new_word_count"] = frame["transcript_path_abs"].map(lambda value: transcript_word_count(Path(value)))
    frame["new_low_word_lt100"] = frame["new_word_count"] < LOW_WORD_THRESHOLD
    return frame


def workbook_simple_key_from_row(row: pd.Series) -> str:
    cohort = normalize_cohort_text(row.get("Cohort"))
    task = normalize_task_text(row.get("Task"))
    if cohort == "CCM":
        return f"{normalize_id_text(row.get('ID'))}_{task}"
    sib = row.get("sibnumber")
    if sib is None or (isinstance(sib, float) and np.isnan(sib)):
        return ""
    return f"{normalize_id_text(row.get('ID'))}_S{normalize_id_text(sib)}_{task}"


def _single_value_or_raise(series: pd.Series, *, key: str, column_name: str) -> Any:
    values = series.drop_duplicates()
    if len(values) != 1:
        value_preview = ", ".join(repr(value) for value in values.tolist()[:5])
        raise ValueError(
            f"Conflicting values for {column_name} under {key}: {value_preview}"
        )
    return values.iloc[0]


def load_previous_quality_lookup(
    scores_path: str | Path = DEFAULT_COMBINED_SCORES_PATH,
    sheet_name: str = DEFAULT_COMBINED_SCORES_SHEET,
    header_row: int = DEFAULT_COMBINED_SCORES_HEADER_ROW,
) -> pd.DataFrame:
    raw = load_combined_workbook_frame(
        scores_path=scores_path,
        sheet_name=sheet_name,
        header_row=header_row,
    )
    raw = filter_primary_qc_rows(raw)
    raw = raw[raw["simple_key"].astype(str).str.len() > 0].copy()

    rows: list[dict[str, Any]] = []
    for simple_key, group in raw.groupby("simple_key", sort=False):
        rows.append(
            {
                "simple_key": simple_key,
                "previous_availability": _single_value_or_raise(
                    group["Availability"], key=simple_key, column_name="Availability"
                ),
                "previous_reason": _single_value_or_raise(
                    group["Reason"], key=simple_key, column_name="Reason"
                ),
                "previous_word_count": _single_value_or_raise(
                    group["Word_Count"], key=simple_key, column_name="Word_Count"
                ),
                "previous_transcript_name": group["Transcript_Name"].dropna().astype(str).iloc[0]
                if group["Transcript_Name"].dropna().any()
                else "",
            }
        )

    lookup = pd.DataFrame(rows)
    lookup["previous_is_normal"] = (
        lookup["previous_availability"].astype(str).str.strip().str.lower() == "usable"
    )
    return lookup


def load_slice_feature_lookup(
    features_cache_path: str | Path = DEFAULT_SLICE_FEATURES_CACHE,
) -> pd.DataFrame:
    frame = pd.read_csv(Path(features_cache_path)).copy()
    frame = frame.sort_values("transcription_key_norm").drop_duplicates(
        "transcription_key_norm", keep="first"
    )
    return frame[
        [
            "transcription_key_norm",
            "canonical_sequence",
            "family_id_norm",
            "Transcription File",
        ]
    ].rename(
        columns={
            "transcription_key_norm": "legacy_transcription_key_norm",
            "canonical_sequence": "legacy_canonical_sequence",
            "family_id_norm": "legacy_family_id_norm",
            "Transcription File": "legacy_transcription_file",
        }
    )


def attach_legacy_features(
    supervisor_frame: pd.DataFrame,
    *,
    slice_features_path: str | Path = DEFAULT_SLICE_FEATURES_CACHE,
    ccm_docx_root: str | Path = DEFAULT_CCM_DOCX_ROOT,
    kfp_docx_root: str | Path = DEFAULT_KFP_DOCX_ROOT,
) -> pd.DataFrame:
    frame = supervisor_frame.copy()
    slice_lookup = load_slice_feature_lookup(slice_features_path)
    frame = frame.merge(slice_lookup, on="legacy_transcription_key_norm", how="left")
    frame["legacy_feature_source"] = np.where(
        frame["legacy_canonical_sequence"].notna(),
        "slice_rankings_cache",
        "",
    )

    docx_index = build_docx_index([Path(ccm_docx_root), Path(kfp_docx_root)])
    frame["legacy_docx_path"] = frame["legacy_transcription_key_norm"].map(
        lambda key: str(docx_index[key]) if key in docx_index else ""
    )

    missing_mask = frame["legacy_canonical_sequence"].isna() & frame["legacy_docx_path"].astype(str).str.len().gt(0)
    for row in frame.loc[missing_mask, ["supervisor_row_id", "legacy_docx_path", "task"]].itertuples(index=False):
        task_is_book = 1 if normalize_task_text(row.task) == "BOOK" else 0
        feats = transcript_features_from_docx(Path(row.legacy_docx_path), task_is_book=task_is_book)
        frame.loc[
            frame["supervisor_row_id"] == row.supervisor_row_id,
            ["legacy_canonical_sequence", "legacy_feature_source"],
        ] = [feats["canonical_sequence"], "parsed_docx"]

    frame["legacy_canonical_sequence"] = frame["legacy_canonical_sequence"].fillna("").astype(str)
    frame["legacy_has_action_description"] = frame["legacy_canonical_sequence"].str.contains(
        r"\[ACTION\]",
        regex=True,
    )
    frame["legacy_embedding_coverage"] = frame["legacy_canonical_sequence"].str.len() > 0
    return frame
