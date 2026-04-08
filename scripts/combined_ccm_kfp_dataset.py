#!/usr/bin/env python3
"""Shared utilities for the combined CCM+KFP workbook."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rifl_baseline import RIFL_ITEM_COLS
from rifl_baseline import normalize_family_id
from rifl_baseline import normalize_transcription_key

DEFAULT_COMBINED_SCORES_PATH = Path("data/score_sheets/CCM_KFP_Combined_Dataset.xlsx")
DEFAULT_COMBINED_SCORES_SHEET = "CCM+KFP DATASET"
DEFAULT_COMBINED_SCORES_HEADER_ROW = 1
DEFAULT_CCM_DOCX_ROOT = Path("data/CCM_transcripts/root_docx")
DEFAULT_KFP_DOCX_ROOT = Path("data/kfp_transcripts/oise_time4_transcripts")

PRIMARY_KFP_DYADS = (3, 4)
FINAL_KEEP_COLS = [
    "Full_ID_Name",
    "Cohort",
    "ID",
    "Task",
    "Dyad",
    "sibnumber",
    "Transcription File",
    "RIFL_Total",
    *RIFL_ITEM_COLS,
]


def build_docx_index(roots: list[Path]) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    duplicates = set()

    for root in roots:
        if not root.exists():
            raise FileNotFoundError(f"Transcript root not found: {root}")
        for path in sorted(root.rglob("*.docx")):
            key = normalize_transcription_key(path.stem)
            current = mapping.get(key)
            if current is None:
                mapping[key] = path
                continue

            current_is_ts = current.name.lower().endswith("_ts.docx")
            new_is_ts = path.name.lower().endswith("_ts.docx")
            if current_is_ts and not new_is_ts:
                mapping[key] = path
                continue
            if current != path and current_is_ts == new_is_ts:
                duplicates.add(key)

    if duplicates:
        preview = ", ".join(sorted(duplicates)[:20])
        raise ValueError(f"Duplicate normalized DOCX keys detected: {preview}")
    return mapping


def normalize_id_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def normalize_key_id_text(value: object) -> str:
    return normalize_id_text(value).upper().replace(" ", "").replace("-", "")


def normalize_task_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip().upper()


def normalize_cohort_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip().upper()


def normalize_sibnumber(value: object) -> int | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        sibnumber = int(float(value))
    except (TypeError, ValueError):
        return None
    return sibnumber if sibnumber >= 1 else None


def normalize_dyad(value: object) -> int | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        dyad = int(float(value))
    except (TypeError, ValueError):
        return None
    return dyad


def format_kfp_transcription_file(famid: object, sibnumber: object) -> str:
    famid_text = normalize_id_text(famid)
    sib = normalize_sibnumber(sibnumber)
    if not famid_text or sib is None:
        return ""
    return f"{famid_text}_S{sib}_Block.docx"


def combined_simple_key_from_row(row: pd.Series | dict[str, Any]) -> str:
    cohort = normalize_cohort_text(row.get("Cohort"))
    task = normalize_task_text(row.get("Task"))
    family_id = normalize_key_id_text(row.get("ID"))
    if cohort == "CCM":
        return f"{family_id}_{task}" if family_id and task else ""
    sib = normalize_sibnumber(row.get("sibnumber"))
    if cohort == "KFP" and family_id and sib is not None and task:
        return f"{family_id}_S{sib}_{task}"
    return ""


def combined_final_key_from_row(row: pd.Series | dict[str, Any]) -> str:
    cohort = normalize_cohort_text(row.get("Cohort"))
    task = normalize_task_text(row.get("Task"))
    family_id = normalize_key_id_text(row.get("ID"))
    if cohort == "CCM":
        return f"CCM::{family_id}::{task}" if family_id and task else ""
    sib = normalize_sibnumber(row.get("sibnumber"))
    if cohort == "KFP" and family_id and sib is not None and task:
        return f"KFP::{family_id}::S{sib}::{task}"
    return ""


def combined_stable_row_key_from_row(row: pd.Series | dict[str, Any]) -> str:
    cohort = normalize_cohort_text(row.get("Cohort"))
    task = normalize_task_text(row.get("Task"))
    family_id = normalize_key_id_text(row.get("ID"))
    if cohort == "CCM":
        return f"CCM::{family_id}::{task}" if family_id and task else ""
    sib = normalize_sibnumber(row.get("sibnumber"))
    dyad = normalize_dyad(row.get("Dyad"))
    if cohort == "KFP" and family_id and sib is not None and dyad is not None and task:
        return f"KFP::{family_id}::S{sib}::DYAD{dyad}::{task}"
    return ""


def expected_transcription_file_from_row(row: pd.Series) -> str:
    cohort = normalize_cohort_text(row.get("Cohort"))
    if cohort == "CCM":
        transcript_name = row.get("Transcript_Name")
        if transcript_name is None or (isinstance(transcript_name, float) and np.isnan(transcript_name)):
            return ""
        return str(transcript_name).strip()
    if cohort == "KFP":
        return format_kfp_transcription_file(row.get("ID"), row.get("sibnumber"))
    return ""


def compute_exclusion_reason(row: pd.Series, *, primary_kfp_dyads: tuple[int, ...]) -> str:
    cohort = normalize_cohort_text(row.get("Cohort"))
    task = normalize_task_text(row.get("Task"))
    if not bool(row.get("is_usable", False)):
        return "availability_not_usable"
    if cohort == "CCM":
        if not bool(row.get("has_transcript_name", False)):
            return "ccm_missing_transcript_name"
        return ""
    if cohort != "KFP":
        return "unsupported_cohort"
    if task and task != "BLOCK":
        return "kfp_unexpected_task"
    if normalize_dyad(row.get("Dyad")) not in primary_kfp_dyads:
        return "kfp_non_primary_dyad"
    if not bool(row.get("has_sibnumber", False)):
        return "kfp_missing_sibnumber"
    return ""


def load_combined_workbook_frame(
    scores_path: str | Path = DEFAULT_COMBINED_SCORES_PATH,
    sheet_name: str = DEFAULT_COMBINED_SCORES_SHEET,
    header_row: int = DEFAULT_COMBINED_SCORES_HEADER_ROW,
    *,
    primary_kfp_dyads: tuple[int, ...] = PRIMARY_KFP_DYADS,
) -> pd.DataFrame:
    raw = pd.read_excel(Path(scores_path), sheet_name=sheet_name, header=header_row).copy()
    raw["raw_workbook_row_id"] = np.arange(len(raw), dtype=int)
    if "Full_ID_Name" in raw.columns:
        raw["source_row_id"] = raw["Full_ID_Name"].astype(str).str.strip()
    else:
        raw["source_row_id"] = raw["raw_workbook_row_id"].map(lambda value: f"row::{value}")
    raw["Cohort"] = raw["Cohort"].map(normalize_cohort_text)
    raw["Task"] = raw["Task"].map(normalize_task_text)
    raw["ID"] = raw["ID"].map(normalize_id_text)
    raw["availability_norm"] = raw["Availability"].astype(str).str.strip().str.lower()
    raw["is_usable"] = raw["availability_norm"].eq("usable")
    raw["dyad_norm"] = raw["Dyad"].map(normalize_dyad)
    raw["sibnumber_norm"] = raw["sibnumber"].map(normalize_sibnumber)
    raw["has_transcript_name"] = raw["Transcript_Name"].notna() & raw["Transcript_Name"].astype(str).str.strip().ne("")
    raw["has_sibnumber"] = raw["sibnumber_norm"].notna()
    raw["is_primary_kfp_dyad"] = raw["dyad_norm"].isin(primary_kfp_dyads)
    raw["Transcription File"] = raw.apply(expected_transcription_file_from_row, axis=1)
    raw["transcription_key_norm"] = raw["Transcription File"].map(
        lambda value: normalize_transcription_key(value) if str(value).strip() else ""
    )
    raw["simple_key"] = raw.apply(combined_simple_key_from_row, axis=1)
    raw["final_dataset_key"] = raw.apply(combined_final_key_from_row, axis=1)
    raw["stable_row_key"] = raw.apply(combined_stable_row_key_from_row, axis=1)
    raw["exclusion_reason"] = raw.apply(
        lambda row: compute_exclusion_reason(row, primary_kfp_dyads=primary_kfp_dyads),
        axis=1,
    )
    raw["included_in_final_dataset"] = raw["exclusion_reason"].eq("")
    raw["family_id_norm"] = raw["ID"].map(normalize_family_id)
    return raw


def attach_transcript_resolution(
    frame: pd.DataFrame,
    *,
    ccm_docx_root: str | Path = DEFAULT_CCM_DOCX_ROOT,
    kfp_docx_root: str | Path = DEFAULT_KFP_DOCX_ROOT,
) -> pd.DataFrame:
    out = frame.copy()
    docx_index = build_docx_index([Path(ccm_docx_root), Path(kfp_docx_root)])
    out["docx_path"] = out["transcription_key_norm"].map(
        lambda key: str(docx_index[key]) if key in docx_index else ""
    )
    out["transcript_exists"] = out["docx_path"].astype(str).str.len().gt(0)
    out["transcript_resolution_reason"] = np.where(
        out["Transcription File"].astype(str).str.len().eq(0),
        "no_expected_transcript_file",
        np.where(out["transcript_exists"], "matched_docx", "missing_docx"),
    )
    return out


def filter_primary_qc_rows(
    frame: pd.DataFrame,
    *,
    primary_kfp_dyads: tuple[int, ...] = PRIMARY_KFP_DYADS,
) -> pd.DataFrame:
    cohort = frame["Cohort"].map(normalize_cohort_text)
    dyad = frame["Dyad"].map(normalize_dyad)
    mask = cohort.eq("CCM") | (cohort.eq("KFP") & dyad.isin(primary_kfp_dyads))
    return frame.loc[mask].copy()


def validate_final_dataset(frame: pd.DataFrame) -> None:
    final = frame.copy()
    ccm = final[final["Cohort"].eq("CCM")]
    kfp = final[final["Cohort"].eq("KFP")]
    duplicate_ccm = ccm["final_dataset_key"].duplicated().sum()
    duplicate_kfp = kfp["final_dataset_key"].duplicated().sum()
    if duplicate_ccm:
        raise ValueError(f"Duplicate CCM final dataset keys detected: {duplicate_ccm}")
    if duplicate_kfp:
        raise ValueError(f"Duplicate KFP final dataset keys detected: {duplicate_kfp}")


def load_combined_dataset(
    scores_path: str | Path = DEFAULT_COMBINED_SCORES_PATH,
    sheet_name: str = DEFAULT_COMBINED_SCORES_SHEET,
    header_row: int = DEFAULT_COMBINED_SCORES_HEADER_ROW,
    *,
    primary_kfp_dyads: tuple[int, ...] = PRIMARY_KFP_DYADS,
    task_filter: tuple[str, ...] | None = None,
    ccm_docx_root: str | Path | None = None,
    kfp_docx_root: str | Path | None = None,
    require_transcripts: bool = False,
    include_audit_columns: bool = False,
) -> pd.DataFrame:
    raw = load_combined_workbook_frame(
        scores_path=scores_path,
        sheet_name=sheet_name,
        header_row=header_row,
        primary_kfp_dyads=primary_kfp_dyads,
    )
    final = raw[raw["included_in_final_dataset"]].copy()
    if task_filter:
        allowed = {normalize_task_text(value) for value in task_filter}
        final = final[final["Task"].isin(allowed)].copy()

    if ccm_docx_root is not None and kfp_docx_root is not None:
        final = attach_transcript_resolution(
            final,
            ccm_docx_root=ccm_docx_root,
            kfp_docx_root=kfp_docx_root,
        )
        if require_transcripts:
            missing = final[~final["transcript_exists"]]["Transcription File"].tolist()
            if missing:
                preview = ", ".join(missing[:10])
                raise FileNotFoundError(
                    f"Missing transcripts for {len(missing)} final rows. Examples: {preview}"
                )

    final = final[final["family_id_norm"].astype(str).str.len() > 0].copy()
    validate_final_dataset(final)

    keep_cols = list(FINAL_KEEP_COLS) + ["source_row_id", "family_id_norm"]
    extra_cols = [
        "simple_key",
        "final_dataset_key",
        "stable_row_key",
        "transcription_key_norm",
        "raw_workbook_row_id",
    ]
    if include_audit_columns:
        keep_cols.extend(
            [
                "availability_norm",
                "is_usable",
                "dyad_norm",
                "sibnumber_norm",
                "is_primary_kfp_dyad",
                "transcript_exists",
                "transcript_resolution_reason",
                "docx_path",
            ]
        )
    keep_cols.extend(extra_cols)
    keep_cols = [column for column in keep_cols if column in final.columns]
    return final.loc[:, keep_cols].reset_index(drop=True)
