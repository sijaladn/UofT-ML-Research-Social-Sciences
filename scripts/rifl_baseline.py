#!/usr/bin/env python3
"""Leakage-safe baseline for predicting RIFL_Total from interaction transcripts."""

from __future__ import annotations

import argparse
import posixpath
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from typing import Sequence

import numpy as np
import pandas as pd
import xml.etree.ElementTree as ET
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

W_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
R_NS = {"r": "http://schemas.openxmlformats.org/package/2006/relationships"}

TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?(?!\d)")
INLINE_SPEAKER_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z][A-Za-z0-9 ]{0,20})\s*:\s*")

MOM_ALIASES = {
    "m",
    "mom",
    "mommy",
    "mum",
    "mother",
    "parent",
    "caregiver",
    "adult",
    "mama",
    "momma",
}
CHILD_ALIASES = {
    "c",
    "child",
    "kid",
    "toddler",
    "baby",
    "daughter",
    "son",
}
OTHER_ALIASES = {"experimenter", "e", "speaker", "researcher", "interviewer"}

RIFL_ITEM_COLS = [f"RIFL_{idx}" for idx in range(1, 12)]


@dataclass
class Segment:
    speaker: str
    text: str


def normalize_space(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:?!])", r"\1", text)
    return text.strip()


def normalize_inaudible(text: str) -> str:
    return re.sub(r"\[?\s*inaudible\s*\]?", "[inaudible]", text, flags=re.IGNORECASE)


def normalize_text(text: str) -> str:
    return normalize_space(normalize_inaudible(text))


def count_words(text: str) -> int:
    scrubbed = re.sub(r"\[[^\]]+\]", " ", text)
    return len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", scrubbed))


def parse_timestamp_seconds(text: str) -> Optional[int]:
    if not text:
        return None
    match = TIME_RE.search(text)
    if not match:
        return None
    first, second, third = match.groups()
    if third is None:
        minutes = int(first)
        seconds = int(second)
        return minutes * 60 + seconds
    hours = int(first)
    minutes = int(second)
    seconds = int(third)
    return hours * 3600 + minutes * 60 + seconds


def format_time_token(seconds: int) -> str:
    minutes = seconds // 60
    rem_seconds = seconds % 60
    return f"[TIME {minutes:02d}:{rem_seconds:02d}]"


def normalize_speaker_label(label: str) -> str:
    cleaned = re.sub(r"[^A-Za-z]", "", label).lower()
    if not cleaned:
        return "UNKNOWN"
    if cleaned in MOM_ALIASES or cleaned.startswith("mom") or cleaned.startswith("mother"):
        return "MOM"
    if cleaned in CHILD_ALIASES or cleaned.startswith("child") or cleaned.startswith("kid"):
        return "CHILD"
    if cleaned in OTHER_ALIASES or cleaned.startswith("experimenter"):
        return "OTHER"
    return "UNKNOWN"


def split_speaker_segments(text: str) -> list[Segment]:
    if not text:
        return []
    working = normalize_space(text.replace("\n", " | "))
    if not working:
        return []
    matches = list(INLINE_SPEAKER_RE.finditer(working))
    if not matches:
        return [Segment(speaker="UNKNOWN", text=working)]
    segments: list[Segment] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(working)
        content = normalize_space(working[start:end].strip(" |"))
        if not content:
            continue
        speaker = normalize_speaker_label(match.group(1))
        segments.append(Segment(speaker=speaker, text=content))
    if segments:
        return segments
    return [Segment(speaker="UNKNOWN", text=working)]


def normalize_family_id(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    raw = str(value).strip().upper().replace(" ", "")
    raw = raw.split("_")[0]
    match = re.match(r"^0*([0-9]+)(.*)$", raw)
    if not match:
        return raw
    number = str(int(match.group(1)))
    suffix = match.group(2)
    return f"{number}{suffix}"


def normalize_transcription_key(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    text = re.sub(r"\.(docx|pdf)$", "", text, flags=re.IGNORECASE)
    text = text.upper().replace("-", "_")
    text = re.sub(r"\s+", "", text)
    return text


def office_document_path(docx_zip: zipfile.ZipFile) -> str:
    rels_xml = docx_zip.read("_rels/.rels")
    rels_root = ET.fromstring(rels_xml)
    for rel in rels_root.findall("r:Relationship", R_NS):
        rel_type = rel.attrib.get("Type", "")
        if rel_type.endswith("/officeDocument"):
            target = rel.attrib["Target"]
            return posixpath.normpath(target.lstrip("/"))
    if "word/document.xml" in docx_zip.namelist():
        return "word/document.xml"
    if "word/document2.xml" in docx_zip.namelist():
        return "word/document2.xml"
    raise ValueError("Unable to locate main DOCX document XML part.")


def load_docx_root(path: Path) -> ET.Element:
    with zipfile.ZipFile(path) as docx_zip:
        main_path = office_document_path(docx_zip)
        xml_bytes = docx_zip.read(main_path)
    return ET.fromstring(xml_bytes)


def extract_paragraph_text(node: ET.Element) -> str:
    chunks = [txt.text for txt in node.findall(".//w:t", W_NS) if txt.text]
    return normalize_space("".join(chunks))


def extract_cell_text(cell: ET.Element) -> str:
    paragraphs = []
    for paragraph in cell.findall("./w:p", W_NS):
        paragraph_text = extract_paragraph_text(paragraph)
        if paragraph_text:
            paragraphs.append(paragraph_text)
    if paragraphs:
        return " | ".join(paragraphs)
    return ""


def extract_best_table_rows(root: ET.Element) -> list[list[str]]:
    table_candidates: list[list[list[str]]] = []
    for table in root.findall(".//w:tbl", W_NS):
        rows: list[list[str]] = []
        for row in table.findall("./w:tr", W_NS):
            cells = [extract_cell_text(cell) for cell in row.findall("./w:tc", W_NS)]
            if any(cell.strip() for cell in cells):
                rows.append(cells)
        if rows:
            table_candidates.append(rows)
    if not table_candidates:
        return []
    return max(table_candidates, key=len)


def extract_body_paragraphs(root: ET.Element) -> list[str]:
    paragraphs = []
    for para in root.findall("./w:body/w:p", W_NS):
        text = extract_paragraph_text(para)
        if text:
            paragraphs.append(text)
    capture = False
    transcript_lines = []
    for line in paragraphs:
        if not capture and line.strip().lower() == "transcript":
            capture = True
            continue
        if not capture:
            continue
        transcript_lines.append(line)
    return transcript_lines if transcript_lines else paragraphs


def compute_target_with_fold_safe_imputation(
    frame: pd.DataFrame, train_idx: np.ndarray, val_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray, bool]:
    train_df = frame.iloc[train_idx]
    val_df = frame.iloc[val_idx]

    if train_df["RIFL_Total"].notna().all() and val_df["RIFL_Total"].notna().all():
        return (
            train_df["RIFL_Total"].to_numpy(dtype=float),
            val_df["RIFL_Total"].to_numpy(dtype=float),
            False,
        )

    train_item_means = train_df[RIFL_ITEM_COLS].mean(skipna=True)
    global_mean = train_df[RIFL_ITEM_COLS].stack().mean()
    if np.isnan(global_mean):
        global_mean = 0.0
    train_item_means = train_item_means.fillna(global_mean)

    def row_target(row: pd.Series) -> float:
        if pd.notna(row["RIFL_Total"]):
            return float(row["RIFL_Total"])
        values = []
        for col in RIFL_ITEM_COLS:
            value = row[col]
            if pd.isna(value):
                value = train_item_means[col]
            values.append(float(value))
        return float(np.mean(values))

    y_train = train_df.apply(row_target, axis=1).to_numpy(dtype=float)
    y_val = val_df.apply(row_target, axis=1).to_numpy(dtype=float)
    return y_train, y_val, True


def build_docx_index(docx_dir: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    duplicates = set()
    for path in sorted(docx_dir.glob("*.docx")):
        key = normalize_transcription_key(path.stem)
        if key in mapping and mapping[key] != path:
            duplicates.add(key)
            continue
        mapping[key] = path
    if duplicates:
        dupes = ", ".join(sorted(duplicates))
        raise ValueError(f"Duplicate normalized DOCX keys detected: {dupes}")
    return mapping


def update_segment_metrics(
    segment: Segment,
    is_action: bool,
    metrics: dict[str, float],
    canonical_parts: list[str],
) -> None:
    normalized_text = normalize_text(segment.text)
    if not normalized_text:
        return

    if is_action:
        canonical_parts.append("[ACTION]")
    canonical_parts.append(f"[{segment.speaker}] {normalized_text}")

    word_count = count_words(normalized_text)
    question_count = normalized_text.count("?")
    inaudible_count = len(re.findall(r"\[inaudible\]", normalized_text, flags=re.IGNORECASE))

    metrics["word_count_total"] += word_count
    metrics["question_count_total"] += question_count
    metrics["inaudible_count"] += inaudible_count

    if segment.speaker == "MOM":
        metrics["word_count_mom"] += word_count
        metrics["question_count_mom"] += question_count
    elif segment.speaker == "CHILD":
        metrics["word_count_child"] += word_count
        metrics["question_count_child"] += question_count


def transcript_features_from_docx(path: Path, task_is_book: int) -> dict[str, object]:
    root = load_docx_root(path)
    table_rows = extract_best_table_rows(root)
    body_lines = extract_body_paragraphs(root) if not table_rows else []

    metrics: dict[str, float] = {
        "word_count_total": 0.0,
        "word_count_mom": 0.0,
        "word_count_child": 0.0,
        "question_count_total": 0.0,
        "question_count_mom": 0.0,
        "question_count_child": 0.0,
        "inaudible_count": 0.0,
    }
    canonical_parts: list[str] = []
    row_timestamps: list[int] = []
    turn_timestamps: list[int] = []
    turn_count = 0

    if table_rows:
        header = [cell.upper() for cell in table_rows[0]]
        is_header = any("TIME" in cell for cell in header) and any("AUDIO" in cell for cell in header)
        rows_iter = table_rows[1:] if is_header else table_rows

        for row in rows_iter:
            timestamp_text = row[0] if len(row) >= 1 else ""
            audio_text = row[1] if len(row) >= 2 else ""
            action_text = " | ".join(cell for cell in row[2:] if cell) if len(row) >= 3 else ""

            timestamp_seconds = parse_timestamp_seconds(timestamp_text)
            if timestamp_seconds is not None:
                row_timestamps.append(timestamp_seconds)
                canonical_parts.append(format_time_token(timestamp_seconds))

            audio_segments = split_speaker_segments(audio_text)
            for segment in audio_segments:
                update_segment_metrics(segment, is_action=False, metrics=metrics, canonical_parts=canonical_parts)
                if segment.speaker in {"MOM", "CHILD"}:
                    turn_count += 1
                    if timestamp_seconds is not None:
                        turn_timestamps.append(timestamp_seconds)

            action_segments = split_speaker_segments(action_text)
            for segment in action_segments:
                update_segment_metrics(segment, is_action=True, metrics=metrics, canonical_parts=canonical_parts)
    else:
        for line in body_lines:
            normalized_line = normalize_text(line)
            if not normalized_line:
                continue
            timestamp_seconds = parse_timestamp_seconds(normalized_line)
            line_body = normalized_line
            if timestamp_seconds is not None:
                row_timestamps.append(timestamp_seconds)
                canonical_parts.append(format_time_token(timestamp_seconds))
                line_body = normalize_space(TIME_RE.sub("", line_body, count=1))

            line_segments = split_speaker_segments(line_body)
            for segment in line_segments:
                update_segment_metrics(segment, is_action=False, metrics=metrics, canonical_parts=canonical_parts)
                if segment.speaker in {"MOM", "CHILD"}:
                    turn_count += 1
                    if timestamp_seconds is not None:
                        turn_timestamps.append(timestamp_seconds)

    total_words = metrics["word_count_total"]
    if total_words > 0:
        word_ratio_mom = metrics["word_count_mom"] / total_words
        word_ratio_child = metrics["word_count_child"] / total_words
        question_rate = metrics["question_count_total"] / total_words
        inaudible_rate = metrics["inaudible_count"] / total_words
    else:
        word_ratio_mom = 0.0
        word_ratio_child = 0.0
        question_rate = 0.0
        inaudible_rate = 0.0

    if len(turn_timestamps) >= 2:
        turn_deltas = [max(0.0, float(t2 - t1)) for t1, t2 in zip(turn_timestamps[:-1], turn_timestamps[1:])]
        mean_latency = float(np.mean(turn_deltas))
        max_latency = float(np.max(turn_deltas))
        min_latency = float(np.min(turn_deltas))
    else:
        mean_latency = 0.0
        max_latency = 0.0
        min_latency = 0.0

    if len(row_timestamps) >= 2:
        total_duration = float(max(row_timestamps) - min(row_timestamps))
    else:
        total_duration = 0.0

    return {
        "canonical_sequence": normalize_space(" ".join(canonical_parts)),
        "word_count_total": float(metrics["word_count_total"]),
        "word_count_mom": float(metrics["word_count_mom"]),
        "word_count_child": float(metrics["word_count_child"]),
        "word_ratio_mom": float(word_ratio_mom),
        "word_ratio_child": float(word_ratio_child),
        "question_count_total": float(metrics["question_count_total"]),
        "question_count_mom": float(metrics["question_count_mom"]),
        "question_count_child": float(metrics["question_count_child"]),
        "question_rate": float(question_rate),
        "inaudible_count": float(metrics["inaudible_count"]),
        "inaudible_rate": float(inaudible_rate),
        "turn_count": float(turn_count),
        "mean_latency": float(mean_latency),
        "max_latency": float(max_latency),
        "min_latency": float(min_latency),
        "total_duration": float(total_duration),
        "task_is_book": int(task_is_book),
    }


def both_task_families(frame: pd.DataFrame) -> set[str]:
    grouped = frame.groupby("family_id_norm")["Task"].nunique(dropna=True)
    return set(grouped[grouped > 1].index.tolist())


def evaluate_baseline(
    frame: pd.DataFrame,
    feature_cols: Sequence[str],
    n_splits: int,
    ridge_alpha: float,
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]], bool]:
    X = frame.loc[:, feature_cols].to_numpy(dtype=float)
    groups = frame["family_id_norm"].to_numpy()
    gkf = GroupKFold(n_splits=n_splits)
    dual_task_families = both_task_families(frame)

    fold_rows = []
    target_imputed_any = False

    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, groups=groups), start=1):
        train_groups = set(groups[train_idx])
        val_groups = set(groups[val_idx])
        overlap = train_groups.intersection(val_groups)
        if overlap:
            shared = ", ".join(sorted(overlap))
            raise AssertionError(f"Leakage detected in fold {fold_idx}. Shared families: {shared}")

        split_dual = sorted(fam for fam in dual_task_families if fam in train_groups and fam in val_groups)
        if split_dual:
            offenders = ", ".join(split_dual)
            raise AssertionError(
                f"Task leakage detected in fold {fold_idx}. Families split across folds: {offenders}"
            )

        y_train, y_val, used_target_imputation = compute_target_with_fold_safe_imputation(
            frame, train_idx, val_idx
        )
        target_imputed_any = target_imputed_any or used_target_imputation

        model = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=ridge_alpha, solver="lsqr")),
            ]
        )

        model.fit(X[train_idx], y_train)
        preds = model.predict(X[val_idx])

        mae = float(mean_absolute_error(y_val, preds))
        rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
        r2 = float(r2_score(y_val, preds))

        fold_rows.append(
            {
                "fold": fold_idx,
                "train_n": int(len(train_idx)),
                "val_n": int(len(val_idx)),
                "train_families": int(len(train_groups)),
                "val_families": int(len(val_groups)),
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
            }
        )

    fold_results = pd.DataFrame(fold_rows)
    summary = {
        "mae": (float(fold_results["mae"].mean()), float(fold_results["mae"].std(ddof=1))),
        "rmse": (float(fold_results["rmse"].mean()), float(fold_results["rmse"].std(ddof=1))),
        "r2": (float(fold_results["r2"].mean()), float(fold_results["r2"].std(ddof=1))),
    }
    return fold_results, summary, target_imputed_any


def resolve_docx_path(transcription_key: str, docx_index: dict[str, Path]) -> Optional[Path]:
    if transcription_key in docx_index:
        return docx_index[transcription_key]
    alt = transcription_key.replace("_BOOK", "_Book").replace("_BLOCK", "_Block")
    return docx_index.get(normalize_transcription_key(alt))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores-path",
        default="data/score_sheets/Combined_Tracking_with_Scores.xlsx",
        help="Path to score file with Combined_Data sheet.",
    )
    parser.add_argument("--scores-sheet", default="Combined_Data")
    parser.add_argument(
        "--docx-dir",
        default="data/transcripts/with_scores/Transcriptions_DOCX",
        help="Directory containing DOCX transcripts matching rows in score sheet.",
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument(
        "--output-dir",
        default="outputs/baseline",
        help="Directory for feature and metric outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scores_path = Path(args.scores_path)
    docx_dir = Path(args.docx_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_excel(scores_path, sheet_name=args.scores_sheet).copy()
    frame["transcription_key_norm"] = frame["Transcription File"].map(normalize_transcription_key)
    frame["family_id_norm"] = frame["ID"].map(normalize_family_id)

    docx_index = build_docx_index(docx_dir)
    frame["docx_path"] = frame["transcription_key_norm"].map(lambda key: resolve_docx_path(key, docx_index))

    missing_paths = frame[frame["docx_path"].isna()]["Transcription File"].tolist()
    if missing_paths:
        missing_preview = ", ".join(missing_paths[:10])
        raise FileNotFoundError(
            f"Missing transcript files for {len(missing_paths)} rows. "
            f"Examples: {missing_preview}"
        )

    feature_records = []
    for row in frame.itertuples(index=False):
        task = str(row.Task).strip().upper()
        task_is_book = 1 if task == "BOOK" else 0
        docx_path = Path(row.docx_path)
        transcript_feats = transcript_features_from_docx(docx_path, task_is_book=task_is_book)
        feature_records.append(transcript_feats)

    feature_frame = pd.DataFrame(feature_records)
    model_frame = pd.concat([frame.reset_index(drop=True), feature_frame], axis=1)

    feature_cols = [
        "word_count_total",
        "word_count_mom",
        "word_count_child",
        "word_ratio_mom",
        "word_ratio_child",
        "question_count_total",
        "question_count_mom",
        "question_count_child",
        "question_rate",
        "inaudible_count",
        "inaudible_rate",
        "turn_count",
        "mean_latency",
        "max_latency",
        "min_latency",
        "total_duration",
        "task_is_book",
    ]

    fold_results, summary, target_imputed_any = evaluate_baseline(
        frame=model_frame,
        feature_cols=feature_cols,
        n_splits=args.n_splits,
        ridge_alpha=args.ridge_alpha,
    )

    selected_cols = [
        "Transcription File",
        "ID",
        "Task",
        "family_id_norm",
        "transcription_key_norm",
        "canonical_sequence",
    ] + feature_cols
    model_frame.loc[:, selected_cols].to_csv(output_dir / "transcript_features.csv", index=False)
    fold_results.to_csv(output_dir / "cv_fold_metrics.csv", index=False)

    print("================================================================================")
    print("AUTOMATED RIFL BASELINE RESULTS (RIDGE + GROUPKFold by Family ID)")
    print("================================================================================")
    print(f"Rows evaluated: {len(model_frame)}")
    print(f"Unique families: {model_frame['family_id_norm'].nunique()}")
    print(f"Book rows: {(model_frame['Task'].str.upper() == 'BOOK').sum()}")
    print(f"Block rows: {(model_frame['Task'].str.upper() == 'BLOCK').sum()}")
    print(f"Target imputation used within folds: {'YES' if target_imputed_any else 'NO'}")
    print()
    print("Fold metrics:")
    print(fold_results.to_string(index=False))
    print()
    print("Mean +/- std across folds:")
    print(f"MAE : {summary['mae'][0]:.4f} +/- {summary['mae'][1]:.4f}")
    print(f"RMSE: {summary['rmse'][0]:.4f} +/- {summary['rmse'][1]:.4f}")
    print(f"R2  : {summary['r2'][0]:.4f} +/- {summary['r2'][1]:.4f}")
    print()
    print(f"Saved features to: {output_dir / 'transcript_features.csv'}")
    print(f"Saved fold metrics to: {output_dir / 'cv_fold_metrics.csv'}")


if __name__ == "__main__":
    main()
