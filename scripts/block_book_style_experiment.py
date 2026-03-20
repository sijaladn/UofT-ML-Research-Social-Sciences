#!/usr/bin/env python3
"""Heuristic block-to-book-style transcript conversion experiment."""

from __future__ import annotations

import argparse
import json
import re
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from docx import Document

from frozen_encoder_linear_baselines import choose_device
from frozen_encoder_linear_baselines import clean_for_embedding
from frozen_encoder_linear_baselines import nested_group_cv_linear
from frozen_encoder_linear_baselines import set_global_determinism
from rifl_baseline import RIFL_ITEM_COLS
from rifl_baseline import extract_body_paragraphs
from rifl_baseline import load_docx_root
from rifl_baseline import normalize_family_id
from rifl_baseline import normalize_transcription_key
from rifl_baseline import transcript_features_from_docx
from rifl_combined_top2_runner import _normalize_id_text
from rifl_combined_top2_runner import build_docx_index
from rifl_combined_top2_runner import nested_group_cv_evaluate
from rifl_slice_rankings_runner import build_transformer_embeddings
from rifl_slice_rankings_runner import embedding_summary_row
from rifl_slice_rankings_runner import numeric_summary_rows

SEED = 42
DISTIL_MODEL_NAME = "distilbert-base-uncased"
LONGFORMER_MODEL_NAME = "allenai/longformer-base-4096"

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
TIMESTAMP_LINE_RE = re.compile(r"^(?P<ts>\d{2}:\d{2}:\d{2})(?:\s+Speaker\s+(?P<speaker>\d+))?$", re.IGNORECASE)

COLORS = {
    "blue",
    "green",
    "brown",
    "yellow",
    "black",
    "white",
    "clear",
    "dark",
    "light",
}
NUMBERS = {
    "one",
    "two",
    "three",
    "four",
    "five",
    "1",
    "2",
    "3",
    "4",
    "5",
}
ACKS = {
    "yeah",
    "yes",
    "no",
    "ok",
    "okay",
    "right",
    "good",
    "awesome",
    "great",
    "mm-hmm",
    "uh-huh",
}
CHILD_PHRASES = {
    "this one",
    "that one",
    "i don't know",
    "i dont know",
    "my turn",
    "not lily",
    "got to go play",
}
MOM_PHRASES = {
    "let's",
    "lets",
    "look",
    "can you",
    "we need",
    "we have to",
    "put",
    "which one",
    "what color",
    "your turn",
    "my turn",
    "go ahead",
    "is this correct",
    "are we doing it right",
    "help me",
    "take it off",
    "start all over again",
    "squeeze",
    "make sure",
}
OTHER_PHRASES = {
    "here are some building blocks",
    "i want you to",
    "you only have",
    "one rule",
    "get started",
    "try this one now",
    "guess what",
    "same one",
    "same rules still apply",
    "same will still apply",
    "different angles",
    "from different angles",
    "while you're still",
    "while you are still",
    "you still have more minutes",
    "you still have a little bit of time",
    "how old are you",
    "step away",
    "you guys have a bit more time",
    "follow the same rules",
    "mom,",
    "mom you're",
    "mom, you're",
    "you're only allowed to touch",
    "you are only allowed to touch",
    "you guys have a bit more time left",
    "i'm gonna give you this one to build",
    "i'm going to step away",
    "the picture of this design",
    "all right",
}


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
        "--converted-root",
        default="experiments/block_to_book_style/converted_docx",
        help="Separate destination for converted block transcripts.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/block_to_book_style_experiment",
    )
    parser.add_argument(
        "--features-cache",
        default="outputs/block_to_book_style_experiment/transcript_features.csv",
    )
    parser.add_argument(
        "--cache-dir",
        default="outputs/block_to_book_style_experiment/cache",
    )
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=4)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--distil-window", type=int, default=510)
    parser.add_argument("--distil-stride", type=int, default=128)
    parser.add_argument("--distil-window-batch-size", type=int, default=16)
    parser.add_argument("--longformer-window", type=int, default=4094)
    parser.add_argument("--longformer-stride", type=int, default=512)
    parser.add_argument("--longformer-window-batch-size", type=int, default=4)
    parser.add_argument(
        "--timestamp-mode",
        default="blank",
        choices=["blank", "estimated"],
        help="Whether to leave timestamps blank or estimate them from turn length.",
    )
    parser.add_argument("--force-recompute-embeddings", action="store_true")
    parser.add_argument("--force-reconvert-docx", action="store_true")
    return parser.parse_args()


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def sentence_units(paragraph: str) -> list[str]:
    normalized = normalize_space(paragraph)
    if not normalized:
        return []
    pieces = SENTENCE_SPLIT_RE.split(normalized)
    return [piece.strip() for piece in pieces if piece.strip()]


def is_ack_text(text: str) -> bool:
    normalized = normalize_space(text).lower().rstrip(".!?")
    if not normalized:
        return False
    if normalized in ACKS:
        return True
    token_set = set(words(normalized))
    return bool(token_set) and token_set.issubset(ACKS)


def infer_unit_speaker(text: str) -> str:
    lower = text.lower()
    token_list = words(text)
    token_set = set(token_list)

    other_score = 0
    mom_score = 0
    child_score = 0

    if any(phrase in lower for phrase in OTHER_PHRASES):
        other_score += 6
    if "speaker" in lower and any(ch.isdigit() for ch in lower):
        other_score += 4

    if "?" in text:
        mom_score += 2
    if any(phrase in lower for phrase in MOM_PHRASES):
        mom_score += 3
    mom_score += sum(1 for tok in token_list if tok in COLORS or tok in NUMBERS)
    if len(token_list) >= 8:
        mom_score += 1

    if len(token_list) <= 3:
        child_score += 2
    if lower in ACKS or lower.rstrip(".!?") in ACKS:
        child_score += 3
    if any(phrase in lower for phrase in CHILD_PHRASES):
        child_score += 2
    if token_set and token_set.issubset(COLORS | NUMBERS | ACKS):
        child_score += 3

    if other_score >= max(mom_score, child_score) + 2:
        return "E"
    if mom_score >= child_score + 2:
        return "M"
    if child_score >= mom_score + 2:
        return "C"
    return "?"


def infer_sequence_labels(units: list[str]) -> list[str]:
    labels: list[str] = []
    prev_conv: str | None = None
    prev_had_question = False

    for unit in units:
        base = infer_unit_speaker(unit)
        lower = unit.lower()
        token_list = words(unit)

        if base == "E":
            labels.append("E")
            prev_had_question = "?" in unit
            continue

        if any(phrase in lower for phrase in MOM_PHRASES):
            label = "M"
        elif any(phrase in lower for phrase in CHILD_PHRASES):
            label = "C"
        elif lower.rstrip(".!?") in ACKS:
            label = "C" if prev_conv in {"M", "E", None} else "M"
        elif "?" in unit and len(token_list) >= 4:
            label = "M"
        elif prev_had_question and len(token_list) <= 6:
            label = "C"
        elif prev_conv == "M" and len(token_list) <= 5:
            label = "C"
        elif prev_conv == "C" and len(token_list) >= 5:
            label = "M"
        elif base in {"M", "C"}:
            label = base
        else:
            label = "M" if prev_conv in {None, "C"} else "C"

        labels.append(label)
        if label in {"M", "C"}:
            prev_conv = label
        prev_had_question = "?" in unit

    return smooth_speaker_labels(labels)


def smooth_speaker_labels(labels: list[str]) -> list[str]:
    smoothed: list[str] = []
    prev_conv: str | None = None
    for idx, label in enumerate(labels):
        if label == "E":
            smoothed.append(label)
            continue
        if label in {"M", "C"}:
            smoothed.append(label)
            prev_conv = label
            continue

        next_conv: str | None = None
        for future in labels[idx + 1 :]:
            if future in {"M", "C"}:
                next_conv = future
                break

        if prev_conv is None:
            assigned = "M"
        elif next_conv is not None and next_conv != prev_conv:
            assigned = next_conv
        else:
            assigned = "C" if prev_conv == "M" else "M"
        smoothed.append(assigned)
        prev_conv = assigned
    return smoothed


def format_timestamp_from_seconds(total_seconds: float) -> str:
    whole = max(0, int(round(total_seconds)))
    hours, rem = divmod(whole, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def estimate_segment_seconds(speaker: str, text: str) -> float:
    word_count = max(1, len(words(text)))
    words_per_minute = {
        "M": 130.0,
        "C": 105.0,
        "E": 145.0,
    }.get(speaker, 120.0)
    speaking_seconds = (word_count / words_per_minute) * 60.0
    return max(0.8, speaking_seconds + 0.35)


def paragraph_to_audio_segments(paragraph: str) -> tuple[str, dict[str, int], float]:
    units = sentence_units(paragraph)
    if not units:
        return "", {"M": 0, "C": 0, "E": 0}, 0.0

    labels = infer_sequence_labels(units)
    segments: list[tuple[str, str]] = []
    for speaker, group in groupby(zip(labels, units), key=lambda item: item[0]):
        merged_text = " ".join(unit for _, unit in group)
        segments.append((speaker, normalize_space(merged_text)))

    audio_parts: list[str] = []
    counts = {"M": 0, "C": 0, "E": 0}
    estimated_seconds = 0.0
    for speaker, text in segments:
        if not text:
            continue
        prefix = speaker if speaker in {"M", "C", "E"} else "E"
        counts[prefix] += 1
        audio_parts.append(f"{prefix}: {text}")
        estimated_seconds += estimate_segment_seconds(prefix, text)
    return " | ".join(audio_parts), counts, estimated_seconds


def parse_timestamped_entries(path: Path) -> list[dict[str, str | None]]:
    lines = extract_body_paragraphs(load_docx_root(path))
    entries: list[dict[str, str | None]] = []
    idx = 0
    while idx < len(lines):
        marker = normalize_space(lines[idx])
        match = TIMESTAMP_LINE_RE.match(marker)
        if not match:
            idx += 1
            continue

        utterance_parts: list[str] = []
        probe = idx + 1
        while probe < len(lines):
            candidate = normalize_space(lines[probe])
            if TIMESTAMP_LINE_RE.match(candidate):
                break
            if candidate:
                utterance_parts.append(candidate)
            probe += 1

        utterance_text = normalize_space(" ".join(utterance_parts))
        if utterance_text:
            entries.append(
                {
                    "timestamp": match.group("ts"),
                    "speaker_id": match.group("speaker"),
                    "text": utterance_text,
                }
            )
        idx = probe
    return entries


def aggregate_numbered_speaker_roles(
    entries: list[dict[str, str | None]],
) -> tuple[dict[str, str], dict[str, dict[str, float]]]:
    grouped_texts: dict[str, list[str]] = {}
    for entry in entries:
        speaker_id = entry.get("speaker_id")
        text = normalize_space(str(entry.get("text") or ""))
        if not speaker_id or not text:
            continue
        grouped_texts.setdefault(str(speaker_id), []).append(text)

    speaker_stats: dict[str, dict[str, float]] = {}
    role_map: dict[str, str] = {}
    for speaker_id, texts in grouped_texts.items():
        mom_votes = 0
        child_votes = 0
        other_votes = 0
        total_words = 0
        total_questions = 0
        short_turns = 0
        long_turns = 0
        ack_turns = 0
        mom_phrase_hits = 0
        child_phrase_hits = 0
        other_phrase_hits = 0

        for text in texts:
            lower = text.lower()
            token_count = len(words(text))
            total_words += token_count
            total_questions += text.count("?")
            short_turns += int(token_count <= 3)
            long_turns += int(token_count >= 6)
            ack_turns += int(is_ack_text(text))
            mom_phrase_hits += int(any(phrase in lower for phrase in MOM_PHRASES))
            child_phrase_hits += int(any(phrase in lower for phrase in CHILD_PHRASES))
            other_phrase_hits += int(any(phrase in lower for phrase in OTHER_PHRASES))

            vote = infer_unit_speaker(text)
            if vote == "M":
                mom_votes += 1
            elif vote == "C":
                child_votes += 1
            elif vote == "E":
                other_votes += 1

        adultish = (
            (mom_votes * 3.0)
            + (total_questions * 1.7)
            + (long_turns * 0.8)
            + (mom_phrase_hits * 2.5)
            + (total_words / 45.0)
        )
        childish = (
            (child_votes * 3.0)
            + (short_turns * 0.9)
            + (ack_turns * 0.8)
            + (child_phrase_hits * 2.4)
        )
        otherish = (other_votes * 4.0) + (other_phrase_hits * 5.0)

        speaker_stats[speaker_id] = {
            "adultish": adultish,
            "childish": childish,
            "otherish": otherish,
            "total_words": float(total_words),
            "total_questions": float(total_questions),
            "mom_votes": float(mom_votes),
            "child_votes": float(child_votes),
            "other_votes": float(other_votes),
        }

        if speaker_id not in {"1", "2"} and total_words < 25:
            role_map[speaker_id] = "E"
            continue
        if otherish >= max(adultish, childish) + 3.0:
            role_map[speaker_id] = "E"
        elif adultish >= childish + 1.0:
            role_map[speaker_id] = "M"
        elif childish >= adultish + 1.0:
            role_map[speaker_id] = "C"
        else:
            role_map[speaker_id] = "M" if total_questions >= 1 or total_words >= 120 else "C"

    conversational_ids = [sid for sid, role in role_map.items() if role in {"M", "C"}]
    if conversational_ids and not any(role_map[sid] == "M" for sid in conversational_ids):
        best_m = max(conversational_ids, key=lambda sid: speaker_stats[sid]["adultish"])
        role_map[best_m] = "M"
    if conversational_ids and not any(role_map[sid] == "C" for sid in conversational_ids):
        best_c = max(conversational_ids, key=lambda sid: speaker_stats[sid]["childish"])
        role_map[best_c] = "C"

    return role_map, speaker_stats


def explicit_other_line(text: str) -> bool:
    lower = normalize_space(text).lower()
    if not lower:
        return False
    if any(phrase in lower for phrase in OTHER_PHRASES):
        return True
    return "speaker " in lower and any(ch.isdigit() for ch in lower)


def resolve_timestamped_labels(
    entries: list[dict[str, str | None]],
    speaker_role_map: dict[str, str],
) -> list[str]:
    texts = [normalize_space(str(entry.get("text") or "")) for entry in entries]
    sequence_hints = infer_sequence_labels(texts)
    labels: list[str] = []

    for idx, entry in enumerate(entries):
        text = texts[idx]
        speaker_id = str(entry.get("speaker_id") or "").strip()
        explicit_vote = infer_unit_speaker(text)

        if explicit_other_line(text) or explicit_vote == "E":
            labels.append("E")
            continue

        mapped = speaker_role_map.get(speaker_id) if speaker_id else None
        if mapped in {"M", "C", "E"}:
            labels.append(mapped)
            continue

        hint = sequence_hints[idx]
        if hint in {"M", "C", "E"}:
            labels.append(hint)
            continue

        prev_conv = next((lab for lab in reversed(labels) if lab in {"M", "C"}), None)
        next_conv = next(
            (
                speaker_role_map.get(str(future.get("speaker_id") or "").strip())
                for future in entries[idx + 1 :]
                if speaker_role_map.get(str(future.get("speaker_id") or "").strip()) in {"M", "C"}
            ),
            None,
        )
        token_count = len(words(text))
        if is_ack_text(text):
            if prev_conv == "M":
                labels.append("C")
            elif prev_conv == "C":
                labels.append("M")
            elif next_conv in {"M", "C"}:
                labels.append(str(next_conv))
            else:
                labels.append("C")
            continue
        if prev_conv and next_conv and prev_conv == next_conv:
            labels.append(prev_conv)
            continue
        if token_count <= 3:
            if prev_conv == "M":
                labels.append("C")
            elif prev_conv == "C":
                labels.append("M")
            else:
                labels.append("C")
            continue
        if prev_conv in {"M", "C"}:
            labels.append(prev_conv if token_count >= 7 else ("C" if prev_conv == "M" else "M"))
            continue
        if next_conv in {"M", "C"}:
            labels.append(str(next_conv))
            continue
        labels.append("M" if token_count >= 6 else "C")

    return labels


def write_book_style_docx_from_timestamped(
    source_path: Path,
    timestamped_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    entries = parse_timestamped_entries(timestamped_path)
    speaker_role_map, speaker_stats = aggregate_numbered_speaker_roles(entries)
    resolved_labels = resolve_timestamped_labels(entries, speaker_role_map)

    table_rows: list[tuple[str, str, str]] = []
    segment_counts = {"M": 0, "C": 0, "E": 0}
    timestamped_rows = 0
    numbered_rows = 0
    unlabeled_rows = 0

    for entry, speaker in zip(entries, resolved_labels):
        text = normalize_space(str(entry.get("text") or ""))
        if not text:
            continue
        timestamp_text = str(entry.get("timestamp") or "")
        if timestamp_text:
            timestamped_rows += 1
        if entry.get("speaker_id"):
            numbered_rows += 1
        else:
            unlabeled_rows += 1

        prefix = speaker if speaker in {"M", "C", "E"} else "E"
        segment_counts[prefix] += 1
        table_rows.append((timestamp_text, f"{prefix}: {text}", ""))

    doc = Document()
    table = doc.add_table(rows=1, cols=3)
    header_cells = table.rows[0].cells
    header_cells[0].text = "TIME STAMP"
    header_cells[1].text = "AUDIO TRANSCRIPT"
    header_cells[2].text = "ACTION TRANSCRIPT"

    for timestamp_text, audio_text, action_text in table_rows:
        row_cells = table.add_row().cells
        row_cells[0].text = timestamp_text
        row_cells[1].text = audio_text
        row_cells[2].text = action_text

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output_path)
    return {
        "source_path": str(source_path),
        "timestamp_source_path": str(timestamped_path),
        "converted_path": str(output_path),
        "source_paragraph_count": len(extract_body_paragraphs(load_docx_root(source_path))),
        "converted_row_count": len(table_rows),
        "mom_segment_count": segment_counts["M"],
        "child_segment_count": segment_counts["C"],
        "other_segment_count": segment_counts["E"],
        "estimated_total_seconds": np.nan,
        "used_real_timestamps": True,
        "timestamped_rows": timestamped_rows,
        "numbered_speaker_rows": numbered_rows,
        "unlabeled_timestamp_rows": unlabeled_rows,
        "speaker_role_map": json.dumps(speaker_role_map, sort_keys=True),
        "speaker_role_stats": json.dumps(speaker_stats, sort_keys=True),
    }


def write_book_style_docx(
    source_path: Path,
    output_path: Path,
    timestamp_mode: str,
    timestamped_path: Path | None = None,
) -> dict[str, Any]:
    if timestamped_path is not None and timestamped_path.exists():
        return write_book_style_docx_from_timestamped(
            source_path=source_path,
            timestamped_path=timestamped_path,
            output_path=output_path,
        )

    paragraphs = extract_body_paragraphs(load_docx_root(source_path))
    table_rows: list[tuple[str, str, str]] = []
    segment_counts = {"M": 0, "C": 0, "E": 0}
    estimated_total_seconds = 0.0
    current_timestamp_seconds = 0.0

    for paragraph in paragraphs:
        audio_text, counts, estimated_seconds = paragraph_to_audio_segments(paragraph)
        if not audio_text:
            continue
        for key, value in counts.items():
            segment_counts[key] += value
        timestamp_text = ""
        if timestamp_mode == "estimated":
            timestamp_text = format_timestamp_from_seconds(current_timestamp_seconds)
            current_timestamp_seconds += estimated_seconds
            estimated_total_seconds = current_timestamp_seconds
        table_rows.append((timestamp_text, audio_text, ""))

    doc = Document()
    table = doc.add_table(rows=1, cols=3)
    header_cells = table.rows[0].cells
    header_cells[0].text = "TIME STAMP"
    header_cells[1].text = "AUDIO TRANSCRIPT"
    header_cells[2].text = "ACTION TRANSCRIPT"

    for timestamp_text, audio_text, action_text in table_rows:
        row_cells = table.add_row().cells
        row_cells[0].text = timestamp_text
        row_cells[1].text = audio_text
        row_cells[2].text = action_text

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output_path)
    return {
        "source_path": str(source_path),
        "timestamp_source_path": "",
        "converted_path": str(output_path),
        "source_paragraph_count": len(paragraphs),
        "converted_row_count": len(table_rows),
        "mom_segment_count": segment_counts["M"],
        "child_segment_count": segment_counts["C"],
        "other_segment_count": segment_counts["E"],
        "estimated_total_seconds": estimated_total_seconds if timestamp_mode == "estimated" else np.nan,
        "used_real_timestamps": False,
        "timestamped_rows": 0,
        "numbered_speaker_rows": 0,
        "unlabeled_timestamp_rows": 0,
        "speaker_role_map": "",
        "speaker_role_stats": "",
    }


def load_block_rows(args: argparse.Namespace) -> pd.DataFrame:
    raw = pd.read_excel(
        Path(args.scores_path),
        sheet_name=args.scores_sheet,
        header=args.scores_header_row,
    ).copy()
    usable = raw[raw["Availability"].astype(str).str.strip().str.lower() == "usable"].copy()

    ccm = usable[
        (usable["Cohort"].astype(str).str.upper() == "CCM")
        & (usable["Task"].astype(str).str.upper() == "BLOCK")
        & usable["Transcript_Name"].notna()
    ].copy()
    ccm["ID"] = ccm["ID"].map(_normalize_id_text)
    ccm["Transcription File"] = ccm["Transcript_Name"].astype(str).str.strip()

    kfp = usable[
        (usable["Cohort"].astype(str).str.upper() == "KFP")
        & usable["Dyad"].isin([3, 4])
        & usable["sibnumber"].notna()
    ].copy()
    kfp["ID"] = kfp["ID"].map(_normalize_id_text)
    kfp["Transcription File"] = kfp.apply(
        lambda row: f"{row['ID']}_S{int(row['sibnumber'])}_Block.docx",
        axis=1,
    )

    keep_cols = [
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
    frame = pd.concat([ccm[keep_cols], kfp[keep_cols]], ignore_index=True)
    frame["source_row_id"] = frame["Full_ID_Name"].astype(str)
    frame["family_id_norm"] = frame["ID"].map(normalize_family_id)
    frame["transcription_key_norm"] = frame["Transcription File"].map(normalize_transcription_key)
    frame = frame[frame["family_id_norm"].astype(str).str.len() > 0].copy()
    frame = frame.reset_index(drop=True)
    return frame


def convert_block_transcripts(args: argparse.Namespace, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    source_index = build_docx_index([Path(args.ccm_docx_root), Path(args.kfp_docx_root)])
    converted_root = Path(args.converted_root)

    manifest_rows: list[dict[str, Any]] = []
    transcript_map: dict[str, Path] = {}

    unique_transcripts = (
        frame[["Cohort", "Transcription File", "transcription_key_norm"]]
        .drop_duplicates()
        .sort_values(["Cohort", "Transcription File"])
        .rename(
            columns={
                "Cohort": "cohort",
                "Transcription File": "transcription_file",
            }
        )
    )

    for row in unique_transcripts.itertuples(index=False):
        source_path = source_index.get(row.transcription_key_norm)
        if source_path is None:
            raise FileNotFoundError(f"Missing source block transcript for {row.transcription_file}")
        cohort_dir = converted_root / str(row.cohort).upper()
        converted_path = cohort_dir / Path(str(row.transcription_file)).with_suffix(".docx").name
        timestamped_path = None
        if str(row.cohort).upper() == "KFP":
            candidate = source_path.with_name(f"{source_path.stem}_ts.docx")
            if candidate.exists():
                timestamped_path = candidate

        if args.force_reconvert_docx or not converted_path.exists():
            stats = write_book_style_docx(
                source_path=source_path,
                output_path=converted_path,
                timestamp_mode=args.timestamp_mode,
                timestamped_path=timestamped_path,
            )
        else:
            stats = {
                "source_path": str(source_path),
                "timestamp_source_path": str(timestamped_path) if timestamped_path else "",
                "converted_path": str(converted_path),
                "source_paragraph_count": np.nan,
                "converted_row_count": np.nan,
                "mom_segment_count": np.nan,
                "child_segment_count": np.nan,
                "other_segment_count": np.nan,
                "estimated_total_seconds": np.nan,
                "used_real_timestamps": bool(timestamped_path),
                "timestamped_rows": np.nan,
                "numbered_speaker_rows": np.nan,
                "unlabeled_timestamp_rows": np.nan,
                "speaker_role_map": "",
                "speaker_role_stats": "",
            }

        stats["Cohort"] = str(row.cohort).upper()
        stats["Transcription File"] = str(row.transcription_file)
        manifest_rows.append(stats)
        transcript_map[row.transcription_key_norm] = converted_path

    converted_frame = frame.copy()
    converted_frame["converted_docx_path"] = converted_frame["transcription_key_norm"].map(transcript_map)
    missing_converted = converted_frame["converted_docx_path"].isna().sum()
    if missing_converted:
        raise FileNotFoundError(f"Missing converted DOCX paths for {missing_converted} rows.")

    manifest_df = pd.DataFrame(manifest_rows)
    return converted_frame, manifest_df


def build_converted_features(args: argparse.Namespace, frame: pd.DataFrame) -> pd.DataFrame:
    cache_path = Path(args.features_cache)
    if cache_path.exists() and not args.force_reconvert_docx:
        cached = pd.read_csv(cache_path)
        merged = cached.merge(
            frame[
                [
                    "source_row_id",
                    "Cohort",
                    "ID",
                    "Task",
                    "Dyad",
                    "sibnumber",
                    "Transcription File",
                    "RIFL_Total",
                    *RIFL_ITEM_COLS,
                ]
            ],
            on="source_row_id",
            how="inner",
            suffixes=("", "_score"),
        )
        for col in ["Cohort", "ID", "Task", "Dyad", "sibnumber", "Transcription File", "RIFL_Total", *RIFL_ITEM_COLS]:
            score_col = f"{col}_score"
            if score_col in merged.columns:
                if col in merged.columns:
                    merged[col] = merged[score_col].combine_first(merged[col])
                else:
                    merged[col] = merged[score_col]
                merged = merged.drop(columns=[score_col])
        return merged.reset_index(drop=True)

    records: list[dict[str, Any]] = []
    for row in frame.itertuples(index=False):
        feats = transcript_features_from_docx(Path(row.converted_docx_path), task_is_book=0)
        records.append(feats)

    feature_frame = pd.concat([frame.reset_index(drop=True), pd.DataFrame(records)], axis=1)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    selected_cols = [
        "source_row_id",
        "Full_ID_Name",
        "Cohort",
        "ID",
        "Task",
        "Dyad",
        "sibnumber",
        "Transcription File",
        "transcription_key_norm",
        "family_id_norm",
        "converted_docx_path",
        "canonical_sequence",
    ] + [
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
    feature_frame.loc[:, selected_cols].to_csv(cache_path, index=False)
    return feature_frame


def run_slice(
    *,
    slice_name: str,
    frame: pd.DataFrame,
    distil_embeddings: np.ndarray,
    longformer_embeddings: np.ndarray,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    numeric_fold_df, numeric_summary_df = nested_group_cv_evaluate(
        frame=frame.reset_index(drop=True),
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
    )
    distil_fold_df, distil_summary = nested_group_cv_linear(
        frame=frame.reset_index(drop=True),
        X=distil_embeddings.astype(np.float32),
        feature_set_name="distilbert_frozen",
        feature_type="embedding",
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
        n_jobs=args.n_jobs,
    )
    longformer_fold_df, longformer_summary = nested_group_cv_linear(
        frame=frame.reset_index(drop=True),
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
    return leaderboard, {
        "numeric": numeric_fold_df,
        "distilbert": distil_fold_df,
        "longformer": longformer_fold_df,
    }


def main() -> None:
    args = parse_args()
    set_global_determinism(SEED)

    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    print("====================================================================")
    print("BLOCK TO BOOK-STYLE CONVERSION EXPERIMENT")
    print("====================================================================")
    print(f"Device: {device}")
    print(f"Seed: {SEED}")
    print()

    block_rows = load_block_rows(args)
    converted_rows, manifest_df = convert_block_transcripts(args, block_rows)
    manifest_df.to_csv(output_dir / "conversion_manifest.csv", index=False)
    feature_frame = build_converted_features(args, converted_rows).reset_index(drop=True)
    feature_frame["embedding_text"] = feature_frame["canonical_sequence"].fillna("").astype(str).map(clean_for_embedding)

    print(f"Rows: {len(feature_frame)} | Families: {feature_frame['family_id_norm'].nunique()}")
    print(f"Cohorts: {feature_frame['Cohort'].astype(str).str.upper().value_counts().to_dict()}")
    print()

    ids = feature_frame["transcription_key_norm"].astype(str).tolist()
    texts = feature_frame["embedding_text"].astype(str).tolist()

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

    slice_masks = {
        "ccm_block_bookstyle": feature_frame["Cohort"].astype(str).str.upper() == "CCM",
        "kfp_block_bookstyle": feature_frame["Cohort"].astype(str).str.upper() == "KFP",
        "ccm_kfp_block_bookstyle": pd.Series(True, index=feature_frame.index),
    }

    all_leaderboards: list[pd.DataFrame] = []
    slice_rows: dict[str, int] = {}
    slice_families: dict[str, int] = {}

    for slice_name, mask in slice_masks.items():
        subset = feature_frame.loc[mask].copy().reset_index(drop=True)
        subset_idx = feature_frame.index[mask].to_numpy()
        subset_distil = distil_embeddings[subset_idx]
        subset_longformer = longformer_embeddings[subset_idx]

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
        slice_rows[slice_name] = int(len(subset))
        slice_families[slice_name] = int(subset["family_id_norm"].nunique())
        print(leaderboard.to_string(index=False))
        print()

    combined = pd.concat(all_leaderboards, ignore_index=True)
    combined.to_csv(output_dir / "all_slice_leaderboards.csv", index=False)

    metadata = {
        "device": str(device),
        "rows_evaluated_full_frame": int(len(feature_frame)),
        "unique_families_full_frame": int(feature_frame["family_id_norm"].nunique()),
        "slice_rows": slice_rows,
        "slice_families": slice_families,
        "converted_root": str(Path(args.converted_root)),
        "conversion_notes": [
            "Block transcripts were rewritten into book-style 3-column DOCX tables.",
            "KFP transcripts used paired *_Block_ts.docx files when available to recover real timestamps and diarized speaker turns.",
            "CCM transcripts still relied on heuristic speaker reconstruction because no paired timestamped block transcripts were available.",
            "TIME STAMP cells used real timestamps when available; otherwise they were left blank or estimated from turn length depending on timestamp mode.",
            "ACTION TRANSCRIPT cells were left blank because source block transcripts lacked reliable action annotations.",
            "Audio speaker prefixes were resolved as M:, C:, or E: from timestamped speaker IDs when available and heuristically otherwise.",
        ],
        "timestamp_mode": args.timestamp_mode,
    }
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, sort_keys=True)

    print(f"Saved converted transcripts under: {Path(args.converted_root)}")
    print(f"Saved combined leaderboard: {output_dir / 'all_slice_leaderboards.csv'}")
    print(f"Saved metadata: {output_dir / 'run_metadata.json'}")


if __name__ == "__main__":
    main()
