#!/usr/bin/env python3
"""Frozen-encoder transcript-level regression baselines with linear heads only.

This script runs leakage-safe nested grouped CV (outer 5, inner 4 by default)
for transcript-level RIFL_Total prediction using:
1) SBERT frozen embeddings
2) DistilBERT frozen embeddings
3) Lightweight engineered diagnostics (style/dynamics/LIWC-proxy)

Hard constraints enforced:
- No transformer fine-tuning (encoders run in eval + torch.no_grad()).
- Linear regression heads only (Ridge/ElasticNet).
- All fitted preprocessing (imputer/scaler + model) is inside inner-CV selection.
- Family-level grouping preserved for both outer and inner CV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import random
import re
import warnings
from pathlib import Path
from typing import Any
from typing import Iterable
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from joblib import parallel_backend
from sentence_transformers import SentenceTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel
from transformers import AutoTokenizer

from rifl_baseline import RIFL_ITEM_COLS
from rifl_baseline import build_docx_index
from rifl_baseline import compute_target_with_fold_safe_imputation
from rifl_baseline import normalize_family_id
from rifl_baseline import normalize_transcription_key
from rifl_baseline import resolve_docx_path
from rifl_baseline import transcript_features_from_docx

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning, message="Singular matrix in solving dual problem.*")

SEED = 42
SBERT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DISTIL_MODEL_NAME = "distilbert-base-uncased"

NUMERIC_FEATURES = [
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

PRONOUN_GROUPS = {
    "pronoun_i_rate": {"i", "me", "my", "mine", "myself"},
    "pronoun_we_rate": {"we", "us", "our", "ours", "ourselves"},
    "pronoun_you_rate": {"you", "your", "yours", "yourself", "yourselves"},
    "pronoun_they_rate": {"they", "them", "their", "theirs", "themselves"},
}

LIWC_PROXY_LEXICONS = {
    "liwc_proxy_joy_rate": {
        "happy",
        "joy",
        "smile",
        "laugh",
        "fun",
        "love",
        "excited",
        "glad",
        "play",
        "celebrate",
    },
    "liwc_proxy_sadness_rate": {
        "sad",
        "cry",
        "lonely",
        "upset",
        "tears",
        "hurt",
        "mad",
        "afraid",
        "scared",
        "sorry",
    },
    "liwc_proxy_anger_rate": {
        "angry",
        "mad",
        "annoyed",
        "frustrated",
        "yell",
        "shout",
        "stop",
        "no",
        "mean",
        "fight",
    },
    "liwc_proxy_fear_rate": {
        "afraid",
        "fear",
        "scared",
        "worry",
        "worried",
        "nervous",
        "danger",
        "careful",
        "panic",
        "alone",
    },
    "liwc_proxy_social_rate": {
        "mom",
        "mother",
        "child",
        "baby",
        "friend",
        "family",
        "hug",
        "together",
        "help",
        "share",
    },
    "liwc_proxy_cognitive_rate": {
        "think",
        "know",
        "because",
        "maybe",
        "guess",
        "remember",
        "understand",
        "learn",
        "why",
        "how",
    },
}

TIME_TOKEN_RE = re.compile(r"\[TIME\s+(\d{2}):(\d{2})\]")
CANONICAL_TOKEN_RE = re.compile(r"\[(TIME\s+\d{2}:\d{2}|MOM|CHILD|OTHER|UNKNOWN|ACTION)\]")
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-path", default="data/score_sheets/Combined_Tracking_with_Scores.xlsx")
    parser.add_argument("--scores-sheet", default="Combined_Data")
    parser.add_argument("--docx-dir", default="data/transcripts/with_scores/Transcriptions_DOCX")
    parser.add_argument("--features-cache", default="outputs/baseline/transcript_features.csv")
    parser.add_argument("--output-dir", default="outputs/frozen_encoder")
    parser.add_argument("--cache-dir", default="outputs/frozen_encoder/cache")
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=4)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--sbert-batch-size", type=int, default=32)
    parser.add_argument("--distil-window", type=int, default=510)
    parser.add_argument("--distil-stride", type=int, default=128)
    parser.add_argument("--distil-window-batch-size", type=int, default=16)
    parser.add_argument("--force-recompute-embeddings", action="store_true")
    return parser.parse_args()


def set_global_determinism(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    np.seterr(all="ignore")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def text_sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def model_cache_path(cache_dir: Path, model_name: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name)
    return cache_dir / f"{safe}_embeddings.pkl"


def load_embedding_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open("rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, dict):
        return {}
    return payload


def save_embedding_cache(path: Path, cache: dict[str, dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("wb") as f:
        pickle.dump(cache, f)


def clean_for_embedding(canonical_sequence: str) -> str:
    text = canonical_sequence
    text = re.sub(r"\[TIME\s+\d{2}:\d{2}\]", " ", text)
    text = text.replace("[ACTION]", " ")
    text = text.replace("[MOM]", " Parent: ")
    text = text.replace("[CHILD]", " Child: ")
    text = text.replace("[OTHER]", " Speaker: ")
    text = text.replace("[UNKNOWN]", " Speaker: ")
    return normalize_space(text)


def sentence_split(text: str) -> list[str]:
    # Fast regex split without external dependencies.
    text = normalize_space(text)
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_sentences_for_sbert(
    text: str,
    tokenizer: Any,
    min_sentences: int = 3,
    target_sentences: int = 4,
    max_sentences: int = 5,
    max_tokens: int = 220,
) -> list[str]:
    sents = sentence_split(text)
    if not sents:
        return [text] if text else []

    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sent in sents:
        sent_ids = tokenizer.encode(sent, add_special_tokens=False)
        sent_tokens = len(sent_ids)
        should_flush = False
        if current:
            if len(current) >= max_sentences:
                should_flush = True
            elif len(current) >= target_sentences and len(current) >= min_sentences:
                should_flush = True
            elif current_tokens + sent_tokens > max_tokens and len(current) >= 1:
                should_flush = True
        if should_flush:
            chunks.append(" ".join(current))
            current = [sent]
            current_tokens = sent_tokens
        else:
            current.append(sent)
            current_tokens += sent_tokens
    if current:
        chunks.append(" ".join(current))
    return chunks


def sbert_transcript_embedding(
    model: SentenceTransformer,
    text: str,
    batch_size: int,
) -> np.ndarray:
    tokenizer = model.tokenizer
    chunks = chunk_sentences_for_sbert(text=text, tokenizer=tokenizer)
    if not chunks:
        dim = int(model.get_sentence_embedding_dimension())
        return np.zeros(dim, dtype=np.float32)
    vectors = model.encode(
        chunks,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=False,
        convert_to_numpy=True,
    )
    return vectors.mean(axis=0).astype(np.float32)


def build_sbert_embeddings(
    ids: Sequence[str],
    texts: Sequence[str],
    cache_dir: Path,
    device: torch.device,
    batch_size: int,
    force_recompute: bool,
) -> np.ndarray:
    cache_path = model_cache_path(cache_dir, SBERT_MODEL_NAME)
    cache = {} if force_recompute else load_embedding_cache(cache_path)
    needed = []
    for tid, text in zip(ids, texts):
        h = text_sha1(text)
        entry = cache.get(tid)
        if not entry or entry.get("sha1") != h:
            needed.append((tid, text, h))

    if needed:
        print(f"[SBERT] Computing {len(needed)} uncached transcript embeddings...")
        model = SentenceTransformer(SBERT_MODEL_NAME, device=str(device))
        model.eval()
        with torch.no_grad():
            for idx, (tid, text, h) in enumerate(needed, start=1):
                vec = sbert_transcript_embedding(model=model, text=text, batch_size=batch_size)
                cache[tid] = {"sha1": h, "vector": vec}
                if idx % 25 == 0 or idx == len(needed):
                    print(f"[SBERT] {idx}/{len(needed)} complete")
        save_embedding_cache(cache_path, cache)
        print(f"[SBERT] Cache saved: {cache_path}")
    else:
        print("[SBERT] All embeddings loaded from cache.")

    vectors: list[np.ndarray] = []
    for tid in ids:
        vec = cache[tid]["vector"]
        vectors.append(np.asarray(vec, dtype=np.float32))
    return np.vstack(vectors)


def distil_window_embeddings(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    text: str,
    device: torch.device,
    window_size: int,
    stride: int,
    window_batch_size: int,
) -> np.ndarray:
    encoded = tokenizer(text, add_special_tokens=False, truncation=False)
    token_ids = encoded.get("input_ids", [])
    hidden_size = int(model.config.hidden_size)
    if not token_ids:
        return np.zeros(hidden_size, dtype=np.float32)

    max_window = max(8, min(window_size, int(tokenizer.model_max_length) - 2))
    step = max(1, max_window - stride)

    windows: list[dict[str, list[int]]] = []
    for start in range(0, len(token_ids), step):
        chunk_ids = token_ids[start : start + max_window]
        if not chunk_ids:
            continue
        window = tokenizer.prepare_for_model(
            chunk_ids,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=True,
        )
        windows.append(
            {
                "input_ids": window["input_ids"],
                "attention_mask": window["attention_mask"],
            }
        )
        if start + max_window >= len(token_ids):
            break

    if not windows:
        return np.zeros(hidden_size, dtype=np.float32)

    pooled_windows: list[np.ndarray] = []
    with torch.no_grad():
        for b_start in range(0, len(windows), window_batch_size):
            b_end = b_start + window_batch_size
            batch_items = windows[b_start:b_end]
            batch = tokenizer.pad(batch_items, return_tensors="pt")
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            hidden = outputs.last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            summed = (hidden * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp(min=1.0)
            pooled = (summed / denom).cpu().numpy().astype(np.float32)
            pooled_windows.extend([row for row in pooled])

    return np.vstack(pooled_windows).mean(axis=0).astype(np.float32)


def build_distil_embeddings(
    ids: Sequence[str],
    texts: Sequence[str],
    cache_dir: Path,
    device: torch.device,
    window_size: int,
    stride: int,
    window_batch_size: int,
    force_recompute: bool,
) -> np.ndarray:
    cache_path = model_cache_path(cache_dir, DISTIL_MODEL_NAME)
    cache = {} if force_recompute else load_embedding_cache(cache_path)
    needed = []
    for tid, text in zip(ids, texts):
        h = text_sha1(text)
        entry = cache.get(tid)
        if not entry or entry.get("sha1") != h:
            needed.append((tid, text, h))

    if needed:
        print(f"[DistilBERT] Computing {len(needed)} uncached transcript embeddings...")
        tokenizer = AutoTokenizer.from_pretrained(DISTIL_MODEL_NAME)
        model = AutoModel.from_pretrained(DISTIL_MODEL_NAME)
        model.to(device)
        model.eval()
        for idx, (tid, text, h) in enumerate(needed, start=1):
            vec = distil_window_embeddings(
                model=model,
                tokenizer=tokenizer,
                text=text,
                device=device,
                window_size=window_size,
                stride=stride,
                window_batch_size=window_batch_size,
            )
            cache[tid] = {"sha1": h, "vector": vec}
            if idx % 10 == 0 or idx == len(needed):
                print(f"[DistilBERT] {idx}/{len(needed)} complete")
        save_embedding_cache(cache_path, cache)
        print(f"[DistilBERT] Cache saved: {cache_path}")
    else:
        print("[DistilBERT] All embeddings loaded from cache.")

    vectors: list[np.ndarray] = []
    for tid in ids:
        vec = cache[tid]["vector"]
        vectors.append(np.asarray(vec, dtype=np.float32))
    return np.vstack(vectors)


def estimate_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    vowels = "aeiouy"
    groups = 0
    prev_is_vowel = False
    for ch in w:
        is_vowel = ch in vowels
        if is_vowel and not prev_is_vowel:
            groups += 1
        prev_is_vowel = is_vowel
    if w.endswith("e") and groups > 1:
        groups -= 1
    return max(1, groups)


def flesch_reading_ease_proxy(text: str) -> float:
    sentence_count = max(1, len(sentence_split(text)))
    token_list = words(text)
    word_count = max(1, len(token_list))
    syllables = sum(estimate_syllables(tok) for tok in token_list)
    asl = word_count / sentence_count
    asw = syllables / word_count
    return 206.835 - 1.015 * asl - 84.6 * asw


def build_style_features(texts: Sequence[str]) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for text in texts:
        sents = sentence_split(text)
        token_list = words(text)
        token_count = len(token_list)
        sent_count = len(sents)
        avg_sentence_len = float(token_count / max(sent_count, 1))
        avg_word_len = float(np.mean([len(t) for t in token_list])) if token_list else 0.0
        ttr = float(len(set(token_list)) / max(token_count, 1))
        punctuation_counts = {
            "punct_exclaim_rate": text.count("!") / max(token_count, 1),
            "punct_question_rate": text.count("?") / max(token_count, 1),
            "punct_comma_rate": text.count(",") / max(token_count, 1),
            "punct_period_rate": text.count(".") / max(token_count, 1),
        }
        pronoun_feats = {}
        token_set_counts = {}
        for token in token_list:
            token_set_counts[token] = token_set_counts.get(token, 0) + 1
        for name, vocab in PRONOUN_GROUPS.items():
            count = sum(token_set_counts.get(w, 0) for w in vocab)
            pronoun_feats[name] = count / max(token_count, 1)

        stopword_count = sum(1 for token in token_list if token in ENGLISH_STOP_WORDS)
        stopword_ratio = stopword_count / max(token_count, 1)
        flesch = flesch_reading_ease_proxy(text)

        row = {
            "style_avg_sentence_length": avg_sentence_len,
            "style_avg_word_length": avg_word_len,
            "style_type_token_ratio": ttr,
            "style_stopword_ratio": stopword_ratio,
            "style_flesch_reading_ease": flesch,
        }
        row.update(punctuation_counts)
        row.update(pronoun_feats)
        rows.append(row)
    return pd.DataFrame(rows)


def parse_canonical_turns(canonical: str) -> list[dict[str, Any]]:
    parts = CANONICAL_TOKEN_RE.split(canonical)
    current_time: float | None = None
    turns: list[dict[str, Any]] = []
    for idx in range(1, len(parts), 2):
        token = parts[idx]
        content = normalize_space(parts[idx + 1]) if idx + 1 < len(parts) else ""
        if token.startswith("TIME "):
            match = TIME_TOKEN_RE.search(f"[{token}]")
            if match:
                minute = int(match.group(1))
                second = int(match.group(2))
                current_time = float(minute * 60 + second)
            continue
        if token == "ACTION":
            continue
        if token not in {"MOM", "CHILD", "OTHER", "UNKNOWN"}:
            continue
        wc = len(words(content))
        q_count = content.count("?")
        turns.append(
            {
                "speaker": token,
                "word_count": wc,
                "question_count": q_count,
                "timestamp": current_time,
            }
        )
    return turns


def build_dynamics_features(canonical_sequences: Sequence[str]) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for canonical in canonical_sequences:
        turns = [t for t in parse_canonical_turns(canonical) if t["speaker"] in {"MOM", "CHILD"}]
        turn_count = len(turns)
        switches = 0
        latencies: list[float] = []
        short_turns = 0
        mom_words = 0
        child_words = 0
        mom_turn_lengths: list[int] = []
        child_turn_lengths: list[int] = []
        mom_questions = 0
        child_questions = 0

        for idx, turn in enumerate(turns):
            wc = int(turn["word_count"])
            if wc <= 2:
                short_turns += 1
            if turn["speaker"] == "MOM":
                mom_words += wc
                mom_turn_lengths.append(wc)
                mom_questions += int(turn["question_count"])
            elif turn["speaker"] == "CHILD":
                child_words += wc
                child_turn_lengths.append(wc)
                child_questions += int(turn["question_count"])

            if idx > 0:
                prev = turns[idx - 1]
                if prev["speaker"] != turn["speaker"]:
                    switches += 1
                    if prev["timestamp"] is not None and turn["timestamp"] is not None:
                        delta = float(turn["timestamp"] - prev["timestamp"])
                        if delta >= 0:
                            latencies.append(delta)

        total_words = mom_words + child_words
        row = {
            "dyn_turn_count": float(turn_count),
            "dyn_turn_taking_ratio": float(switches / max(turn_count - 1, 1)),
            "dyn_mom_mean_turn_len": float(np.mean(mom_turn_lengths)) if mom_turn_lengths else 0.0,
            "dyn_child_mean_turn_len": float(np.mean(child_turn_lengths)) if child_turn_lengths else 0.0,
            "dyn_interruptions_proxy_rate": float(short_turns / max(turn_count, 1)),
            "dyn_mom_question_rate": float(mom_questions / max(mom_words, 1)),
            "dyn_child_question_rate": float(child_questions / max(child_words, 1)),
            "dyn_parent_child_word_ratio": float(mom_words / max(child_words, 1)),
            "dyn_mean_response_latency": float(np.mean(latencies)) if latencies else np.nan,
            "dyn_total_words_mom_child": float(total_words),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def build_liwc_proxy_features(texts: Sequence[str]) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for text in texts:
        token_list = words(text)
        token_count = max(len(token_list), 1)
        counts: dict[str, int] = {}
        for token in token_list:
            counts[token] = counts.get(token, 0) + 1
        row: dict[str, float] = {}
        for feat_name, lexicon in LIWC_PROXY_LEXICONS.items():
            hits = sum(counts.get(w, 0) for w in lexicon)
            row[feat_name] = hits / token_count
        row["liwc_proxy_affect_total_rate"] = (
            row["liwc_proxy_joy_rate"]
            + row["liwc_proxy_sadness_rate"]
            + row["liwc_proxy_anger_rate"]
            + row["liwc_proxy_fear_rate"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _build_features_from_docx(scores: pd.DataFrame, docx_dir: Path) -> pd.DataFrame:
    work = scores.copy()
    work["transcription_key_norm"] = work["Transcription File"].map(normalize_transcription_key)
    work["family_id_norm"] = work["ID"].map(normalize_family_id)

    docx_index = build_docx_index(docx_dir)
    work["docx_path"] = work["transcription_key_norm"].map(lambda key: resolve_docx_path(key, docx_index))
    missing = work[work["docx_path"].isna()]["Transcription File"].tolist()
    if missing:
        preview = ", ".join(missing[:10])
        raise FileNotFoundError(f"Missing transcripts for {len(missing)} rows. Examples: {preview}")

    records: list[dict[str, Any]] = []
    for row in work.itertuples(index=False):
        task_is_book = 1 if str(row.Task).strip().upper() == "BOOK" else 0
        feats = transcript_features_from_docx(Path(row.docx_path), task_is_book=task_is_book)
        records.append(feats)
    return pd.concat([work.reset_index(drop=True), pd.DataFrame(records)], axis=1)


def load_transcript_frame(args: argparse.Namespace) -> pd.DataFrame:
    scores = pd.read_excel(args.scores_path, sheet_name=args.scores_sheet).copy()
    keep_cols = ["Transcription File", "ID", "Task", "RIFL_Total"] + RIFL_ITEM_COLS
    scores = scores[keep_cols].copy()

    cache_path = Path(args.features_cache)
    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        frame = cached.merge(scores, on="Transcription File", how="left", suffixes=("", "_score"))
        for col in ["ID", "Task", "RIFL_Total", *RIFL_ITEM_COLS]:
            score_col = f"{col}_score"
            if score_col in frame.columns:
                if col in frame.columns:
                    frame[col] = frame[score_col].combine_first(frame[col])
                else:
                    frame[col] = frame[score_col]
                frame = frame.drop(columns=[score_col])
    else:
        frame = _build_features_from_docx(scores=scores, docx_dir=Path(args.docx_dir))
        selected = [
            "Transcription File",
            "ID",
            "Task",
            "transcription_key_norm",
            "family_id_norm",
            "canonical_sequence",
        ] + NUMERIC_FEATURES
        ensure_dir(cache_path.parent)
        frame.loc[:, selected].to_csv(cache_path, index=False)

    if "transcription_key_norm" not in frame.columns:
        frame["transcription_key_norm"] = frame["Transcription File"].map(normalize_transcription_key)
    if "family_id_norm" not in frame.columns:
        frame["family_id_norm"] = frame["ID"].map(normalize_family_id)

    frame["canonical_sequence"] = frame["canonical_sequence"].fillna("").astype(str)
    frame["embedding_text"] = frame["canonical_sequence"].map(clean_for_embedding)

    for col in NUMERIC_FEATURES:
        if col not in frame.columns:
            frame[col] = np.nan

    frame = frame[frame["family_id_norm"].astype(str).str.len() > 0].copy()
    frame = frame.reset_index(drop=True)
    return frame


def linear_param_grid() -> list[dict[str, Any]]:
    ridge_alphas = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    enet_alphas = np.logspace(-4, 2, 7).tolist()
    return [
        {
            "model": [Ridge(solver="auto")],
            "model__alpha": ridge_alphas,
        },
        {
            "model": [ElasticNet(max_iter=60000, random_state=SEED)],
            "model__alpha": enet_alphas,
            "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
        },
    ]


def nested_group_cv_linear(
    frame: pd.DataFrame,
    X: np.ndarray,
    feature_set_name: str,
    feature_type: str,
    outer_splits: int,
    inner_splits: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    groups = frame["family_id_norm"].to_numpy()
    if len(np.unique(groups)) < outer_splits:
        raise ValueError("Not enough unique families for requested outer splits.")

    outer_cv = GroupKFold(n_splits=outer_splits)
    fold_rows: list[dict[str, Any]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X, groups=groups), start=1):
        train_groups = set(groups[train_idx].tolist())
        val_groups = set(groups[val_idx].tolist())
        if train_groups.intersection(val_groups):
            raise AssertionError(f"Family leakage detected in outer fold {fold_idx}.")

        y_train, y_val, _ = compute_target_with_fold_safe_imputation(frame, train_idx, val_idx)
        X_train = X[train_idx]
        X_val = X[val_idx]
        groups_train = groups[train_idx]

        pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler(with_mean=True)),
                ("model", Ridge()),
            ]
        )
        inner_cv = GroupKFold(n_splits=inner_splits)
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=linear_param_grid(),
            scoring="neg_mean_absolute_error",
            cv=inner_cv,
            n_jobs=n_jobs,
            refit=True,
            error_score=np.nan,
        )
        with parallel_backend("threading", n_jobs=n_jobs):
            search.fit(X_train, y_train, groups=groups_train)
        best = search.best_estimator_

        train_pred = best.predict(X_train)
        val_pred = best.predict(X_val)
        train_mae = float(mean_absolute_error(y_train, train_pred))
        val_mae = float(mean_absolute_error(y_val, val_pred))
        val_rmse = float(math.sqrt(mean_squared_error(y_val, val_pred)))
        val_r2 = float(r2_score(y_val, val_pred))
        selected_model = type(best.named_steps["model"]).__name__

        serializable_params: dict[str, Any] = {}
        for key, value in search.best_params_.items():
            if key == "model":
                serializable_params[key] = type(value).__name__
            elif isinstance(value, np.floating):
                serializable_params[key] = float(value)
            elif isinstance(value, np.integer):
                serializable_params[key] = int(value)
            else:
                serializable_params[key] = value

        fold_rows.append(
            {
                "feature_set": feature_set_name,
                "feature_type": feature_type,
                "fold": fold_idx,
                "train_n": int(len(train_idx)),
                "val_n": int(len(val_idx)),
                "train_mae": train_mae,
                "val_mae": val_mae,
                "val_rmse": val_rmse,
                "val_r2": val_r2,
                "overfit_gap_mae": float(train_mae - val_mae),
                "selected_model": selected_model,
                "best_params": json.dumps(serializable_params, sort_keys=True),
            }
        )

    fold_df = pd.DataFrame(fold_rows)
    selection_counts = fold_df["selected_model"].value_counts().to_dict()
    dominant_model = max(selection_counts, key=selection_counts.get)
    summary = {
        "model": dominant_model,
        "feature_set": feature_set_name,
        "feature_type": feature_type,
        "outer_MAE_mean": float(fold_df["val_mae"].mean()),
        "outer_MAE_std": float(fold_df["val_mae"].std(ddof=1)),
        "outer_RMSE_mean": float(fold_df["val_rmse"].mean()),
        "outer_R2_mean": float(fold_df["val_r2"].mean()),
        "overfit_gap_MAE": float(fold_df["overfit_gap_mae"].mean()),
        "selected_model_counts": json.dumps(selection_counts, sort_keys=True),
    }
    return fold_df, summary


def to_matrix(df: pd.DataFrame, prefix: str) -> tuple[np.ndarray, list[str]]:
    cols = [f"{prefix}_{idx}" for idx in range(df.shape[1])]
    return df.to_numpy(dtype=np.float32), cols


def build_feature_sets(frame: pd.DataFrame, sbert: np.ndarray, distil: np.ndarray) -> dict[str, dict[str, Any]]:
    numeric_df = frame[NUMERIC_FEATURES].copy()
    style_df = build_style_features(frame["embedding_text"].tolist())
    dynamics_df = build_dynamics_features(frame["canonical_sequence"].tolist())
    liwc_df = build_liwc_proxy_features(frame["embedding_text"].tolist())

    numeric_mat = numeric_df.to_numpy(dtype=np.float32)
    style_mat = style_df.to_numpy(dtype=np.float32)
    dynamics_mat = dynamics_df.to_numpy(dtype=np.float32)
    liwc_mat = liwc_df.to_numpy(dtype=np.float32)

    return {
        "numeric_engineered": {"feature_type": "numeric", "X": numeric_mat},
        "sbert_frozen": {"feature_type": "embedding", "X": sbert},
        "distilbert_frozen": {"feature_type": "embedding", "X": distil},
        "style_only": {"feature_type": "style", "X": style_mat},
        "dynamics_only": {"feature_type": "dynamics", "X": dynamics_mat},
        "liwc_proxy_only": {"feature_type": "liwc_proxy", "X": liwc_mat},
        "sbert_plus_style": {"feature_type": "embedding+style", "X": np.hstack([sbert, style_mat])},
        "distilbert_plus_style": {"feature_type": "embedding+style", "X": np.hstack([distil, style_mat])},
        "sbert_plus_dynamics": {
            "feature_type": "embedding+dynamics",
            "X": np.hstack([sbert, dynamics_mat]),
        },
        "distilbert_plus_dynamics": {
            "feature_type": "embedding+dynamics",
            "X": np.hstack([distil, dynamics_mat]),
        },
        "sbert_plus_liwc_proxy": {
            "feature_type": "embedding+liwc_proxy",
            "X": np.hstack([sbert, liwc_mat]),
        },
        "distilbert_plus_liwc_proxy": {
            "feature_type": "embedding+liwc_proxy",
            "X": np.hstack([distil, liwc_mat]),
        },
    }


def load_existing_family_baseline() -> dict[str, float] | None:
    summary_path = Path("outputs/optimized/model_summary.csv")
    if not summary_path.exists():
        return None
    summary = pd.read_csv(summary_path)
    if summary.empty:
        return None
    row = summary.sort_values("val_mae_mean").iloc[0]
    return {
        "model": str(row.get("model", "unknown")),
        "mae": float(row.get("val_mae_mean", np.nan)),
        "rmse": float(row.get("val_rmse_mean", np.nan)),
        "r2": float(row.get("val_r2_mean", np.nan)),
    }


def feature_metric(results: pd.DataFrame, feature_set: str, metric: str) -> float | None:
    subset = results[results["feature_set"] == feature_set]
    if subset.empty:
        return None
    return float(subset.iloc[0][metric])


def delta_str(base: float | None, new: float | None, better_lower: bool = True) -> str:
    if base is None or new is None:
        return "n/a"
    delta = new - base
    direction = "improved" if (delta < 0 if better_lower else delta > 0) else "worsened"
    return f"{delta:+.4f} ({direction})"


def build_report_markdown(
    results_df: pd.DataFrame,
    existing_family_baseline: dict[str, float] | None,
) -> str:
    best_row = results_df.sort_values("outer_MAE_mean").iloc[0]
    lines: list[str] = []
    lines.append("# Frozen Encoder Transcript-Level Baselines")
    lines.append("")
    lines.append("## Protocol")
    lines.append("- Task: Transcript-level regression for `RIFL_Total`.")
    lines.append("- CV: Nested GroupKFold (outer=5, inner=4), grouped by normalized `family_id`.")
    lines.append("- Model heads: Ridge, ElasticNet (selected by inner-CV MAE only).")
    lines.append("- Encoders: frozen `all-MiniLM-L6-v2` and frozen `distilbert-base-uncased`.")
    lines.append("- Determinism: numpy/torch/python seeds set to 42.")
    lines.append("")
    lines.append("## Best Transcript-Level Result")
    lines.append(
        f"- Feature set: `{best_row['feature_set']}` | Selected head (dominant): `{best_row['model']}`"
    )
    lines.append(
        f"- Outer MAE: **{best_row['outer_MAE_mean']:.4f}** +/- {best_row['outer_MAE_std']:.4f}"
    )
    lines.append(f"- Outer RMSE: {best_row['outer_RMSE_mean']:.4f}")
    lines.append(f"- Outer R2: {best_row['outer_R2_mean']:.4f}")
    lines.append(f"- Overfit gap (train MAE - val MAE): {best_row['overfit_gap_MAE']:.4f}")
    lines.append("")
    lines.append("## Results Table")
    try:
        lines.append(results_df.to_markdown(index=False))
    except Exception:
        lines.append("```text")
        lines.append(results_df.to_string(index=False))
        lines.append("```")
    lines.append("")

    # Question 1: style markers
    sbert = feature_metric(results_df, "sbert_frozen", "outer_MAE_mean")
    distil = feature_metric(results_df, "distilbert_frozen", "outer_MAE_mean")
    sbert_style = feature_metric(results_df, "sbert_plus_style", "outer_MAE_mean")
    distil_style = feature_metric(results_df, "distilbert_plus_style", "outer_MAE_mean")
    style_only_mae = feature_metric(results_df, "style_only", "outer_MAE_mean")
    sbert_r2 = feature_metric(results_df, "sbert_frozen", "outer_R2_mean")
    distil_r2 = feature_metric(results_df, "distilbert_frozen", "outer_R2_mean")
    sbert_style_r2 = feature_metric(results_df, "sbert_plus_style", "outer_R2_mean")
    distil_style_r2 = feature_metric(results_df, "distilbert_plus_style", "outer_R2_mean")

    lines.append("## Research Question 1: Are linguistic style markers missing?")
    lines.append(
        "- Style feature proxy set: avg sentence length, avg word length, type-token ratio, punctuation rates, pronoun rates, stopword ratio, Flesch proxy."
    )
    lines.append(f"- `style_only` MAE: {style_only_mae:.4f}" if style_only_mae is not None else "- `style_only` MAE: n/a")
    lines.append(
        f"- `sbert_plus_style` vs `sbert_frozen` MAE delta: {delta_str(sbert, sbert_style, better_lower=True)}"
    )
    lines.append(
        f"- `distilbert_plus_style` vs `distilbert_frozen` MAE delta: {delta_str(distil, distil_style, better_lower=True)}"
    )
    if sbert_r2 is not None and sbert_style_r2 is not None:
        lines.append(
            f"- `sbert_plus_style` vs `sbert_frozen` R2 delta: {delta_str(sbert_r2, sbert_style_r2, better_lower=False)}"
        )
    if distil_r2 is not None and distil_style_r2 is not None:
        lines.append(
            f"- `distilbert_plus_style` vs `distilbert_frozen` R2 delta: {delta_str(distil_r2, distil_style_r2, better_lower=False)}"
        )
    style_helped = (
        (sbert is not None and sbert_style is not None and sbert_style < sbert)
        or (distil is not None and distil_style is not None and distil_style < distil)
    )
    lines.append(
        f"- Answer: {'Yes, style features added measurable signal.' if style_helped else 'No strong evidence that style features improved over embeddings.'}"
    )
    lines.append("")

    # Question 2: dynamics
    dynamics_only = feature_metric(results_df, "dynamics_only", "outer_MAE_mean")
    sbert_dyn = feature_metric(results_df, "sbert_plus_dynamics", "outer_MAE_mean")
    distil_dyn = feature_metric(results_df, "distilbert_plus_dynamics", "outer_MAE_mean")
    numeric_mae = feature_metric(results_df, "numeric_engineered", "outer_MAE_mean")

    lines.append("## Research Question 2: Are interaction dynamics captured well?")
    lines.append(
        "- Dynamics proxies: turn count, turn-taking ratio, speaker mean turn length, short-turn interruption proxy, question rates by speaker, parent/child word ratio, mean response latency."
    )
    if dynamics_only is not None:
        lines.append(f"- `dynamics_only` MAE: {dynamics_only:.4f}")
    lines.append(
        f"- `sbert_plus_dynamics` vs `sbert_frozen` MAE delta: {delta_str(sbert, sbert_dyn, better_lower=True)}"
    )
    lines.append(
        f"- `distilbert_plus_dynamics` vs `distilbert_frozen` MAE delta: {delta_str(distil, distil_dyn, better_lower=True)}"
    )
    if numeric_mae is not None and dynamics_only is not None:
        lines.append(
            f"- `dynamics_only` vs `numeric_engineered` MAE delta: {delta_str(numeric_mae, dynamics_only, better_lower=True)}"
        )
    dynamics_helped = (
        (sbert is not None and sbert_dyn is not None and sbert_dyn < sbert)
        or (distil is not None and distil_dyn is not None and distil_dyn < distil)
    )
    lines.append(
        f"- Answer: {'Dynamics features add signal on top of at least one embedding baseline.' if dynamics_helped else 'Dynamics proxies did not consistently add signal over embedding baselines.'}"
    )
    lines.append("")

    # Question 3: liwc proxy
    liwc_only = feature_metric(results_df, "liwc_proxy_only", "outer_MAE_mean")
    sbert_liwc = feature_metric(results_df, "sbert_plus_liwc_proxy", "outer_MAE_mean")
    distil_liwc = feature_metric(results_df, "distilbert_plus_liwc_proxy", "outer_MAE_mean")
    lines.append("## Research Question 3: Would LIWC-style features help?")
    lines.append(
        "- LIWC-proxy categories: joy, sadness, anger, fear, social, cognitive, and combined affect rate (open lexicon approximation)."
    )
    if liwc_only is not None:
        lines.append(f"- `liwc_proxy_only` MAE: {liwc_only:.4f}")
    lines.append(
        f"- `sbert_plus_liwc_proxy` vs `sbert_frozen` MAE delta: {delta_str(sbert, sbert_liwc, better_lower=True)}"
    )
    lines.append(
        f"- `distilbert_plus_liwc_proxy` vs `distilbert_frozen` MAE delta: {delta_str(distil, distil_liwc, better_lower=True)}"
    )
    liwc_helped = (
        (sbert is not None and sbert_liwc is not None and sbert_liwc < sbert)
        or (distil is not None and distil_liwc is not None and distil_liwc < distil)
    )
    lines.append(
        f"- Answer: {'LIWC-proxy features provided incremental value for at least one embedding setup.' if liwc_helped else 'LIWC-proxy features did not show consistent incremental gain.'}"
    )
    lines.append("")

    if existing_family_baseline is not None:
        lines.append("## Existing Numeric ElasticNet Baseline (Reference from prior run)")
        lines.append(
            "- Existing baseline source: `outputs/optimized/model_summary.csv` (family-level Book-only protocol)."
        )
        lines.append(
            f"- `{existing_family_baseline['model']}` | MAE={existing_family_baseline['mae']:.4f}, RMSE={existing_family_baseline['rmse']:.4f}, R2={existing_family_baseline['r2']:.4f}"
        )
        lines.append(
            "- Note: this reference is family-level and not directly comparable to transcript-level metrics."
        )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    set_global_determinism(SEED)

    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    ensure_dir(output_dir)
    ensure_dir(cache_dir)

    device = choose_device(args.device)
    print("====================================================================")
    print("FROZEN ENCODER TRANSCRIPT-LEVEL BASELINES (LINEAR HEADS ONLY)")
    print("====================================================================")
    print(f"Device: {device}")
    print(f"Seed: {SEED}")
    print(f"Outer folds: {args.outer_splits} | Inner folds: {args.inner_splits}")
    print()

    frame = load_transcript_frame(args)
    frame = frame.reset_index(drop=True)
    print(f"Rows: {len(frame)} | Families: {frame['family_id_norm'].nunique()}")
    print(f"Tasks: {frame['Task'].astype(str).str.upper().value_counts().to_dict()}")
    print()

    ids = frame["transcription_key_norm"].astype(str).tolist()
    texts = frame["embedding_text"].astype(str).tolist()

    sbert_embeddings = build_sbert_embeddings(
        ids=ids,
        texts=texts,
        cache_dir=cache_dir,
        device=device,
        batch_size=args.sbert_batch_size,
        force_recompute=args.force_recompute_embeddings,
    )
    print(f"[SBERT] Matrix shape: {sbert_embeddings.shape}")

    distil_embeddings = build_distil_embeddings(
        ids=ids,
        texts=texts,
        cache_dir=cache_dir,
        device=device,
        window_size=args.distil_window,
        stride=args.distil_stride,
        window_batch_size=args.distil_window_batch_size,
        force_recompute=args.force_recompute_embeddings,
    )
    print(f"[DistilBERT] Matrix shape: {distil_embeddings.shape}")
    print()

    feature_sets = build_feature_sets(frame=frame, sbert=sbert_embeddings, distil=distil_embeddings)
    all_fold_rows: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []

    for feature_set_name, payload in feature_sets.items():
        X = np.asarray(payload["X"], dtype=np.float32)
        feature_type = str(payload["feature_type"])
        print(f"[EVAL] {feature_set_name} | shape={X.shape}")
        fold_df, summary = nested_group_cv_linear(
            frame=frame,
            X=X,
            feature_set_name=feature_set_name,
            feature_type=feature_type,
            outer_splits=args.outer_splits,
            inner_splits=args.inner_splits,
            n_jobs=args.n_jobs,
        )
        all_fold_rows.append(fold_df)
        summary_rows.append(summary)
        print(
            f"[EVAL] {feature_set_name} -> MAE {summary['outer_MAE_mean']:.4f} +/- {summary['outer_MAE_std']:.4f} "
            f"| RMSE {summary['outer_RMSE_mean']:.4f} | R2 {summary['outer_R2_mean']:.4f}"
        )

    folds_df = pd.concat(all_fold_rows, ignore_index=True)
    results_df = pd.DataFrame(summary_rows)
    results_df = results_df.sort_values("outer_MAE_mean").reset_index(drop=True)

    results_csv_path = output_dir / "results.csv"
    folds_csv_path = output_dir / "outer_fold_metrics.csv"
    results_df.to_csv(results_csv_path, index=False)
    folds_df.to_csv(folds_csv_path, index=False)

    existing_family_baseline = load_existing_family_baseline()
    report_md = build_report_markdown(results_df=results_df, existing_family_baseline=existing_family_baseline)
    report_path = output_dir / "frozen_encoder_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    print()
    print("====================================================================")
    print("SUMMARY")
    print("====================================================================")
    print(results_df.loc[:, [
        "feature_set",
        "model",
        "outer_MAE_mean",
        "outer_MAE_std",
        "outer_RMSE_mean",
        "outer_R2_mean",
        "overfit_gap_MAE",
    ]].to_string(index=False))
    print()
    print(f"Saved results: {results_csv_path}")
    print(f"Saved fold metrics: {folds_csv_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
