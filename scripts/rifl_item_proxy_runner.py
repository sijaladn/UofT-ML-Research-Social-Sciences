#!/usr/bin/env python3
"""Manual-aligned RIFL proxy features with linear models only.

Runs nested GroupKFold CV for transcript-level regression using:
- numeric_engineered
- rifl_item_proxies
- numeric_plus_rifl_item_proxies

Model candidates are restricted to Ridge and ElasticNet.
No transformer encoders are used in this script.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any
from typing import Optional

import numpy as np
import pandas as pd
from joblib import parallel_backend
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

from rifl_baseline import RIFL_ITEM_COLS
from rifl_baseline import compute_target_with_fold_safe_imputation
from rifl_baseline import normalize_family_id

SEED = 42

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

TOKEN_RE = re.compile(r"\[(TIME\s+\d{2}:\d{2}|MOM|CHILD|OTHER|UNKNOWN|ACTION)\]")
TIME_TOKEN_RE = re.compile(r"TIME\s+(\d{2}):(\d{2})")
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

IMPERATIVE_VERBS = {
    "put",
    "take",
    "count",
    "sort",
    "find",
    "look",
    "place",
    "move",
    "give",
    "show",
    "build",
    "copy",
    "start",
    "stop",
    "try",
    "choose",
    "pick",
    "match",
    "touch",
    "remember",
    "check",
    "hold",
    "use",
    "make",
    "turn",
    "go",
}

COLOR_WORDS = {
    "blue",
    "green",
    "yellow",
    "red",
    "orange",
    "purple",
    "pink",
    "brown",
    "black",
    "white",
    "light",
    "dark",
}
NUMBER_WORDS = {
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
}
SIZE_WORDS = {"big", "small", "larger", "smaller", "tiny", "long", "short"}
SPATIAL_WORDS = {
    "beside",
    "under",
    "next",
    "between",
    "above",
    "below",
    "left",
    "right",
    "behind",
    "front",
    "top",
    "bottom",
}
DEICTIC_WORDS = {"that", "there", "this", "these", "those", "here", "it", "one", "ones"}

GOAL_RULE_PHRASES = [
    "remember",
    "we are trying",
    "we're trying",
    "we are building",
    "we're building",
    "the rule",
    "rules",
    "we have to",
    "we only have",
    "copy this picture",
    "goal",
]
TASK_FRAMING_WORDS = {
    "build",
    "copy",
    "sort",
    "match",
    "task",
    "goal",
    "picture",
    "robot",
    "house",
    "next",
    "step",
    "finish",
}
TIME_LIMIT_WORDS = {"minute", "minutes", "second", "seconds", "time"}

SUPPORTIVE_PHRASES = [
    "it's okay",
    "thats okay",
    "that's okay",
    "no worries",
    "good try",
    "try again",
    "we can",
    "it's fine",
    "you can do it",
    "almost",
]
FLEXIBILITY_PHRASES = [
    "we can",
    "if you want",
    "that's okay",
    "thats okay",
    "it's okay",
    "lets do",
    "let's do",
]

CLEAR_HELP_REQUEST_PHRASES = [
    "can you",
    "could you",
    "please",
    "help me",
    "show me",
    "tell me",
]

CHILD_CONFUSION_PHRASES = [
    "i can't",
    "i cant",
    "can't find",
    "dont know",
    "don't know",
    "i don't understand",
    "i dont understand",
    "which one",
    "where",
    "huh",
    "help",
]
CAREGIVER_HELP_RESPONSE_PHRASES = [
    "look",
    "over here",
    "let me show",
    "i'll help",
    "i will help",
    "try this",
    "this one",
    "right here",
    "watch me",
    "like this",
    "that one",
    "start here",
    "find the",
]

REPHRASE_MARKERS = [
    "i mean",
    "another way",
    "lets try",
    "let's try",
    "like this",
    "that means",
    "in other words",
]
SCAFFOLDING_PHRASES = [
    "first",
    "then",
    "next",
    "after that",
    "start with",
    "let's start",
    "step",
    "what color",
    "which color",
    "where does",
]

PRAISE_PHRASES = [
    "good job",
    "good work",
    "great",
    "nice",
    "yes",
    "that's it",
    "thats it",
    "right",
    "awesome",
    "well done",
    "perfect",
    "exactly",
    "high five",
]
POSITIVE_NONVERBAL_WORDS = {
    "smile",
    "smiles",
    "nod",
    "nodding",
    "high",
    "five",
    "pat",
    "clap",
    "laugh",
    "laughs",
}
NONVERBAL_DIRECTION_WORDS = {
    "point",
    "pointing",
    "guide",
    "guiding",
    "show",
    "shows",
    "model",
    "modeling",
    "watch",
}

TURN_PROMPT_PHRASES = [
    "your turn",
    "my turn",
    "our turn",
    "you do the next",
    "now you",
    "what should we do next",
    "what do we do next",
    "you try",
    "you do it",
    "take a turn",
    "it's your turn",
    "its your turn",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores-path",
        default="data/score_sheets/Combined_Tracking_with_Scores.xlsx",
    )
    parser.add_argument("--scores-sheet", default="Combined_Data")
    parser.add_argument(
        "--features-cache",
        default="outputs/baseline/transcript_features.csv",
        help="Transcript-level numeric+canonical cache from rifl_baseline.py",
    )
    parser.add_argument("--output-dir", default="outputs/rifl_item_proxy")
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=4)
    parser.add_argument("--n-jobs", type=int, default=1)
    return parser.parse_args()


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def contains_any_phrase(text: str, phrases: list[str]) -> bool:
    low = text.lower()
    return any(p in low for p in phrases)


def count_phrase_hits(text: str, phrases: list[str]) -> int:
    low = text.lower()
    return sum(1 for p in phrases if p in low)


def jaccard_similarity(tokens_a: list[str], tokens_b: list[str]) -> float:
    a = set(tokens_a)
    b = set(tokens_b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a.intersection(b)) / len(a.union(b))


def parse_canonical_segments(canonical: str) -> list[dict[str, Any]]:
    parts = TOKEN_RE.split(canonical)
    current_time: Optional[float] = None
    action_next = False
    segments: list[dict[str, Any]] = []

    for idx in range(1, len(parts), 2):
        token = parts[idx]
        text = normalize_space(parts[idx + 1]) if idx + 1 < len(parts) else ""
        if token.startswith("TIME"):
            match = TIME_TOKEN_RE.search(token)
            if match:
                mm = int(match.group(1))
                ss = int(match.group(2))
                current_time = float(mm * 60 + ss)
            continue
        if token == "ACTION":
            action_next = True
            continue
        if token not in {"MOM", "CHILD", "OTHER", "UNKNOWN"}:
            action_next = False
            continue
        if text:
            segments.append(
                {
                    "speaker": token,
                    "text": text,
                    "tokens": words(text),
                    "timestamp": current_time,
                    "is_action": action_next,
                }
            )
        action_next = False
    return segments


def safe_rate(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def build_item_proxy_features(canonical_sequence: str) -> dict[str, float]:
    segments = parse_canonical_segments(canonical_sequence)
    mom_speech = [s for s in segments if s["speaker"] == "MOM" and not s["is_action"]]
    mom_actions = [s for s in segments if s["speaker"] == "MOM" and s["is_action"]]
    child_speech = [s for s in segments if s["speaker"] == "CHILD" and not s["is_action"]]
    turns = [s for s in segments if s["speaker"] in {"MOM", "CHILD"} and not s["is_action"]]

    mom_word_count = sum(len(s["tokens"]) for s in mom_speech)
    child_word_count = sum(len(s["tokens"]) for s in child_speech)
    mom_turn_count = len(mom_speech)
    child_turn_count = len(child_speech)

    imperative_hits = 0
    specificity_hits = 0
    deictic_hits = 0
    goal_rule_hits = 0
    time_limit_hits = 0
    task_framing_hits = 0
    supportive_hits = 0
    flexibility_hits = 0
    clear_help_request_hits = 0
    rephrase_marker_hits = 0
    scaffolding_hits = 0
    praise_hits = 0
    turn_prompt_hits = 0
    mom_question_marks = 0
    modeling_hits = 0

    for seg in mom_speech:
        text = seg["text"].lower()
        toks = seg["tokens"]
        if toks and (toks[0] in IMPERATIVE_VERBS or text.startswith("let's ") or text.startswith("lets ")):
            imperative_hits += 1
        specificity_hits += sum(
            1
            for t in toks
            if t in COLOR_WORDS or t in NUMBER_WORDS or t in SIZE_WORDS or t in SPATIAL_WORDS or t.isdigit()
        )
        deictic_hits += sum(1 for t in toks if t in DEICTIC_WORDS)
        goal_rule_hits += count_phrase_hits(text, GOAL_RULE_PHRASES)
        time_limit_hits += sum(1 for t in toks if t in TIME_LIMIT_WORDS)
        task_framing_hits += sum(1 for t in toks if t in TASK_FRAMING_WORDS)
        supportive_hits += count_phrase_hits(text, SUPPORTIVE_PHRASES)
        flexibility_hits += count_phrase_hits(text, FLEXIBILITY_PHRASES)
        clear_help_request_hits += count_phrase_hits(text, CLEAR_HELP_REQUEST_PHRASES)
        rephrase_marker_hits += count_phrase_hits(text, REPHRASE_MARKERS)
        scaffolding_hits += count_phrase_hits(text, SCAFFOLDING_PHRASES)
        praise_hits += count_phrase_hits(text, PRAISE_PHRASES)
        turn_prompt_hits += count_phrase_hits(text, TURN_PROMPT_PHRASES)
        modeling_hits += sum(1 for t in toks if t in {"watch", "show", "model"})
        mom_question_marks += seg["text"].count("?")

    nonverbal_direction_hits = 0
    positive_nonverbal_hits = 0
    for seg in mom_actions:
        toks = seg["tokens"]
        nonverbal_direction_hits += sum(1 for t in toks if t in NONVERBAL_DIRECTION_WORDS)
        positive_nonverbal_hits += sum(1 for t in toks if t in POSITIVE_NONVERBAL_WORDS)

    # Item 7/8/9 interaction-adaptive proxies
    child_confusion_indices: list[int] = []
    for idx, turn in enumerate(turns):
        if turn["speaker"] != "CHILD":
            continue
        text = turn["text"].lower()
        is_confused = contains_any_phrase(text, CHILD_CONFUSION_PHRASES)
        if not is_confused and turn["text"].count("?") > 0:
            is_confused = any(q in text for q in ["where", "what", "how", "which"])
        if is_confused:
            child_confusion_indices.append(idx)

    response_count = 0
    adaptive_response_count = 0
    response_turn_gaps: list[float] = []
    response_time_gaps: list[float] = []
    for idx in child_confusion_indices:
        found = False
        for gap, next_idx in enumerate(range(idx + 1, min(idx + 3, len(turns))), start=1):
            nxt = turns[next_idx]
            if nxt["speaker"] != "MOM":
                continue
            text = nxt["text"].lower()
            is_help_response = contains_any_phrase(text, CAREGIVER_HELP_RESPONSE_PHRASES)
            is_adaptive = is_help_response or contains_any_phrase(text, REPHRASE_MARKERS + SCAFFOLDING_PHRASES)
            if is_adaptive:
                adaptive_response_count += 1
            if is_help_response:
                response_count += 1
                response_turn_gaps.append(float(gap))
                t0 = turns[idx]["timestamp"]
                t1 = nxt["timestamp"]
                if t0 is not None and t1 is not None and t1 >= t0:
                    response_time_gaps.append(float(t1 - t0))
                found = True
                break
        if not found:
            continue

    mom_turn_pairs = 0
    rephrase_pair_hits = 0
    rephrase_pair_sims: list[float] = []
    mom_turn_positions = [i for i, t in enumerate(turns) if t["speaker"] == "MOM"]
    for i in range(len(mom_turn_positions) - 1):
        pos_a = mom_turn_positions[i]
        pos_b = mom_turn_positions[i + 1]
        if pos_b - pos_a > 3:
            continue
        a = turns[pos_a]
        b = turns[pos_b]
        toks_a = a["tokens"]
        toks_b = b["tokens"]
        if not toks_a or not toks_b:
            continue
        mom_turn_pairs += 1
        sim = jaccard_similarity(toks_a, toks_b)
        if sim >= 0.5 and len(toks_b) <= len(toks_a):
            rephrase_pair_hits += 1
            rephrase_pair_sims.append(sim)

    switches = 0
    for i in range(1, len(turns)):
        if turns[i - 1]["speaker"] != turns[i]["speaker"]:
            switches += 1

    # Rates are normalized mostly by mom_word_count to maintain scale consistency.
    specific_rate = safe_rate(specificity_hits, max(mom_word_count, 1))
    deictic_rate = safe_rate(deictic_hits, max(mom_word_count, 1))
    features = {
        "rifl_p1_imperative_rate": safe_rate(imperative_hits, max(mom_turn_count, 1)),
        "rifl_p1_specificity_rate": specific_rate,
        "rifl_p1_deictic_rate": deictic_rate,
        "rifl_p1_clarity_index": float(specific_rate - deictic_rate),
        "rifl_p2_nonverbal_direction_rate": safe_rate(nonverbal_direction_hits, max(len(mom_actions), 1)),
        "rifl_p2_modeling_rate": safe_rate(modeling_hits, max(mom_turn_count, 1)),
        "rifl_p3_goal_rule_rate": safe_rate(goal_rule_hits, max(mom_turn_count, 1)),
        "rifl_p3_time_limit_rate": safe_rate(time_limit_hits, max(mom_word_count, 1)),
        "rifl_p3_task_framing_rate": safe_rate(task_framing_hits, max(mom_word_count, 1)),
        "rifl_p45_supportive_balance_rate": safe_rate(supportive_hits, max(mom_turn_count, 1)),
        "rifl_p45_flexibility_rate": safe_rate(flexibility_hits, max(mom_turn_count, 1)),
        "rifl_p6_clear_help_request_rate": safe_rate(clear_help_request_hits, max(mom_turn_count, 1)),
        "rifl_p7_child_confusion_rate": safe_rate(len(child_confusion_indices), max(child_turn_count, 1)),
        "rifl_p7_help_response_rate": safe_rate(response_count, max(len(child_confusion_indices), 1)),
        "rifl_p7_help_response_turn_gap_mean": float(np.mean(response_turn_gaps)) if response_turn_gaps else np.nan,
        "rifl_p7_help_response_time_gap_mean": float(np.mean(response_time_gaps)) if response_time_gaps else np.nan,
        "rifl_p8_rephrase_marker_rate": safe_rate(rephrase_marker_hits, max(mom_turn_count, 1)),
        "rifl_p8_rephrase_pair_rate": safe_rate(rephrase_pair_hits, max(mom_turn_pairs, 1)),
        "rifl_p8_rephrase_similarity_mean": float(np.mean(rephrase_pair_sims)) if rephrase_pair_sims else 0.0,
        "rifl_p9_scaffolding_rate": safe_rate(scaffolding_hits, max(mom_turn_count, 1)),
        "rifl_p9_adaptive_response_rate": safe_rate(adaptive_response_count, max(len(child_confusion_indices), 1)),
        "rifl_p10_praise_rate": safe_rate(praise_hits, max(mom_turn_count, 1)),
        "rifl_p10_positive_nonverbal_rate": safe_rate(positive_nonverbal_hits, max(len(mom_actions), 1)),
        "rifl_p11_turn_prompt_rate": safe_rate(turn_prompt_hits, max(mom_turn_count, 1)),
        "rifl_p11_turn_alternation_ratio": safe_rate(switches, max(len(turns) - 1, 1)),
        "rifl_p11_mom_question_rate": safe_rate(mom_question_marks, max(mom_turn_count, 1)),
        "rifl_proxy_parent_child_word_ratio": safe_rate(mom_word_count, max(child_word_count, 1)),
    }
    return features


def load_frame(args: argparse.Namespace) -> pd.DataFrame:
    scores = pd.read_excel(args.scores_path, sheet_name=args.scores_sheet).copy()
    keep = ["Transcription File", "ID", "Task", "RIFL_Total"] + RIFL_ITEM_COLS
    scores = scores[keep].copy()

    cache_path = Path(args.features_cache)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Missing features cache at {cache_path}. Run scripts/rifl_baseline.py first."
        )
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

    frame["family_id_norm"] = frame["ID"].map(normalize_family_id)
    frame["canonical_sequence"] = frame["canonical_sequence"].fillna("").astype(str)
    frame = frame[frame["family_id_norm"].astype(str).str.len() > 0].reset_index(drop=True)
    return frame


def model_param_grid() -> list[dict[str, Any]]:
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


def nested_group_eval(
    frame: pd.DataFrame,
    X: np.ndarray,
    feature_set_name: str,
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
        y_train, y_val, _ = compute_target_with_fold_safe_imputation(frame, train_idx, val_idx)
        X_train = X[train_idx]
        X_val = X[val_idx]
        groups_train = groups[train_idx]

        pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge()),
            ]
        )
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=model_param_grid(),
            scoring="neg_mean_absolute_error",
            cv=GroupKFold(n_splits=inner_splits),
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
        val_rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))
        val_r2 = float(r2_score(y_val, val_pred))
        selected_model = type(best.named_steps["model"]).__name__

        best_params: dict[str, Any] = {}
        for k, v in search.best_params_.items():
            if k == "model":
                best_params[k] = type(v).__name__
            elif isinstance(v, np.floating):
                best_params[k] = float(v)
            elif isinstance(v, np.integer):
                best_params[k] = int(v)
            else:
                best_params[k] = v

        fold_rows.append(
            {
                "feature_set": feature_set_name,
                "fold": fold_idx,
                "train_n": int(len(train_idx)),
                "val_n": int(len(val_idx)),
                "train_mae": train_mae,
                "val_mae": val_mae,
                "val_rmse": val_rmse,
                "val_r2": val_r2,
                "overfit_gap_mae": float(train_mae - val_mae),
                "selected_model": selected_model,
                "best_params": json.dumps(best_params, sort_keys=True),
            }
        )

    fold_df = pd.DataFrame(fold_rows)
    model_counts = fold_df["selected_model"].value_counts().to_dict()
    dominant_model = max(model_counts, key=model_counts.get)
    summary = {
        "model": dominant_model,
        "feature_set": feature_set_name,
        "outer_MAE_mean": float(fold_df["val_mae"].mean()),
        "outer_MAE_std": float(fold_df["val_mae"].std(ddof=1)),
        "outer_RMSE_mean": float(fold_df["val_rmse"].mean()),
        "outer_R2_mean": float(fold_df["val_r2"].mean()),
        "overfit_gap_MAE": float(fold_df["overfit_gap_mae"].mean()),
        "selected_model_counts": json.dumps(model_counts, sort_keys=True),
    }
    return fold_df, summary


def write_summary_md(path: Path, results_df: pd.DataFrame) -> None:
    best = results_df.sort_values("outer_MAE_mean").iloc[0]
    lines = [
        "# RIFL Item-Proxy Linear Models",
        "",
        "## Setup",
        "- Models: Ridge + ElasticNet only.",
        "- No transformer encoders used.",
        "- CV: Nested GroupKFold (outer=5, inner=4) grouped by family.",
        "- Feature sets: `numeric_engineered`, `rifl_item_proxies`, `numeric_plus_rifl_item_proxies`.",
        "",
        "## Best Set",
        f"- `{best['feature_set']}` using dominant `{best['model']}`",
        f"- MAE: {best['outer_MAE_mean']:.4f} +/- {best['outer_MAE_std']:.4f}",
        f"- RMSE: {best['outer_RMSE_mean']:.4f}",
        f"- R2: {best['outer_R2_mean']:.4f}",
        f"- Overfit gap (train MAE - val MAE): {best['overfit_gap_MAE']:.4f}",
        "",
        "## Results",
        "```text",
        results_df.to_string(index=False),
        "```",
        "",
        "## Manual-Aligned Proxy Coverage",
        "- Item 1: clarity/specificity/deictic ambiguity",
        "- Item 2: positive nonverbal directions (action-guidance/modeling)",
        "- Item 3: goals/rules framing and time-limit reminders",
        "- Items 4/5: supportive/flexible balance while pursuing task rules",
        "- Item 6: clarity of caregiver help requests",
        "- Item 7: responsiveness to child confusion/help requests",
        "- Item 8: rephrasing markers and repeated-similar caregiver turns",
        "- Item 9: scaffolding and adaptive follow-up",
        "- Item 10: positive feedback (verbal/nonverbal proxy)",
        "- Item 11: turn-taking prompts and alternation ratio",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(SEED)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = load_frame(args)
    proxy_rows = [build_item_proxy_features(text) for text in frame["canonical_sequence"].tolist()]
    proxy_df = pd.DataFrame(proxy_rows)

    feature_frame = pd.concat(
        [
            frame[
                [
                    "Transcription File",
                    "ID",
                    "Task",
                    "family_id_norm",
                    "RIFL_Total",
                    *RIFL_ITEM_COLS,
                ]
            ].reset_index(drop=True),
            frame[NUMERIC_FEATURES].reset_index(drop=True),
            proxy_df.reset_index(drop=True),
        ],
        axis=1,
    )
    feature_frame.to_csv(out_dir / "item_proxy_features.csv", index=False)

    proxy_cols = list(proxy_df.columns)
    X_numeric = feature_frame[NUMERIC_FEATURES].to_numpy(dtype=np.float32)
    X_proxy = feature_frame[proxy_cols].to_numpy(dtype=np.float32)
    X_combined = np.hstack([X_numeric, X_proxy])

    fold_tables: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []
    for name, X in [
        ("numeric_engineered", X_numeric),
        ("rifl_item_proxies", X_proxy),
        ("numeric_plus_rifl_item_proxies", X_combined),
    ]:
        print(f"[EVAL] {name} | shape={X.shape}")
        fold_df, summary = nested_group_eval(
            frame=feature_frame,
            X=X,
            feature_set_name=name,
            outer_splits=args.outer_splits,
            inner_splits=args.inner_splits,
            n_jobs=args.n_jobs,
        )
        fold_tables.append(fold_df)
        summaries.append(summary)
        print(
            f"[EVAL] {name} -> MAE {summary['outer_MAE_mean']:.4f} +/- {summary['outer_MAE_std']:.4f} | "
            f"RMSE {summary['outer_RMSE_mean']:.4f} | R2 {summary['outer_R2_mean']:.4f}"
        )

    folds_out = pd.concat(fold_tables, ignore_index=True)
    results_out = pd.DataFrame(summaries).sort_values("outer_MAE_mean").reset_index(drop=True)

    folds_out.to_csv(out_dir / "outer_fold_metrics.csv", index=False)
    results_out.to_csv(out_dir / "results.csv", index=False)
    write_summary_md(out_dir / "run_summary.md", results_out)

    print("\nResults saved:")
    print(f"- {out_dir / 'item_proxy_features.csv'}")
    print(f"- {out_dir / 'outer_fold_metrics.csv'}")
    print(f"- {out_dir / 'results.csv'}")
    print(f"- {out_dir / 'run_summary.md'}")


if __name__ == "__main__":
    main()
