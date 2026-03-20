from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Callable


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "outputs" / "final_results_catalog_with_explanations.csv"


FIELDNAMES = [
    "experiment_bundle",
    "experiment_phase",
    "dataset_scope",
    "source_mix",
    "evaluation_level",
    "data_slice",
    "target",
    "candidate_name",
    "model_head",
    "feature_family",
    "rank",
    "val_mae_mean",
    "val_mae_std",
    "val_rmse_mean",
    "val_r2_mean",
    "train_mae_mean",
    "overfit_gap_mae_mean",
    "selected_model_counts",
    "source_file",
    "explanation",
]


SLICE_SCOPE = {
    "ccm_book_only": "CCM",
    "ccm_block_only": "CCM",
    "ccm_book_and_block": "CCM",
    "kfp_block_only": "KFP",
    "ccm_kfp_block_only": "CCM+KFP",
    "ccm_kfp": "CCM+KFP",
    "ccm_block_bookstyle": "CCM",
    "kfp_block_bookstyle": "KFP",
    "ccm_kfp_block_bookstyle": "CCM+KFP",
}


SLICE_ORDER = {
    "ccm_book_only": 1,
    "ccm_block_only": 2,
    "ccm_book_and_block": 3,
    "kfp_block_only": 4,
    "ccm_kfp_block_only": 5,
    "ccm_kfp": 6,
    "ccm_block_bookstyle": 7,
    "kfp_block_bookstyle": 8,
    "ccm_kfp_block_bookstyle": 9,
}


BUNDLE_ORDER = {
    "legacy_optimized_book_family": 1,
    "legacy_frozen_encoder_book_family": 2,
    "legacy_rifl_item_proxy_book_family": 3,
    "legacy_elasticnet_frozen_all_targets": 4,
    "combined_top2_numeric_rerun": 5,
    "original_raw_slice_rankings": 6,
    "block_to_book_style_v1": 7,
    "block_to_book_style_v2": 8,
    "ccm_kfp_regime_screening": 9,
    "ccm_kfp_transcript_targeted": 10,
    "ccm_kfp_family_probe": 11,
    "ccm_kfp_family_all_targets": 12,
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def safe_float(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    return float(value)


def target_order(target: str) -> tuple[int, int]:
    if not target:
        return (99, 99)
    if target == "RIFL_Total":
        return (0, 0)
    if target.startswith("RIFL_"):
        try:
            return (1, int(target.split("_", 1)[1]))
        except ValueError:
            return (1, 99)
    return (2, 99)


def rank_note(rank: int | None) -> str:
    if rank is None:
        return ""
    if rank == 1:
        return "It was the winner in its comparison set."
    if rank == 2:
        return "It was the runner-up in its comparison set."
    return f"It finished rank {rank} in its comparison set."


def r2_note(r2: float | None) -> str:
    if r2 is None:
        return ""
    if r2 < 0:
        return "Negative R2 means it underperformed a mean-only baseline on held-out folds."
    if r2 >= 0.25:
        return "R2 was comparatively strong for this project, so the setup captured a meaningful share of variance."
    if r2 >= 0.15:
        return "R2 was moderate for these noisy behavioral targets."
    if r2 >= 0.05:
        return "R2 was modest, so the setup found some signal but still left substantial variance unexplained."
    return "R2 was weak, which fits the small and noisy transcript setting."


def legacy_feature_reason(row: dict[str, object]) -> str:
    candidate = str(row.get("candidate_name") or "")
    feature = str(row.get("feature_family") or "")
    if "numeric" in candidate or "numeric" in feature:
        return "Structured numeric features worked well because the book transcripts already had clean speaker and task organization."
    if "proxy" in candidate:
        return "Proxy features helped by approximating components of the target, but they still depended on the same limited book-only signal."
    if "style" in candidate or "liwc" in candidate or "dynamics" in candidate:
        return "These proxy-style features added some structure, but they carried less direct signal than the strongest numeric baselines."
    if "distilbert" in candidate or "sbert" in candidate:
        return "Frozen embeddings were less sample-efficient here because the dataset was small and the book transcripts were already highly structured."
    if "longformer" in candidate:
        return "Long-context text features helped somewhat, but the book-only family setting still favored strong structured baselines."
    return "This comparison mainly tested how far structured book-only features could go before generic text embeddings were needed."


def slice_reason(slice_name: str, candidate: str) -> str:
    if slice_name == "ccm_book_only":
        return (
            "This was the original raw CCM book-only transcript comparison. "
            "Book transcripts were already well structured, so numeric and embedding models were close and simple regularized baselines stayed competitive."
        )
    if slice_name == "ccm_block_only":
        return (
            "This was the original raw CCM block-only transcript comparison. "
            "Block transcripts were less structured than the book files, so embeddings beat numeric baselines and shorter-context DistilBERT handled the noisy text slightly better."
        )
    if slice_name == "ccm_book_and_block":
        return (
            "This used raw CCM book and block transcripts together at transcript level. "
            "Mixing task types increased heterogeneity, so embeddings handled the raw text variation better than pure numeric features."
        )
    if slice_name == "kfp_block_only":
        return (
            "This was the original raw KFP block-only comparison. "
            "KFP block transcripts were longer and more sequential, which is why Longformer had the strongest natural advantage."
        )
    if slice_name == "ccm_kfp_block_only":
        return (
            "This combined raw CCM and KFP block-only transcripts at transcript level. "
            "Embeddings still benefited from the text context, but cross-cohort variability kept the task noisy."
        )
    if slice_name == "ccm_kfp":
        return (
            "This was the main original raw CCM+KFP transcript benchmark using both book and block material. "
            "Longformer won because it could exploit longer context across cohorts without introducing conversion artifacts."
        )
    if "longformer" in candidate:
        return "Longformer helped most when transcript context was long enough to reward broader context windows."
    if "distilbert" in candidate:
        return "DistilBERT helped when the transcript text was shorter or noisier and the lighter embedding was enough."
    return "This slice tested how much signal could be recovered from the raw transcripts without conversion."


def bookstyle_reason(version: str, slice_name: str, candidate: str) -> str:
    if version == "v1":
        intro = (
            "This was the first block-to-book conversion pass, where block transcripts were rewritten into book-style tables with heuristic speaker labels and blank timestamp/action columns."
        )
        outro = (
            "The added structure often helped numeric and some embedding runs, but the synthetic speaker labels also injected noise."
        )
    else:
        intro = (
            "This was the second block-to-book conversion pass, which recovered stronger speaker and timestamp structure and used real KFP _ts.docx timestamps when available."
        )
        outro = (
            "It recovered more real structure than v1, but the rewritten text could still introduce artifacts, so gains were uneven across datasets."
        )

    if slice_name == "kfp_block_bookstyle" and "longformer" in candidate:
        outro = (
            "KFP block transcripts are relatively long and sequential, so Longformer often remained the strongest option once that structure was surfaced."
        )
    elif slice_name == "ccm_kfp_block_bookstyle":
        outro = (
            "On the combined CCM+KFP block set, better structure helped some models, but mismatched conversion artifacts across cohorts could still limit gains."
        )
    return f"{intro} {outro}"


def regime_reason(regime: str, feature_set: str) -> str:
    regime_text = (
        f"This was a fast CCM+KFP regime screen over mixed transcript sources, using {feature_set} to decide which source mix was worth deeper reruns."
    )
    if "v1" in regime and regime.endswith("kfp_v1"):
        why = "The strongest rows usually balanced extra block structure with fewer rewrite artifacts, which is why v1-based regimes rose to the top."
    elif "v2" in regime:
        why = "v2 sometimes recovered more structure, but that extra reconstruction could also add noise and erase some of the gain."
    elif "orig" in regime:
        why = "Original raw text avoided rewrite artifacts, but it left block structure less explicit for engineered features."
    else:
        why = "This regime captured a different tradeoff between original raw text and converted block structure."
    return f"{regime_text} {why}"


def explanation_for(row: dict[str, object]) -> str:
    bundle = str(row["experiment_bundle"])
    rank = int(row["rank"]) if str(row.get("rank") or "").isdigit() else None
    r2 = safe_float(str(row.get("val_r2_mean") or ""))
    data_slice = str(row.get("data_slice") or "")
    candidate = str(row.get("candidate_name") or "")
    target = str(row.get("target") or "")
    source_mix = str(row.get("source_mix") or "")

    if bundle == "legacy_optimized_book_family":
        base = (
            "This was the legacy CCM book-only family-level numeric optimization on the original book transcripts. "
            "Scores were strong because the transcripts were already structured and family-level aggregation reduced transcript noise."
        )
    elif bundle == "legacy_frozen_encoder_book_family":
        base = (
            "This was the legacy CCM book-only family-level feature comparison across numeric, proxy, style, dynamics, and frozen embedding sets. "
            f"{legacy_feature_reason(row)}"
        )
    elif bundle == "legacy_rifl_item_proxy_book_family":
        base = (
            "This was the legacy CCM book-only family-level experiment that added RIFL item proxy features to the numeric baseline. "
            "Item proxies helped when they approximated pieces of the total score, but they still depended on the same underlying structured book transcripts."
        )
    elif bundle == "legacy_elasticnet_frozen_all_targets":
        base = (
            "This was the legacy CCM book-only all-target run comparing numeric, DistilBERT, and SBERT features across RIFL_Total and the individual RIFL items. "
            f"{legacy_feature_reason(row)}"
        )
        if target != "RIFL_Total":
            base += " Individual items were noisier than the total score, so their metrics usually varied more."
    elif bundle == "combined_top2_numeric_rerun":
        base = (
            "This was the clean rerun of the two original numeric winners on the usable combined CCM+KFP transcript-level dataset. "
            "Scores dropped versus the legacy book-only benchmark because the data became broader, more heterogeneous, and transcript-level instead of family-level."
        )
    elif bundle == "original_raw_slice_rankings":
        base = slice_reason(data_slice, candidate)
    elif bundle == "block_to_book_style_v1":
        base = bookstyle_reason("v1", data_slice, candidate)
    elif bundle == "block_to_book_style_v2":
        base = bookstyle_reason("v2", data_slice, candidate)
    elif bundle == "ccm_kfp_regime_screening":
        base = regime_reason(source_mix, candidate)
    elif bundle == "ccm_kfp_transcript_targeted":
        base = (
            "This was a targeted transcript-level rerun on the screened-best CCM v1 + KFP v1 regime. "
            "The reruns recovered some useful structure, but they still did not beat the original raw CCM+KFP Longformer benchmark because conversion artifacts offset part of the gain."
        )
    elif bundle == "ccm_kfp_family_probe":
        base = (
            "This was the family-level aggregation probe on the screened-best CCM v1 + KFP v1 source mix, combining book and block information per family. "
            "Family aggregation reduced transcript noise, and the hybrid text-plus-proxy setup became the best overall combined CCM+KFP result."
        )
    elif bundle == "ccm_kfp_family_all_targets":
        base = (
            "This applied the winning family-level CCM v1 + KFP v1 hybrid setup to RIFL_Total and every individual RIFL item. "
            "RIFL_Total stayed the most stable summary target because it averages item noise, while single items were smaller and noisier targets."
        )
    else:
        base = "This row comes from a summarized experiment result in the thesis project outputs."

    extra_parts = []
    if bundle not in {"ccm_kfp_family_all_targets"}:
        note = rank_note(rank)
        if note:
            extra_parts.append(note)
    if bundle == "ccm_kfp_family_all_targets" and target != "RIFL_Total":
        extra_parts.append("Item-level performance is expected to vary more than total-score performance.")
    r2_text = r2_note(r2)
    if r2_text:
        extra_parts.append(r2_text)
    return " ".join([base, *extra_parts]).strip()


def add_rank(rows: list[dict[str, object]], group_keys: list[str]) -> None:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        key = tuple(row.get(key) for key in group_keys)
        grouped[key].append(row)

    for group_rows in grouped.values():
        ranked = sorted(
            group_rows,
            key=lambda item: (
                safe_float(str(item.get("val_mae_mean") or "")) if item.get("val_mae_mean") not in ("", None) else float("inf"),
                str(item.get("candidate_name") or ""),
            ),
        )
        for idx, row in enumerate(ranked, start=1):
            row["rank"] = idx


def normalize_row(**kwargs: object) -> dict[str, object]:
    row = {field: "" for field in FIELDNAMES}
    row.update(kwargs)
    return row


def load_optimized() -> list[dict[str, object]]:
    path = ROOT / "outputs" / "optimized" / "model_summary.csv"
    rows = []
    for raw in read_csv(path):
        rows.append(
            normalize_row(
                experiment_bundle="legacy_optimized_book_family",
                experiment_phase="legacy_book_only",
                dataset_scope="CCM",
                source_mix="original_book_only",
                evaluation_level="family",
                data_slice="ccm_book_only",
                target="RIFL_Total",
                candidate_name=raw["model"],
                model_head=raw["model"],
                feature_family="numeric_engineered",
                val_mae_mean=raw["val_mae_mean"],
                val_mae_std=raw["val_mae_std"],
                val_rmse_mean=raw["val_rmse_mean"],
                val_r2_mean=raw["val_r2_mean"],
                train_mae_mean=raw["train_mae_mean"],
                overfit_gap_mae_mean=raw["overfit_gap_mae_mean"],
                source_file=path.relative_to(ROOT).as_posix(),
            )
        )
    add_rank(rows, ["experiment_bundle", "data_slice", "target"])
    return rows


def load_frozen_encoder() -> list[dict[str, object]]:
    path = ROOT / "outputs" / "frozen_encoder" / "results.csv"
    rows = []
    for raw in read_csv(path):
        rows.append(
            normalize_row(
                experiment_bundle="legacy_frozen_encoder_book_family",
                experiment_phase="legacy_book_only",
                dataset_scope="CCM",
                source_mix="original_book_only",
                evaluation_level="family",
                data_slice="ccm_book_only",
                target="RIFL_Total",
                candidate_name=raw["feature_set"],
                model_head=raw["model"],
                feature_family=raw["feature_type"],
                val_mae_mean=raw["outer_MAE_mean"],
                val_mae_std=raw["outer_MAE_std"],
                val_rmse_mean=raw["outer_RMSE_mean"],
                val_r2_mean=raw["outer_R2_mean"],
                overfit_gap_mae_mean=raw["overfit_gap_MAE"],
                selected_model_counts=raw["selected_model_counts"],
                source_file=path.relative_to(ROOT).as_posix(),
            )
        )
    add_rank(rows, ["experiment_bundle", "data_slice", "target"])
    return rows


def load_rifl_item_proxy() -> list[dict[str, object]]:
    path = ROOT / "outputs" / "rifl_item_proxy" / "results.csv"
    rows = []
    for raw in read_csv(path):
        rows.append(
            normalize_row(
                experiment_bundle="legacy_rifl_item_proxy_book_family",
                experiment_phase="legacy_book_only",
                dataset_scope="CCM",
                source_mix="original_book_only",
                evaluation_level="family",
                data_slice="ccm_book_only",
                target="RIFL_Total",
                candidate_name=raw["feature_set"],
                model_head=raw["model"],
                feature_family="numeric_plus_proxy" if "numeric" in raw["feature_set"] else "proxy_only",
                val_mae_mean=raw["outer_MAE_mean"],
                val_mae_std=raw["outer_MAE_std"],
                val_rmse_mean=raw["outer_RMSE_mean"],
                val_r2_mean=raw["outer_R2_mean"],
                overfit_gap_mae_mean=raw["overfit_gap_MAE"],
                selected_model_counts=raw["selected_model_counts"],
                source_file=path.relative_to(ROOT).as_posix(),
            )
        )
    add_rank(rows, ["experiment_bundle", "data_slice", "target"])
    return rows


def load_elasticnet_frozen_all_targets() -> list[dict[str, object]]:
    path = ROOT / "outputs" / "elasticnet_frozen" / "elasticnet_frozen_all_targets_summary.csv"
    rows = []
    for raw in read_csv(path):
        rows.append(
            normalize_row(
                experiment_bundle="legacy_elasticnet_frozen_all_targets",
                experiment_phase="legacy_book_only_all_targets",
                dataset_scope="CCM",
                source_mix="original_book_only",
                evaluation_level="family",
                data_slice="ccm_book_only",
                target=raw["target"],
                candidate_name=raw["feature_set"],
                model_head=raw["model"],
                feature_family="embedding" if "frozen" in raw["feature_set"] else "numeric_engineered",
                val_mae_mean=raw["outer_MAE_mean"],
                val_mae_std=raw["outer_MAE_std"],
                val_rmse_mean=raw["outer_RMSE_mean"],
                val_r2_mean=raw["outer_R2_mean"],
                overfit_gap_mae_mean=raw["overfit_gap_MAE"],
                source_file=path.relative_to(ROOT).as_posix(),
            )
        )
    add_rank(rows, ["experiment_bundle", "target"])
    return rows


def load_combined_top2() -> list[dict[str, object]]:
    path = ROOT / "outputs" / "combined_top2_models" / "model_summary.csv"
    rows = []
    for raw in read_csv(path):
        rows.append(
            normalize_row(
                experiment_bundle="combined_top2_numeric_rerun",
                experiment_phase="combined_transcript_rerun",
                dataset_scope="CCM+KFP",
                source_mix="usable_combined_transcript_rows",
                evaluation_level="transcript",
                data_slice="ccm_kfp",
                target="RIFL_Total",
                candidate_name=raw["model"],
                model_head=raw["model"],
                feature_family="numeric_engineered",
                val_mae_mean=raw["val_mae_mean"],
                val_mae_std=raw["val_mae_std"],
                val_rmse_mean=raw["val_rmse_mean"],
                val_r2_mean=raw["val_r2_mean"],
                train_mae_mean=raw["train_mae_mean"],
                overfit_gap_mae_mean=raw["overfit_gap_mae_mean"],
                source_file=path.relative_to(ROOT).as_posix(),
            )
        )
    add_rank(rows, ["experiment_bundle", "data_slice", "target"])
    return rows


def load_slice_file(path: Path) -> list[dict[str, object]]:
    rows = []
    for raw in read_csv(path):
        slice_name = raw["slice"]
        rows.append(
            normalize_row(
                experiment_bundle="original_raw_slice_rankings",
                experiment_phase="raw_transcript_slices",
                dataset_scope=SLICE_SCOPE.get(slice_name, ""),
                source_mix="original_raw_transcripts",
                evaluation_level="transcript",
                data_slice=slice_name,
                target="RIFL_Total",
                candidate_name=raw["candidate"],
                model_head=raw["dominant_head"],
                feature_family=raw["feature_type"],
                rank=raw["rank"],
                val_mae_mean=raw["val_mae_mean"],
                val_mae_std=raw["val_mae_std"],
                val_rmse_mean=raw["val_rmse_mean"],
                val_r2_mean=raw["val_r2_mean"],
                train_mae_mean=raw["train_mae_mean"],
                overfit_gap_mae_mean=raw["overfit_gap_mae_mean"],
                selected_model_counts=raw["selected_model_counts"],
                source_file=path.relative_to(ROOT).as_posix(),
            )
        )
    return rows


def load_original_slices() -> list[dict[str, object]]:
    slice_files = [
        ROOT / "outputs" / "slice_rankings" / "ccm_book_only_leaderboard_all.csv",
        ROOT / "outputs" / "slice_rankings" / "ccm_block_only_leaderboard_all.csv",
        ROOT / "outputs" / "slice_rankings" / "ccm_book_and_block_leaderboard_all.csv",
        ROOT / "outputs" / "slice_rankings" / "kfp_block_only_leaderboard_all.csv",
        ROOT / "outputs" / "slice_rankings" / "ccm_kfp_block_only_leaderboard_all.csv",
        ROOT / "outputs" / "slice_rankings" / "ccm_kfp_leaderboard_all.csv",
    ]
    rows = []
    for path in slice_files:
        rows.extend(load_slice_file(path))
    return rows


def load_bookstyle(path: Path, bundle: str, phase: str, mix_name: str) -> list[dict[str, object]]:
    rows = []
    for raw in read_csv(path):
        slice_name = raw["slice"]
        rows.append(
            normalize_row(
                experiment_bundle=bundle,
                experiment_phase=phase,
                dataset_scope=SLICE_SCOPE.get(slice_name, ""),
                source_mix=mix_name,
                evaluation_level="transcript",
                data_slice=slice_name,
                target="RIFL_Total",
                candidate_name=raw["candidate"],
                model_head=raw["dominant_head"],
                feature_family=raw["feature_type"],
                rank=raw["rank"],
                val_mae_mean=raw["val_mae_mean"],
                val_mae_std=raw["val_mae_std"],
                val_rmse_mean=raw["val_rmse_mean"],
                val_r2_mean=raw["val_r2_mean"],
                train_mae_mean=raw["train_mae_mean"],
                overfit_gap_mae_mean=raw["overfit_gap_mae_mean"],
                selected_model_counts=raw["selected_model_counts"],
                source_file=path.relative_to(ROOT).as_posix(),
            )
        )
    return rows


def load_regime_screening() -> list[dict[str, object]]:
    path = ROOT / "outputs" / "ccm_kfp_exhaustive_search" / "regime_screening.csv"
    rows = []
    for raw in read_csv(path):
        rows.append(
            normalize_row(
                experiment_bundle="ccm_kfp_regime_screening",
                experiment_phase="source_mix_screening",
                dataset_scope="CCM+KFP",
                source_mix=raw["regime"],
                evaluation_level="transcript",
                data_slice="ccm_kfp",
                target="RIFL_Total",
                candidate_name=raw["feature_set"],
                model_head=raw["dominant_model"],
                feature_family=raw["feature_type"],
                val_mae_mean=raw["val_mae_mean"],
                val_mae_std=raw["val_mae_std"],
                val_rmse_mean=raw["val_rmse_mean"],
                val_r2_mean=raw["val_r2_mean"],
                overfit_gap_mae_mean=raw["overfit_gap_mae_mean"],
                selected_model_counts=raw["selected_model_counts"],
                source_file=path.relative_to(ROOT).as_posix(),
            )
        )
    add_rank(rows, ["experiment_bundle", "data_slice", "target"])
    return rows


def load_transcript_targeted() -> list[dict[str, object]]:
    path = ROOT / "outputs" / "ccm_kfp_quick_best" / "transcript_partial_results.csv"
    rows = []
    for raw in read_csv(path):
        rows.append(
            normalize_row(
                experiment_bundle="ccm_kfp_transcript_targeted",
                experiment_phase="targeted_transcript_rerun",
                dataset_scope="CCM+KFP",
                source_mix="ccm_v1__kfp_v1",
                evaluation_level="transcript",
                data_slice="ccm_kfp",
                target="RIFL_Total",
                candidate_name=raw["feature_set"],
                model_head=raw["dominant_model"],
                feature_family="hybrid" if "plus" in raw["feature_set"] else ("embedding" if "frozen" in raw["feature_set"] else "numeric_proxy_meta"),
                val_mae_mean=raw["val_mae_mean"],
                val_rmse_mean=raw["val_rmse_mean"],
                val_r2_mean=raw["val_r2_mean"],
                source_file=path.relative_to(ROOT).as_posix(),
            )
        )
    add_rank(rows, ["experiment_bundle", "data_slice", "target"])
    return rows


def load_family_probe() -> list[dict[str, object]]:
    path = ROOT / "outputs" / "ccm_kfp_family_probe" / "family_probe_results.csv"
    rows = []
    for raw in read_csv(path):
        rows.append(
            normalize_row(
                experiment_bundle="ccm_kfp_family_probe",
                experiment_phase="family_level_probe",
                dataset_scope="CCM+KFP",
                source_mix="ccm_v1__kfp_v1",
                evaluation_level="family",
                data_slice="ccm_kfp",
                target="RIFL_Total",
                candidate_name=raw["feature_set"],
                model_head=raw["dominant_model"],
                feature_family="hybrid" if "plus" in raw["feature_set"] else ("embedding" if "longformer" in raw["feature_set"] else "numeric_proxy_meta"),
                val_mae_mean=raw["val_mae_mean"],
                val_mae_std=raw["val_mae_std"],
                val_rmse_mean=raw["val_rmse_mean"],
                val_r2_mean=raw["val_r2_mean"],
                train_mae_mean=raw["train_mae_mean"],
                selected_model_counts=raw["selected_model_counts"],
                source_file=path.relative_to(ROOT).as_posix(),
            )
        )
    add_rank(rows, ["experiment_bundle", "data_slice", "target"])
    return rows


def load_family_all_targets() -> list[dict[str, object]]:
    path = ROOT / "outputs" / "ccm_kfp_family_all_targets" / "family_all_targets_summary.csv"
    rows = []
    for raw in read_csv(path):
        rows.append(
            normalize_row(
                experiment_bundle="ccm_kfp_family_all_targets",
                experiment_phase="family_level_all_targets",
                dataset_scope="CCM+KFP",
                source_mix="ccm_v1__kfp_v1",
                evaluation_level="family",
                data_slice="ccm_kfp",
                target=raw["target"],
                candidate_name=raw["feature_set"],
                model_head=raw["dominant_model"],
                feature_family="hybrid",
                rank=1,
                val_mae_mean=raw["val_mae_mean"],
                val_mae_std=raw["val_mae_std"],
                val_rmse_mean=raw["val_rmse_mean"],
                val_r2_mean=raw["val_r2_mean"],
                train_mae_mean=raw["train_mae_mean"],
                selected_model_counts=raw["selected_model_counts"],
                source_file=path.relative_to(ROOT).as_posix(),
            )
        )
    return rows


def sort_key(row: dict[str, object]) -> tuple[object, ...]:
    return (
        BUNDLE_ORDER.get(str(row["experiment_bundle"]), 99),
        str(row["experiment_phase"]),
        SLICE_ORDER.get(str(row["data_slice"]), 99),
        *target_order(str(row["target"])),
        int(row["rank"]) if str(row.get("rank") or "").isdigit() else 99,
        str(row["candidate_name"]),
    )


def finalize_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    finalized = []
    for row in rows:
        row = dict(row)
        row["explanation"] = explanation_for(row)
        for field in FIELDNAMES:
            value = row.get(field, "")
            if value is None:
                row[field] = ""
        finalized.append(row)
    finalized.sort(key=sort_key)
    return finalized


def main() -> None:
    loaders: list[Callable[[], list[dict[str, object]]]] = [
        load_optimized,
        load_frozen_encoder,
        load_rifl_item_proxy,
        load_elasticnet_frozen_all_targets,
        load_combined_top2,
        load_original_slices,
        lambda: load_bookstyle(
            ROOT / "outputs" / "block_to_book_style_experiment" / "all_slice_leaderboards.csv",
            bundle="block_to_book_style_v1",
            phase="block_to_book_style_v1",
            mix_name="block_to_book_style_v1",
        ),
        lambda: load_bookstyle(
            ROOT / "outputs" / "block_to_book_style_experiment_v2" / "all_slice_leaderboards.csv",
            bundle="block_to_book_style_v2",
            phase="block_to_book_style_v2",
            mix_name="block_to_book_style_v2",
        ),
        load_regime_screening,
        load_transcript_targeted,
        load_family_probe,
        load_family_all_targets,
    ]

    combined_rows: list[dict[str, object]] = []
    for loader in loaders:
        combined_rows.extend(loader())

    finalized = finalize_rows(combined_rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(finalized)

    print(f"Wrote {len(finalized)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
