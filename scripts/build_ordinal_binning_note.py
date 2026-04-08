#!/usr/bin/env python3
"""Build a concise thresholds and class-balance note for ordinal binning outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="outputs/ccm_kfp_ordinal")
    parser.add_argument("--output-csv", default="outputs/ccm_kfp_ordinal/binning_thresholds_and_class_balance.csv")
    parser.add_argument("--output-md", default="outputs/ccm_kfp_ordinal/binning_thresholds_and_class_balance.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    rows: list[dict[str, object]] = []

    for summary_path in sorted(input_dir.glob("*_summary.json")):
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        label_scheme = str(payload.get("label_scheme", ""))
        evaluation_level = str(payload.get("evaluation_level", ""))
        rows.append(
            {
                "evaluation_level": evaluation_level,
                "label_scheme": label_scheme,
                "feature_set": str(payload.get("feature_set", "")),
                "rows": int(payload.get("rows", 0)),
                "families": int(payload.get("families", 0)),
                "fixed_thresholds_reference": json.dumps(payload.get("fixed_thresholds_reference", [])),
                "global_thresholds": json.dumps(payload.get("global_thresholds", [])),
                "global_class_counts": json.dumps(payload.get("global_class_counts", {}), sort_keys=True),
                "fold_thresholds": json.dumps(payload.get("fold_thresholds", [])),
                "fold_train_class_counts": json.dumps(payload.get("fold_train_class_counts", []), sort_keys=True),
                "fold_val_class_counts": json.dumps(payload.get("fold_val_class_counts", []), sort_keys=True),
                "quadratic_weighted_kappa_mean": float(payload.get("quadratic_weighted_kappa_mean", 0.0)),
                "balanced_accuracy_mean": float(payload.get("balanced_accuracy_mean", 0.0)),
                "macro_f1_mean": float(payload.get("macro_f1_mean", 0.0)),
                "source_file": summary_path.as_posix(),
            }
        )

    df = pd.DataFrame(rows).sort_values(["evaluation_level", "label_scheme"]).reset_index(drop=True)
    output_csv = Path(args.output_csv)
    output_md = Path(args.output_md)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    lines = [
        "# Binning Thresholds And Class Balance",
        "",
        "- Fixed-bin thresholds: `<2.5`, `2.5 to <4`, `>=4`.",
        "- Quantile-bin thresholds are learned from each training fold, so they vary by fold.",
        "- These runs are ordinal classification, so `QWK`, balanced accuracy, and macro F1 are not directly comparable to regression `MAE`.",
        "- Binned results can look worse than regression when binning removes within-bin detail or when the chosen thresholds create uneven class balance.",
        "",
    ]
    if df.empty:
        lines.append("No ordinal summary files were found.")
    else:
        for row in df.to_dict(orient="records"):
            lines.extend(
                [
                    f"## {row['evaluation_level']} / {row['label_scheme']}",
                    "",
                    f"- Feature set: `{row['feature_set']}`",
                    f"- Global thresholds used for summary counts: `{row['global_thresholds']}`",
                    f"- Global class counts: `{row['global_class_counts']}`",
                    f"- Fold thresholds: `{row['fold_thresholds']}`",
                    f"- Fold train class counts: `{row['fold_train_class_counts']}`",
                    f"- Fold validation class counts: `{row['fold_val_class_counts']}`",
                    f"- QWK: `{row['quadratic_weighted_kappa_mean']:.4f}`",
                    f"- Balanced accuracy: `{row['balanced_accuracy_mean']:.4f}`",
                    f"- Macro F1: `{row['macro_f1_mean']:.4f}`",
                    "",
                ]
            )
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("====================================================================")
    print("ORDINAL BINNING NOTE")
    print("====================================================================")
    print(f"Saved CSV: {output_csv}")
    print(f"Saved Markdown: {output_md}")


if __name__ == "__main__":
    main()
