"""Compute per-rule accuracy of IRM / DTM / DPM on the DGA splits.

Reads every CSV in both DGA folders (train, val, test) and reports:
  - 弃权数  (abstain: rule output is empty string)
  - 正确数  (correct: rule == origin and rule != "")
  - 错误数  (wrong:   rule != origin and rule != "")
  - 有效准确率 (correct / (correct + wrong), only counting rules that spoke)
  - 严格准确率 (correct / total, treating abstention as a miss)

Results are written to results/rule_accuracy.csv (one row per dataset ×
split × rule) and a summary is printed to stdout.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parent / "data"

# Folder display name → (subfolder, csv prefix)
FOLDERS = [
    ("全部数据集", "全部数据集", "unreliable"),
    ("保留真实标签", "保留真实标签", "covered"),
]

RULE_COLS = ["IRM", "DTM", "DPM"]
SPLITS = ["train", "val", "test"]


def process_csv(csv_path: Path) -> dict[str, dict[str, int]]:
    """Count correct / wrong / abstain for each rule in one CSV."""
    counts: dict[str, dict[str, int]] = {
        rule: {"correct": 0, "wrong": 0, "abstain": 0}
        for rule in RULE_COLS
    }
    with open(csv_path, "r", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            origin = row["origin"].strip()
            for rule in RULE_COLS:
                out = row[rule].strip()
                if out == "":
                    counts[rule]["abstain"] += 1
                elif out == origin:
                    counts[rule]["correct"] += 1
                else:
                    counts[rule]["wrong"] += 1
    return counts


def main() -> None:
    results: list[dict[str, str | int | float]] = []

    for display, subfolder, prefix in FOLDERS:
        folder = DATA_ROOT / subfolder
        for split in SPLITS:
            csv_path = folder / f"DGA_{prefix}_{split}.csv"
            if not csv_path.exists():
                print(f"  ! missing: {csv_path}")
                continue

            counts = process_csv(csv_path)
            total = sum(next(iter(counts.values())).values())  # any rule → same total
            print(f"\n[{display}]  {split:5s}  (total = {total})")
            for rule in RULE_COLS:
                c = counts[rule]
                n_valid = c["correct"] + c["wrong"]
                eff_acc = c["correct"] / n_valid * 100 if n_valid else 0.0
                strict_acc = c["correct"] / total * 100 if total else 0.0
                print(
                    f"  {rule}: 弃权 {c['abstain']:4d}  "
                    f"正确 {c['correct']:4d}  错误 {c['wrong']:4d}  "
                    f"有效准确率 {eff_acc:5.2f}%  严格准确率 {strict_acc:5.2f}%"
                )
                results.append({
                    "dataset": display,
                    "split": split,
                    "rule": rule,
                    "total": total,
                    "correct": c["correct"],
                    "wrong": c["wrong"],
                    "abstain": c["abstain"],
                    "valid_accuracy_pct": round(eff_acc, 2),
                    "strict_accuracy_pct": round(strict_acc, 2),
                })

    # Save -----------------------------------------------------------
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "rule_accuracy.csv"
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "dataset", "split", "rule", "total",
                "correct", "wrong", "abstain",
                "valid_accuracy_pct", "strict_accuracy_pct",
            ],
        )
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
