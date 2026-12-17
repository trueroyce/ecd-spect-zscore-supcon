#!/usr/bin/env python3
"""Check study split and held-out roster identity without printing scan identifiers."""
import argparse
import csv
from collections import Counter
from pathlib import Path

EXPECTED = Counter({"ad": 25, "dlb": 25})
INPUTS = ("spect", "zscore", "fusion", "zscore_noclip", "spect_zscore")
MODES = ("baseline", "linear_probe", "mlp", "partial_ft", "full_ft")

def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def check(rows, label_col, expected):
    keys = [row["path"] for row in rows]
    labels = [row[label_col].strip().lower() for row in rows]
    if (any(not key.strip() for key in keys) or len(set(keys)) != len(keys)
            or Counter(labels) != expected):
        raise ValueError("Invalid membership or class counts")
    return dict(zip(keys, labels))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True, help="As-run downstream_split.csv")
    parser.add_argument("--runs", type=Path, required=True, help="As-run Stage 05 output directory")
    parser.add_argument("--label-column", help="Override the detected diagnosis column in the saved split.")
    args = parser.parse_args()
    try:
        split = read_rows(args.split)
        legacy = "\u8a3a\u65b7_\u6574\u4f75"
        label_column = args.label_column or ("label" if split and "label" in split[0] else legacy)
        check(split, label_column, Counter({"ad": 125, "dlb": 125}))
        reference = check([r for r in split if r["fold"] == "test"], label_column, EXPECTED)
        validation = [check([r for r in split if r["fold"] == str(f)], label_column,
                            Counter({"ad": 20, "dlb": 20})) for f in range(5)]
    except (OSError, ValueError, KeyError, csv.Error):
        print("FAIL: invalid or unreadable 160/40/50 study split.")
        return 1
    good = missing = failed = 0
    for arm in INPUTS:
        for mode in MODES:
            for fold in range(5):
                run = args.runs / arm / mode / f"fold{fold}"
                if not (run / "metrics.json").is_file():
                    missing += 1
                    continue
                try:
                    rows = read_rows(run / "predictions.csv")
                    held_out = check([r for r in rows if r["subset"] == "test"], "label", EXPECTED)
                    val = check([r for r in rows if r["subset"] == "val"], "label",
                                Counter({"ad": 20, "dlb": 20}))
                    if held_out != reference or val != validation[fold] or len(rows) != 90:
                        raise ValueError("Unexpected prediction membership")
                except (OSError, ValueError, KeyError, csv.Error):
                    print(f"FAIL: {arm}/{mode}/fold{fold} prediction roster differs or is unreadable.")
                    failed += 1
                else:
                    good += 1
    print(f"Checked {good + failed}; matched {good}; mismatched {failed}; not complete {missing}.")
    return 1 if failed else (2 if missing else 0)

if __name__ == "__main__":
    raise SystemExit(main())
