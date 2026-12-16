"""Stage 01: create disjoint scan manifests without opening any image files."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

FIELDS = ("source_site", "source_label", "site", "label", "path", "zscore_path")
CLASSES = ("Normal", "MCI", "AD", "DLB", "others")
DOWNSTREAM_LABELS = ("AD", "DLB")  # This order is part of the random protocol.


def read_manifest(path, columns):
    """Read only the six fields needed by this workflow."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(columns.values()) - set(reader.fieldnames or ())
        if missing:
            raise ValueError("The input is missing one or more configured columns.")
        return [{name: (row[col] or "") for name, col in columns.items()} for row in reader]


def partition(rows, downstream_site, excluded_site, per_class=125, seed=20261203):
    if not rows or not downstream_site or not excluded_site or downstream_site == excluded_site:
        raise ValueError("Provide a nonempty manifest and two distinct site codes.")
    if per_class < 1:
        raise ValueError("The per-class count must be positive.")
    if any(not row[field].strip() for row in rows for field in FIELDS):
        raise ValueError("Required manifest fields cannot be empty.")
    for field, prefix in (("path", "SPECT/"), ("zscore_path", "zscore/")):
        keys = [row[field] for row in rows]
        if len(set(keys)) != len(keys) or any(not key.startswith(prefix) for key in keys):
            raise ValueError(f"{field} must contain unique keys beginning with {prefix}.")
    if not {row["label"] for row in rows}.issubset(CLASSES):
        raise ValueError("Unknown harmonized class label.")

    excluded = [row for row in rows if row["source_site"] == excluded_site]
    if not excluded:
        raise ValueError("The specified excluded site is absent from the manifest.")
    rng = np.random.default_rng(seed)
    chosen = set()
    for label in DOWNSTREAM_LABELS:
        # Select by the original site and label, not by their harmonized values.
        # The legacy script put the first 50 in test and the next 75 in dev.
        # Taking the first 125 of the same permutation preserves their union.
        candidates = sorted(
            (row["path"] for row in rows
             if row["source_site"] == downstream_site and row["source_label"] == label)
        )
        if len(candidates) < per_class:
            raise ValueError(f"Not enough eligible scans in the {label} candidate pool.")
        chosen.update(candidates[int(i)] for i in rng.permutation(len(candidates))[:per_class])

    pool = [row for row in rows if row["path"] in chosen]
    pretrain = [row for row in rows if row["path"] not in chosen
                and row["source_site"] != excluded_site]
    if any(row["source_label"] != row["label"] for row in pool):
        raise ValueError("A downstream label differs from its verified source label.")
    if len(pretrain) + len(pool) + len(excluded) != len(rows):
        raise ValueError("The partition does not cover the input exactly.")
    return pretrain, pool, excluded


def label_counts(rows):
    observed = Counter(row["label"] for row in rows)
    return {label: observed[label] for label in CLASSES}


def verify_study_counts(rows, pretrain, pool, excluded, downstream_site):
    expected = (
        {"Normal": 175, "MCI": 753, "AD": 595, "DLB": 372, "others": 642},
        {"Normal": 152, "MCI": 753, "AD": 395, "DLB": 218, "others": 629},
        {"Normal": 0, "MCI": 0, "AD": 125, "DLB": 125, "others": 0},
        {"Normal": 23, "MCI": 0, "AD": 75, "DLB": 29, "others": 13},
    )
    actual = tuple(label_counts(part) for part in (rows, pretrain, pool, excluded))
    candidate_counts = Counter(row["source_label"] for row in rows
                               if row["source_site"] == downstream_site
                               and row["source_label"] in DOWNSTREAM_LABELS)
    if (actual != expected or candidate_counts != {"AD": 266, "DLB": 291}
            or len({row["site"] for row in pretrain}) != 6):
        raise ValueError("The manifest does not match the documented study counts.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="New local directory for private manifests and aggregate counts.")
    parser.add_argument("--downstream-site", required=True, help="Original downstream site code.")
    parser.add_argument("--excluded-site", required=True, help="Original site code to exclude.")
    parser.add_argument("--per-class", type=int, default=125)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--verify-study-counts", action="store_true")
    for field in FIELDS:
        parser.add_argument(f"--{field.replace('_', '-')}-column", default=field)
    args = parser.parse_args()
    columns = {field: getattr(args, f"{field}_column") for field in FIELDS}
    try:
        rows = read_manifest(args.input, columns)
        pretrain, pool, excluded = partition(
            rows, args.downstream_site, args.excluded_site, args.per_class, args.seed
        )
        if args.verify_study_counts:
            verify_study_counts(rows, pretrain, pool, excluded, args.downstream_site)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for name, part in (("cl_train.csv", pretrain), ("downstream_pool.csv", pool)):
            with (args.output_dir / name).open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(part)
        summary = {
            "seed": args.seed, "numpy_version": np.__version__, "unit": "scan",
            "inventory": label_counts(rows), "pretraining": label_counts(pretrain),
            "downstream_pool": label_counts(pool), "excluded_site": label_counts(excluded),
        }
        (args.output_dir / "split_counts.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Pretraining: {len(pretrain)}; downstream pool: {len(pool)}; excluded: {len(excluded)}.")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Stage 01 failed: {exc}\n")


if __name__ == "__main__":
    main()
