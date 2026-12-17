#!/usr/bin/env python3
"""Verify and replay the tracked aggregate results. No clinical data needed."""
import argparse
import csv
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
RUNS = ("spect", "zscore_clipped", "zscore_unclipped", "spect_zscore_clipped")
ARMS = ("spect", "zscore_clipped", "feature_fusion", "zscore_unclipped", "spect_zscore_clipped")
MODES = ("from_scratch", "linear_probe", "mlp", "partial_ft", "full_ft")
METRICS = ("acc", "bacc", "f1_macro", "auc")
REGIONAL = {
    "Clipped Z-score (zero fill)": "zscore_zero_silhouette_drop",
    "SPECT (normative fill)": "spect_normative_silhouette_drop",
    "Regional mean Z-score (signed Cohen's d)": "zscore_regional_mean_cohens_d",
}


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def need(condition, message):
    if not condition:
        raise ValueError(message)


def score(value):
    x = float(value)
    need(isfinite(x) and 0.0 <= x <= 1.0, "Metric must be between zero and one.")
    return x


def stage02(root):
    print("Stage 02 training objective")
    print("| Input | Epoch 1 | Epoch 500 |")
    print("| --- | ---: | ---: |")
    for arm in RUNS:
        rows = load(root / "02_supcon" / arm / "loss_log.csv")
        need([int(r["epoch"]) for r in rows] == list(range(1, 501)), f"{arm}: expected epochs 1–500.")
        loss = [float(r["loss"]) for r in rows]
        need(all(isfinite(x) for x in loss), f"{arm}: nonfinite loss.")
        print(f"| {arm} | {loss[0]:.6f} | {loss[-1]:.6f} |")


def stage04b(root):
    rows = load(root / "04b_ad_vs_normal" / "ad_vs_normal_region_ranking.csv")
    region = [int(r["region_id"]) for r in rows]
    need(sorted(region) == list(range(1, 91)), "Expected the 90 included regions, each exactly once.")
    flags = [int(r["physician_ad_priority"]) for r in rows]
    need(set(flags) == {0, 1} and sum(flags) == 16, "Expected 16 priority regions.")
    print("\nStage 04b: AD versus Normal, exploratory")
    print("| Regional score | Top 16 hits | Mean priority rank | Ranking AUROC |")
    print("| --- | ---: | ---: | ---: |")
    for title, column in REGIONAL.items():
        values = [float(r[column]) for r in rows]
        need(all(isfinite(x) for x in values), f"{column}: nonfinite score.")
        order = sorted(range(len(rows)), key=lambda i: (-values[i], region[i]))
        hits = sum(flags[i] for i in order[:16])
        rank = mean(j for j, i in enumerate(order, 1) if flags[i])
        priority = [x for x, f in zip(values, flags) if f]
        other = [x for x, f in zip(values, flags) if not f]
        auc = mean(1 if p > q else 0.5 if p == q else 0 for p, q in product(priority, other))
        print(f"| {title} | {hits}/16 | {rank:.3f} | {auc:.6f} |")


def stage05(root, require_complete):
    fits = {}
    summaries = {}
    for r in load(root / "downstream_ad_vs_dlb_folds.csv"):
        key = (r["input"], r["mode"], int(r["fold"]))
        need(key not in fits, f"Duplicate fit: {key}.")
        need(tuple(int(r[k]) for k in ("train_n", "val_n", "test_n")) == (160, 40, 50),
             f"Unexpected fit cohort sizes: {key}.")
        fits[key] = r
    for r in load(root / "downstream_ad_vs_dlb.csv"):
        key = (r["input"], r["mode"])
        need(key not in summaries, f"Duplicate summary: {key}.")
        need(int(r["n_folds"]) == 5 and int(r["ensemble_n"]) == 50, f"Unexpected ensemble size: {key}.")
        summaries[key] = r
    active_arms = set(a for a, _ in summaries)
    expected = set(product(active_arms, MODES))
    need(bool(expected) and active_arms <= set(ARMS) and expected == set(summaries),
         "Each archived input must have the five expected strategies.")
    need(set(fits) == {(a, m, f) for a, m in expected for f in range(5)},
         "Fit rows must match the summary configurations and all five folds.")
    missing = [arm for arm in ARMS if arm not in active_arms]
    need(not require_complete or not missing, f"Missing final input arms: {', '.join(missing)}.")
    print(f"\nStage 05: {len(summaries)} configurations, {len(fits)} fits.")
    if missing:
        print("Not in this snapshot: " + ", ".join(missing) + ".")
    print("| Input | Strategy | Mean bACC | Mean AUROC | Ensemble bACC | Ensemble AUROC |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for key in sorted(expected, key=lambda k: (ARMS.index(k[0]), MODES.index(k[1]))):
        row = summaries[key]
        computed = {}
        for metric in METRICS:
            values = [score(fits[(*key, f)]["test_" + metric]) for f in range(5)]
            computed[metric] = mean(values)
            for stat, value in [("mean", computed[metric]), ("sd", stdev(values))]:
                stored = score(row[f"folds_{metric}_{stat}"])
                need(isclose(stored, value, abs_tol=1e-9, rel_tol=0), f"{key}: {metric} {stat} differs.")
            score(row[f"ensemble_{metric}"])
        print(f"| {key[0]} | {key[1]} | {computed['bacc']:.3f} | {computed['auc']:.3f} | "
              f"{float(row['ensemble_bacc']):.3f} | {float(row['ensemble_auc']):.3f} |")
    print("Fold means/SDs were recomputed. Ensemble metrics were replayed from the aggregate export.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "02", "04b", "05"), default="all")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--require-complete", action="store_true", help="Require all five Stage 05 input arms.")
    args = parser.parse_args()
    try:
        if args.stage in ("02", "all"):
            stage02(args.results_dir)
        if args.stage in ("04b", "all"):
            stage04b(args.results_dir)
        if args.stage in ("05", "all"):
            stage05(args.results_dir, args.require_complete)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Result check failed: {exc}\n")


if __name__ == "__main__":
    main()
