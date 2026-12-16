"""Run or summarize the exploratory Stage 04b AD-versus-Normal occlusion analysis."""

import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

KEY_IDS = frozenset([*range(33, 41), 61, 62, 67, 68, *range(79, 83)])
ATLAS_IDS = set(range(1, 92))
EXCLUDED_ID = 91  # Whle_CER is not part of the ranking or its denominator.
REGIONS = ATLAS_IDS - {EXCLUDED_ID}
METRICS = {
    "zscore_zero_silhouette_drop": ("zscore", "zero", "occlude", "sil_score"),
    "spect_normative_silhouette_drop": ("spect", "normal", "occlude", "sil_score"),
    "zscore_regional_mean_cohens_d": ("zscore", "none", "zscore_d", "score_mean"),
}
OUTPUT_FIELDS = [
    "zscore_zero_rank", "region_id", "region_name", "n_voxels",
    "physician_ad_priority", *METRICS,
]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rank_rows(rows, metric):
    return sorted(rows, key=lambda row: (-float(row[metric]), row["region_id"]))


def summarize(rows, epoch):
    by_metric = {}
    identities = {}
    for metric, (arm, fill, method, field) in METRICS.items():
        by_id = {}
        for row in rows:
            if (row["arm"], row["fill"], row["method"]) != (arm, fill, method):
                continue
            if int(row["epoch"]) != epoch:
                continue
            region = int(row["region_id"])
            if region == EXCLUDED_ID:
                continue
            value = float(row[field])
            if region in by_id or not math.isfinite(value):
                raise ValueError(f"Invalid or duplicate score: {metric}, region {region}")
            identity = row["region_name"], int(row["n_voxels"])
            if identity != identities.setdefault(region, identity):
                raise ValueError(f"Conflicting atlas metadata for region {region}")
            by_id[region] = row[field]  # Preserve the precision of archived scores.
        if set(by_id) != REGIONS:
            raise ValueError(f"{metric}: expected exactly region IDs 1 through 90.")
        by_metric[metric] = by_id

    out = []
    for region in sorted(REGIONS):
        name, voxels = identities[region]
        out.append({
            "region_id": region, "region_name": name, "n_voxels": voxels,
            "physician_ad_priority": int(region in KEY_IDS),
            **{metric: scores[region] for metric, scores in by_metric.items()},
        })

    main = next(iter(METRICS))
    out = rank_rows(out, main)
    for rank, row in enumerate(out, 1):
        row["zscore_zero_rank"] = rank

    summary = []
    for metric in METRICS:
        ordered = rank_rows(out, metric)
        key = [float(r[metric]) for r in out if r["physician_ad_priority"]]
        other = [float(r[metric]) for r in out if not r["physician_ad_priority"]]
        wins = sum((x > y) + .5 * (x == y) for x in key for y in other)
        summary.append({
            "metric": metric,
            "top16_hits": sum(r["physician_ad_priority"] for r in ordered[:16]),
            "mean_rank": sum(i for i, r in enumerate(ordered, 1)
                             if r["physician_ad_priority"]) / len(key),
            "ranking_auroc": wins / (len(key) * len(other)),
        })
    return out, summary


def run_experiment(args):
    import numpy as np
    import torch
    from sklearn.metrics import silhouette_score
    from data import IMAGE_SHAPE, INPUT_COLUMNS, load_split
    from models import build_model

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    atlas = np.fromfile(args.atlas, dtype=np.int8).reshape(IMAGE_SHAPE)
    names = {int(r["number"]): r["name"].strip() for r in read_csv(args.region_names)}
    if set(np.unique(atlas)) != ATLAS_IDS | {0} or set(names) != ATLAS_IDS:
        raise ValueError("Expected the registered atlas with region IDs 1 through 91.")
    if names[EXCLUDED_ID] != "Whle_CER":
        raise ValueError("Region 91 must be the Whle_CER label.")
    template = [np.load(f, allow_pickle=False).astype(np.float32)
                for f in (args.mean_weight, args.mean_bias)]
    if any(v.shape != IMAGE_SHAPE or not np.isfinite(v).all() for v in template):
        raise ValueError("Normative mean arrays must be finite and match the atlas shape.")
    weight, intercept = (torch.from_numpy(v).to(device) for v in template)
    rows = [r for r in read_csv(args.manifest) if r["label"].strip().lower() in {"ad", "normal"}]
    labels = np.array([r["label"].strip().lower() for r in rows])
    ad = labels == "ad"
    if min(int(ad.sum()), int((~ad).sum())) < 2:
        raise ValueError("Need at least two AD and two Normal scans.")
    ages = np.asarray([float(r[args.age_column]) for r in rows], dtype=np.float32)
    if not np.isfinite(ages).all():
        raise ValueError("AD and Normal age values must be finite.")
    print(f"AD: {ad.sum()}, Normal: {(~ad).sum()}")

    def features(encoder, images, mask=None, normative=False):
        out = []
        with torch.inference_mode():
            for i in range(0, len(images), args.batch_size):
                x = torch.from_numpy(images[i:i + args.batch_size]).to(device)
                if mask is not None:
                    if normative:
                        age = torch.from_numpy(ages[i:i + len(x)]).to(device)[:, None, None, None]
                        x = torch.where(mask, weight * age + intercept, x)
                    else:
                        x = x.masked_fill(mask, 0)
                out.append(torch.nn.functional.normalize(encoder(x[:, None]).float(), dim=1)
                           .cpu().numpy())
        return np.concatenate(out)

    scores = []
    for arm, fill, checkpoint in [
        ("zscore", "zero", args.zscore_checkpoint),
        ("spect", "normal", args.spect_checkpoint),
    ]:
        # Use the Stage 02 loader on a local manifest containing only the needed columns.
        with TemporaryDirectory() as temp:
            subset = Path(temp) / "subset.csv"
            key = INPUT_COLUMNS[arm]
            write_csv(subset, [{"label": r["label"], key: r[key]} for r in rows], ["label", key])
            images, order, _ = load_split(subset, input=arm, data_dir=args.data_dir,
                                          num_threads=args.num_threads, verbose=False)
        if not np.array_equal(order, labels):
            raise ValueError("Image and label order mismatch.")
        # This reader accepts only local, trusted Stage 02 checkpoints.
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        allowed = {arm, "zscore_clipped"} if arm == "zscore" else {arm}
        if ck.get("input") not in allowed or int(ck["epoch"]) != args.epoch:
            raise ValueError("Checkpoint input or epoch does not match the requested analysis.")
        encoder = build_model(ck.get("config", {}).get("model", "resnet18"), in_channels=1).encoder
        encoder.load_state_dict(ck["encoder_state_dict"], strict=True)
        encoder = encoder.to(device).eval()
        full = silhouette_score(features(encoder, images), labels, metric="cosine")
        for region in sorted(REGIONS):
            roi = atlas == region
            mask = torch.from_numpy(roi).to(device)
            after = silhouette_score(features(encoder, images, mask, fill == "normal"),
                                     labels, metric="cosine")
            info = {"arm": arm, "epoch": args.epoch, "region_id": region,
                    "region_name": names[region], "n_voxels": int(roi.sum())}
            scores.append({**info, "fill": fill, "method": "occlude", "sil_score": full - after})
            if arm == "zscore":
                vals = images[:, roi].mean(axis=1)
                a, b = vals[ad], vals[~ad]
                pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                                 / (len(a) + len(b) - 2))
                if not np.isfinite(pooled) or pooled <= 0:
                    raise ValueError(f"Undefined regional Cohen's d for region {region}.")
                scores.append({**info, "fill": "none", "method": "zscore_d",
                               "score_mean": (a.mean() - b.mean()) / pooled})
            print(f"{arm}: region {region:02d}, silhouette drop {full - after:+.5f}", flush=True)
        del images, encoder, ck
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    summary = modes.add_parser("summarize", help="Rank aggregate rows from the original 04b export.")
    summary.add_argument("--scores", type=Path, required=True)
    run = modes.add_parser("run", help="Recompute from authorized scans and local checkpoints.")
    for name in ("manifest", "data-dir", "atlas", "region-names", "mean-weight", "mean-bias",
                 "spect-checkpoint", "zscore-checkpoint"):
        run.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--age-column", default="age")
    run.add_argument("--batch-size", type=int, default=16)
    run.add_argument("--num-threads", type=int, default=4)
    run.add_argument("--device")
    for p in (summary, run):
        p.add_argument("--epoch", type=int, default=500)
        p.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "run" and min(args.batch_size, args.num_threads) < 1:
        parser.error("Batch size and reader count must be positive.")
    rank_file = args.out_dir / "ad_vs_normal_region_ranking.csv"
    metrics_file = args.out_dir / "ad_vs_normal_metrics.csv"
    if rank_file.exists() or metrics_file.exists():
        parser.error("Choose a fresh output directory; existing results are not overwritten.")
    scores = read_csv(args.scores) if args.mode == "summarize" else run_experiment(args)
    ranking, metrics = summarize(scores, args.epoch)
    write_csv(rank_file, ranking, OUTPUT_FIELDS)
    write_csv(metrics_file, metrics, ["metric", "top16_hits", "mean_rank", "ranking_auroc"])


if __name__ == "__main__":
    main()
