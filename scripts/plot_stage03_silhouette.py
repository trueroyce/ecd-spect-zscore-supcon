"""Regenerate the Stage 03 diagnostic silhouette figure from aggregate metrics."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "03_embeddings"
ARMS = {
    "spect": ("Perfusion SPECT", "#13588a", "o", "-"),
    "zscore_clipped": ("Clipped Z-score", "#9e421a", "s", "--"),
}
METRICS = (
    ("silhouette_512d_cosine", "A   Encoder space (512D, cosine)"),
    ("silhouette_tsne_2d_euclidean", "B   t-SNE space (2D, Euclidean)"),
)


def read_metrics(path):
    data = {arm: {} for arm in ARMS}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            arm, epoch = row["input"], int(row["epoch"])
            scores = tuple(float(row[key]) for key, _ in METRICS)
            if arm not in data or epoch in data[arm]:
                raise ValueError(f"Unexpected or duplicate checkpoint: {arm}, {epoch}")
            if (int(row["n_scans"]), int(row["n_classes"])) != (2147, 5):
                raise ValueError("Expected the five-class, 2,147-scan pretraining pool.")
            if not all(math.isfinite(v) and -1 <= v <= 1 for v in scores):
                raise ValueError(f"Invalid silhouette score: {arm}, {epoch}")
            data[arm][epoch] = scores
    expected = set(range(0, 501, 50))
    if any(set(group) != expected for group in data.values()):
        raise ValueError("Both inputs must contain epochs 0 through 500 in steps of 50.")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS / "cl_train_silhouette.csv")
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "figures")
    args = parser.parse_args()
    data = read_metrics(args.input)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), sharey=True, facecolor="white")
        fig.subplots_adjust(left=.105, right=.985, bottom=.195, top=.78, wspace=.13)
        for i, (ax, (_, title)) in enumerate(zip(axes, METRICS)):
            ax.axhline(0, color="#878787", linewidth=.8, zorder=1)
            for arm, (label, color, marker, style) in ARMS.items():
                epochs = sorted(data[arm])
                ax.plot(epochs, [data[arm][epoch][i] for epoch in epochs], label=label,
                        color=color, marker=marker, linestyle=style, linewidth=1.6,
                        markersize=3.7, zorder=3)
            ax.set(title=title, xlabel="Pretraining epoch", xlim=(-12, 512), ylim=(-.1, .9))
            ax.xaxis.set_major_locator(MultipleLocator(100))
            ax.yaxis.set_major_locator(MultipleLocator(.2))
            ax.grid(axis="y", color="#dedede", linewidth=.55)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Diagnostic silhouette")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
        fig.text(.5, .028, "SupCon training pool: 2,147 scans, five diagnosis groups",
                 ha="center", color="#333333", fontsize=8)
        for extension in ("eps", "pdf"):
            fig.savefig(args.out_dir / f"cl_train_silhouette.{extension}",
                        facecolor="white", transparent=False)
        plt.close(fig)


if __name__ == "__main__":
    main()
