#!/usr/bin/env python3
"""Plot archived training losses and collect existing t-SNE exports, without inference."""
import argparse
import csv
import html
from math import isfinite
from pathlib import Path
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "spect": ("SPECT", "#126496", "-"),
    "zscore_clipped": ("Clipped Z-score", "#ad421f", "--"),
    "zscore_unclipped": ("Unclipped Z-score", "#1a7750", "-."),
    "spect_zscore_clipped": ("SPECT + clipped Z-score (early fusion)", "#735098", ":"),
}
TSNE_NAME = re.compile(r"tsne_train_epoch_\d+\.png")


def read_loss(path):
    with path.open(encoding="utf-8-sig", newline="") as inp:
        rows = list(csv.DictReader(inp))
    epoch = [int(row["epoch"]) for row in rows]
    loss = [float(row["loss"]) for row in rows]
    if epoch != list(range(1, 501)) or not all(isfinite(x) for x in loss):
        raise ValueError(f"{path.name}: expected one finite loss value for every epoch from 1 to 500.")
    return epoch, loss


def plot_loss(results, target):
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9})
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    for run, (label, color, ls) in RUNS.items():
        epoch, loss = read_loss(results / run / "loss_log.csv")
        ax.plot(epoch, loss, color=color, linestyle=ls, linewidth=1.1, label=label)
    ax.set(xlabel="Epoch", ylabel="Training SupCon loss", xlim=(1, 500))
    ax.set_title("Stage 02: pretraining loss", loc="left", fontweight="bold")
    ax.grid(axis="y", color="#ddd", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    for ext in ("pdf", "eps"):
        fig.savefig(target / f"supcon_training_loss.{ext}")
    plt.close(fig)


def archive_gallery(results, target):
    blocks = []
    for run, (label, _, _) in RUNS.items():
        images = [x for x in sorted((results / run).glob("tsne_train_epoch_*.png"))
                  if TSNE_NAME.fullmatch(x.name) and x.is_file()]
        blocks.append(f"<section><h2>{html.escape(label)}</h2>")
        if not images:
            blocks.append("<p>No precomputed t-SNE image in the archive.</p>")
        for src in images:
            dst = target / "tsne" / run / src.name
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dst)
            href = html.escape(dst.relative_to(target).as_posix(), quote=True)
            file_label = html.escape(src.name)
            blocks.append(f'<figure><a href="{href}"><img src="{href}" alt="{file_label}"></a>'
                          f'<figcaption>{file_label}</figcaption></figure>')
        blocks.append("</section>")
    head = (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Stage 02: archived t-SNE images</title>'
        '<style>body{font:16px system-ui,sans-serif;max-width:75rem;margin:2rem auto;padding:0 1rem;color:#222}'
        'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(23rem,100%),1fr));gap:1rem}'
        'section{border:1px solid #ddd;border-radius:.4rem;padding:.8rem}figure{margin:0}img{width:100%;height:auto}</style>'
        '<h1>Stage 02: archived t-SNE images</h1>'
        '<p>Original static exports from the pretraining pool. No embeddings are recalculated, '
        'and panels are not aligned in a common t-SNE space. '
        'These plots are not downstream performance estimates.</p><main>'
    )
    (target / "tsne_gallery.html").write_text(head + "\n".join(blocks) + "</main></html>\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=ROOT / "results" / "02_supcon")
    p.add_argument("--out-dir", type=Path, default=ROOT / "local" / "stage02_plots")
    a = p.parse_args()
    a.out_dir.mkdir(exist_ok=True, parents=True)
    plot_loss(a.results_dir, a.out_dir)
    archive_gallery(a.results_dir, a.out_dir)
    print(f"Saved loss PDF/EPS and the static t-SNE gallery to {a.out_dir}")


if __name__ == "__main__":
    main()
