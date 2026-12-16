# Stage 03: Exploratory representation analysis

The figure compares perfusion SPECT with clipped normative Z-score at 11 checkpoints on the same 2,147-scan SupCon training pool. Labels comprise five diagnosis groups, including Others. The 512-dimensional encoder features are evaluated using cosine silhouette; the 2D t-SNE coordinates are evaluated using Euclidean silhouette. The upstream sweep fitted t-SNE separately at each checkpoint and for each input; the panels do not share an embedding space. This is a descriptive, in-training analysis, not a test of classification performance or generalization.

At epoch 500, the SPECT and clipped Z-score silhouettes were 0.790 and 0.786 in encoder space and 0.573 and 0.666 in t-SNE space, respectively. The stronger 2D separation does not imply better separation in encoder space.

## Regenerate the figure

From the repository root:

```sh
python -m pip install -r requirements-stage03-plot.txt
python scripts/plot_stage03_silhouette.py
```

The script reads [the aggregate CSV](cl_train_silhouette.csv), a filtered export of the author's `metrics_sweep.csv` (training pool, diagnosis including Others). It writes vector EPS and PDF files under `results/03_embeddings/figures/`. The plotting step does not recreate the encoder features, re-fit t-SNE, or need access to scans. Older development/test and held-out site analyses are not included in this figure.
