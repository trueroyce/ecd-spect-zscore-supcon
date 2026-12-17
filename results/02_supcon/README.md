# Stage 02: SupCon pretraining diagnostics

Each directory contains a 500-epoch training log. Values are training-objective diagnostics, not held-out metrics. The runs used the spatial-padding protocols listed in the [root README](../../README.md#stage-02-supervised-contrastive-pretraining); comparisons between those protocol families do not isolate clipping alone.

| Input | Epoch 1 loss | Epoch 500 loss |
| --- | ---: | ---: |
| [SPECT](spect/loss_log.csv) | 3.142616 | 1.373986 |
| [Clipped Z-score](zscore_clipped/loss_log.csv) | 3.007305 | 1.318410 |
| [Unclipped Z-score](zscore_unclipped/loss_log.csv) | 3.102428 | 1.346459 |
| [SPECT + clipped Z-score, early fusion](spect_zscore_clipped/loss_log.csv) | 3.072194 | 1.352702 |

The early-fusion [epoch-500 t-SNE](spect_zscore_clipped/tsne_train_epoch_0500.png) is the original static export of 1,499 pretraining samples. It is not the Stage 03 all-2,147-scan analysis or a downstream evaluation. No raw scans, sample identifiers, embedding arrays or point-coordinate tables are included.
