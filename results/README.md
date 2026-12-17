# Downstream AD vs DLB results

[Download the aggregate CSV](downstream_ad_vs_dlb.csv). It contains 15 configurations from the completed three-input batch, with accuracy, balanced accuracy, macro F1, and AUROC. Values are on a 0–1 scale. The scores were retained from the author's `ensemble_results.csv` export; the input and baseline labels were clarified for this repository.

- **Individual models (`folds_*`)**: Five models were fitted per configuration. Each fit used 160 training scans and 40 validation scans from the same 200-scan development pool. Each model was evaluated on the **same fixed set of 50 held-out scans**. The CSV reports the mean and standard deviation of the resulting five scores. The standard deviation describes variation across fits, not a confidence interval or variation across independent test sets.
- **Ensemble (`ensemble_*`)**: Predictions from those five models were combined first, then scored once on the same 50 scans. `ensemble_n` counts scans, not model predictions.
- **Input labels**: `spect` is the perfusion input; `zscore_clipped` is the normative Z-score input with negative values set to zero; `feature_fusion` combines features from two separate single-input 3D encoders. It is not the Stage 02 two-channel input (`spect_zscore_clipped`). `from_scratch` uses no pretrained initialization.
- **Scope**: Unclipped Z-score and two-channel pretraining are not represented in this result snapshot. This is an aggregate export, not patient-level data or a substitute for rerunning training and evaluation with authorized scans.

## Verify the tables from a clean checkout

```sh
python scripts/replay_results.py --stage 05
```

This command checks all per-fit group memberships and regenerates means and sample standard deviations (ddof=1). It displays ensemble metrics from the aggregate export; recomputing them requires the private per-scan predictions. It does not retrain or recompute test predictions. When the final snapshot is available, add `--require-complete` to require all five inputs.

## Selected results

| Input | Strategy | Mean balanced accuracy | Mean AUROC | Ensemble balanced accuracy | Ensemble AUROC |
| --- | --- | ---: | ---: | ---: | ---: |
| `spect` | `from_scratch` | 0.648 | 0.649 | 0.660 | 0.664 |
| `spect` | `full_ft` | 0.816 | 0.901 | 0.860 | 0.922 |
| `zscore_clipped` | `from_scratch` | 0.572 | 0.646 | 0.640 | 0.675 |
| `zscore_clipped` | `full_ft` | 0.736 | 0.835 | 0.780 | 0.846 |
| `feature_fusion` | `from_scratch` | 0.620 | 0.641 | 0.640 | 0.683 |
| `feature_fusion` | `full_ft` | 0.816 | 0.909 | 0.840 | 0.915 |

## Per-fold audit and settings used

The [75-row audit CSV](downstream_ad_vs_dlb_folds.csv) contains one row per input, strategy, and development fold, including the selected epoch and held-out test metrics. Every run used 160 training, 40 validation, and 50 fixed test scans. The selected checkpoint minimized validation loss. Test-fold means and sample standard deviations in the 15-row table were verified against this file. Ensemble scores are reported separately; per-fold aggregate scores are not sufficient to reconstruct the ensemble.

Training augmentation was enabled for all 75 runs. The from-scratch strategy used random initialization and Adam learning rates of 0.00005 for both encoder and head. The remaining four strategies loaded the epoch-500 SupCon encoder and used a head learning rate of 0.0001; partial and full fine-tuning used an encoder learning rate of 0.00005. Linear probe and MLP had no encoder optimizer learning rate. None of these training exports contain per-scan identifiers or predictions. The unclipped Z-score and two-channel runs are not included in this snapshot.
