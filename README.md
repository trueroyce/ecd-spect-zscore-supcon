# ECD SPECT Z-Score SupCon

Experiment code for comparing brain perfusion ECD SPECT and normative Z-score representations. This repository documents the experimental workflow from data preparation to representation learning. The Stage 05 runner evaluates pretrained transfer and from-scratch controls on a fixed held-out test set.

## Rebuild the reported outputs without clinical data

From a clean checkout, using Python 3:

```sh
python scripts/replay_results.py
python scripts/replay_results.py --stage 05 --require-complete
python -m pip install -r requirements-stage03-plot.txt
python scripts/plot_stage03_silhouette.py
python scripts/plot_stage02_diagnostics.py
```

The first command uses only the Python standard library. It checks the four Stage 02 logs, recalculates the Stage 04b rankings, and rebuilds Stage 05 fold summaries from the tracked per-fit aggregate metrics. It reads ensemble metrics from the tracked export, not from individual predictions. Use `--stage 02`, `--stage 04b`, or `--stage 05` for just one output, and `--stage 05 --require-complete` to verify the final five-input snapshot. The plotting commands write the Stage 03 silhouette figure and the four Stage 02 loss curves as vector PDF and EPS. Stage 02 also creates a local gallery of the existing t-SNE PNGs without recalculating the coordinates.

| Step | In a clean checkout | With authorized local data |
| --- | --- | --- |
| 01 | Run synthetic tests | Recreate the pretraining and downstream pools |
| 02 | Check four loss logs and view the archived early-fusion t-SNE | Pretrain the encoders and regenerate embeddings |
| 03 | Recreate the two-panel silhouette figure | Recalculate the underlying embeddings and silhouette scores |
| 04b | Recalculate the exploratory AD-vs-Normal region rankings | Repeat the regional perturbation with images, masks and the reference |
| 05 | Recalculate fold means/SDs and view archived ensemble results | Retrain the models and rebuild ensemble predictions |

The final course snapshot contains 125 Stage 05 fits and 25 ensembles across five input settings. No clinical example or trained weights are provided. The **local** commands below require authorized inputs and are separate from the aggregate replay.

## Environment for rerunning with authorized clinical data

The [training requirements](requirements-training.txt) use the direct third-party imports and versions from the author's reported Windows environment. The inventory lists PyTorch `2.8.0+cu129`; use the appropriate build for your CPU or CUDA setup.

```sh
python -m pip install -r requirements-training.txt
```

This documents the training environment, not a guarantee of an identical GPU rerun on another platform. Clinical volumes, cohort manifests, normative-reference files and trained weights are not distributed. The plotting environment above is independent and does not need these inputs.

## Set up and test

```sh
python -m pip install -r requirements-stage01.txt
python -m unittest discover -s tests -p test_split_datasets.py -v
```

The tests generate invented manifests automatically. They check that Stage 01 reproduces the legacy pool-selection algorithm on synthetic data, is independent of input row order for selection, rejects duplicate paths, and writes only the specified workflow fields.

## Run Stage 01 on an authorized local manifest

```sh
python scripts/split_datasets.py --input /path/to/local_manifest.csv --output-dir local/stage01 --downstream-site ORIGINAL_DOWNSTREAM_SITE --excluded-site ORIGINAL_RESERVED_SITE --verify-study-counts
```

Replace the site values with the original source codes in the authorized manifest. Required input columns are `source_site`, `source_label`, `site` (harmonized site), `label` (harmonized diagnosis), `path` (original SPECT sort key), and `zscore_path`. For a manifest with different headers, rename them locally or pass `--source-site-column`, `--source-label-column`, `--site-column`, `--label-column`, `--path-column`, and `--zscore-path-column` as needed. Keep the original path strings and class labels: changing sort keys can change the sampled cohort. The expected path prefixes are `SPECT/` and `zscore/`. The script never opens the referenced image files.

Stage 01 excludes 140 of 2,537 scans from the reserved site. It draws 125 scans per original downstream class (AD and DLB) from one original source site and places the remaining 2,147 eligible scans in the five-class SupCon pretraining set. For each class, the input path keys are sorted and permuted with a shared NumPy generator (seed 20261203; AD first, then DLB). The resulting 250-scan pool has the same selection rule as the union of the original development and test manifests; there is no 150/100 split in this interface.

| Local output | Contents |
| --- | --- |
| `cl_train.csv` | Private scan manifest for SupCon pretraining |
| `downstream_pool.csv` | Private 250-scan pool for the later downstream split |
| `split_counts.json` | Aggregate label counts and sampling information |

Stage 05 performs the separate 200/50 split and the five development folds (160 train / 40 validation per fold). All models use the same fixed test set. The original 150/100 partition is historical, not the final evaluation design.

## Data boundary

Clinical scans, input manifests, row-level outputs, embeddings, predictions and weights are not included. The Stage 01 manifests contain local image references and should not be committed. Validation is at the scan-path level; it does not establish patient-level independence. Synthetic tests verify the workflow, not reproduction of the clinical metrics.

## Stage 02: supervised contrastive pretraining

The pretraining runners are consolidated into one English entry point. The four input settings are distinct. Early fusion in this table is not the two-encoder feature concatenation used in Stage 05.

| Input setting | Channels supplied to one encoder | Spatial padding protocol |
| --- | --- | --- |
| `spect` | SPECT | Original TorchIO defaults (original 02) |
| `zscore_clipped` | Normative Z-score with negative values set to zero | Original TorchIO defaults (original 02) |
| `zscore_unclipped` | Normative Z-score retaining negative values | Zero fill (02b) |
| `spect_zscore_clipped` | Aligned SPECT and clipped Z-score, in that order | Zero fill (02b) |

All modes use the Stage 01 pretraining pool. Inputs are little-endian `float32`, shaped `91 × 109 × 91`. The loader does not rescale intensities or calculate or clip Z-scores; provide the matching precomputed inputs. The unclipped manifest must have `path` and `zscore_noclip_path` columns and a unique match for every pretraining scan.

The core uses a 3D ResNet-18 encoder, a 512-to-256-to-128 projection head, and the original class-aware 4-by-3 scan sampler with two augmented views per scan. Distinct scans in the heterogeneous Others class are neither positives nor denominator terms for one another; the paired view of the same scan remains a positive. Default settings are 500 epochs, Adam, learning rate 0.001, weight decay 0.00001, temperature 0.07, and seed 42. These are runner defaults, not a substitute for archived as-run configurations.

```sh
python -m pip install -r requirements-stage02.txt
python -m unittest discover -s tests -v
python scripts/pretrain_supcon.py --input spect --data-dir /path/to/authorized/volumes
python scripts/pretrain_supcon.py --input zscore_clipped --data-dir /path/to/authorized/volumes
python scripts/pretrain_supcon.py --input zscore_unclipped --data-dir /path/to/authorized/volumes --noclip-csv /path/to/local_unclipped_manifest.csv
python scripts/pretrain_supcon.py --input spect_zscore_clipped --data-dir /path/to/authorized/volumes
```

Use `--train-csv` to override `local/stage01/cl_train.csv`. Checkpoints and logs are written under `local/runs` by default. Use a fresh `--save-dir` for this refactor; old checkpoints are not automatically resumed under the revised protocol identifier. Optional diagnostic figures are exported as vector PDF and EPS. Load only trusted local checkpoints. The repository does not ship the inputs needed to reproduce clinical training or run its GPU workload.

[Stage 02 training diagnostics and early-fusion t-SNE](results/02_supcon/README.md)

## Stage 05: fixed-test AD versus DLB transfer

The runner uses five input settings, five training strategies, and five development folds (125 fits when all runs finish). Each fit uses 160 scans for training and 40 for validation; all fits are evaluated on the same 50 held-out scans (25 AD, 25 DLB). Checkpoint selection uses validation loss. The ensemble averages five test probabilities with DLB as the positive class; a score of 0.5 or above predicts DLB. Fold means and ensemble scores are different summaries.

| Run name | Input and encoder design |
| --- | --- |
| `spect` | SPECT, one encoder |
| `zscore` | Clipped normative Z-score, one encoder |
| `zscore_noclip` | Unclipped normative Z-score, one encoder |
| `spect_zscore` | Early fusion: SPECT and clipped Z-score stacked into a single two-channel encoder |
| `fusion` | Late fusion: concatenate the 512-dimensional features of two separate encoders |

```sh
python -m pip install -r requirements-stage05.txt
python scripts/evaluate_stage05.py --split-csv /path/to/private/downstream_split.csv --data-dir /path/to/authorized/volumes --runs-dir /path/to/stage02/run-parent --noclip-csv /path/to/private/unclipped_manifest.csv --out-dir local/runs/05_reproduction
```

Use the archived local split for the original study. It stores the original SPECT keys (`path`), clipped Z-score paths (`zscore_path`), diagnoses (`label` or the original diagnosis header), and `fold` (0–4 or `test`). With no archived split, the runner can construct one from Stage 01's `downstream_pool.csv` using split seed 20261209; matching counts and seed alone do not prove membership matches the archived study. The unclipped manifest requires `path` and `zscore_noclip_path`. The runner resolves relative paths from the repository root. The Stage 05 requirements are the direct third-party imports with versions from the reported experiment environment; use a compatible PyTorch build for your hardware.

In the original experiment, the first three arms used the original spatial augmentation padding and the later two used explicit zero fill, which avoids padding signed Z-score maps with a negative minimum. The released runner uses explicit zero fill for all arms. Its defaults preserve the supplied runner's epoch-500 checkpoint, training seed 42, training-only zero-filled spatial augmentation, batch size 8, 100 training epochs, and five training strategies: random initialization, linear probe, MLP probe, layer-4 fine-tuning, and full fine-tuning. Checkpoints may be in the original or packaged Stage 02 folder names; only load trusted local weights. The archived and newly packaged runners are separate: use a fresh output directory, then use `--resume` only with the same configuration, data and checkpoints. The packaged runner checks completed ensemble predictions against the fixed scan keys and labels.

The checked-in [summary](results/downstream_ad_vs_dlb.csv) and [per-fit summary](results/downstream_ad_vs_dlb_folds.csv) are aggregate-only. They cover all five inputs, including the final unclipped Z-score and early-fusion runs. The [full fine-tuning class counts](results/downstream_full_ft_class_counts.csv) report the number correctly classified out of 25 AD and 25 DLB scans for each five-model ensemble. The published tables do not enable retraining, which requires approved images, manifests, and weights. Keep all scan-level outputs local.

To check membership in an original local run without training, auditing only aggregate counts and failed fit names:

```sh
python scripts/check_stage05_rosters.py --split /path/to/private/downstream_split.csv --runs /path/to/original/stage05/output
```
