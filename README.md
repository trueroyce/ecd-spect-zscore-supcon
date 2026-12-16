# ECD SPECT Z-Score SupCon

Experiment code for comparing brain perfusion ECD SPECT and normative Z-score representations. This first part covers **Stage 01: dataset preparation**. It does not train a model or run the Stage 05 downstream evaluation.

## Set up and test

```sh
python -m pip install -r requirements-stage01.txt
python -m unittest discover -s tests -v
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
