"""Load registered float32 volumes using local processed-data manifests."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["IMAGE_SHAPE", "CLASSES", "INPUT_COLUMNS", "LABEL_COLUMN", "load_split"]

IMAGE_SHAPE = (91, 109, 91)
CLASSES = ["normal", "mci", "ad", "dlb", "others"]  # Fixed encoding order.
INPUT_COLUMNS = {"spect": "path", "zscore": "zscore_path"}
LABEL_COLUMN = "label"
_NBYTES = int(np.prod(IMAGE_SHAPE)) * 4


def _read_raw(path):
    path = Path(path)
    size = path.stat().st_size
    if size != _NBYTES:
        raise ValueError(f"Volume has {size} bytes; expected {_NBYTES} for {IMAGE_SHAPE} float32.")
    return np.fromfile(path, dtype="<f4").reshape(IMAGE_SHAPE)


def load_split(csv, input="spect", data_dir="../data", num_threads=16, check_finite=True, verbose=True):
    """Load all volumes in manifest order, without scaling or augmentation.

    Return images (N, D, H, W), lowercase harmonized labels, and the manifest.
    SPECT loads path; Z-score loads zscore_path.
    Both keys are relative to data_dir.
    num_threads controls parallel read operations.






    """
    if input not in INPUT_COLUMNS:
        raise ValueError(f"Unknown input {input!r}; expected one of {list(INPUT_COLUMNS)}.")
    csv = Path(csv)
    data_dir = Path(data_dir).resolve()
    col = INPUT_COLUMNS[input]

    df = pd.read_csv(csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    for c in (col, LABEL_COLUMN):
        if c not in df.columns:
            raise ValueError(f"{csv.name} is missing column {c}.")
    if len(df) == 0:
        raise ValueError(f"{csv.name} contains no records.")
    if not df[col].is_unique:
        raise ValueError(f"{csv.name} contains duplicate values in {col}.")

    labels = df[LABEL_COLUMN].str.strip().str.lower().to_numpy()
    unknown = sorted(set(labels) - set(CLASSES))
    if unknown:
        raise ValueError(f"{csv.name} contains unknown labels: {unknown}.")

    files = [data_dir / p for p in df[col]]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} input volumes are missing.")

    images = np.empty((len(files),) + IMAGE_SHAPE, dtype=np.float32)

    def _load(i):
        images[i] = _read_raw(files[i])

    with ThreadPoolExecutor(max_workers=max(1, int(num_threads))) as pool:
        list(pool.map(_load, range(len(files))))

    if check_finite and not np.isfinite(images).all():
        bad = np.where(~np.isfinite(images).reshape(len(files), -1).all(1))[0]
        raise ValueError(f"{len(bad)} input volumes contain NaN or Inf.")

    if verbose:
        counts = {c: int((labels == c).sum()) for c in CLASSES if (labels == c).any()}
        print(f"load_split: {csv.name} input={input} shape={images.shape} "
              f"{images.nbytes / 1024**3:.2f} GiB counts={counts}")
    return images, labels, df