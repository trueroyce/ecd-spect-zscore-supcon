"""Stage 02: supervised contrastive pretraining for four ECD SPECT input representations."""

import argparse
import copy
import csv
import hashlib
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchio as tio
from torchio.data.io import nib_to_sitk
from torch.utils.data import DataLoader, Dataset, Sampler

if __package__:
    from .data import CLASSES, IMAGE_SHAPE, LABEL_COLUMN, _read_raw, load_split
    from .models import build_model
else:
    from data import CLASSES, IMAGE_SHAPE, LABEL_COLUMN, _read_raw, load_split
    from models import build_model

HETEROGENEOUS_CLASS = "others"
FORBIDDEN_SPLITS = ("probe_test", "nckuh_holdout", "downstream_split", "downstream_pool")
INPUT_ALIASES = {"spect": "spect", "zscore_clipped": "zscore", "zscore_unclipped": "zscore_noclip", "spect_zscore_clipped": "spect_zscore"}
NOCLIP_COLUMN = "zscore_noclip_path"


# CLI and experiment configuration

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, choices=tuple(INPUT_ALIASES),
                   help="Input representation; see the Stage 02 table in the README.")
    p.add_argument("--num-epochs", type=int, default=500)
    p.add_argument("--save-every", type=int, default=50, help="Save a historical checkpoint every N epochs.")
    p.add_argument("--restart", action="store_true", help="Start fresh; requires an output directory without checkpoints.")
    p.add_argument("--preflight-only", action="store_true", help="Run a single forward/backward preflight.")
    p.add_argument("--train-csv", default="local/stage01/cl_train.csv")
    p.add_argument("--probe-dev-csv", default=None, help="Development-only manifest for optional t-SNE.")
    p.add_argument("--noclip-csv", default="local/zscore_noclip_manifest.csv",
                   help="Unclipped Z-score manifest, joined to the split by the original SPECT path.")
    p.add_argument("--data-dir", default="local/data")
    p.add_argument("--save-dir", default=None, help="Defaults to local/runs/02_supcon_<input>.")
    p.add_argument("--model", default="resnet18")
    p.add_argument("--classes-per-batch", type=int, default=4)
    p.add_argument("--samples-per-class", type=int, default=3)
    p.add_argument("--num-workers", type=int, default=0,
                   help="Volume data are in memory; keep 0 to avoid worker copies on Windows.")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--feature-dim", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tsne", action="store_true", help="Plot pretraining-set t-SNE after training.")
    p.add_argument("--tsne-only", action="store_true", help="Plot from a trusted local checkpoint without training.")
    p.add_argument("--tsne-probe-dev", action="store_true", help="Add a plot including the supplied development-only manifest.")
    p.add_argument("--tsne-checkpoint", default="final_model.pth")
    p.add_argument("--tsne-max-samples", type=int, default=1500, help="Use 0 for all scans.")
    p.add_argument("--device", default=None, help="Example: cuda:0; defaults to automatic selection.")
    return p.parse_args()


def build_config(args):
    def rel(x):
        x = Path(x)
        return x.resolve()

    cfg = {
        "input": INPUT_ALIASES[args.input],
        "representation": args.input,
        "padding": "torchio-default" if args.input in ("spect", "zscore_clipped") else "zero",
        "train_csv": rel(args.train_csv),
        "probe_dev_csv": rel(args.probe_dev_csv) if args.probe_dev_csv else None,
        "noclip_csv": rel(args.noclip_csv),
        "data_dir": rel(args.data_dir),
        "save_dir": rel(args.save_dir or f"local/runs/02_supcon_{args.input}"),
        "model": args.model,
        "in_channels": 2 if args.input == "spect_zscore_clipped" else 1,
        "num_epochs": args.num_epochs,
        "classes_per_batch": args.classes_per_batch,
        "samples_per_class": args.samples_per_class,
        "batch_size": args.classes_per_batch * args.samples_per_class,
        "save_every": args.save_every,
        "num_workers": args.num_workers,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "temperature": args.temperature,
        "feature_dim": args.feature_dim,
        "seed": args.seed,
    }
    if cfg["save_every"] < 1:
        raise ValueError("save_every must be at least 1.")
    if not 2 <= cfg["classes_per_batch"] <= len(CLASSES):
        raise ValueError("classes_per_batch must be between 2 and the number of classes.")
    if args.tsne_probe_dev and cfg["probe_dev_csv"] is None:
        raise ValueError("--tsne-probe-dev requires --probe-dev-csv.")
    for key in ("train_csv", "probe_dev_csv"):
        if cfg[key] is not None and any(s in cfg[key].name for s in FORBIDDEN_SPLITS):
            raise ValueError(f"{key} must not point to a held-out or unsplit downstream manifest.")
    return cfg


# Logging, checkpoints, and seeds

class Logger:
    """Write to both stdout and the local training log."""

    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(line, flush=True)
        self.f.write(f"{stamp} {line}\n")
        self.f.flush()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_ckpt(path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # older PyTorch
        return torch.load(path, map_location=map_location)


def sha256_file(path, chunk=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


# Input modes

def load_noclip_split(csv, noclip_csv, data_dir, num_threads=16, verbose=True):
    """Join unclipped paths to the split using the unchanged SPECT key.

    Reject missing or ambiguous mappings before loading any tensors.

    Return images, labels, and the manifest with the joined column.
    """
    csv, noclip_csv = Path(csv), Path(noclip_csv)
    data_dir = Path(data_dir).resolve()
    df = pd.read_csv(csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    ref = pd.read_csv(noclip_csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    for name, table, cols in [(csv.name, df, ("path", LABEL_COLUMN)), (noclip_csv.name, ref, ("path", NOCLIP_COLUMN))]:
        for c in cols:
            if c not in table.columns:
                raise ValueError(f"{name} is missing column {c}.")
    if len(df) == 0:
        raise ValueError(f"{csv.name} contains no records.")
    if not df["path"].is_unique:
        raise ValueError(f"{csv.name} contains duplicate SPECT keys.")
    if not ref["path"].is_unique:
        raise ValueError(f"{noclip_csv.name} contains duplicate SPECT keys.")

    # Pair each unclipped volume with its matching source scan.
    mapping = dict(zip(ref["path"], ref[NOCLIP_COLUMN]))
    unmatched = [p for p in df["path"] if p not in mapping]
    if unmatched:
        raise ValueError(f"{len(unmatched)} scan keys in {csv.name} have no unclipped match.")
    df[NOCLIP_COLUMN] = df["path"].map(mapping)
    if (df[NOCLIP_COLUMN].str.strip() == "").any():
        raise ValueError(f"{noclip_csv.name} contains empty {NOCLIP_COLUMN} values.")
    if not df[NOCLIP_COLUMN].is_unique:
        raise ValueError(f"{csv.name} maps to duplicate {NOCLIP_COLUMN} values.")

    labels = df[LABEL_COLUMN].str.strip().str.lower().to_numpy()
    unknown = sorted(set(labels) - set(CLASSES))
    if unknown:
        raise ValueError(f"{csv.name} contains unknown labels: {unknown}.")

    files = [data_dir / p for p in df[NOCLIP_COLUMN]]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} input images are missing.")

    images = np.empty((len(files),) + IMAGE_SHAPE, dtype=np.float32)

    def _load(i):
        images[i] = _read_raw(files[i])

    with ThreadPoolExecutor(max_workers=max(1, int(num_threads))) as pool:
        list(pool.map(_load, range(len(files))))

    if not np.isfinite(images).all():
        bad = np.where(~np.isfinite(images).reshape(len(files), -1).all(1))[0]
        raise ValueError(f"{len(bad)} volumes contain NaN or Inf.")

    if verbose:
        counts = {c: int((labels == c).sum()) for c in CLASSES if (labels == c).any()}
        print(f"load_noclip_split: {csv.name} shape={images.shape} "
              f"{images.nbytes / 1024**3:.2f} GiB counts={counts}")
    return images, labels, df


def load_input(csv, cfg, verbose=True):
    """Load one representation or aligned early-fusion channels.

    Single-channel modes return (N, D, H, W).
    Early fusion stacks SPECT first and clipped Z-score second.
    Each channel is loaded in the order of the same scan manifest.
    """
    name = cfg["input"]
    if name in ("spect", "zscore"):
        return load_split(csv, input=name, data_dir=cfg["data_dir"], verbose=verbose)
    if name == "zscore_noclip":
        return load_noclip_split(csv, cfg["noclip_csv"], cfg["data_dir"], verbose=verbose)
    if name == "spect_zscore":
        spect, labels, df = load_split(csv, input="spect", data_dir=cfg["data_dir"], verbose=verbose)
        zscore, labels_z, _ = load_split(csv, input="zscore", data_dir=cfg["data_dir"], verbose=verbose)
        if not np.array_equal(labels, labels_z):
            raise ValueError("SPECT and Z-score label order differs.")
        images = np.stack([spect, zscore], axis=1)   # (N, 2, D, H, W)
        del spect, zscore
        return images, labels, df
    raise ValueError(f"Unknown input: {name}")


# TorchIO elastic augmentation with a zero boundary fill

# Adapted from TorchIO v0.20.23. Copyright 2020 Fernando Perez-Garcia.
# SPDX-License-Identifier: Apache-2.0 (the two zero-fill classes only).
class ZeroFillElasticDeformation(tio.ElasticDeformation):
    """Adapted from TorchIO v0.20.23 (Apache-2.0).

    Change the resampling fill to 0; preserve the transform and interpolation.
    See LICENSES/TorchIO-Apache-2.0.txt and THIRD_PARTY_NOTICES.md.
    """

    def apply_bspline_transform(self, tensor, affine, interpolation):
        assert tensor.dim() == 4
        results = []
        for component in tensor:
            image = nib_to_sitk(component[np.newaxis], affine, force_3d=True)
            floating = reference = image
            bspline_transform = self.get_bspline_transform(image)
            self.parse_free_form_transform(bspline_transform, self.max_displacement)
            interpolator = self.get_sitk_interpolator(interpolation)
            resampler = sitk.ResampleImageFilter()
            resampler.SetReferenceImage(reference)
            resampler.SetTransform(bspline_transform)
            resampler.SetInterpolator(interpolator)
            resampler.SetDefaultPixelValue(0.0)
            resampler.SetOutputPixelType(sitk.sitkFloat32)
            resampled = resampler.Execute(floating)
            result, _ = self.sitk_to_nib(resampled)
            results.append(torch.as_tensor(result))
        return torch.cat(results)


class ZeroFillRandomElasticDeformation(tio.RandomElasticDeformation):
    """Use the upstream parameter sampler with zero-filled elastic interpolation."""

    def apply_transform(self, subject):
        subject.check_consistent_spatial_shape()
        control_points = self.get_params(self.num_control_points, self.max_displacement, self.num_locked_borders)
        transform = ZeroFillElasticDeformation(
            control_points=control_points,
            max_displacement=self.max_displacement,
            image_interpolation=self.image_interpolation,
            label_interpolation=self.label_interpolation,
        )
        return transform(subject)


# Augmentation, two-view dataset, and class-aware sampling

# Preserve each original run family's padding policy.
# Paired input channels share the spatial transform, not the noise draw.
def make_train_transform(padding):
    if padding not in ("torchio-default", "zero"):
        raise ValueError(f"Unknown padding policy: {padding}")
    zero_fill = padding == "zero"
    affine = {"default_pad_value": 0} if zero_fill else {}
    elastic = ZeroFillRandomElasticDeformation if zero_fill else tio.RandomElasticDeformation
    return tio.Compose([
        tio.RandomAffine(scales=(0.95, 1.05), degrees=10, translation=4, p=0.9, **affine),
        elastic(num_control_points=7, max_displacement=5.0, p=0.5),
        tio.RandomNoise(mean=0.0, std=(0, 0.05), p=0.5),
        tio.RandomBlur(std=(0.1, 0.5), p=0.5),
    ])


class TwoViewDataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        # Add a channel axis only to single-channel inputs.
        x = self.images[i] if self.images.ndim == 5 else self.images[i][None, ...]
        a = np.ascontiguousarray(np.asarray(self.transform(x.copy())), dtype=np.float32)
        b = np.ascontiguousarray(np.asarray(self.transform(x.copy())), dtype=np.float32)
        return torch.from_numpy(a), torch.from_numpy(b), int(self.labels[i]), int(i)


class ClassAwareBatchSampler(Sampler):
    """Draw distinct scans from classes with sufficient remaining examples."""

    def __init__(self, labels, classes_per_batch, samples_per_class, seed):
        self.labels = np.asarray(labels)
        self.classes = sorted(set(self.labels.tolist()))
        self.cpb, self.spc, self.seed = classes_per_batch, samples_per_class, seed
        self.epoch = 0
        self._cache = None

    def set_epoch(self, epoch):
        self.epoch = epoch

    def _plan(self):
        if self._cache is not None and self._cache[0] == self.epoch:
            return self._cache[1]
        rng = random.Random(self.seed + self.epoch)
        pools = {}
        for c in self.classes:
            ids = np.where(self.labels == c)[0].tolist()
            rng.shuffle(ids)
            pools[c] = ids
        ptr = {c: 0 for c in self.classes}
        batches = []
        while True:
            eligible = [c for c in self.classes if len(pools[c]) - ptr[c] >= self.spc]
            if len(eligible) < self.cpb:
                break
            ix = []
            for c in sorted(rng.sample(eligible, self.cpb)):
                ix.extend(pools[c][ptr[c]:ptr[c] + self.spc])
                ptr[c] += self.spc
            rng.shuffle(ix)
            batches.append(ix)
        self._cache = (self.epoch, batches)
        return batches

    def __iter__(self):
        yield from self._plan()

    def __len__(self):
        return len(self._plan())


# ---------------------------------------------------------------- loss

class AsymmetricSupConLoss(nn.Module):
    """Exclude distinct Others scans from each other; retain each scan's paired view."""

    def __init__(self, temperature, hetero_label):
        super().__init__()
        self.temperature = temperature
        self.hetero = hetero_label

    def forward(self, features, labels, sample_ids):
        z = F.normalize(features, dim=1)
        n = len(labels)
        eye = torch.eye(n, dtype=torch.bool, device=z.device)
        same_label = labels[:, None] == labels[None, :]
        same_image = sample_ids[:, None] == sample_ids[None, :]
        h = labels == self.hetero
        cut = h[:, None] & h[None, :] & ~same_image
        positive = same_label & ~eye & ~cut
        denominator = ~eye & ~cut
        npos = positive.sum(1)
        if not bool((npos > 0).all()):
            raise ValueError("A SupCon anchor has no positive pair. Check views and sample IDs.")
        logits = (z @ z.T) / self.temperature
        log_prob = F.log_softmax(logits.masked_fill(~denominator, -1e9), dim=1)
        p = positive.to(z.dtype) / npos[:, None]
        loss = -(p * log_prob).sum(1).mean()
        return loss, {"positive": float(npos.float().mean().item())}


# ---------------------------------------------------------------- t-SNE

def on_white(color, opacity):
    """Preblend colors so EPS and PDF match without a transparency channel."""
    return tuple(1.0 - opacity + opacity * c for c in color[:3])


def run_tsne(cfg, args, model, train_images, labels, label_map, device, log):
    from sklearn.manifold import TSNE

    save_dir = cfg["save_dir"]
    p = Path(args.tsne_checkpoint)
    if not p.is_absolute():
        p = save_dir / p
    if not p.exists():
        raise FileNotFoundError(f"Missing t-SNE checkpoint: {p}")
    ck = load_ckpt(p, "cpu")
    if ck.get("label_map") != label_map or ck.get("input", ck.get("run_id", {}).get("input")) != cfg["input"]:
        raise ValueError("Checkpoint representation or label mapping does not match.")
    encoder = model.encoder
    encoder.load_state_dict(ck["encoder_state_dict"], strict=True)
    ck_epoch = int(ck["epoch"])
    del ck

    @torch.no_grad()
    def extract(images):
        encoder.eval()
        chunks = []
        for i in range(0, len(images), cfg["batch_size"]):
            x = torch.from_numpy(np.ascontiguousarray(images[i:i + cfg["batch_size"]])).float()
            if x.dim() == 4:  # Add a channel axis for single-channel input.
                x = x.unsqueeze(1)
            chunks.append(encoder(x.to(device)).cpu().numpy())
        return np.concatenate(chunks, axis=0)

    def choose(lab, budget, seed):
        if budget <= 0 or len(lab) <= budget:
            return np.arange(len(lab))
        rng = np.random.default_rng(seed)
        ids = []
        for c in sorted(set(lab)):
            idx = np.where(lab == c)[0]
            k = max(1, round(budget * len(idx) / len(lab)))
            ids.append(rng.choice(idx, min(k, len(idx)), replace=False))
        return np.sort(np.concatenate(ids))

    def project(feat):
        if len(feat) < 5:
            raise ValueError("t-SNE needs at least five scans.")
        perplexity = min(30.0, max(2.0, (len(feat) - 1) / 3))
        return TSNE(n_components=2, perplexity=perplexity,
                    random_state=cfg["seed"], init="pca").fit_transform(feat)

    colors = {c: plt.cm.tab10(i) for i, c in enumerate(CLASSES)}
    tr_ids = choose(labels, args.tsne_max_samples, cfg["seed"])
    tr_label = labels[tr_ids]
    tr_features = extract(train_images[tr_ids])
    log(f"t-SNE checkpoint: {p.name} (epoch={ck_epoch}); CL train {len(tr_ids)} scans, 512-D")

    xy = project(tr_features)
    fig, ax = plt.subplots(figsize=(9, 7))
    for name in CLASSES:
        m = tr_label == name
        if m.any():
            ax.scatter(xy[m, 0], xy[m, 1], s=20, color=on_white(colors[name], .6), label=f"{name} (n={int(m.sum())})")
    ax.set(title=f"CL train encoder t-SNE | {cfg['input']}, epoch {ck_epoch}")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(); ax.grid(color="0.87")
    fig.tight_layout()
    out = save_dir / f"tsne_train_epoch_{ck_epoch:04d}.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".eps"))
    plt.close(fig)
    log("t-SNE figure:", out.name)

    if args.tsne_probe_dev:
        dev_images, dev_label, _ = load_input(cfg["probe_dev_csv"], cfg)
        dev_features = extract(dev_images)
        del dev_images
        xy = project(np.concatenate([tr_features, dev_features], axis=0))
        xy_tr, xy_dev = xy[:len(tr_label)], xy[len(tr_label):]
        fig, ax = plt.subplots(figsize=(9, 7))
        for name in CLASSES:
            m = tr_label == name
            if m.any():
                ax.scatter(xy_tr[m, 0], xy_tr[m, 1], s=18, color=on_white(colors[name], .45), marker="o",
                           label=f"{name}-train (n={int(m.sum())})")
            m = dev_label == name
            if m.any():
                ax.scatter(xy_dev[m, 0], xy_dev[m, 1], s=110, color=on_white(colors[name], .85), marker="*",
                           edgecolors="k", linewidths=.4, label=f"{name}-probe_dev (n={int(m.sum())})")
        ax.set(title=f"CL train + probe_dev encoder t-SNE | {cfg['input']}, epoch {ck_epoch}")
        ax.set_xticks([]); ax.set_yticks([])
        ax.legend(fontsize=9); ax.grid(color="0.87")
        fig.tight_layout()
        out = save_dir / f"tsne_train_probedev_epoch_{ck_epoch:04d}.pdf"
        fig.savefig(out)
        fig.savefig(out.with_suffix(".eps"))
        plt.close(fig)
        log("t-SNE figure:", out.name)


# Training entry point

def main():
    args = parse_args()
    cfg = build_config(args)
    save_dir = cfg["save_dir"]
    save_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(save_dir / f"train_{datetime.now():%Y%m%d_%H%M%S}.log")
    log("Command:", " ".join(sys.argv))
    log("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(),
        "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")

    set_seed(cfg["seed"])
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    log("INPUT:", cfg["input"], "| Device:", device, "| save_dir:", save_dir)
    log("Configuration:", {k: str(v) if isinstance(v, Path) else v for k, v in cfg.items()})

    # Load the private pretraining manifest.
    t0 = time.time()
    train_images, labels, _ = load_input(cfg["train_csv"], cfg, verbose=False)
    log(f"Read in {time.time() - t0:.1f}s; shape={train_images.shape}; {train_images.nbytes / 1024**3:.2f} GiB")
    label_map = {label: i for i, label in enumerate(CLASSES)}
    train_y = np.array([label_map[x] for x in labels], dtype=np.int64)
    counts = Counter(labels)
    missing = set(CLASSES) - set(counts)
    if missing:
        raise ValueError(f"Missing pretraining classes: {sorted(missing)}.")
    log("Classes:", {c: counts[c] for c in CLASSES})
    log("Input range:", float(train_images.min()), "~", float(train_images.max()),
        "| mean", float(train_images.mean()))

    sampler = ClassAwareBatchSampler(train_y, cfg["classes_per_batch"], cfg["samples_per_class"], cfg["seed"])
    loader = DataLoader(TwoViewDataset(train_images, train_y, make_train_transform(cfg["padding"])),
                        batch_sampler=sampler, num_workers=cfg["num_workers"])

    # Model, loss, and optimizer
    set_seed(cfg["seed"])
    model = build_model(cfg["model"], in_channels=cfg["in_channels"], feature_dim=cfg["feature_dim"]).to(device)
    init_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    criterion = AsymmetricSupConLoss(cfg["temperature"], label_map[HETEROGENEOUS_CLASS])
    log("Parameters:", sum(p.numel() for p in model.parameters()))

    if args.tsne_only:
        run_tsne(cfg, args, model, train_images, labels, label_map, device, log)
        return

    # Preview sampler composition without reading any additional scans.
    _n, _used = [], Counter()
    for e in range(1, 21):
        sampler.set_epoch(e)
        plan = sampler._plan()
        _n.append(len(plan))
        _used.update(train_y[np.concatenate(plan)].tolist())
    log(f"Batches per epoch: {min(_n)}-{max(_n)} (mean {np.mean(_n):.1f})")
    for c in CLASSES:
        k = label_map[c]
        log(f"  {c:7s} n={counts[c]:4d}  mean scans per epoch={_used[k] / 20:6.1f} ({_used[k] / 20 / counts[c]:.0%})")
    sampler._cache = None

    # ---- Preflight
    sampler.set_epoch(-1)
    model.train()
    a, b, y, sid = next(iter(loader))
    assert tuple(a.shape) == (cfg["batch_size"], cfg["in_channels"], *IMAGE_SHAPE), a.shape
    assert sorted(Counter(y.tolist()).values()) == [cfg["samples_per_class"]] * cfg["classes_per_batch"]
    assert len(set(sid.tolist())) == cfg["batch_size"]
    x = torch.cat([a, b], 0).to(device)
    y2 = torch.cat([y, y], 0).to(device)
    sid2 = torch.cat([sid, sid], 0).to(device)
    z = model(x)
    loss, info = criterion(z, y2, sid2)
    assert z.shape == (2 * cfg["batch_size"], cfg["feature_dim"])
    assert torch.isfinite(loss).item()
    loss.backward()
    assert all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
    log("Preflight PASS: loss=", round(loss.item(), 5), info)
    if device.type == "cuda":
        log(f"Peak GPU memory: {torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GiB")
    del a, b, x, y2, sid2, z, loss, info
    optimizer.zero_grad(set_to_none=True)
    model.load_state_dict(init_state, strict=True)  # Restore BatchNorm buffers after preflight.
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if args.preflight_only:
        log("Preflight complete; no training was run.")
        return

    # Resume from a compatible local checkpoint or initialize a clean run.
    latest = save_dir / "last_checkpoint.pth"
    if args.restart and (latest.exists() or (save_dir / "final_model.pth").exists()
                         or any(save_dir.glob("checkpoint_epoch_*.pth"))):
        raise FileExistsError("Checkpoint files already exist. Choose a new --save-dir to restart.")

    start_epoch = 1
    history = []
    run_id = {"input": cfg["input"], "label_map": label_map, "heterogeneous_class": HETEROGENEOUS_CLASS,
              "train_csv": cfg["train_csv"].name, "train_csv_sha256": sha256_file(cfg["train_csv"]),
              "data_shape": tuple(train_images.shape), "counts": {c: counts[c] for c in CLASSES},
              "model": cfg["model"], "in_channels": cfg["in_channels"],
              "feature_dim": cfg["feature_dim"], "lr": cfg["lr"],
              "weight_decay": cfg["weight_decay"], "temperature": cfg["temperature"],
              "batch_size": cfg["batch_size"], "classes_per_batch": cfg["classes_per_batch"],
              "samples_per_class": cfg["samples_per_class"], "seed": cfg["seed"], "padding": cfg["padding"]}
    if cfg["input"] == "zscore_noclip":
        run_id["noclip_csv"] = cfg["noclip_csv"].name
        run_id["noclip_csv_sha256"] = sha256_file(cfg["noclip_csv"])
    resume_path = None
    if not args.restart:
        candidates = [latest] + sorted(save_dir.glob("checkpoint_epoch_*.pth"), reverse=True)
        for path in candidates:
            if not path.exists():
                continue
            try:
                ck = load_ckpt(path, "cpu")
            except Exception as e:
                log("Skipping unreadable checkpoint:", path.name, str(e)[:150])
                continue
            if ck.get("run_id") != run_id:
                raise ValueError(f"{path.name} uses a different protocol. Choose a new --save-dir.")
            resume_path = path
            break

    cfg_saved = {k: str(v) if isinstance(v, Path) else v for k, v in cfg.items()}

    def snapshot(ep):
        return {"epoch": ep, "model_state_dict": model.state_dict(),
                "encoder_state_dict": model.encoder.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history, "label_map": label_map, "run_id": run_id,
                "config": cfg_saved, "input": cfg["input"]}

    def save_history():
        tmp = save_dir / "loss_log.csv.tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "loss", "positive", "batches", "seconds"])
            writer.writerows(history)
        os.replace(tmp, save_dir / "loss_log.csv")

    if resume_path is not None:
        model.load_state_dict(ck["model_state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = int(ck["epoch"]) + 1
        history = ck["history"]
        del ck
        log("Resume from", resume_path.name, "→ epoch", start_epoch)
    else:
        ck0 = snapshot(0)
        atomic_save(ck0, save_dir / "checkpoint_epoch_0000.pth")
        atomic_save(ck0, latest)
        del ck0
        log("Starting epoch 1; wrote checkpoint_epoch_0000.pth.")

    # Training loop
    for epoch in range(start_epoch, cfg["num_epochs"] + 1):
        set_seed(cfg["seed"] + epoch)
        sampler.set_epoch(epoch)
        model.train()
        t0 = time.time()
        total_loss, total_n, total_pos, n_batches = 0.0, 0, 0.0, 0
        for a, b, y, sid in loader:
            x = torch.cat([a, b], 0).to(device, non_blocking=True)
            y2 = torch.cat([y, y], 0).to(device)
            sid2 = torch.cat([sid, sid], 0).to(device)
            optimizer.zero_grad(set_to_none=True)
            z = model(x)
            loss, info = criterion(z, y2, sid2)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Epoch {epoch}: non-finite loss.")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y2)
            total_pos += info["positive"] * len(y2)
            total_n += len(y2)
            n_batches += 1
        avg = total_loss / total_n
        avg_pos = total_pos / total_n
        sec = time.time() - t0
        history.append((epoch, avg, round(avg_pos, 3), n_batches, round(sec, 2)))
        ck_epoch = snapshot(epoch)
        atomic_save(ck_epoch, latest)
        if epoch % cfg["save_every"] == 0:
            historic = save_dir / f"checkpoint_epoch_{epoch:04d}.pth"
            atomic_save(ck_epoch, historic)
            log("  checkpoint saved:", historic.name)
        del ck_epoch
        save_history()
        log(f"Epoch {epoch:04d}/{cfg['num_epochs']}  loss={avg:.5f}  pos={avg_pos:.2f}  "
            f"batches={n_batches}  time={sec:.1f}s")

    if not latest.exists():
        raise RuntimeError("No checkpoint was written.")
    last = load_ckpt(latest, device)
    if last.get("run_id") != run_id:
        raise ValueError("Checkpoint protocol differs from the current run.")
    model.load_state_dict(last["model_state_dict"], strict=True)
    history = last["history"]
    if last["epoch"] >= cfg["num_epochs"]:
        atomic_save(last, save_dir / "final_model.pth")
        log("Finished epoch:", last["epoch"], "→ final_model.pth")
    else:
        log(f"Incomplete run: epoch {last['epoch']} / {cfg['num_epochs']}; no final model was written.")
    del last

    # Export vector training curves.
    if history:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot([r[0] for r in history], [r[1] for r in history])
        ax.set(title=f"SupCon ({cfg['input']}, asymmetric, hetero={HETEROGENEOUS_CLASS})",
               xlabel="Epoch", ylabel="Training loss")
        ax.grid(color="0.87")
        fig.tight_layout()
        fig.savefig(save_dir / "loss_curve.pdf")
        fig.savefig(save_dir / "loss_curve.eps")
        plt.close(fig)
    log("Saved to:", save_dir)

    if args.tsne or args.tsne_probe_dev:
        run_tsne(cfg, args, model, train_images, labels, label_map, device, log)


if __name__ == "__main__":
    main()