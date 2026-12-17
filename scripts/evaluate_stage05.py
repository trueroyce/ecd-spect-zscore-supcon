"""Stage 05: held-out AD versus DLB evaluation. Clinical inputs remain local."""


import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import SimpleITK as sitk
import torchio as tio
from torchio.data.io import nib_to_sitk
from torch.utils.data import DataLoader, Dataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data import CLASSES as DATA_CLASSES, IMAGE_SHAPE, LABEL_COLUMN, _read_raw, load_split  # noqa: E402
from models import build_model  # noqa: E402


# =====================================================================
# Study defaults
# =====================================================================
CKPT_EPOCH = 500
MAX_EPOCHS = 100
LR_HEAD = 1e-4
LR_ENCODER = 5e-5
BASELINE_LR = 5e-5
WEIGHT_DECAY = 1e-5
BATCH_SIZE = 8
MLP_HIDDEN = 128
MLP_DROPOUT = 0.3
FT_DROPOUT = 0.3
UNFREEZE_LAYERS = ["layer4"]
SEED = 42
N_BOOT = 2000

AUGMENT = True

NOCLIP_CSV = "local/registrated_snapshot_zscore_noclip.csv"
OUT_DIR = "local/runs/05_final"
POOL_CSV = "local/stage01/downstream_pool.csv"
DATA_DIR = "local/data"
RUNS_DIR = "local/runs"
# =====================================================================

CLASSES = ["ad", "dlb"]  # DLB is positive.
INPUTS = {"spect": ["spect"], "zscore": ["zscore"], "fusion": ["spect", "zscore"],
          "zscore_noclip": ["zscore_noclip"], "spect_zscore": ["spect_zscore"]}
ARM_CHANNELS = {"spect": 1, "zscore": 1, "zscore_noclip": 1, "spect_zscore": 2}
NOCLIP_COLUMN = "zscore_noclip_path"
RUN_DIR_NAMES = dict(spect="spect", zscore="zscore_clipped", zscore_noclip="zscore_unclipped",
                     spect_zscore="spect_zscore_clipped")
MODES = ["baseline", "linear_probe", "mlp", "partial_ft", "full_ft"]
FOLDS = [0, 1, 2, 3, 4]
ENCODER_BLOCKS = ["stem", "layer1", "layer2", "layer3", "layer4"]
N_TEST_PER_CLASS, N_FOLDS, SPLIT_SEED = 25, 5, 20261209


def parse_args():
    p = argparse.ArgumentParser(description="Stage 05: fixed-test AD versus DLB transfer.")
    p.add_argument("--no-augment", action="store_true", help="Disable training augmentation.")
    p.add_argument("--resume", action="store_true", help="Continue the same packaged run in its original output directory.")
    p.add_argument("--baseline-lr", type=float, help="Override the baseline learning rate.")
    p.add_argument("--split-csv", help="Archived 250-scan assignment; preferred for the original study.")
    p.add_argument("--pool-csv", default=POOL_CSV, help="Stage 01 downstream pool for split generation.")
    p.add_argument("--data-dir", default=DATA_DIR, help="Authorized local image root.")
    p.add_argument("--runs-dir", default=RUNS_DIR, help="Parent directory of Stage 02 run folders.")
    p.add_argument("--noclip-csv", default=NOCLIP_CSV, help="Local mapping to unclipped Z-score images.")
    p.add_argument("--out-dir", help="Local output folder.")
    a = p.parse_args()

    class Cfg:
        pass
    cfg = Cfg()
    cfg.ckpt_epoch, cfg.max_epochs = CKPT_EPOCH, MAX_EPOCHS
    cfg.lr_head, cfg.lr_encoder = LR_HEAD, LR_ENCODER
    cfg.baseline_lr = BASELINE_LR if a.baseline_lr is None else a.baseline_lr
    cfg.weight_decay, cfg.batch_size = WEIGHT_DECAY, BATCH_SIZE
    cfg.mlp_hidden, cfg.mlp_dropout, cfg.ft_dropout = MLP_HIDDEN, MLP_DROPOUT, FT_DROPOUT
    cfg.unfreeze_layers = list(UNFREEZE_LAYERS)
    cfg.seed, cfg.n_boot = SEED, N_BOOT
    cfg.augment = AUGMENT and not a.no_augment
    cfg.resume = a.resume
    cfg.out_dir = a.out_dir or (OUT_DIR if cfg.augment else OUT_DIR + "_noaug")
    cfg.split_csv, cfg.pool_csv = a.split_csv, a.pool_csv
    cfg.data_dir, cfg.runs_dir, cfg.noclip_csv = a.data_dir, a.runs_dir, a.noclip_csv
    return cfg


def rel(x):
    x = Path(x)
    return x if x.is_absolute() else HERE.parent / x

class Logger:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        print(line, flush=True)
        self.f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {line}\n")
        self.f.flush()


def read_manifest(path):
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    legacy = "\u8a3a\u65b7_\u6574\u4f75"
    if LABEL_COLUMN not in df and legacy in df:
        df = df.rename(columns={legacy: LABEL_COLUMN})
    if not {"path", "zscore_path", LABEL_COLUMN}.issubset(df.columns):
        raise ValueError("Expected path, zscore_path, and label in the local manifest.")
    df[LABEL_COLUMN] = df[LABEL_COLUMN].str.strip().str.lower()
    return df


def make_split(df):
    df = df[df[LABEL_COLUMN].isin(CLASSES)].sort_values("path").reset_index(drop=True).copy()
    lab = df[LABEL_COLUMN].to_numpy()
    if Counter(lab) != {"ad": 125, "dlb": 125}:
        raise ValueError("Expected 125 AD and 125 DLB scans in the Stage 01 pool.")
    rng = np.random.default_rng(SPLIT_SEED)
    df["fold"] = ""
    test_rows = np.concatenate([rng.choice(np.where(lab == c)[0], N_TEST_PER_CLASS, replace=False) for c in CLASSES])
    df.loc[test_rows, "fold"] = "test"
    rest = np.where(df["fold"] != "test")[0]
    for f, (_, vi) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SPLIT_SEED).split(rest, lab[rest])):
        df.loc[rest[vi], "fold"] = str(f)
    return df


def get_split(args, out_dir, log):
    path = out_dir / "study_split.csv"
    source = rel(args.split_csv) if args.split_csv else path
    df = read_manifest(source) if args.split_csv or path.exists() else make_split(read_manifest(rel(args.pool_csv)))
    if "fold" not in df or len(df) != 250:
        raise ValueError("Expected a 250-scan split with a fold column.")
    for key in ("path", "zscore_path"):
        if (df[key].str.strip() == "").any() or not df[key].is_unique:
            raise ValueError(f"Blank or duplicate {key} values in the split.")
    for f, n in [("test", 25)] + [(str(f), 20) for f in FOLDS]:
        if Counter(df.loc[df["fold"] == f, LABEL_COLUMN]) != {"ad": n, "dlb": n}:
            raise ValueError(f"Invalid class counts for partition {f}.")
    if path.exists():
        cols = ["path", "zscore_path", LABEL_COLUMN, "fold"]
        if not df[cols].equals(read_manifest(path)[cols]):
            raise ValueError("The ordered split differs from this run directory; use a fresh --out-dir.")
    else:
        if args.resume and any(out_dir.glob("*/*/fold*/metrics.json")):
            raise ValueError("Cannot resume without this runner's saved split. Audit the original outputs separately.")
        df.to_csv(path, index=False, encoding="utf-8-sig")
    log(f"Using local split: {path.name}")
    return df, path


class ZeroFillElasticDeformation(tio.ElasticDeformation):
    """Preserve elastic parameters with zero-filled boundaries."""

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
    """Apply the sampled elastic transform with zero-filled boundaries."""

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


def make_transform():
    return tio.Compose([
        tio.RandomAffine(scales=(0.95, 1.05), degrees=10, translation=4, default_pad_value=0, p=0.9),
        ZeroFillRandomElasticDeformation(num_control_points=7, max_displacement=5.0, p=0.5),
        tio.RandomNoise(mean=0.0, std=(0, 0.05), p=0.5),
        tio.RandomBlur(std=(0.1, 0.5), p=0.5),
    ])


class ImageDataset(Dataset):
    def __init__(self, X, y, idx, transform=None):
        self.X, self.y, self.idx, self.transform = X, y, idx, transform

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        x = self.X[j]
        if self.transform is not None:
            x = np.asarray(self.transform(x.copy()))
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), int(self.y[j])


# Models

def load_encoder(runs_dir, arm, epoch):
    name = f"checkpoint_epoch_{epoch:04d}.pth"
    path = runs_dir / f"02_supcon_{RUN_DIR_NAMES[arm]}" / name
    if not path.is_file():
        path = runs_dir / f"02_supcon_{arm}" / name
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("input") != arm or int(ck["epoch"]) != epoch:
        raise ValueError(f"{path.name}: incorrect checkpoint input or epoch for {arm}.")
    in_ch = int(ck.get("config", {}).get("in_channels", 1))
    if in_ch != ARM_CHANNELS[arm]:
        raise ValueError(f"{path.name}: expected {ARM_CHANNELS[arm]} channels but found {in_ch}.")
    enc = build_model(ck.get("config", {}).get("model", "resnet18"), in_channels=in_ch).encoder
    enc.load_state_dict(ck["encoder_state_dict"], strict=True)
    return enc


class ClassifierModel(nn.Module):
    """Encode the assigned channels and concatenate each encoder output."""

    def __init__(self, encoders, channels, num_classes, mode, args):
        super().__init__()
        self.encoders = nn.ModuleList(encoders)
        self.channels = list(channels)
        d = 512 * len(encoders)                 # fusion = 1024
        if mode == "linear_probe":
            self.head = nn.Linear(d, num_classes)
        elif mode == "mlp":
            self.head = nn.Sequential(nn.Linear(d, args.mlp_hidden), nn.ReLU(inplace=True),
                                      nn.Dropout(args.mlp_dropout), nn.Linear(args.mlp_hidden, num_classes))
        else:
            self.head = nn.Sequential(nn.Dropout(args.ft_dropout), nn.Linear(d, num_classes))

    def forward(self, x):
        feats, c0 = [], 0
        for enc, c in zip(self.encoders, self.channels):
            feats.append(enc(x[:, c0:c0 + c]))
            c0 += c
        feat = torch.cat(feats, dim=1)
        return self.head(feat), feat


def trained_blocks(mode, args):
    return {"baseline": ENCODER_BLOCKS, "full_ft": ENCODER_BLOCKS,
            "partial_ft": list(args.unfreeze_layers)}.get(mode, [])


# Metrics

def metrics_with_ci(y, pred, probs, n_boot, seed):
    res = {"n": int(len(y)), "acc": accuracy_score(y, pred), "bacc": balanced_accuracy_score(y, pred),
           "f1_macro": f1_score(y, pred, average="macro"), "auc": roc_auc_score(y, probs[:, 1])}
    rng = np.random.default_rng(seed)
    groups = [np.where(y == c)[0] for c in np.unique(y)]
    boot = {"bacc": [], "auc": []}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        boot["bacc"].append(balanced_accuracy_score(y[idx], pred[idx]))
        boot["auc"].append(roc_auc_score(y[idx], probs[idx, 1]))
    for k, v in boot.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        res[f"{k}_ci_low"], res[f"{k}_ci_high"] = float(lo), float(hi)
    return {k: float(v) for k, v in res.items()}


def plot_curves(log_df, best_epoch, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, key, name in [(axes[0], "loss", "Loss"), (axes[1], "bacc", "Balanced accuracy")]:
        ax.plot(log_df["epoch"], log_df[f"train_{key}"], label="train")
        ax.plot(log_df["epoch"], log_df[f"val_{key}"], label="val")
        ax.axvline(best_epoch, color="red", linestyle="--", alpha=0.5, label=f"best={best_epoch}")
        ax.set_xlabel("Epoch"); ax.set_title(name); ax.legend(); ax.grid(True, alpha=0.3)
    plt.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def rebuild_results(out_dir):
    rows = []
    for p in sorted(out_dir.glob("*/*/fold*/metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        c = m["config"]
        row = {"encoder_init": "random" if m["mode"] == "baseline" else f"supcon_ep{c['ckpt_epoch']}",
               "augment": c["augment"], "lr_head": c["lr_head_used"], "lr_encoder": c["lr_encoder_used"],
               **{k: m[k] for k in ["input", "mode", "fold", "best_epoch", "best_val_loss", "train_seconds"]}}
        for split in ["train", "val", "test"]:
            for k, v in m["metrics"][split].items():
                row[f"{split}_{k}"] = v
        rows.append(row)
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "results.csv", index=False, encoding="utf-8-sig")


# Fit one model

def run_one(inp, mode, fold, X, y, split_df, args, device, run_dir, log):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    folds = split_df["fold"].to_numpy()
    sets = {"train": np.where((folds != "test") & (folds != str(fold)))[0],
            "val": np.where(folds == str(fold))[0],
            "test": np.where(folds == "test")[0]}
    g = torch.Generator().manual_seed(args.seed)
    transform = make_transform() if args.augment else None
    loaders = {k: DataLoader(ImageDataset(X, y, idx, transform if k == "train" else None),
                             batch_size=args.batch_size, shuffle=(k == "train"),
                             generator=g if k == "train" else None)
               for k, idx in sets.items()}

    if mode == "baseline":
        encoders = [build_model("resnet18", in_channels=ARM_CHANNELS[a]).encoder for a in INPUTS[inp]]
    else:
        encoders = [load_encoder(rel(args.runs_dir), a, args.ckpt_epoch) for a in INPUTS[inp]]
    model = ClassifierModel(encoders, [ARM_CHANNELS[a] for a in INPUTS[inp]], len(CLASSES), mode, args).to(device)
    blocks = trained_blocks(mode, args)
    for p in model.encoders.parameters():
        p.requires_grad = False
    for enc in model.encoders:
        for name in blocks:
            for p in getattr(enc, name).parameters():
                p.requires_grad = True
    enc_params = [p for p in model.encoders.parameters() if p.requires_grad]
    lr_head = args.baseline_lr if mode == "baseline" else args.lr_head
    lr_enc = args.baseline_lr if mode == "baseline" else args.lr_encoder
    groups = [{"params": model.head.parameters(), "lr": lr_head}]
    if enc_params:
        groups.append({"params": enc_params, "lr": lr_enc})
    optimizer = optim.Adam(groups, weight_decay=args.weight_decay)

    counts = np.bincount(y[sets["train"]], minlength=len(CLASSES))
    w = 1.0 / counts.astype(np.float32)
    w = w / w.sum() * len(counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w).float().to(device))

    def set_train_mode():
        model.train()
        for enc in model.encoders:
            for name in ENCODER_BLOCKS:
                if name not in blocks:
                    getattr(enc, name).eval()

    @torch.no_grad()
    def predict(loader):
        model.eval()
        probs, ys, loss, n = [], [], 0.0, 0
        for x, yb in loader:
            x, yb = x.to(device), yb.to(device)
            logits, _ = model(x)
            loss += criterion(logits, yb).item() * len(yb)
            n += len(yb)
            probs.append(F.softmax(logits, 1).cpu().numpy())
            ys.append(yb.cpu().numpy())
        probs, ys = np.concatenate(probs), np.concatenate(ys)
        return loss / n, probs, ys

    def state_to_save():
        if blocks:
            return model.state_dict()
        return {f"head.{k}": v for k, v in model.head.state_dict().items()}

    best_path = run_dir / "best_model.pth"
    rows, best_val_loss, best_epoch = [], float("inf"), 0
    t_start = time.time()
    for epoch in range(1, args.max_epochs + 1):
        t0 = time.time()
        set_train_mode()
        tl, tn, tp, ty = 0.0, 0, [], []
        for x, yb in loaders["train"]:
            x, yb = x.to(device), yb.to(device)
            logits, _ = model(x)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tl += loss.item() * len(yb); tn += len(yb)
            tp.append(logits.argmax(1).detach().cpu().numpy()); ty.append(yb.cpu().numpy())
        t_loss, t_bacc = tl / tn, balanced_accuracy_score(np.concatenate(ty), np.concatenate(tp))
        v_loss, v_probs, v_y = predict(loaders["val"])
        v_bacc = balanced_accuracy_score(v_y, v_probs.argmax(1))
        star = ""
        if v_loss < best_val_loss:
            best_val_loss, best_epoch, star = v_loss, epoch, " *"
            torch.save(state_to_save(), best_path)
        rows.append({"epoch": epoch, "train_loss": t_loss, "train_bacc": t_bacc, "val_loss": v_loss, "val_bacc": v_bacc})
        if epoch == 1 or epoch % 10 == 0 or star:
            log(f"    ep {epoch:3d} | t_loss {t_loss:.4f} t_bacc {t_bacc:.3f} | v_loss {v_loss:.4f} "
                f"v_bacc {v_bacc:.3f} | best {best_epoch} | {time.time() - t0:.1f}s{star}")
    train_seconds = time.time() - t_start
    log_df = pd.DataFrame(rows)
    log_df.to_csv(run_dir / "training_log.csv", index=False, encoding="utf-8-sig")
    plot_curves(log_df, best_epoch, f"{inp} / {mode} / fold {fold} (best={best_epoch})", run_dir / "training_curves.png")

    # Evaluate the checkpoint selected by validation loss.
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True), strict=bool(blocks))
    metrics, pred_rows = {}, []
    for split in ["train", "val", "test"]:
        _, probs, ys = predict(loaders[split])
        metrics[split] = metrics_with_ci(ys, probs.argmax(1), probs, args.n_boot, args.seed)
        if split != "train":
            sub = split_df.iloc[sets[split]]
            pred_rows.append(pd.DataFrame({
                "subset": split, "path": sub["path"].to_numpy(), "zscore_path": sub["zscore_path"].to_numpy(),
                "label": [CLASSES[i] for i in ys], "pred": [CLASSES[i] for i in probs.argmax(1)],
                "p_ad": probs[:, 0], "p_dlb": probs[:, 1]}))
    pd.concat(pred_rows, ignore_index=True).to_csv(run_dir / "predictions.csv", index=False, encoding="utf-8-sig")

    cfg = dict(vars(args))
    cfg["lr_head_used"], cfg["lr_encoder_used"] = lr_head, (lr_enc if enc_params else None)
    cfg["trained_blocks"] = blocks
    out = {"input": inp, "mode": mode, "fold": fold, "best_epoch": best_epoch, "best_val_loss": best_val_loss,
           "train_seconds": train_seconds, "n": {k: int(len(v)) for k, v in sets.items()},
           "metrics": metrics, "config": cfg}
    # Write the completion marker last.
    tmp = run_dir / "metrics.json.tmp"
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(run_dir / "metrics.json")
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# Ensembling and input loading

def build_ensemble(out_dir, args, log, split_df):
    """Average five DLB probabilities and apply the 0.5 threshold."""
    reference = (split_df.loc[split_df["fold"] == "test", ["path", LABEL_COLUMN]]
                 .rename(columns={LABEL_COLUMN: "label"}).sort_values("path").reset_index(drop=True))
    rows = []
    for inp in INPUTS:
        for mode in MODES:
            dirs = [out_dir / inp / mode / f"fold{f}" for f in FOLDS]
            if not all((d / "metrics.json").exists() for d in dirs):
                continue
            preds = [pd.read_csv(d / "predictions.csv", encoding="utf-8-sig", dtype={"path": str, "label": str}).query("subset == 'test'")
                     .sort_values("path").reset_index(drop=True) for d in dirs]
            for p in preds:
                if not p[["path", "label"]].equals(reference):
                    raise ValueError(f"{inp}/{mode}: test scan keys or labels differ from the study split.")
            y = np.array([CLASSES.index(l) for l in preds[0]["label"]])
            p_dlb = np.mean([p["p_dlb"].to_numpy() for p in preds], axis=0)
            probs = np.stack([1 - p_dlb, p_dlb], axis=1)
            ens = metrics_with_ci(y, (p_dlb >= 0.5).astype(int), probs, args.n_boot, args.seed)
            fold_m = [json.loads((d / "metrics.json").read_text(encoding="utf-8"))["metrics"]["test"] for d in dirs]
            row = {"input": inp, "mode": mode, "n_folds": len(dirs)}
            row.update({f"ensemble_{k}": v for k, v in ens.items()})
            for k in ["acc", "bacc", "f1_macro", "auc"]:
                v = np.array([fm[k] for fm in fold_m])
                row[f"folds_{k}_mean"], row[f"folds_{k}_sd"] = float(v.mean()), float(v.std(ddof=1))
            rows.append(row)
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "ensemble_results.csv", index=False, encoding="utf-8-sig")
        log(f"Ensemble results: {len(rows)} input/strategy combinations.")
        for r in rows:
            log(f"  {r['input']:6s} {r['mode']:12s} ensemble bacc {r['ensemble_bacc']:.3f} "
                f"({r['ensemble_bacc_ci_low']:.3f}-{r['ensemble_bacc_ci_high']:.3f}) AUC {r['ensemble_auc']:.3f} | "
                f"folds bacc {r['folds_bacc_mean']:.3f} ± {r['folds_bacc_sd']:.3f}")


def load_noclip(split_csv, args):
    """Join the unclipped volumes to the split by the original SPECT key."""
    df = pd.read_csv(split_csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    noclip_csv = rel(args.noclip_csv)
    ref = pd.read_csv(noclip_csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    for name, table, cols in [(split_csv.name, df, ("path", LABEL_COLUMN)), (noclip_csv.name, ref, ("path", NOCLIP_COLUMN))]:
        for c in cols:
            if c not in table.columns:
                raise ValueError(f"{name} is missing column {c}.")
    if not df["path"].is_unique:
        raise ValueError(f"{split_csv.name} contains duplicate path keys.")
    if not ref["path"].is_unique:
        raise ValueError(f"{noclip_csv.name} contains duplicate path keys.")
    mapping = dict(zip(ref["path"], ref[NOCLIP_COLUMN]))
    unmatched = [p for p in df["path"] if p not in mapping]
    if unmatched:
        raise ValueError(f"{len(unmatched)} split scans lack an unclipped-map match.")
    paths = df["path"].map(mapping)
    if (paths.str.strip() == "").any() or not paths.is_unique:
        raise ValueError("Unclipped map paths are blank or duplicated.")
    labels = df[LABEL_COLUMN].str.strip().str.lower().to_numpy()
    unknown = sorted(set(labels) - set(DATA_CLASSES))
    if unknown:
        raise ValueError("Unrecognized label in the downstream split.")
    data_dir = rel(args.data_dir).resolve()
    files = [data_dir / p for p in paths]
    missing = [str(p) for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} unclipped map files are missing.")
    images = np.empty((len(files),) + IMAGE_SHAPE, dtype=np.float32)

    def _load(i):
        images[i] = _read_raw(files[i])

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(_load, range(len(files))))
    if not np.isfinite(images).all():
        raise ValueError("Nonfinite voxel values in unclipped Z-score maps.")
    return images, labels


def load_arm(arm, split_csv, args):
    """Return channel-first images and labels; early-fusion order is SPECT, clipped Z-score."""
    if arm in ("spect", "zscore"):
        im, lab, _ = load_split(split_csv, input=arm, data_dir=rel(args.data_dir), verbose=False)
        return im[:, None], lab
    if arm == "zscore_noclip":
        im, lab = load_noclip(split_csv, args)
        return im[:, None], lab
    if arm == "spect_zscore":
        sp, lab, _ = load_split(split_csv, input="spect", data_dir=rel(args.data_dir), verbose=False)
        zs, lab_z, _ = load_split(split_csv, input="zscore", data_dir=rel(args.data_dir), verbose=False)
        if not np.array_equal(lab, lab_z):
            raise ValueError("SPECT and Z-score label ordering differs.")
        return np.stack([sp, zs], axis=1), lab
    raise ValueError(f"Unknown encoder input: {arm}")


def main():
    args = parse_args()
    out_dir = rel(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(out_dir / f"run_{datetime.now():%Y%m%d_%H%M%S}.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jobs = [(i, m, f) for i in INPUTS for m in MODES for f in FOLDS]
    done = [j for j in jobs if (out_dir / j[0] / j[1] / f"fold{j[2]}" / "metrics.json").exists()]
    if done and not args.resume:
        raise ValueError("Existing fits found; use a fresh --out-dir or explicitly --resume.")
    todo = [j for j in jobs if not (args.resume and j in done)]
    log(f"Stage 05: {len(jobs)} fits, {len(done)} previously completed, {len(todo)} selected.")
    log(f"Device={device}; augment={args.augment}; resume={args.resume}; output={out_dir}")


    split_df, split_csv = get_split(args, out_dir, log)
    log("Split counts:", dict(sorted(Counter(split_df["fold"]).items())))

    config_file = out_dir / "run_config.json"
    config = {k: v for k, v in vars(args).items() if k not in ("resume", "out_dir")}
    if config_file.exists():
        if json.loads(config_file.read_text(encoding="utf-8")) != config:
            raise ValueError("Run settings differ; use a fresh --out-dir.")
    elif done:
        raise ValueError("Completed fits lack a matching packaged-run configuration.")
    else:
        config_file.write_text(json.dumps(config, indent=2), encoding="utf-8")

    t_all = time.time()
    if todo:
        images, y = {}, None
        for arm in sorted({a for i, _, _ in todo for a in INPUTS[i]}):
            t0 = time.time()
            im, lab = load_arm(arm, split_csv, args)
            yy = np.array([CLASSES.index(l) for l in lab])
            if y is not None and not np.array_equal(y, yy):
                raise ValueError("Input arms have inconsistent label ordering.")
            y, images[arm] = yy, im
            log(f"[{arm}] Loaded {im.shape} in {time.time() - t0:.0f} s.")

        for n, (inp, mode, fold) in enumerate(todo, 1):
            arm_arrays = [images[a] for a in INPUTS[inp]]
            X = arm_arrays[0] if len(arm_arrays) == 1 else np.concatenate(arm_arrays, axis=1)
            log(f"[{n}/{len(todo)}] Starting {inp} / {mode} / fold {fold}")
            res = run_one(inp, mode, fold, X, y, split_df, args, device, out_dir / inp / mode / f"fold{fold}", log)
            mt = res["metrics"]["test"]
            log(f"[{n}/{len(todo)}] Completed {inp} / {mode} / fold {fold}: best epoch {res['best_epoch']}; "
                f"val bacc {res['metrics']['val']['bacc']:.3f}, test bacc {mt['bacc']:.3f} "
                f"({mt['bacc_ci_low']:.3f}-{mt['bacc_ci_high']:.3f}), test AUC {mt['auc']:.3f}, "
                f"{res['train_seconds'] / 60:.1f} min")
            rebuild_results(out_dir)
            del X
    else:
        log("All requested fits already complete.")

    rebuild_results(out_dir)
    build_ensemble(out_dir, args, log, split_df)
    log(f"Finished in {(time.time() - t_all) / 60:.1f} min; fits: {out_dir / 'results.csv'}; "
        f"ensemble {out_dir / 'ensemble_results.csv'}")


if __name__ == "__main__":
    main()
