"""U-Net road segmentation on the chips from nepal_roads.chips, with cross-validation.

uv run python -m nepal_roads.train --districts kaski bajhang --cv district        # train on one, test on the other
uv run python -m nepal_roads.train --districts kaski bajhang --cv blocks --k 5    # spatial blocks of 2x2 tiles
uv run python -m nepal_roads.train --districts kaski bajhang --cv blocks --drop elev slope   # same, no DEM
uv run python -m nepal_roads.train --districts kaski --cv none                    # final model -> model.pt for predict

Writes data/out/unet/<run>/: metrics.csv (one row per fold) and fold*/<district>_prob.tif (held-out road probability,
0-254, 255 = no data) to look at in QGIS next to OSM.

Metrics are "relaxed" (within --tol pixels, 2 px = 20 m by default) because OSM lines are often offset by a pixel or two.
recall_major/minor/track: share of OSM road pixels of that class found. precision: share of predicted pixels near an
OSM road. OSM is incomplete, so a "false positive" may be a real unmapped road: look at the map before trusting precision.
"""
import argparse
import random
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from rasterio.merge import merge
from rasterio.windows import Window
from torch import nn

from nepal_roads.chips import CHIPS, IGNORE, INPUTS, NODATA, TILE

OUT = Path("data/out/unet")
CLASSES = {1: "major", 2: "minor", 3: "track"}
# Fixed scales keep train and test districts on the same footing (no per-district statistics).
SCALE = {"B2": 5, "B3": 5, "B4": 5, "B8": 3, "B11": 3, "B12": 3, "elev": 1 / 3000, "slope": 1 / 45}


# ---------------- model ----------------
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch, base=32, depth=4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList([block(in_ch, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([block(ch[i] * 2, ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):  # H and W must be multiples of 2**depth
        skips = []
        for i, d in enumerate(self.down):
            x = d(F.max_pool2d(x, 2) if i else x)
            skips.append(x)
        for up, dec, s in zip(self.up, self.dec, reversed(skips[:-1])):
            x = dec(torch.cat([up(x), s], 1))
        return self.head(x)[:, 0]


# ---------------- data ----------------
def prep(x: np.ndarray, inputs) -> np.ndarray:
    """Raw tile bands (all INPUTS + label) -> scaled model input for the chosen bands."""
    idx = [INPUTS.index(b) for b in inputs]
    s = np.array([SCALE[b] for b in inputs], "float32")[:, None, None]
    x = x[idx]
    return np.nan_to_num(np.where(x <= NODATA / 2, 0, x * s), nan=0.0).astype("float32")  # nodata -> 0; label masks it anyway


class Crops(torch.utils.data.Dataset):
    """Random crops from random tiles. Crops without a road are kept only 30% of the time (roads are ~1-3% of pixels)."""

    def __init__(self, files, inputs, crop=256, n=4000, cache=False):
        self.files, self.inputs, self.crop, self.n = files, inputs, crop, n
        self.cache = {f: read_tile(f) for f in files} if cache else None  # ~10 MB per tile; avoids a file open per crop

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        for _ in range(20):
            f = random.choice(self.files)
            r, c = random.randrange(TILE - self.crop + 1), random.randrange(TILE - self.crop + 1)
            if self.cache is not None:
                a = self.cache[f][:, r:r + self.crop, c:c + self.crop]
            else:
                with rasterio.open(f) as src:
                    a = src.read(window=Window(c, r, self.crop, self.crop))
            lab = a[-1].astype("uint8")
            if (lab != IGNORE).mean() < 0.3 or ((lab == 0) | (lab == IGNORE)).all() and random.random() > 0.3:
                continue
            break
        x, lab = prep(a, self.inputs), lab
        if random.random() < 0.5:
            x, lab = x[:, :, ::-1], lab[:, ::-1]
        k = random.randrange(4)
        return torch.from_numpy(np.rot90(x, k, (1, 2)).copy()), torch.from_numpy(np.rot90(lab, k).copy())


def read_tile(f) -> np.ndarray:
    with rasterio.open(f) as src:
        return src.read()


def tile_info(districts) -> pd.DataFrame:
    rows = []
    for d in districts:
        files = sorted((CHIPS / d).glob("tile_*.tif"))
        if not files:
            raise SystemExit(f"No chips for {d}: run nepal_roads.chips --district {d} first")
        for f in files:
            with rasterio.open(f) as src:
                lab = src.read(src.count)
            _, r, c = f.stem.split("_")
            rows.append({"district": d, "file": f, "row": int(r[1:]), "col": int(c[1:]),
                         "valid": (lab != IGNORE).mean(), "road": ((lab > 0) & (lab != IGNORE)).mean()})
    df = pd.DataFrame(rows)
    return df[df.valid > 0.05].reset_index(drop=True)  # tiles that only graze the district edge


def assign_folds(tiles: pd.DataFrame, cv: str, k: int, seed=0) -> pd.Series:
    if cv == "district":
        return tiles.district.map({d: i for i, d in enumerate(sorted(tiles.district.unique()))})
    if cv == "none":
        return pd.Series(-1, index=tiles.index)
    # 2x2-tile blocks (10 km) so neighbouring pixels of one road don't sit in both train and test.
    group = tiles.district + "_" + (tiles.row // 2).astype(str) + "_" + (tiles.col // 2).astype(str)
    groups = sorted(group.unique(), key=lambda g: zlib.crc32(f"{seed}{g}".encode()))
    return group.map({g: i % k for i, g in enumerate(groups)})


# ---------------- metrics ----------------
def counts(prob: torch.Tensor, lab: torch.Tensor, tol=2, thr=0.5) -> dict:
    """Relaxed hit counts for a batch: prob (B,H,W) in [0,1], lab (B,H,W) uint8 with IGNORE."""
    valid = lab != IGNORE
    pred = (prob > thr) & valid
    gt = (lab > 0) & valid
    near = lambda m: F.max_pool2d(m.float()[:, None], 2 * tol + 1, 1, tol)[:, 0] > 0  # noqa: E731
    near_pred, near_gt = near(pred), near(gt)
    out = {"pred": int(pred.sum()), "pred_hit": int((pred & near_gt).sum())}
    for k, name in CLASSES.items():
        m = lab == k
        out[f"gt_{name}"], out[f"hit_{name}"] = int(m.sum()), int((m & near_pred).sum())
    return out


def scores(c: dict) -> dict:
    gt = sum(c[f"gt_{n}"] for n in CLASSES.values())
    hit = sum(c[f"hit_{n}"] for n in CLASSES.values())
    p = c["pred_hit"] / max(c["pred"], 1)
    r = hit / max(gt, 1)
    out = {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9)}
    out.update({f"recall_{n}": c[f"hit_{n}"] / max(c[f"gt_{n}"], 1) for n in CLASSES.values()})
    return {k: round(v, 4) for k, v in out.items()}


# ---------------- train / predict ----------------
def loss_fn(logits, lab, pos_weight=5.0):
    valid = (lab != IGNORE).float()
    y = ((lab > 0) & (lab != IGNORE)).float()
    bce = F.binary_cross_entropy_with_logits(logits, y, weight=valid * (1 + (pos_weight - 1) * y), reduction="sum")
    bce = bce / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits) * valid
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce + dice


def train(files, inputs, a, dev) -> UNet:
    model = UNet(len(inputs), a.base).to(dev)
    dl = torch.utils.data.DataLoader(Crops(files, inputs, a.crop, a.steps * a.batch, a.cache), batch_size=a.batch,
                                     num_workers=a.workers, persistent_workers=a.workers > 0,
                                     # fork shares the cached tiles with workers; Python 3.14+ defaults to forkserver, which copies them
                                     multiprocessing_context="fork" if a.cache and a.workers > 0 else None)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * a.steps)
    for ep in range(a.epochs):
        model.train()
        t, tot = time.time(), 0.0
        for x, lab in dl:
            x, lab = x.to(dev, non_blocking=True), lab.to(dev, non_blocking=True)
            # Full precision: fp16 gives NaN on GTX 16xx cards, and they have no tensor cores to gain from it.
            with torch.autocast(dev.type, torch.bfloat16, enabled=a.amp):
                out = model(x)
            loss = loss_fn(out.float(), lab)
            if not torch.isfinite(loss):
                raise SystemExit(f"loss is {loss.item()} in epoch {ep + 1}: stopping instead of training on NaN")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        print(f"  epoch {ep + 1}/{a.epochs} loss {tot / a.steps:.4f} ({time.time() - t:.0f}s)", flush=True)
    return model


@torch.no_grad()
def predict_tiles(model, files, inputs, out_dir: Path, dev, tol=2, amp=False) -> dict:
    """Predict whole tiles, write uint8 probability tiles + one mosaic per district, return summed hit counts."""
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    total, written = {}, {}
    for f in files:
        with rasterio.open(f) as src:
            a, profile = src.read(), src.profile
        lab = torch.from_numpy(a[-1].astype("uint8"))[None].to(dev)
        x = torch.from_numpy(prep(a, inputs))[None].to(dev)
        with torch.autocast(dev.type, torch.bfloat16, enabled=amp):
            prob = torch.sigmoid(model(x).float())
        for k, v in counts(prob, lab, tol).items():
            total[k] = total.get(k, 0) + v
        img = (prob[0] * 254).round().byte()
        img[lab[0] == IGNORE] = 255
        g = out_dir / "tiles" / f.parent.name / f.name
        g.parent.mkdir(parents=True, exist_ok=True)
        profile.update(count=1, dtype="uint8", nodata=255, compress="deflate")
        with rasterio.open(g, "w", **profile) as dst:
            dst.write(img.cpu().numpy()[None])
        written.setdefault(f.parent.name, []).append(g)
    for d, paths in written.items():
        mosaic, transform = merge(paths, nodata=255)
        profile.update(width=mosaic.shape[2], height=mosaic.shape[1], transform=transform)
        with rasterio.open(out_dir / f"{d}_prob.tif", "w", **profile) as dst:
            dst.write(mosaic)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--districts", nargs="+", required=True, help="lowercase chip folder names, e.g. kaski bajhang")
    ap.add_argument("--cv", choices=["district", "blocks", "none"], default="district")
    ap.add_argument("--k", type=int, default=5, help="folds for --cv blocks")
    ap.add_argument("--drop", nargs="*", default=[], choices=INPUTS, help="input bands to leave out, e.g. elev slope")
    ap.add_argument("--run", help="output folder name (default: from the options)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps", type=int, default=250, help="batches per epoch")
    ap.add_argument("--batch", type=int, default=8)  # for a 4 GB GPU at crop 256, base 32; use 4 if CUDA runs out of memory
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tol", type=int, default=2)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--amp", action="store_true", help="bf16 mixed precision; needs A100/L4/H100-class GPU (not T4, not GTX 16xx)")
    ap.add_argument("--cache", action="store_true", help="keep all tiles in RAM (~10 MB each) instead of reading crops from disk")
    ap.add_argument("--resume", action="store_true", help="skip folds already in this run's metrics.csv")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.amp and not (dev.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8):
        raise SystemExit("--amp needs a GPU with native bf16 (A100, L4, H100...); leave it off on T4 / GTX 16xx")
    inputs = [b for b in INPUTS if b not in a.drop]
    run = a.run or f"{a.cv}_{'-'.join(a.districts)}" + (f"_no-{'-'.join(a.drop)}" if a.drop else "")
    out = OUT / run
    tiles = tile_info(a.districts)
    tiles["fold"] = assign_folds(tiles, a.cv, a.k)
    print(f"{dev} | inputs {inputs} | {len(tiles)} tiles")
    print(tiles.groupby(["district", "fold"]).agg(tiles=("file", "size"), road_pct=("road", "mean")).round(4).to_string())

    if a.cv == "none":
        model = train(list(tiles.file), inputs, a, dev)
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"state": model.state_dict(), "inputs": inputs, "base": a.base}, out / "model.pt")
        print(f"-> {out / 'model.pt'}")
        return

    old = out / "metrics.csv"
    rows = pd.read_csv(old).to_dict("records") if a.resume and old.exists() else []
    for fold in sorted(tiles.fold.unique()):
        if any(r["fold"] == fold for r in rows):
            print(f"fold {fold}: already in {old}, skipping")
            continue
        test = tiles[tiles.fold == fold]
        print(f"fold {fold}: train {len(tiles) - len(test)} tiles, test {len(test)} ({', '.join(test.district.unique())})")
        model = train(list(tiles.file[tiles.fold != fold]), inputs, a, dev)
        c = predict_tiles(model, list(test.file), inputs, out / f"fold{fold}", dev, a.tol, a.amp)
        rows.append({"fold": fold, "test": "+".join(test.district.unique()), **scores(c), **c})
        print("  ", scores(c), flush=True)
        pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)  # after every fold, so a crash keeps the rest
    df = pd.DataFrame(rows)
    print(df[["fold", "test", "precision", "recall", "f1", "recall_major", "recall_minor", "recall_track"]].to_string())
    print(f"mean f1 {df.f1.mean():.3f} -> {out / 'metrics.csv'}")


if __name__ == "__main__":
    main()
