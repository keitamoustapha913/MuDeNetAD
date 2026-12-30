"""Learn whether a center patch agrees with nearby colors from healthy images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from .data import read
from .detail_scale import outlines
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def patches(im, distance):
    a = (
        cv.resize(im, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA).astype("f")
        / 64
        - 2
    )
    h, w = a.shape[:2]
    y, x = np.indices((h, w), dtype="f")
    d = distance
    pad = cv.copyMakeBorder(a, d, d, d, d, cv.BORDER_REFLECT)
    neighbors = [
        pad[d + i : d + i + h, d + j : d + j + w]
        for i, j in [(0, d), (0, -d), (d, 0), (-d, 0)]
    ]
    size = 3 * d + 5
    return np.dstack((x / 40 - 2, y / 40 - 2, cv.blur(a, (size, size)), *neighbors, a))


@torch.random.fork_rng(devices=[])
def fit(train, seed, steps=2200):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(20, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)
    )
    train = torch.from_numpy(train.reshape(-1, 20))
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(steps):
        rows = train[torch.randint(len(train), (1024,))]
        alt = rows.clone()
        diff = torch.randn(1024, 3) * 0.35 + torch.randn(1024, 1) * 0.55
        alt[:, 17:] = (rows[:, 17:] + diff).clamp(-2, 2)
        clean, changed = net(torch.cat([rows, alt])).chunk(2)
        loss = (nn.functional.softplus(clean) + nn.functional.softplus(-changed)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def score(net, arr):
    logits = net(torch.from_numpy(arr)).numpy()[:, :, 0]
    return cv.blur(logits.clip(0), (3, 3))


def collect(root, seeds=(42, 7)):
    records = {}
    paths = sorted(root.glob("train/good/*.png"))
    for d in (2, 6):
        sample = patches(read(paths[0]), d)
        train = np.empty((len(paths), *sample.shape), "f")
        for i, p in enumerate(paths):
            train[i] = patches(read(p), d)
        models = {
            str(seed): fit(train, seed, 2200 if d == 2 else 1400) for seed in seeds
        }
        del train
        valid = [
            patches(read(p), d) for p in sorted(root.glob("validation/good/*.png"))
        ]
        runs = {
            s: {"limit": max(float(score(net, a).max()) for a in valid), "images": {}}
            for s, net in models.items()
        }
        del valid
        for group in GROUPS:
            for p in sorted((root / "test" / group).glob("*.png")):
                im = read(p)
                arr = patches(im, d)
                for s, net in models.items():
                    field = score(net, arr)
                    peak = float(field.max())
                    if peak <= runs[s]["limit"]:
                        continue
                    masks = list(outlines(field, im.shape[1::-1]))
                    truth = (
                        np.zeros_like(masks[0])
                        if group == "good"
                        else load_mask(root, group, p, im.shape[:2])
                    )
                    runs[s]["images"][group + "/" + p.stem] = [
                        peak,
                        int(truth.sum()),
                        [count(m, truth)[1:] for m in masks],
                    ]
        records[str(d)] = runs
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument(
        "--extra",
        action="store_true",
        help="Train independent partners with seeds 13 and 91",
    )
    args = parser.parse_args()
    seeds = (13, 91) if args.extra else (42, 7)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for p in args.roots:
        print(json.dumps({p.name: collect(p, seeds)}, allow_nan=False), flush=True)
