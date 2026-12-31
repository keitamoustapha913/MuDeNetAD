"""Learn a material transition inside a persistent textured region."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .texture_occupancy import discover, texture


def contrast(a, region):
    # Signed square root of the between-group variance for every cut.
    mass = region.sum(1).cumsum()
    values = (a * region).sum(1)
    return (values.cumsum() - mass * values.sum() / mass[-1]) / np.sqrt(
        np.maximum(mass * (mass[-1] - mass), 1)
    )


def discover_axis(train, region):
    interior = cv.erode(region.astype("B"), np.ones((9, 9), "B")).astype(bool)
    if not interior.any():
        return None
    profiles = [
        contrast(np.rot90(train.mean(0), j), np.rot90(interior, j)) for j in range(2)
    ]
    turn = int(np.argmax([abs(v).max() for v in profiles]))
    best = profiles[turn]
    if best[abs(best).argmax()] < 0:
        turn += 2
    inside = np.rot90(interior, turn)
    extent = np.ptp(np.where(inside)[0])
    if not extent:
        return None
    scores = np.stack([contrast(np.rot90(a, turn), inside) for a in train])
    cuts = scores.argmax(1)
    strength = scores.max(1)
    if np.ptp(cuts) > 0.3 * extent or strength.min() <= 0.5 * np.median(strength):
        return None
    return turn, inside, cuts


def features(a):
    x = a.astype("f")
    return (
        np.stack(
            [cv.blur(x, (5, 5)), cv.blur(x * x, (5, 5)) ** 0.5, cv.blur(x, (11, 11))], 2
        )
        / 10
    )


@torch.random.fork_rng(devices=[])
def fit(arr, region, loc, seed):
    torch.manual_seed(seed)
    x = torch.tensor(np.stack([features(a)[region] for a in arr]).reshape(-1, 3))
    y = torch.tensor(
        (np.where(region)[0][None] <= loc[:, None]).flatten(), dtype=torch.float32
    )

    net = nn.Sequential(
        nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(500):
        ids = torch.randint(len(y), (1024,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[ids]).flatten(), y[ids]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def profile(net, a, region):
    z = net(torch.tensor(features(a))).sigmoid().numpy()[:, :, 0]
    return ((z * 2 - 1) * region).sum(1).cumsum()


def calibrate(train, valid):
    lo, hi = np.percentile(train, [1, 99])
    all_cuts = np.concatenate([train, valid])
    return [
        int(all_cuts.min()),
        int(all_cuts.max()),
        float(lo),
        float(hi),
        float(np.median(train)),
    ]


def propose(cut, limits, region, turn, shape):
    low, high, lo, hi, median = limits
    distance = max(low - cut, cut - high)
    if distance <= 2:
        return None
    y = np.arange(len(region))[:, None]
    masks = []
    for expected in [lo if cut < low else hi, median]:
        mask = region & ((y <= cut) != (y <= expected))
        masks.append(cv.resize(np.rot90(mask.astype("f"), -turn), shape[::-1]) > 0.5)
    return int(distance), masks


def collect(root):
    def load(folder):
        return np.stack(
            [texture(read(p)) for p in sorted(root.glob(folder + "/*.png"))]
        )

    train = load("train/good")
    region = discover(train)
    if region is None:
        return None
    axis = discover_axis(train, region)
    if axis is None:
        return None
    turn, inside, cuts = axis
    region = np.rot90(region, turn)
    train = np.rot90(train, turn, axes=(1, 2))
    valid = np.rot90(load("validation/good"), turn, axes=(1, 2))
    nets = {"raw": None, **{str(s): fit(train, inside, cuts, s) for s in (42, 7)}}

    def locate(net, a):
        return int(
            (contrast(a, inside) if net is None else profile(net, a, inside)).argmax()
        )

    records = {"turn": turn}
    for key, net in nets.items():
        normal = cuts if net is None else np.array([locate(net, a) for a in train])
        limits = calibrate(normal, [locate(net, a) for a in valid])
        records[key] = {"range": limits, "limit": 2, "images": {}}
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            a = np.rot90(texture(im), turn)
            for key, net in nets.items():
                record = records[key]
                result = propose(
                    locate(net, a), record["range"], region, turn, im.shape[:2]
                )
                if result is None:
                    continue
                distance, masks = result
                truth = (
                    np.zeros_like(masks[0])
                    if group == "good"
                    else load_mask(root, group, path, im.shape[:2])
                )
                record["images"][group + "/" + path.stem] = [
                    distance,
                    int(truth.sum()),
                    [count(m, truth)[1:] for m in masks],
                ]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
