"""Learn material coverage from recurring regions and multiscale texture."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from .area_landmarks import thumbnail
from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS

METHODS = ("color", "material", "conservative")


def features(im):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    sat = im.max(-1) - im.min(-1)
    z = np.dstack([im, gray, sat])
    arrays = [z]
    for r in (3, 7, 13):
        avg = cv.blur(z, (r, r))
        std = np.sqrt(np.maximum(cv.blur(z * z, (r, r)) - avg**2, 0))
        arrays.extend([avg, std])
    return np.concatenate(arrays, 2)


def discover(f):
    avg = f.mean(0)
    sat = avg[:, :, 4]
    _, raw = cv.threshold(np.uint8(sat * 255), 0, 1, cv.THRESH_OTSU)
    n, ids, _, _ = cv.connectedComponentsWithStats(raw)
    labels = np.zeros_like(raw, dtype=int)
    i = 1
    split = False
    for j in range(1, n):
        m = ids == j
        if m.mean() < 0.05:
            continue
        dist = cv.distanceTransform(m.astype("B"), cv.DIST_L2, 5)
        core = dist > dist.max() * 0.3
        feat = avg[:, :, 13] / (avg[:, :, 33] + 0.01)
        level = (
            cv.threshold(
                np.uint8((feat[core] * 200).clip(0, 255)), 0, 1, cv.THRESH_OTSU
            )[0]
            / 200
        )
        binary = feat > level
        xx = np.argwhere(core)
        weights = np.linalg.lstsq(
            np.column_stack([xx, np.ones(len(xx))]),
            binary[core].astype(float),
            rcond=None,
        )[0]
        y, x = np.indices(m.shape)
        sub = weights[0] * y + weights[1] * x + weights[2] > 0.5
        agreement = (sub[core] == binary[core]).mean()

        if agreement > 0.9 and 0.2 < binary[core].mean() < 0.8:
            split = True
            labels[m] = i + sub[m]
            i += 2
        else:
            labels[m] = i
            i += 1
    return labels if split and not labels.all() else None


@torch.random.fork_rng(devices=[])
def fit(f, labels, seed):
    torch.manual_seed(seed)
    k = labels.max() + 1
    samples = []
    for j in range(k):
        dist = cv.distanceTransform(np.uint8(labels == j), cv.DIST_L2, 5)
        samples.append(torch.tensor(np.argwhere(dist > dist.max() * 0.25)))
    x = torch.from_numpy(f)
    mean = x.mean((0, 1, 2))
    sd = x.std((0, 1, 2)).clamp_min(0.01)
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, k),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(500):
        y, z = torch.cat([a[torch.randint(len(a), (256,))] for a in samples]).T
        v = x[torch.randint(len(x), (len(y),)), y, z]
        loss = nn.functional.cross_entropy(
            net((v - mean) / sd), torch.arange(k).repeat_interleave(256)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(images):
        return np.stack(
            [
                net((torch.tensor(features(im)) - mean) / sd).softmax(-1).numpy()
                for im in images
            ]
        )

    return pred


def scores(images, labels, predict):
    fields = predict(images)
    saturation = images.max(3) - images.min(3)
    roles = range(1, int(labels.max()) + 1)
    color = np.stack([saturation[:, labels == j].mean(1) for j in roles], 1)
    material = np.stack([fields[:, labels == j, j].mean(1) for j in roles], 1)
    return np.stack([color, material, material], 1)


def limits(validation):
    out = np.median(validation, 0)
    out[2] = validation[:, 2].min(0)
    return 0.5 * out


def masks(labels, values, cutoffs, shape):
    flags = values < cutoffs
    indexed = np.column_stack([np.zeros(len(flags), bool), flags])
    return [
        cv.resize(np.uint8(x[labels]), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
        for x in indexed
    ]


def collect(root, seed, images=None):
    def load(g):
        if images is not None:
            return images[g]
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return np.stack([thumbnail(read(p)) for p in sorted(folder.glob("*.png"))])

    train = np.stack([features(im) for im in load("train")])
    labels = discover(train)
    if labels is None:
        return None
    predict = fit(train, labels, seed)
    cutoffs = limits(scores(load("val"), labels, predict))
    records = {}
    for group in GROUPS:
        values = scores(load(group), labels, predict)
        paths = sorted((root / "test" / group).glob("*.png"))
        shape = read(paths[0]).shape[:2]
        for path, x in zip(paths, values, strict=True):
            if not (x < cutoffs).any():
                continue
            options = masks(labels, x, cutoffs, shape)
            truth = (
                np.zeros(shape, bool)
                if group == "good"
                else load_mask(root, group, path, shape)
            )
            records[group + "/" + path.stem] = [
                int(truth.sum()),
                [count(m, truth)[1:] for m in options],
            ]
    return {
        "areas": np.bincount(labels.ravel()).tolist(),
        "limits": cutoffs.tolist(),
        "images": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps({p.name: collect(p, args.seed) for p in args.roots}, allow_nan=False)
    )
