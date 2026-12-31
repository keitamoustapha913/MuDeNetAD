"""Find enlarged examples of recurring mobile parts from normal views."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .angular_damage import polar
from .logical_scan_check import count
from .mobile_counts import GROUPS, candidates, discover, gray, read

METHODS = ("template", "classifier", "contrast")


def gradient(im):
    """Square integer Sobel responses before taking the square root."""
    x = cv.Sobel(im, cv.CV_32F, 1, 0)
    y = cv.Sobel(im, cv.CV_32F, 0, 1)
    return np.sqrt(np.minimum(x * x + y * y, 120**2))


def correlation(a, b):
    """Rescore the winning window in double precision across OpenCV backends."""
    x = a.astype(np.float64) - a.mean(dtype=np.float64)
    y = b.astype(np.float64) - b.mean(dtype=np.float64)
    denominator = np.sqrt((x * x).sum() * (y * y).sum())
    return float(np.clip((x * y).sum() / denominator, -1, 1)) if denominator else 0.0


def scan(im, templates):
    intensity, edge = templates
    out = []
    for scale in [1.5, 1.8, 2.1, 2.4, 2.7]:
        small = cv.resize(
            im, None, fx=1 / scale, fy=1 / scale, interpolation=cv.INTER_AREA
        )
        for a, t in [(small.astype("f"), intensity), (gradient(small), edge)]:
            _, _, _, (x, y) = cv.minMaxLoc(cv.matchTemplate(a, t, cv.TM_CCOEFF_NORMED))
            val = correlation(a[y : y + t.shape[0], x : x + t.shape[1]], t)
            out.append((val, (x + 14.5) * scale, (y + 14.5) * scale, scale))
    return max(out)


def refine(im, peak):
    score, x, y, s = peak
    a = np.arange(40) * np.pi / 20
    offsets = np.indices((7, 7)).reshape(2, -1).T - 3
    dirs = np.stack([np.cos(a), np.sin(a)], 1)
    coords = [x, y] + s * (
        offsets[:, None, None, :] * 0.5
        + np.arange(2, 12)[None, :, None, None] * dirs[None, None]
    )
    z = (
        cv.remap(im, coords.reshape(-1, 40, 2).astype("f"), None, cv.INTER_LINEAR)
        .reshape(len(offsets), 10, 40)
        .astype("f")
    )
    diff = z[:, 3:] - z[:, :-3]
    q = np.percentile(diff, 25, axis=2) + diff.mean(2) * 0.5
    i, j = np.unravel_index(q.argmax(), q.shape)
    return (score, x + s * offsets[i, 0] * 0.5, y + s * offsets[i, 1] * 0.5, s), j + 3.5


def radial(im, p):
    (_, x, y, s), r = p
    a = np.arange(32) * 2 * np.pi / 32
    axis = np.stack([np.cos(a), np.sin(a)], 1)
    coords = [x, y] + (r * s / 6.5) * np.arange(14)[:, None, None] * axis[None]
    return cv.remap(im, coords.astype("f"), None, cv.INTER_LINEAR).astype("f")


def features(b):
    z = (b - b[:, :5].mean((1, 2), keepdims=True)) / (
        b[:, :5].std((1, 2), keepdims=True) + 2
    )
    v = z[:, 7:10].max(1) - z[:, 1:5].mean(1)
    return torch.tensor(
        np.percentile(v, [5, 10, 25, 50, 75, 90], axis=1).T, dtype=torch.float32
    ).asinh()


@torch.random.fork_rng(devices=[])
def network(crops, negatives, seed):
    torch.manual_seed(seed)
    nn = torch.nn
    net = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.025)
    pos = features((polar(crops).numpy() + 1) * 128)
    neg = features(negatives)
    x = torch.cat([pos, neg])
    y = (torch.arange(len(x)) < len(pos)).float()
    for _ in range(250):
        loss = nn.functional.binary_cross_entropy_with_logits(net(x)[:, 0], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def measure(images, templates):
    proposals = [refine(im, scan(im, templates)) for im in images]
    profiles = np.stack(
        [radial(im, p) for im, p in zip(images, proposals, strict=True)]
    )
    return proposals, profiles


@torch.no_grad()
def scores(model, batch):
    proposals, profiles = batch
    x = features(profiles)
    return np.column_stack(
        [[p[0] for p, r in proposals], model(x).numpy().ravel(), x[:, 0].sinh().numpy()]
    )


def mask(shape, proposal, outer):
    (_, x, y, scale), radius = proposal
    yy, xx = np.indices(shape)
    dist = np.hypot(xx - x, yy - y) / scale
    return (dist >= radius) & (dist <= outer)


def fit_normal(train, validation, spec, seed):
    crops = np.stack(
        [
            cv.getRectSubPix(im, (29, 29), tuple(map(float, xy)))
            for im in train
            for xy in candidates(im, spec)
        ]
    )
    templates = crops.mean(0).astype("f"), np.mean([gradient(i) for i in crops], 0)
    profile = polar(templates[0]).mean((0, 2)).numpy()
    bright = np.flatnonzero(profile > (profile.max() + profile[0]) / 2)
    if not len(bright):
        return None

    outer = int(bright.max()) + 1
    normal = measure(train, templates)
    val = measure(validation, templates)
    model = network(crops, normal[1], seed)
    tr, va = scores(model, normal), scores(model, val)
    thresholds = [float(max(tr[:, 0].max(), va[:, 0].max())), 0.0, 0.0]
    for batch, values in ((normal, tr), (val, va)):
        for (peak, r), row in zip(batch[0], values, strict=True):
            if peak[3] * r > 9:
                for j in (1, 2):
                    thresholds[j] = max(thresholds[j], float(row[j]))
    return templates, outer, model, thresholds


def collect(root, seed, cache=None):
    def load(g, limit=None):
        if cache is not None:
            return cache[g][:limit]
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return np.stack([gray(p) for p in sorted(folder.glob("*.png"))[:limit]])

    spec = discover(load("train", 64))
    if spec[0] < 0.6:
        return None

    def normalize(g):
        ims = load(g)
        scale = 6 / spec[3]
        if scale != 1:
            ims = np.stack([cv.resize(im, None, fx=scale, fy=scale) for im in ims])
        return ims if spec[1] == 1 else 255 - ims

    learned = fit_normal(normalize("train"), normalize("val"), spec, seed)
    if learned is None:
        return None
    templates, outer, model, thresholds = learned
    records = {}
    for g in GROUPS:
        images = normalize(g)
        batch = measure(images, templates)
        paths = sorted((root / "test" / g).glob("*.png"))
        for path, proposal, row in zip(
            paths, batch[0], scores(model, batch), strict=True
        ):
            peak, r = proposal
            if peak[3] * r <= 9 or not np.any(row > thresholds):
                continue
            local = mask(images.shape[1:], proposal, outer)
            if not local.any():
                continue
            shape = read(path).shape[:2]
            pred = (
                cv.resize(
                    local.astype("B"), shape[::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            records[g + "/" + path.stem] = [
                row.tolist(),
                float(peak[3]),
                float(r),
                *count(pred, truth),
            ]
    return {
        "agreement": spec[0],
        "outer": outer,
        "thresholds": thresholds,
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
