"""Discover mobile landmarks and learn type assignments from count consistency."""

import argparse
import itertools
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from torch import nn

from localization_metrics import load_mask

from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS

METHODS = ("total", "typed", "guarded")


def interiors(im, level):
    _n, _l, st, c = cv.connectedComponentsWithStats(np.uint8(im < level))
    x, y, w, h, a = st.T
    good = (
        (x > 0)
        & (y > 0)
        & (x + w < im.shape[1])
        & (y + h < im.shape[0])
        & (a >= 16)
        & (a > 0.5 * w * h)
        & (np.minimum(w, h) > 0.65 * np.maximum(w, h))
    )
    return np.column_stack([c[good], np.sqrt(a[good] / np.pi)])


def discover(images):
    best = (0,)
    for sign in [1, -1]:
        for level in range(20, 241, 10):
            obs = [
                interiors(im if sign == 1 else 255 - im, level) for im in images[:64]
            ]
            sizes = np.concatenate(obs)
            if not len(sizes):
                continue
            ids = np.repeat(np.arange(len(obs)), list(map(len, obs)))
            for radius in np.unique(
                np.rint(np.geomspace(3, min(images.shape[1:]) / 8, 18))
            ):
                keep = (sizes[:, 2] >= radius * 0.7) & (sizes[:, 2] < radius * 1.3)
                counts = np.bincount(ids[keep], minlength=len(obs))
                k = np.bincount(counts).argmax()
                if not 2 <= k <= 10:
                    continue
                agree = np.mean(counts == k)
                if agree <= best[0]:
                    continue
                complete = [
                    a[(a[:, 2] >= radius * 0.7) & (a[:, 2] < radius * 1.3), :2]
                    for a, n in zip(obs, counts)
                    if n == k
                ]
                if len(complete) < 3:
                    continue
                drift = np.median(
                    [cdist(a, b).min(1) for a, b in itertools.pairwise(complete)]
                )
                if drift > radius * 2:
                    best = (
                        float(agree),
                        sign,
                        level,
                        float(radius),
                        int(k),
                        float(drift),
                    )
    return best


def candidates(im, spec):
    _, sign, level, radius, _k, _ = spec
    a = interiors(im if sign == 1 else 255 - im, level)
    return a[(a[:, 2] >= radius * 0.7) & (a[:, 2] < radius * 1.3), :2]


@torch.random.fork_rng(devices=[])
def train_detector(images, spec, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    points = [candidates(im, spec) for im in images]
    z = np.concatenate(points)
    ids = np.repeat(np.arange(len(images)), list(map(len, points)))
    n, h, w = images.shape
    xx, yy = np.meshgrid(np.arange(-12, 13), np.arange(-12, 13))

    def sample(index, xy):
        x, y = np.rint(xy).astype(int).T
        return images[
            index[:, None, None],
            (y[:, None, None] + yy).clip(0, h - 1),
            (x[:, None, None] + xx).clip(0, w - 1),
        ]

    net = nn.Sequential(
        nn.Conv2d(1, 8, 5, 2),
        nn.SiLU(),
        nn.Conv2d(8, 16, 3, 2),
        nn.SiLU(),
        nn.Conv2d(16, 1, 5),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    complete = np.flatnonzero([len(a) == spec[4] for a in points])
    if not len(complete):
        return None
    hard = None
    for j in range(550):
        if j in (200, 350, 450):
            batch = rng.choice(complete, 64)
            peaks = scan(net, images[batch], spec[3])
            hard = np.vstack(
                [
                    np.column_stack([np.full(len(a), b), a[:, :2]])[
                        cdist(a[:, :2], points[b]).min(1) > spec[3]
                    ]
                    for a, b in zip(peaks, batch, strict=True)
                ]
            )
        idx = rng.integers(len(z), size=64)
        pos = sample(ids[idx], z[idx] + rng.uniform(-2, 2, (len(idx), 2)))
        neg = sample(rng.integers(n, size=256), rng.random((256, 2)) * [w, h])
        if hard is not None and len(hard):
            hneg = hard[rng.integers(len(hard), size=128)]
            neg[:128] = sample(hneg[:, 0].astype(int), hneg[:, 1:])
        patches = (
            torch.tensor(np.concatenate([pos, neg]), dtype=torch.float32) / 128 - 1
        )
        logits = net(torch.rot90(patches, j % 4, (1, 2))[:, None]).flatten()
        loss = (
            nn.functional.softplus(-logits[:64]).mean()
            + nn.functional.softplus(logits[64:]).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def scan(net, images, r):
    out = []
    for chunk in np.array_split(images, 1 + len(images) // 16):
        z = net(torch.tensor(chunk[:, None], dtype=torch.float32) / 128 - 1)[:, 0]
        best = nn.functional.max_pool2d(
            z[:, None], 2 * round(r / 2) + 1, 1, round(r / 2)
        )[:, 0]
        for a, b in zip(z.numpy(), best.numpy(), strict=True):
            y, x = np.where(a == b)
            ix = np.argsort(-a[y, x])[:12]
            result = np.tile([12.0, 12.0, -1e6], (12, 1))
            result[: len(ix)] = np.column_stack(
                [4 * x[ix] + 12, 4 * y[ix] + 12, a[y[ix], x[ix]]]
            )
            out.append(result)
    return np.stack(out)


def patches(images, points):
    x, y = points[:, :, :2].astype(int).transpose(2, 0, 1)
    yy, xx = np.mgrid[-12:13, -12:13]
    return (
        torch.tensor(
            images[
                np.arange(len(images))[:, None, None, None],
                y[:, :, None, None] + yy,
                x[:, :, None, None] + xx,
            ],
            dtype=torch.float32,
        )
        / 128
        - 1
    )


def slots_for(k, classes, expected=None):
    if expected is None:
        if k % classes:
            raise ValueError("Balanced type counts require a divisor of the inventory")
        expected = [k // classes] * classes
    counts = np.asarray(expected)
    if (
        counts.shape != (classes,)
        or counts.dtype.kind not in "iu"
        or counts.min() < 1
        or counts.sum() != k
    ):
        raise ValueError(
            "Expected one positive count per type summing to the inventory"
        )
    return np.repeat(np.arange(classes), counts)


@torch.random.fork_rng(devices=[])
def train_types(crops, k, classes, seed, expected=None, *, normalize=False):
    def transform(x):
        if not normalize:
            return x
        dims = (-1, -2)
        return (x - x.mean(dims, keepdim=True)) / x.std(dims, keepdim=True).clamp_min(
            0.01
        )

    crops = transform(crops)
    slots = slots_for(k, classes, expected)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 5, 2),
        nn.SiLU(),
        nn.Conv2d(8, 16, 3, 2),
        nn.SiLU(),
        nn.Conv2d(16, classes, 5),
        nn.Flatten(),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for j in range(500):
        x = crops[torch.randint(len(crops), (48,)), :k].reshape(-1, 1, 25, 25)
        z = net(torch.rot90(x, j % 4, (2, 3))).reshape(-1, k, classes)
        ranks = z.detach().numpy()[:, :, slots]
        ids = slots[np.stack([linear_sum_assignment(-a)[1] for a in ranks])]
        loss = nn.functional.cross_entropy(z.flatten(0, 1), torch.tensor(ids).flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(c):
        x = transform(c).reshape(-1, 1, 25, 25)
        return (
            torch.stack([net(torch.rot90(x, j, (2, 3))) for j in range(4)])
            .mean(0)
            .softmax(-1)
            .numpy()
            .reshape(len(c), -1, classes)
        )

    return pred


def penalty(probs, expected=None):
    k, classes = probs.shape
    slots = slots_for(k, classes, expected)
    log = np.log(probs.clip(1e-8))
    ids = slots[linear_sum_assignment(-log[:, slots])[1]]
    return float((log.max(1) - log[np.arange(k), ids]).sum())


def fit_types(crops, check, k, seed):
    """Select a repeatable inventory from unconstrained healthy predictions."""
    scores = {}
    best = None

    def trial(expected, key, normalize=False):
        nc = len(expected)
        model = train_types(crops, k, nc, seed, expected, normalize=normalize)
        p = model(check[:, :k])
        counts = np.eye(nc)[p.argmax(2)].sum(1)
        scores[key] = float(np.mean((counts == expected).all(1)))
        return scores[key], expected, model, p

    for nc in range(2, k + 1):
        if k % nc == 0:
            candidate = trial([k // nc] * nc, nc)
            if best is None or candidate[0] > best[0]:
                best = candidate
    if best is not None and best[0] >= 0.9:
        return scores, *best[1:], False
    # Try both label orders because neural initialization can favor either.
    # Brightness can dominate small appearance differences. If raw crops
    # fail validation, repeat the search with local contrast normalization.
    for normalize in (False, True):
        for left in sorted(range(1, k), key=lambda n: abs(k - 2 * n)):
            if left * 2 == k:
                continue
            expected = [left, k - left]
            key = f"{left}+{k - left}" + (" normalized" if normalize else "")
            score, _, model, p = trial(expected, key, normalize)
            if score >= 0.9:
                return scores, expected, model, p, normalize
    return None


def calibrate(images, val, spec, seed):
    k = spec[4]
    net = train_detector(images, spec, seed)
    if net is None:
        return None
    train = scan(net, images, spec[3])
    held = scan(net, val, spec[3])
    low = np.quantile(train[:, k - 1, 2], 0.05)
    high = np.quantile(train[:, k, 2], 0.95)
    if low <= high:
        return None
    limit = (low + high) / 2
    crops = patches(images, train)
    check = patches(val, held)
    fit = fit_types(crops, check, k, seed)
    if fit is None:
        return None
    scores, expected, model, p, normalize = fit
    checks = np.concatenate([p, model(crops[:, :k])])
    cutoff = 2 * max(penalty(row, expected) for row in checks)
    extra = max(held[:, k, 2].max(), train[:, k, 2].max())
    lo, hi = np.percentile(train[:, :k, :2].reshape(-1, 2), [0.5, 99.5], axis=0)
    # Estimate the usable surround from the range of normal center positions.
    pad = 2 * spec[3]
    extent = np.stack([lo - pad, hi + pad])
    summary = {
        "counts": scores,
        "classes": len(expected),
        "expected": expected,
        "normalize": normalize,
        "penalty": cutoff,
        "threshold": float(limit),
        "train_exact": int(((train[:, :, 2] > limit).sum(1) == k).sum()),
        "val_exact": int(((held[:, :, 2] > limit).sum(1) == k).sum()),
    }
    return net, model, summary, extent, extra, low


def masks(shape, points, prob, spec, calibration):
    _, _, info, extent, extra, low = calibration
    k = spec[4]
    expected = info.get("expected", [k // info["classes"]] * info["classes"])
    threshold = info["threshold"]
    n = int((points[:, 2] > threshold).sum())
    region = np.zeros(shape, "B")
    cv.rectangle(region, *np.int32(extent), 1, -1)
    circles = np.zeros((2, *shape), "B")
    if n > k:
        types = prob[:n].argmax(1)
        counts = np.bincount(types, minlength=info["classes"])
        for point, label in zip(points[:n], types, strict=True):
            for j in range(2):
                if not j or counts[label] > expected[label]:
                    cv.circle(
                        circles[j],
                        tuple(np.int32(point[:2])),
                        round(2 * spec[3]),
                        1,
                        -1,
                    )
        return (
            circles[0],
            circles[1],
            circles[1] if points[k, 2] > extra else np.zeros_like(region),
        )
    empty = np.zeros_like(region)
    if n < k:
        return region, region, empty
    if penalty(prob[:k], expected) > info["penalty"]:
        return empty, region, region if points[k - 1, 2] > low else empty
    return empty, empty, empty


def gray(path):
    return gray_image(read(path))


def gray_image(image):
    return cv.cvtColor(
        cv.resize(image, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA),
        cv.COLOR_BGR2GRAY,
    )


def collect(root, seed, cache=None, *, breaks=False):
    def load(g, limit=None):
        if cache is not None:
            return cache[g][:limit]
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return np.stack([gray(p) for p in sorted(folder.glob("*.png"))[:limit]])

    spec = discover(load("train", 64))
    record = {"proposal": spec, "images": {}}
    if spec[0] < 0.6:
        return record
    # Normalize the discovered interior radius to six pixels for the CNN.
    scale = 6 / spec[3]

    def resize(g):
        batch = load(g)
        if scale == 1:
            return batch
        return np.stack([cv.resize(im, None, fx=scale, fy=scale) for im in batch])

    spec = (*spec[:3], 6.0, *spec[4:])
    cal = calibrate(resize("train"), resize("val"), spec, seed)
    if cal is None:
        return record
    net, classifier, info, *_ = cal
    record["fit"] = info
    if breaks:
        from .mobile_break import learn, review

        model = learn(resize("train"), resize("val"), spec, cal, seed)
        record["breaks"] = {"limit": model[2], "changes": {}}

    for g in GROUPS:
        batch = resize(g)
        paths = sorted((root / "test" / g).glob("*.png"))
        shape = read(paths[0]).shape[:2]
        points = scan(net, batch, spec[3])
        probs = classifier(patches(batch, points))
        changes = (
            review(model, batch, points, spec, info["threshold"], shape)
            if breaks
            else {}
        )
        record[g] = np.bincount((points[:, :, 2] > info["threshold"]).sum(1)).tolist()
        for j, (path, a, p) in enumerate(zip(paths, points, probs, strict=True)):
            options = masks(batch.shape[1:], a, p, spec, cal)
            if not any(mask.any() for mask in options):
                continue
            restored = [
                cv.resize(mask, shape[::-1], interpolation=cv.INTER_NEAREST) > 0
                for mask in options
            ]
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            if j in changes:
                score, alternatives = changes[j]
                record["breaks"]["changes"][g + "/" + path.stem] = [
                    score,
                    [count(mask, truth)[1:] for mask in alternatives],
                ]
            record["images"][g + "/" + path.stem] = [
                int(truth.sum()),
                [count(mask, truth)[1:] for mask in restored],
            ]
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--breaks", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {p.name: collect(p, args.seed, breaks=args.breaks) for p in args.roots},
            allow_nan=False,
        )
    )
