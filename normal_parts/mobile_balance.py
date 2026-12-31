"""Verify moving parts by radial evidence and learn recurring type counts."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .angular_damage import gradient, locate
from .logical_scan_check import count
from .mobile_counts import GROUPS, candidates, discover, gray, read
from .mobile_spectrum import margins
from .mobile_surround import accessible


def polar(im, pts):
    ang = np.arange(96) * np.pi / 48
    grid = 2 * pts[:, None, None, :2] + np.arange(27)[:, None, None] * np.stack(
        [np.cos(ang), np.sin(ang)], 1
    )
    return cv.remap(
        im, grid.reshape(-1, 96, 2).astype("f"), None, cv.INTER_LINEAR
    ).reshape(len(pts), 27, 96)


@torch.random.fork_rng(devices=[])
def fit_presence(data, k, seed):
    torch.manual_seed(seed)
    x = torch.tensor(data.transpose(0, 1, 3, 2) / 128 - 1)
    nn = torch.nn
    net = nn.Sequential(
        nn.Linear(x.shape[-1], 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.008)
    for _ in range(160):
        rows = x[torch.randint(len(x), (24,))]
        score = net(rows).squeeze(-1)
        loss = (
            nn.functional.softplus(-score[:, :k]).mean()
            + nn.functional.softplus(score[:, k:]).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def presence(net, x):
    with torch.no_grad():
        return (
            net(torch.tensor(x.transpose(0, 1, 3, 2) / 128 - 1))
            .sigmoid()
            .mean(2)
            .squeeze(-1)
            .numpy()
        )


def features(x):
    return (
        np.concatenate(
            [
                x.mean(-1),
                x.std(-1),
                np.quantile(x, [0.1, 0.9], axis=-1)
                .transpose(1, 2, 0, 3)
                .reshape(*x.shape[:2], -1),
            ],
            -1,
        ).astype("f")
        / 128
        - 1
    )


@torch.random.fork_rng(devices=[])
def fit_identity(x, seed, *, balanced=True):
    torch.manual_seed(seed)
    x = torch.tensor(x)
    net = torch.nn.Sequential(
        torch.nn.Linear(x.shape[-1], 32),
        torch.nn.SiLU(),
        torch.nn.Linear(32, 1),
        torch.nn.Tanh(),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(400):
        z = net(x).squeeze(-1)
        # A stable sum allows any recurring mix. Reward distinct part scores
        # so the constant solution cannot win by having zero variance.
        total = z.sum(1)
        error = total.square().mean() if balanced else total.var(unbiased=False)
        loss = error - z.var()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def power(x):
    return (abs(np.fft.rfft(x[:, :, 13:22], axis=-1)).mean(2) / 96)[:, :, 8:26].max(2)


def band(profile):
    baseline = (profile[0] + profile[-1]) / 2
    active = np.flatnonzero(profile > baseline + 0.25 * (profile.max() - baseline))
    if not len(active):
        return None
    return [int(active.min()), int(active.max()) + 1]


def ring(shape, center, bounds):
    y, x = np.ogrid[: shape[0], : shape[1]]
    dist = (x - center[0]) ** 2 + (y - center[1]) ** 2
    return (dist >= bounds[0] ** 2) & (dist <= bounds[1] ** 2)


@torch.no_grad()
def identity(net, code):
    return net(torch.tensor(code)).squeeze(-1).numpy()


def learn_mix(train, val, seed):
    k = train.shape[1]
    best = None
    # Retain the equal-count hypothesis on ties for reproducibility.
    for balanced in [True, False] if k % 2 == 0 else [False]:
        net = fit_identity(train, seed, balanced=balanced)
        freq = np.bincount((identity(net, train) > 0).sum(1), minlength=k + 1)
        positive = k // 2 if balanced else int(freq.argmax())
        if not 0 < positive < k or freq[positive] <= len(train) / 2:
            continue
        labels = identity(net, val)
        agreement = float(((labels > 0).sum(1) == positive).mean())
        if agreement >= 0.95 and (best is None or agreement > best[0]):
            best = agreement, net, [k - positive, positive], labels
    return best


def fit(train, val, k, seed):
    if len(train) < 2:
        return None
    code = features(train)[:, :k]
    mix = learn_mix(code, features(val)[:, :k], seed)
    if mix is None:
        return None
    agreement, t, expected, labels = mix
    p = fit_presence(train, k, seed)
    q = presence(p, val)
    types = identity(t, code) > 0
    bands = [band(train[:, :k][types == v].mean((0, 2))) for v in (False, True)]
    if None in bands:
        return None
    limit = max(
        float(power(x)[presence(p, x) > 0.5].max(initial=0)) for x in (train, val)
    )
    return (
        p,
        t,
        {
            "agreement": agreement,
            "expected": expected,
            "bands": bands,
            "power": limit * 1.25,
            "confidence": float(np.quantile(abs(labels).min(1), 0.1)),
            "normal": float(np.median(q[:, :k].min(1))),
        },
    )


def inspect(im, pts, x, prob, labels, energy, k, limits, margin):
    active = prob > 0.5
    types = labels > 0
    found = np.bincount(types[active].astype(int), minlength=2)
    empty = np.zeros_like(im, bool)
    unusual = np.where(active, energy, 0)
    if unusual.max() > limits["power"]:
        j = unusual.argmax()
        bounds = band(x[j].mean(1))
        if bounds:
            return "texture", ring(im.shape, 2 * pts[j, :2], bounds)
    delta = found - limits.get("expected", [k // 2, k // 2])
    if active.sum() == k + 1 and delta.min() == 0:
        mask = empty.copy()
        for j in np.flatnonzero(active & (types == delta.argmax())):
            mask |= ring(im.shape, 2 * pts[j, :2], limits["bands"][int(types[j])])
        return "extra", mask
    if active.sum() == k:
        if delta.min() < 0 and abs(labels[active]).min() > limits["confidence"]:
            return "conflict", accessible(im, margin)
        if not delta.any() and prob[active].min() > limits["normal"]:
            return "normal", empty
    return "uncertain", empty


def radial_samples(root, *, with_centers=False):
    paths = sorted(root.glob("train/good/*.png"))
    held = sorted(root.glob("validation/good/*.png"))

    def full(p):
        return cv.cvtColor(read(p), cv.COLOR_BGR2GRAY)

    return radial_views(paths, held, gray, full, with_centers=with_centers)


def radial_views(paths, held, gray, full, *, with_centers=False):
    spec = discover(np.stack([gray(p) for p in paths[:64]]))
    if spec[0] < 0.6 or spec[1] != 1:
        return None
    k = spec[4]
    small = np.stack([gray(p) for p in paths])

    raw = [full(p) for p in paths]
    margin = margins(small, raw, spec)
    if margin is None:
        return None
    scale = 6 / spec[3]

    def norm(im):
        return cv.resize(im, None, fx=scale, fy=scale) if scale != 1 else im

    crops = np.stack(
        [
            cv.getRectSubPix(norm(im), (29, 29), tuple(map(float, xy * scale)))
            for im in small
            for xy in candidates(im, spec)
        ]
    )
    refs = crops.mean(0).astype("f"), np.mean([gradient(im) for im in crops], 0)

    def sample(images, fulls):
        pts = np.stack([locate(norm(im), refs, k + 2) for im in images])
        data = np.stack(
            [polar(norm(im), p) for im, p in zip(fulls, pts, strict=True)]
        ).astype("f")
        return pts, data

    train = sample(small, raw)
    val = sample(map(gray, held), map(full, held))
    if not with_centers:
        train, val = train[1], val[1]
    return k, scale, margin, norm, full, sample, train, val


def collect(root):
    sampled = radial_samples(root)
    if sampled is None:
        return None
    k, scale, margin, norm, full, sample, train, val = sampled
    fits = {s: fit(train, val, k, s) for s in (42, 7)}
    if any(v is None for v in fits.values()):
        return None
    records = {s: {"limits": v[2], "images": {}} for s, v in fits.items()}
    for g in GROUPS:
        files = sorted((root / "test" / g).glob("*.png"))
        ims = [full(f) for f in files]
        pts, data = sample(map(gray, files), ims)
        energy = power(data)
        code = features(data)
        for s, (p, t, limits) in fits.items():
            scores = presence(p, data)
            ids = identity(t, code)
            for i, path in enumerate(files):
                im = ims[i]
                # Score in normalized coordinates, retain the native enclosure.
                mode, mask = inspect(
                    norm(im),
                    pts[i],
                    data[i],
                    scores[i],
                    ids[i],
                    energy[i],
                    k,
                    limits,
                    margin * scale,
                )
                if mode == "uncertain":
                    continue
                if scale != 1:
                    mask = (
                        cv.resize(
                            mask.astype("B"),
                            im.shape[::-1],
                            interpolation=cv.INTER_NEAREST,
                        )
                        > 0
                    )
                truth = (
                    np.zeros_like(im, bool)
                    if g == "good"
                    else load_mask(root, g, path, im.shape)
                )
                records[s]["images"][g + "/" + path.stem] = [mode, *count(mask, truth)]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
