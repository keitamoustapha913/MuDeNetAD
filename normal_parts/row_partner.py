"""Recognize local attachments and infer compatible row pairs from normal views."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from . import path_quantiles
from .logical_scan_check import count
from .paired_instances import rectangles
from .paired_links import GROUPS, features, measure, orientation, read, thumbnail
from .repeated_subparts import align, layout


def parts(image, views, params):
    pitch, offset, _, hi = params
    result = []
    for s, h, o, u, v in views:
        n = round((h - offset) / pitch)
        if n < 2 or n > 6:
            return None
        centers = (np.arange(n) - (n - 1) / 2) * pitch
        yy, xx = np.mgrid[-8:9, -4:16]
        points = (
            o
            + (xx[..., None] + hi - 32) * u
            + (yy[None, :, :, None] + centers[:, None, None, None]) * v
        )
        a = cv.remap(
            image, points.astype("f").reshape(-1, 20, 2), None, cv.INTER_LINEAR
        ).reshape(n, 17, 20, 3)
        result.append((centers, a))
    return (
        result if len(result) == 2 and len(result[0][0]) == len(result[1][0]) else None
    )


def targets(pts, obs):
    d = features(obs)[1]
    return [abs(c - y).argmin() for (c, a), y in zip(pts, d)]


def encode(a):
    return (
        np.stack([cv.resize(im, (5, 6), interpolation=cv.INTER_AREA) for im in a])
        .reshape(len(a), -1)
        .astype("f")
        / 128
        - 1
    )


@torch.random.fork_rng(devices=[])
def fit(examples, obs, seed):
    torch.manual_seed(seed)
    x, y = [], []
    for pts, o in zip(examples, obs):
        if not pts or not o or len(o[1]) != 1:
            continue
        for (c, a), i in zip(pts, targets(pts, o)):
            x.extend(encode(a))
            y.extend(np.arange(len(c)) == i)
    x = torch.tensor(np.stack(x))
    y = torch.tensor(np.array(y), dtype=torch.float32)
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.006)
    for _ in range(250):
        loss = nn.functional.binary_cross_entropy_with_logits(net(x)[:, 0], y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, ex):
    return [net(torch.tensor(encode(a))).detach().numpy()[:, 0] for c, a in ex]


def drift(pts, obs):
    ends, _, strip = obs
    y, x = np.where(strip)
    centers = ends[:, 1:].mean(1) + [p[0][i] for p, i in zip(pts, targets(pts, obs))]
    line = np.linspace(*centers, strip.shape[1])
    actual = np.array(
        [np.median(y[x == i]) - m if (x == i).any() else 0 for i, m in enumerate(line)]
    )
    return np.interp(np.linspace(0, 1, 17), np.linspace(0, 1, len(line)), actual)


def association(samples, observations):
    mapping = {}
    for pts, obs in zip(samples, observations, strict=True):
        if not pts or not obs or len(obs[1]) != 1:
            return None
        a, b = targets(pts, obs)
        n = len(pts[0][0])
        for side, i, j in [(0, a, b), (1, b, a)]:
            if mapping.setdefault((n, side, int(i)), int(j)) != j:
                return None
    return mapping


def conflict(scores, mapping):
    a, b = [int(x.argmax()) for x in scores]
    n = len(scores[0])
    u = mapping.get((n, 0, a))
    v = mapping.get((n, 1, b))
    if u is None or v is None or u == b:
        return None
    margin = min(float(np.diff(np.sort(x)[-2:])[0]) for x in scores)
    return margin, ((a, u), (v, b))


def corridor(ends, pts, paths, spread):
    x0, x1 = ends[:, 0]
    y, x = np.indices((160, 320))
    t = np.clip((x - x0) / (x1 - x0), 0, 1)
    lines = []
    for path in paths:
        a, b = ends[:, 1:].mean(1) + [p[0][j] for p, j in zip(pts, path, strict=True)]
        lines.append(a + (b - a) * t)
    radius = np.interp(t, np.linspace(0, 1, len(spread)), spread)
    return (
        (x >= x0)
        & (x <= x1)
        & (y >= np.minimum(*lines) - radius)
        & (y <= np.maximum(*lines) + radius)
    )


def opening(samples, observations, aligned, params):
    pitch, _, lo, hi = params
    groups = [[], []]
    for pts, obs, views in zip(samples, observations, aligned, strict=True):
        for (c, _), i, (s, *_) in zip(pts, targets(pts, obs), views, strict=True):
            for j, y in enumerate(c):
                patch = cv.getRectSubPix(
                    s, (63, 2 * round(pitch / 3) + 1), (31.0, 50.0 + float(y))
                )
                groups[int(i == j)].append(patch)
    delta = abs(np.mean(groups[1], 0) - np.mean(groups[0], 0)).mean(0)
    # Restrict the comparison to the support, excluding the path outside it.
    profile = delta[lo : hi - round(pitch / 2)]
    if not profile.size or profile.max() <= 0:
        return None
    ids = np.flatnonzero(profile >= profile.max() * 0.5) + lo
    return [int(ids.min()) - 32, int(ids.max()) - 32]


def ports(views, pts, paths, interval, pitch):
    mask = np.zeros((160, 320), "B")
    for j, (_, _, o, u, v) in enumerate(views):
        for path in paths:
            center = pts[j][0][path[j]]
            corners = [
                o + x * u + (center + y) * v
                for x in interval
                for y in (-pitch / 6, pitch / 6)
            ]
            cv.fillConvexPoly(mask, cv.convexHull(np.rint(corners).astype("i")), 1)
    return mask > 0


def separate(obs, pts, paths, spread):
    ends, _, strip = obs
    mask = corridor(ends, pts, [paths[0]] * 2, spread) | corridor(
        ends, pts, [paths[1]] * 2, spread
    )
    start = round(ends[0, 0]) + 6
    mask[:, start : start + strip.shape[1]] |= strip
    return mask


def collect(root):
    paths = sorted(root.glob("train/good/*.png"))
    found = orientation(np.stack([thumbnail(read(p)) for p in paths]))
    if found is None:
        return None
    turn, rate = found

    def load(path):
        image = read(path)
        im = cv.resize(np.rot90(image, turn), (320, 160), interpolation=cv.INTER_AREA)
        return im, measure(im, np.rot90(thumbnail(image), turn)), image.shape[:2]

    train = [load(p) for p in paths]
    return evaluate(root, turn, rate, train, load)


def fit_normal(
    turn,
    rate,
    train,
    load,
    held,
    *,
    association_fn=association,
    runner_up=None,
    tail=0.01,
    seeds=(42, 7),
):
    cut = float(np.percentile(np.stack([im.max(2) for im, _, _ in train]), 40))

    def views(im):
        boxes = rectangles(im, cut)
        return [align(im, b, j) for j, b in enumerate(boxes)] if len(boxes) == 2 else []

    aligned = [views(im) for im, _, _ in train]
    params = layout([v for vs in aligned for v in vs]) if all(aligned) else None
    if params is None:
        return None
    samples = [
        parts(im, v, params) for (im, _, _), v in zip(train, aligned, strict=True)
    ]
    observations = [o for _, o, _ in train]
    mapping = association_fn(samples, observations)
    if not mapping:
        return None
    deviations = np.stack(
        [drift(p, o) for p, o in zip(samples, observations, strict=True)]
    )
    spread = np.percentile(abs(deviations), 99, axis=0)

    interval = opening(samples, observations, aligned, params)
    thickness = float(np.median([o[2].sum(0).mean() for o in observations]))

    def example(path):
        im, o, shape = load(path)
        if not o or len(o[1]) != 1:
            return None
        vs = views(im)
        pts = parts(im, vs, params)
        return (pts, o, shape, vs) if pts else None

    valid = [e[0] for p in held if (e := example(p))]
    nets = {str(s): fit(samples, observations, s) for s in seeds}
    sizes = np.array([len(p[0][0]) for p in samples])
    indices = np.array(
        [targets(p, o)[0] for p, o in zip(samples, observations, strict=True)]
    )
    grouped = {
        n: np.percentile(abs(deviations[sizes == n]), 99, axis=0)
        for n in np.unique(sizes)
    }
    regressors = {
        s: path_quantiles.fit(sizes, indices, deviations, int(s), tail=tail)
        for s in nets
    }
    records = {
        "rate": rate,
        "interval": interval,
        "thickness": thickness,
        "spread": spread.tolist(),
        "pitch": params[0],
        "pairs": len(mapping) // 2,
    }
    for seed, net in nets.items():
        limit = max(
            [0.0]
            + [
                r[0]
                for p in samples + valid
                if (r := conflict(predict(net, p), mapping))
            ]
        )
        records[seed] = {
            "limit": limit,
            "images": {},
            "outlines": {},
            "conditional": {},
        }
        if runner_up is not None:
            records[seed]["second_limit"] = max(
                runner_up(predict(net, p)) for p in samples + valid
            )
            records[seed]["second"] = {}
    return (
        example,
        nets,
        mapping,
        interval,
        params,
        spread,
        thickness,
        grouped,
        regressors,
        records,
    )


def evaluate(
    root,
    turn,
    rate,
    train,
    load,
    *,
    association_fn=association,
    runner_up=None,
    tail=0.01,
):
    fitted = fit_normal(
        turn,
        rate,
        train,
        load,
        sorted(root.glob("validation/good/*.png")),
        association_fn=association_fn,
        runner_up=runner_up,
        tail=tail,
    )
    if fitted is None:
        return None
    (
        example,
        nets,
        mapping,
        interval,
        params,
        spread,
        thickness,
        grouped,
        regressors,
        records,
    ) = fitted
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            e = example(path)
            if e is None:
                continue
            pts, o, shape, vs = e
            for seed, net in nets.items():
                scores = predict(net, pts)
                r = conflict(scores, mapping)
                if not r or r[0] <= records[seed]["limit"]:
                    continue
                if runner_up is not None:
                    records[seed]["second"][group + "/" + path.stem] = runner_up(scores)
                masks = []
                extra = (
                    ports(vs, pts, r[1], interval, params[0])
                    if interval
                    else np.zeros((160, 320), bool)
                )
                curved = corridor(o[0], pts, r[1], spread)
                n = len(pts[0][0])
                bounds = [
                    path_quantiles.limits(regressors[seed], n, i)
                    + np.array([[-thickness / 2], [thickness / 2]])
                    for i, _ in r[1]
                ]
                for m in (
                    corridor(o[0], pts, r[1], np.full_like(spread, spread.min())),
                    curved,
                    curved | extra,
                    separate(o, pts, r[1], spread + thickness / 2) | extra,
                    separate(o, pts, r[1], grouped[n] + thickness / 2) | extra,
                    path_quantiles.outline(o, pts, r[1], bounds) | extra,
                ):
                    masks.append(
                        cv.resize(
                            np.uint8(np.rot90(m, -turn)),
                            shape[::-1],
                            interpolation=cv.INTER_NEAREST,
                        )
                        > 0
                    )
                truth = (
                    np.zeros(shape, bool)
                    if group == "good"
                    else load_mask(root, group, path, shape)
                )
                records[seed]["outlines"][group + "/" + path.stem] = [
                    count(m, truth)[1:] for m in masks[2:4]
                ]
                records[seed]["conditional"][group + "/" + path.stem] = [
                    n,
                    *[count(m, truth)[1:] for m in masks[4:]],
                ]
                records[seed]["images"][group + "/" + path.stem] = [
                    r[0],
                    int(truth.sum()),
                    [count(m, truth)[1:] for m in masks[:2]],
                ]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
