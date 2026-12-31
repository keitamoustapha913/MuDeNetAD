"""Learn pose and length classes from stable normal outlines."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from .data import read
from .length_alignment import bank_for, crop
from .length_completion import groups
from .length_continuity import prepare
from .logical_scan_check import count
from .role_vacancy_check import GROUPS


def envelope(rows, sizes):
    points = np.array(
        [np.median(r[ids, 2:4], axis=0) for r in rows for _, ids in groups(r, sizes)]
    )
    (x, y), (u, v) = (
        np.quantile(points, [0.01, 0.99], axis=0)
        + np.array([[-0.4], [0.4]]) * sizes.min()
    )
    return np.array([[x, y], [u, y], [u, v], [x, v]])


def templates_for(ref, sizes, div=4):
    # Invert the normal crop grid at the coarse search resolution.
    res = []
    for k, r in enumerate(ref):
        size = sizes[k]
        rows, cols = np.mgrid[0:17, 0:60]
        y = (rows / 16 - 0.5) * 0.6 * sizes.min() / div
        x = (cols * 1.75 / 59 - 0.1) * sizes.min() / div - size / 2 / div
        h, w = round(0.55 * sizes.min() / div), round(size / div) + 4
        xy = np.float32(
            [[x[0, 0], y[0, 0]], [x[0, -1], y[0, -1]], [x[-1, 0], y[-1, 0]]]
        )
        mat = cv.getAffineTransform(
            np.float32([[0, 0], [59, 0], [0, 16]]), xy + np.float32([w / 2, h / 2])
        )
        t = cv.warpAffine(r, mat, (w, h), borderValue=50)
        res.append(t)
    return res


def search(im, sizes, templates, region, step=5, div=4, top=4):
    g = cv.resize(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY),
        None,
        fx=1 / div,
        fy=1 / div,
        interpolation=cv.INTER_AREA,
    ).astype("f")
    n = round(np.linalg.norm(g.shape))
    c = np.array(g.shape[::-1]) / 2
    hits = []
    # Rotate the photo so both normal templates can stay horizontal.
    for deg in range(0, 360, step):
        a = cv.getRotationMatrix2D(tuple(c), deg, 1)
        a[:, 2] += n / 2 - c
        rot = cv.warpAffine(g, a, (n, n), borderMode=cv.BORDER_CONSTANT, borderValue=50)
        for k, t in enumerate(templates):
            h, w = t.shape
            m = cv.matchTemplate(rot, t, cv.TM_CCOEFF) / (
                max(float(np.var(t)) * t.size, 1e-6)
            )
            bounds = (region / div) @ a[:, :2].T + a[:, 2] - np.array([w / 2, h / 2])
            mask = cv.fillConvexPoly(
                np.zeros(m.shape, "B"), bounds.round().astype("i"), 1
            )
            m *= mask
            for _ in range(top):
                _, score, _, (x, y) = cv.minMaxLoc(m)
                if score < 0.35:
                    break
                point = (np.array([x + w / 2, y + h / 2]) - a[:, 2]) @ a[:, :2]
                hits.append([score, k, *((point + 0.5) * div - 0.5), np.deg2rad(deg)])
                cv.circle(m, (x, y), round(sizes.min() / div * 0.3), -1, -1)
    return np.array(sorted(hits, reverse=True)).reshape(-1, 5)


def observe(im, sizes, templates, region):
    hits = search(im, sizes, templates, region)[:180]
    axis = np.stack([np.cos(hits[:, 4]), np.sin(hits[:, 4])], 1)
    origin = hits[:, 2:4] - axis * sizes[hits[:, 1].astype(int), None] / 2
    patch = (
        crop(cv.cvtColor(im, cv.COLOR_BGR2GRAY), origin, axis, sizes.min())
        if len(hits)
        else np.empty((0, 17, 60), "B")
    )
    return origin, axis, patch


def examples(rows, views, sizes, *, inventory=None):
    if inventory is None:
        inventory = tuple(range(len(sizes)))
    xs = []
    ys = []
    for r, (o, a, p) in zip(rows, views, strict=True):
        items = groups(r, sizes)
        if tuple(sorted(k for k, ids in items)) != inventory:
            continue
        dist = [[] for _ in sizes]
        for k, ids in items:
            part = r[ids]
            center = part[:, 2:4]
            vec = (
                np.stack([np.cos(part[:, 4]), np.sin(part[:, 4])], 1) * part[:, :1] / 2
            )
            obs = a * sizes[k] / 2
            delta = np.linalg.norm(o[:, None] + obs[:, None] - center, axis=2)
            end = np.minimum(
                np.linalg.norm(obs[:, None] + vec, axis=2),
                np.linalg.norm(obs[:, None] - vec, axis=2),
            )
            dist[k].append((delta + end).min(1))
        # Multiple objects of one length share one target class.
        d = np.stack([np.minimum.reduce(group) for group in dist], 1)
        # Class zero denotes background. Ignore ambiguous matches.
        y = np.where(d.min(1) < 0.115 * sizes.min(), d.argmin(1) + 1, 0)
        ok = (y > 0) | (d.min(1) > 0.2 * sizes.min())
        xs.extend(p[ok])
        ys.extend(y[ok])
    if not xs or len(set(ys)) < len(sizes) + 1:
        return None
    patches = torch.tensor(np.stack(xs), dtype=torch.float32)
    return patches[:, None] / 128 - 1, torch.tensor(ys)


@torch.random.fork_rng(devices=[])
def fit(x, y, seed):
    classes = int(y.max()) + 1
    torch.manual_seed(seed)

    net = nn.Sequential(
        nn.Conv2d(1, 8, 3, 2, 1),
        nn.SiLU(),
        nn.Conv2d(8, 16, 3, 2, 1),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(16 * 5 * 15, classes),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    pools = [torch.where(y == k)[0] for k in range(classes)]
    batch = [64] + [max(1, round(64 / (classes - 1)))] * (classes - 1)
    for _ in range(300):
        ix = torch.cat(
            [v[torch.randint(len(v), (n,))] for v, n in zip(pools, batch, strict=True)]
        )
        loss = nn.functional.cross_entropy(
            net(x[ix] + torch.randn_like(x[ix]) * 0.06), y[ix]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def distance(q, r, sizes):
    # Two distinct centers can still describe the same physical part.
    k, _, o, a, _ = q
    l, _, c, b, _ = r
    pts = o + a * np.linspace(0.05, 0.95, 21)[:, None] * sizes[k]
    oth = c + b * np.linspace(0.05, 0.95, 21)[:, None] * sizes[l]
    return np.linalg.norm(pts[:, None] - oth, axis=2).min()


@torch.no_grad()
def detect(v, net, sizes, span, *, centers=False, limit=3):
    o, a, p = v
    if not len(p):
        return []
    scores = net(torch.tensor(p, dtype=torch.float32)[:, None] / 128 - 1).numpy()
    kinds = scores[:, 1:].argmax(1)
    strength = scores[:, 1:].max(1) - scores[:, 0]
    keep = []
    for j in np.argsort(-strength)[: max(40, limit)]:
        q = (int(kinds[j]), float(strength[j]), o[j], a[j], p[j])

        def separate(r, q=q):
            if centers:
                return (
                    np.linalg.norm(
                        q[2] + q[3] * sizes[q[0]] / 2 - r[2] - r[3] * sizes[r[0]] / 2
                    )
                    > 0.38 * sizes.min()
                )
            return distance(q, r, sizes) > span

        if all(separate(r) for r in keep):
            keep.append(q)
            if len(keep) >= limit:
                break
    return keep


def refine(im, q, sizes, reference):
    k, _, o, a, _ = q
    center = o + a * sizes[k] / 2
    poses = []
    for l, size in enumerate(sizes):
        t, u, v = np.mgrid[-3:4, -3:4, -9:10].reshape(3, -1)
        theta = np.arctan2(a[1], a[0]) + t * np.pi / 72
        ax = np.stack([np.cos(theta), np.sin(theta)], 1)
        ax = np.vstack([ax, -ax])
        orig = (
            center
            + ax * (np.tile(v, 2)[:, None] * 4 - size / 2)
            + ax[:, ::-1] * [1, -1] * np.tile(u, 2)[:, None] * 3
        )
        patches = crop(im, orig, ax, sizes.min())
        # compare bounded brightness difference with emphasis on object support
        ref = reference[l]
        sel = ref > 118
        weight = (sel * 2 + 1).astype("f")
        loss = np.minimum(abs(patches - ref), 100)
        score = 1 - np.einsum("ijk,jk->i", loss, weight) / weight.sum() / 100
        j = score.argmax()
        poses.append((l, score[j], orig[j], ax[j], patches[j]))
    return poses


def texture(im, q, sizes):
    k, _, o, a, _ = q
    u = np.arange(0, round(sizes[k]))
    v = np.arange(-10, 11)
    xy = o + u[:, None, None] * a + v[:, None] * a[::-1] * [1, -1]
    patch = cv.remap(im, xy.astype("f"), None, cv.INTER_LINEAR).astype("f")
    if len(u) < 16:
        return 0.0
    p = patch[round(len(u) * 0.32) : round(len(u) * 0.85)]
    d = np.abs(np.fft.rfft(p * np.hanning(len(p))[:, None], axis=0)) / len(p)
    return d[int(len(p) * 0.17) :].mean(1).max()


def outline(items, shape, sizes, reference, threshold=90, dilate=2):
    mask = np.zeros(shape, "B")

    for k, _, o, a, _ in items:
        xy = np.float32(
            [
                o - 0.1 * sizes[0] * a - 0.30 * sizes[0] * a[::-1] * [1, -1],
                o + 1.65 * sizes[0] * a - 0.30 * sizes[0] * a[::-1] * [1, -1],
                o - 0.1 * sizes[0] * a + 0.30 * sizes[0] * a[::-1] * [1, -1],
            ]
        )
        mat = cv.getAffineTransform(np.float32([[0, 0], [59, 0], [0, 16]]), xy)
        mask |= (cv.warpAffine(reference[k], mat, shape[::-1]) > threshold).astype("B")
    return cv.dilate(mask, np.ones((dilate * 2 + 1,) * 2, "B")) > 0


def continuity(p, sizes):
    stop = round((0.1 + sizes.max() / sizes.min()) * 59 / 1.75)
    return float(min(np.convolve(p[7:10, 4:stop].max(0), np.ones(3) / 3, "valid")))


def duplicate(parts, labels, shape, sizes, reference):
    if sorted(set(labels)) != [0, 1]:
        return None
    selected = [
        pair[k] for pair, k in zip(parts, labels, strict=True) if labels.count(k) > 1
    ]
    return outline(selected, shape, sizes, reference)


def collect(root):
    data = prepare(root)
    if data is None:
        return None
    images, rows, sizes, _, reference, span = data
    if min(sizes) < 16 or max(sizes) > 1.55 * min(sizes):
        return None
    bank = bank_for(images, rows, sizes, (0, 1))
    middle = float(
        np.mean([np.median([continuity(p, sizes) for p in b]) for b in bank])
    )
    templates = templates_for(reference, sizes)
    region = envelope(rows, sizes)

    def view(im):
        return observe(im, sizes, templates, region)

    views = [view(im) for im in images]
    training = examples(rows, views, sizes)
    if training is None:
        return None
    models = {str(seed): fit(*training, seed) for seed in (42, 7)}
    records = {}
    validation = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    calibration = views + [view(im) for im in validation]
    for seed, net in models.items():
        values = []
        limits = [0.0, 0.0]
        for im, v in zip(images + validation, calibration, strict=True):
            for j in range(2):
                found = detect(v, net, sizes, span, centers=j == 0)
                if len(found) == 3:
                    limits[j] = max(limits[j], found[-1][1])
                if j and len(found) >= 2:
                    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
                    values.extend(float(texture(gray, q, sizes)) for q in found[:2])
        if not values:
            return None
        records[seed] = {
            "limits": limits,
            "texture": float(np.quantile(values, 0.01)),
            "images": {},
        }
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            v = view(im)
            truth = None
            for seed, net in models.items():
                record = records[seed]
                results = [None] * 4
                for j in range(2):
                    found = detect(v, net, sizes, span, centers=j == 0)
                    if len(found) != 3 or found[-1][1] <= record["limits"][j]:
                        continue
                    labels = [q[0] for q in found]
                    parts = [refine(gray, q, sizes, reference) for q in found]
                    raw = duplicate(parts, labels, gray.shape, sizes, reference)
                    if truth is None:
                        truth = (
                            np.zeros_like(gray, bool)
                            if group == "good"
                            else load_mask(root, group, path, gray.shape)
                        )
                    if raw is not None:
                        results[j] = count(raw, truth)
                    if (
                        j
                        and min(texture(gray, q, sizes) for q in found)
                        >= record["texture"]
                    ):
                        results[2] = results[1]
                        # Convert the difference in template fit to intensity
                        # units before combining it with longitudinal support.
                        confirmed = [
                            int(
                                continuity(b[-1], sizes) - middle + 255 * (b[1] - a[1])
                                > 0
                            )
                            for a, b in parts
                        ]
                        final = duplicate(
                            parts, confirmed, gray.shape, sizes, reference
                        )
                        if final is not None:
                            results[3] = count(final, truth)
                if any(results):
                    record["images"][group + "/" + path.stem] = results
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
