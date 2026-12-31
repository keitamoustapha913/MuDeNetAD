"""Recheck compact inventory using recentered identities and surviving fragments."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn

from localization_metrics import load_mask

from . import mobile_counts as mobile
from .data import read
from .logical_scan_check import count
from .mobile_break import crops
from .role_vacancy_check import GROUPS


def directions(im, limit):
    dx = cv.Sobel(im, cv.CV_32F, 1, 0)
    dy = cv.Sobel(im, cv.CV_32F, 0, 1)
    mag = cv.magnitude(dx, dy).clip(limit)
    return np.stack([dx / mag, dy / mag], 2)


def alignment_score(im, t):
    return cv.matchTemplate(directions(im, 60), directions(t, 1), cv.TM_CCORR) / np.sum(
        directions(t, 1) ** 2
    )


def search(im, t, known, n=12):
    a = alignment_score(im, t)
    b = cv.matchTemplate(im.astype("f"), t, cv.TM_CCOEFF_NORMED)
    out = []
    for score in [a, b]:
        for x, y in known:
            cv.circle(score, (int(x) - 12, int(y) - 12), 14, -2, -1)
        for _ in range(n):
            _, v, _, (x, y) = cv.minMaxLoc(score)
            out.append([x + 12, y + 12, v])
            cv.circle(score, (x, y), 12, -2, -1)
    return np.array(out)


@torch.random.fork_rng(devices=[])
def fit_fragments(images, peaks, negatives, k, seed):
    torch.manual_seed(seed)
    pos = crops(images, peaks[:, :k]).flatten(0, 1)
    neg = crops(images, negatives).flatten(0, 1)
    bg = neg[neg.std((1, 2)) < neg.std((1, 2)).median()]
    axis = torch.arange(-16, 17)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    rad = (x * x + y * y).sqrt()
    net = nn.Sequential(
        nn.Flatten(),
        nn.Linear(625, 96),
        nn.SiLU(),
        nn.Linear(96, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for j in range(500):
        a = pos[torch.randint(len(pos), (128,))]
        b = bg[torch.randint(len(bg), (128,))]
        angle = torch.rand(128, 1, 1) * 2 * torch.pi
        cut = x * angle.cos() + y * angle.sin() > torch.rand(128, 1, 1) * 17 - 2
        a = torch.where(cut, b, a)
        a = torch.where(
            rad < torch.rand(128, 1, 1) * 8, torch.rand(128, 1, 1) * 1.5 - 0.8, a
        )
        a = b + (a - b) * (0.4 + torch.rand(128, 1, 1) * 0.8)
        v = torch.cat([a, neg[torch.randint(len(neg), (256,))]])[:, 4:-4, 4:-4]
        u = net(torch.rot90(v, j % 4, (1, 2))).flatten()
        loss = (
            nn.functional.softplus(-u[:128]).mean()
            + nn.functional.softplus(u[128:]).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def pred(images, peaks):
        u = crops(images, peaks).flatten(0, 1)[:, 4:-4, 4:-4]
        return (
            torch.stack([net(torch.rot90(u, j, (1, 2))) for j in range(4)])
            .mean(0)
            .reshape(len(images), -1)
            .numpy()
        )

    return pred


def align_peaks(images, p, t, k):
    out = p[:, :k].copy()
    for im, q in zip(images, out):
        for row in q:
            x, y = map(int, row[:2])
            x0, y0 = max(x - 15, 0), max(y - 15, 0)
            a = alignment_score(im[y0 : y + 16, x0 : x + 16], t)
            _, v, _, (u, w) = cv.minMaxLoc(a)
            row[:] = [u + x0 + 12, w + y0 + 12, v]
    return out


def fragment_scores(net, images, props, extent):
    scores = net(images, props)
    q = props[:, :, :2]
    allowed = ((q >= extent[0]) & (q <= extent[1])).all(2)
    scores[~allowed] = -1e6
    ix = scores.argmax(1)
    return scores.max(1), q[np.arange(len(ix)), ix]


def learn(
    train, val, points, held, k, classes, extent, seed, expected=None, normalize=False
):
    patches = mobile.patches(train, points[:, :k]).flatten(0, 1).numpy()
    mean = patches.mean(0)
    kernel = np.mean([np.rot90(mean, j) for j in range(4)], 0)

    def proposals(images, peaks, n):
        return np.stack(
            [search(im, kernel, p[:n, :2]) for im, p in zip(images, peaks, strict=True)]
        )

    negatives = proposals(train, points, k)
    net = fit_fragments(train, points, negatives, k, seed)
    limit = max(
        0.0, float(fragment_scores(net, val, proposals(val, held, k), extent)[0].max())
    )

    def align(images, peaks):
        aligned = align_peaks(images, peaks, kernel, k)
        return aligned, mobile.patches(images, aligned)

    a = align(train, points)[1]
    b = align(val, held)[1]
    classifier = mobile.train_types(a, k, classes, seed, expected, normalize=normalize)
    penalty = 2 * max(
        mobile.penalty(row, expected)
        for row in np.concatenate([classifier(a), classifier(b)])
    )
    yy, xx = np.mgrid[-12:13, -12:13]
    core = xx**2 + yy**2 <= 9**2
    refs = a.flatten(0, 1).numpy()

    def nearest(x):
        d = cdist(x.numpy()[:, core], refs[:, core])
        return d.min(1), refs[d.argmin(1)]

    maximum = float(nearest(b.flatten(0, 1))[0].max())

    def evaluate(images, peaks):
        props = proposals(images, peaks, k - 1)
        scores, xy = fragment_scores(net, images, props, extent)
        aligned, patches = align(images, peaks)
        penalties = [mobile.penalty(row, expected) for row in classifier(patches)]
        for i, im in enumerate(images):
            centers = np.vstack([aligned[i, :, :2], xy[i]])
            x = mobile.patches(im[None], centers[None])[0]
            dist, ref = nearest(x)
            yield (
                (float(scores[i]), float(penalties[i]), float(dist[:k].max())),
                centers,
                np.abs(x.numpy() - ref),
                int(dist[:k].argmax()),
            )

    return [limit, float(penalty), maximum], evaluate


def masks(shape, original, center, diff):
    y, x = np.mgrid[-12:13, -12:13]
    circle = x**2 + y**2 <= 12**2
    cx, cy = map(int, center)
    for local in (circle, circle & (diff > 0.35)):
        m = np.zeros(shape, "B")
        m[cy - 12 : cy + 13, cx - 12 : cx + 13] = local
        yield cv.resize(m, original[::-1], interpolation=cv.INTER_NEAREST) > 0


def collect(root, seed, cache=None, known=None):
    def load(g, limit=None):
        if cache is not None:
            return cache[g][:limit]
        folder = root / {"train": "train/good", "val": "validation/good"}.get(
            g, "test/" + g
        )
        return np.stack([mobile.gray(p) for p in sorted(folder.glob("*.png"))[:limit]])

    spec = mobile.discover(load("train", 64))
    if spec[0] < 0.6:
        return None
    scale = 6 / spec[3]
    spec = (*spec[:3], 6.0, *spec[4:])
    k = spec[4]

    def resize(g):
        batch = load(g)
        return (
            batch
            if scale == 1
            else np.stack([cv.resize(im, None, fx=scale, fy=scale) for im in batch])
        )

    train, val = resize("train"), resize("val")
    if known is None:
        cal = mobile.calibrate(train, val, spec, seed)
        if cal is None:
            return None
        detector, _, info, extent, *_ = cal

        def scan(g, batch):
            return mobile.scan(detector, batch, 6)
    else:
        info, points = known
        extent = np.percentile(
            points["train"][:, :k, :2].reshape(-1, 2), [0.5, 99.5], axis=0
        ) + np.array([[-12], [12]])

        def scan(g, batch):
            return points[g]

    limits, evaluate = learn(
        train,
        val,
        scan("train", train),
        scan("val", val),
        k,
        info["classes"],
        extent,
        seed,
        info.get("expected"),
        info.get("normalize", False),
    )
    records = {}
    for g in GROUPS:
        batch = resize(g)
        peaks = scan(g, batch)
        paths = sorted((root / "test" / g).glob("*.png"))
        shape = read(paths[0]).shape[:2]
        for path, p, (scores, centers, diffs, worst) in zip(
            paths, peaks, evaluate(batch, peaks), strict=True
        ):
            n = int((p[:, 2] > info["threshold"]).sum())
            if n not in (k - 1, k):
                continue
            j = k if n < k else worst
            truth = (
                np.zeros(shape, bool)
                if g == "good"
                else load_mask(root, g, path, shape)
            )
            options = [
                count(mask, truth)[1:]
                for mask in masks(batch.shape[1:], shape, centers[j], diffs[j])
            ]
            records[g + "/" + path.stem] = [int(truth.sum()), n, list(scores), options]
    return {
        "limits": limits,
        "count": k,
        "threshold": info["threshold"],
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
