"""Discover repeat counts, then learn a detector from the ranked responses."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import read


def gray(paths, scale=1):
    return (
        torch.from_numpy(
            np.stack(
                [
                    cv.resize(
                        cv.cvtColor(read(p), cv.COLOR_BGR2GRAY),
                        (128 * scale, 96 * scale),
                        interpolation=cv.INTER_AREA,
                    )
                    for p in paths
                ]
            )
        ).float()[:, None]
        / 255
    )


def modes(x, k):
    p = F.unfold(x[:20], k, stride=1).transpose(1, 2).reshape(-1, k, k)
    p = p - p.mean((1, 2), keepdim=True)
    a = sum(p.rot90(j, (-2, -1)) for j in range(4)) / 4
    q = a.square().mean((1, 2)) / (p.square().mean((1, 2)).sqrt() + 0.01)
    pool = a[q.topk(2000).indices].flatten(1)
    pool = F.normalize(pool)
    c = pool[::125]
    for _ in range(12):
        h = F.one_hot((pool @ c.T).argmax(1), 16).float()
        c = F.normalize(h.T @ pool)
    return c.reshape(-1, 1, k, k)


def correlate(x, w):
    k = w.shape[-1]
    z = F.conv2d(x, w)
    std = (
        (F.avg_pool2d(x.square(), k, 1) - F.avg_pool2d(x, k, 1).square()).clamp_min(0)
        + 0.0025
    ).sqrt()
    z = z / (std * k)
    z = z.masked_fill(F.max_pool2d(z, k, 1, k // 2) != z, -1e3)
    v, i = z.flatten(2).topk(21)
    return v, torch.stack([i // z.shape[-1], i % z.shape[-1]], -1) + k // 2


def discover(x):
    best = None
    for k in (7, 9, 11, 15):
        filters = modes(x, k)
        values, _ = correlate(x[:24], filters)
        gap = (values[:, :, :-1] - values[:, :, 1:]).median(0).values
        gap[values[:, :, 1:].amin(0) < 0] = -1
        gap[:, 0] = -1
        i, j = divmod(int(gap.argmax()), gap.shape[1])
        if best is None or gap[i, j] > best[0]:
            best = float(gap[i, j]), filters[i : i + 1], j + 1
    return best


def ranked(z, k):
    masked = z.masked_fill(F.max_pool2d(z, k, 1, k // 2) != z, -1e3)
    v, i = masked.flatten(1).topk(21)
    return v, torch.stack([i // z.shape[-1], i % z.shape[-1]], -1) + k // 2


def raw(x, w):
    v, c = correlate(x, w)
    return v[:, 0], c[:, 0]


@torch.no_grad()
def scan(x, net, k):
    rows = [ranked(net(b), k) for b in x.split(12)]
    return tuple(torch.cat(group) for group in zip(*rows))


def crop(x, pts, k):
    delta = torch.arange(k) - k // 2
    y = pts[:, :, 0, None, None] + delta[:, None]
    u = pts[:, :, 1, None, None] + delta[None, :]
    return x[torch.arange(len(x))[:, None, None, None], 0, y, u]


@torch.random.fork_rng(devices=[])
def train(x, w, n, seed):
    torch.manual_seed(seed)
    k = w.shape[-1]
    model = nn.Sequential(nn.Conv2d(1, 24, k), nn.SiLU(), nn.Conv2d(24, 1, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.006)
    samples = []
    for epoch in range(4):
        _, pts = raw(x, w) if epoch == 0 else scan(x, model, k)
        samples.append(crop(x, pts, k))
        data = torch.cat(samples)
        for step in range(120):
            pos = data[torch.randint(len(data), (64,)), torch.randint(n, (64,))]
            neg = data[torch.randint(len(data), (64,)), torch.randint(n, 21, (64,))]
            batch = torch.cat([pos, neg]).rot90(step % 4, (-1, -2))[:, None]
            a, b = model(batch).flatten().chunk(2)
            loss = (F.softplus(-a) + F.softplus(b)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def count(scores, n):
    limit = (scores[:, n - 1].median() + scores[:, n].median()) * 0.5
    return float(limit)


@torch.no_grad()
def fine(x, net, k):
    """Reuse the same weights on interlaced half-step sampling grids."""
    rows = []
    for batch in x.split(10):
        b = F.avg_pool2d(batch, 2, 1)
        a = F.conv2d(b, net[0].weight, net[0].bias, dilation=2)
        v, c = ranked(net[2](net[1](a)), 2 * k - 1)
        rows.append((v, c.float() / 2))
    return tuple(torch.cat(group) for group in zip(*rows))


def stable(train_scores, valid_scores, n):
    limit = count(train_scores, n)
    return all(
        float(((s > limit).sum(1) == n).float().mean()) >= 0.8
        for s in (train_scores, valid_scores)
    )


def search_region(pts, n, k):
    mask = np.zeros((96, 128), "B")
    centers = pts[:, :n].reshape(-1, 2).round().int().numpy()[:, ::-1].copy()
    cv.fillConvexPoly(mask, cv.convexHull(centers), 1)
    return cv.dilate(mask, np.ones((k, k), "B"))


def outline(a, pts, n, k, s, c, shape):
    """Use training extrema to leave uncertain counts alone."""
    mask = np.zeros((96, 128), "B")
    if s[n - 1] < a[:, n - 1].min():
        mask = search_region(pts, n, k)
    elif s[n] > a[:, n].max():
        for y, x in c[: n + 1].round().int().tolist():
            cv.circle(mask, (x, y), k // 2, 1, -1)
    return cv.resize(mask, shape[::-1], interpolation=cv.INTER_NEAREST) > 0


def run(roots):
    for root in roots:
        x = gray(sorted((root / "train/good").glob("*.png"))[:96])
        valid = gray(sorted((root / "validation/good").glob("*.png")))
        gap, w, n = discover(x)
        k = w.shape[-1]
        paths = sorted((root / "test").glob("*/*.png"))
        test = gray(paths)
        for seed in [0, 42, 7]:
            if seed:
                net = train(x, w, n, seed)
                a, pts = scan(x, net, k)
                b, _ = scan(valid, net, k)
                c, _ = scan(test, net, k)
            else:
                a, pts = raw(x, w)
                b, _ = raw(valid, w)
                c, _ = raw(test, w)
            limit = count(a, n)
            drift = (
                torch.cdist(pts[:, :n].float(), pts.roll(1, 0)[:, :n].float())
                .amin(2)
                .median()
            )
            good = torch.tensor([p.parent.name == "good" for p in paths])
            logical = torch.tensor(
                [p.parent.name == "logical_anomalies" for p in paths]
            )
            hits = [int(((s > limit).sum(1) == n).sum()) for s in (a, b, c[good])]
            inventory = (c > limit).sum(1)
            yield (
                f"{root.name} {seed} {k} {n} {gap:.4f} {float(drift):.2f} "
                + " ".join(map(str, hits))
                + f" {int((inventory[logical] < n).sum())} {int((inventory[logical] > n).sum())}"
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, *paths = sys.argv[1:]
    result = []
    for line in run(list(map(Path, paths))):
        print(line, flush=True)
        result.append(line)
    file = Path("shared_occurrences_counts.txt")
    text = "\n".join(result) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
