"""Review apparent shortages using simulated partial erasures on normal parts."""

import cv2 as cv
import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch import nn

from .mobile_counts import scan

METHODS = ("patch", "decoder", "expanded")


def crops(images, centers):
    x, y = centers[:, :, :2].astype(int).transpose(2, 0, 1)
    yy, xx = np.mgrid[-16:17, -16:17]
    return (
        torch.tensor(
            images[
                np.arange(len(images))[:, None, None, None],
                (y[:, :, None, None] + yy).clip(0, images.shape[1] - 1),
                (x[:, :, None, None] + xx).clip(0, images.shape[2] - 1),
            ],
            dtype=torch.float32,
        )
        / 128
        - 1
    )


def examples(images, peaks, k, seed):
    rng = np.random.default_rng(seed)
    pos = crops(images, peaks[:, :k]).flatten(0, 1)
    random = crops(
        images, rng.random((len(images), 24, 2)) * images.shape[:0:-1]
    ).flatten(0, 1)
    bg = random[random.std((1, 2)) < random.std((1, 2)).median()]
    return rng, pos, random, bg


def erase(pos, bg):
    b = len(pos)
    axis = torch.arange(-16, 17)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    angle = torch.rand(b, 1, 1) * 2 * torch.pi
    across = x * angle.sin() + y * angle.cos()
    along = x * angle.cos() - y * angle.sin()
    cutoff = torch.rand(b, 1, 1) * 14 - 3
    cut = (
        (along > cutoff)
        & (across.abs() < torch.rand(b, 1, 1) * 8 + 6)
        & (x.square() + y.square() < 14**2)
    )
    edited = torch.where(cut, bg, pos)
    target = cut & ((pos - bg) > 0.35)
    return edited, target


@torch.no_grad()
def mine(net, images):
    out = []
    for chunk in np.array_split(images, 1 + len(images) // 12):
        z = net(torch.tensor(chunk[:, None], dtype=torch.float32) / 128 - 1)[:, 0]
        best = nn.functional.max_pool2d(z[:, None], 7, 1, 3)[:, 0]
        for a, b in zip(z.numpy(), best.numpy(), strict=True):
            y, x = np.where(a == b)
            ix = np.argsort(-a[y, x])[:6]
            result = np.tile([16.0, 16.0, -1e6], (6, 1))
            result[: len(ix)] = np.column_stack(
                [4 * x[ix] + 16, 4 * y[ix] + 16, a[y[ix], x[ix]]]
            )
            out.append(result)
    return np.stack(out)


@torch.random.fork_rng(devices=[])
def fit_detector(images, peaks, k, seed):
    torch.manual_seed(seed)
    rng, pos, random, bg = examples(images, peaks, k, seed)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 5, 2),
        nn.SiLU(),
        nn.Conv2d(8, 16, 3, 2),
        nn.SiLU(),
        nn.Conv2d(16, 24, 3),
        nn.SiLU(),
        nn.Conv2d(24, 1, 5),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)

    def sample(a, n):
        return a[torch.randint(len(a), (n,))]

    hard = random
    for j in range(600):
        if j in (200, 350, 500):
            batch = images[rng.choice(len(images), 48)]
            hard = crops(batch, mine(net, batch)).flatten(0, 1)
        a, _ = erase(sample(pos, 48), sample(bg, 48))
        patches = torch.cat([a, sample(pos, 32), sample(random, 32), sample(hard, 48)])
        logits = net(torch.rot90(patches, j % 4, (1, 2))[:, None]).flatten()
        loss = (
            nn.functional.softplus(-logits[:48]).mean()
            + nn.functional.softplus(logits[48:]).mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def search(net, images, known, r):
    out = []
    for chunk in np.array_split(images, 1 + len(images) // 8):
        x = torch.tensor(chunk[:, None], dtype=torch.float32) / 128 - 1
        h, w = x.shape[-2:]
        start = sum(map(len, out))
        scores = []
        for oy in (0, 2):
            for ox in (0, 2):
                a = x[
                    :,
                    :,
                    oy : oy + ((h - oy - 1) // 4) * 4 + 1,
                    ox : ox + ((w - ox - 1) // 4) * 4 + 1,
                ]
                z = torch.stack(
                    [
                        torch.rot90(net(torch.rot90(a, j, (2, 3))), -j, (2, 3))
                        for j in range(4)
                    ]
                ).mean(0)[:, 0]
                yy, xx = np.indices(z.shape[1:])
                xy = np.stack([4 * xx + 16 + ox, 4 * yy + 16 + oy], -1).reshape(-1, 2)
                for n, pts in enumerate(known[start : start + len(chunk)]):
                    if len(pts):
                        z[n].view(-1)[
                            torch.from_numpy(cdist(xy, pts).min(1) <= r * 2)
                        ] = -1e6
                val, ix = z.flatten(1).max(1)
                scores.append(
                    torch.stack(
                        [
                            4 * (ix % z.shape[2]) + 16 + ox,
                            4 * (ix // z.shape[2]) + 16 + oy,
                            val,
                        ],
                        1,
                    )
                )
        b = torch.stack(scores, 1)
        out.append(b[torch.arange(len(b)), b[:, :, 2].argmax(1)].numpy())
    return np.vstack(out)


@torch.random.fork_rng(devices=[])
def fit_decoder(images, peaks, k, seed):
    torch.manual_seed(seed)
    _rng, pos, _random, bg = examples(images, peaks, k, seed)
    net = nn.Sequential(
        nn.Conv2d(1, 8, 5, 2),
        nn.SiLU(),
        nn.Conv2d(8, 16, 3, 2),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(16 * 7 * 7, 96),
        nn.SiLU(),
        nn.Linear(96, 33 * 33),
        nn.Unflatten(1, (33, 33)),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for j in range(600):
        x, y = erase(
            pos[torch.randint(len(pos), (64,))], bg[torch.randint(len(bg), (64,))]
        )
        p = net(torch.rot90(x, j % 4, (1, 2))[:, None])
        target = torch.rot90(y, j % 4, (1, 2)).float()
        overlap = (
            2
            * (target * p.sigmoid()).sum((1, 2))
            / (target + p.sigmoid()).sum((1, 2)).clamp_min(1)
        )
        loss = (
            nn.functional.binary_cross_entropy_with_logits(p, target) - overlap.mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def decode(net, images, centers):
    x = crops(images, centers[:, None])[:, 0]
    return (
        torch.stack(
            [
                torch.rot90(
                    net(torch.rot90(x, j, (1, 2))[:, None]).sigmoid(), -j, (1, 2)
                )
                for j in range(4)
            ]
        )
        .mean(0)
        .numpy()
    )


def learn(train, val, spec, cal, seed):
    detector, _, info, *_ = cal
    k = spec[4]
    peaks = scan(detector, train, spec[3])
    held = scan(detector, val, spec[3])
    net = fit_detector(train, peaks, k, seed)
    decoder = fit_decoder(train, peaks, k, seed)
    known = [a[a[:, 2] > info["threshold"], :2] for a in held]
    limit = float(search(net, val, known, spec[3])[:, 2].max())
    return net, decoder, limit


def review(model, images, points, spec, threshold, shape):
    net, decoder, limit = model
    visible = [a[a[:, 2] > threshold, :2] for a in points]
    ids = [j for j, a in enumerate(visible) if len(a) == spec[4] - 1]
    if not ids:
        return {}
    peaks = search(net, images[ids], [visible[j] for j in ids], spec[3])
    fields = decode(decoder, images[ids], peaks)
    result = {}
    for j, (x, y, score), field in zip(ids, peaks, fields, strict=True):
        if score <= limit:
            continue
        x, y = int(x), int(y)
        raw = np.zeros(images.shape[1:], "f")
        raw[y - 16 : y + 17, x - 16 : x + 17] = field
        patch = np.zeros_like(raw)
        cv.circle(patch, (x, y), round(2 * spec[3]), 1, -1)
        full = cv.resize(raw, shape[::-1])
        result[j] = (
            float(score),
            [cv.resize(patch, shape[::-1]) >= 0.5, full >= 0.5, full >= 0.25],
        )
    return result
