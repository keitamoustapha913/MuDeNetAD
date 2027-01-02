"""Learn occupied interiors and predict the missing portion of a broken object."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_dense_objects import objects


@torch.random.fork_rng(devices=[])
def learn(t, m, seed):
    """Contrast locations visited by a healthy part with uniformly drawn pixels."""
    torch.manual_seed(seed)
    x = torch.tensor(t.transpose(1, 2, 0).copy()).float().view(-1, 3) / 64
    freq = torch.tensor(m.sum(0).ravel()).float()
    net = nn.Sequential(
        nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.007)
    pos = torch.repeat_interleave(torch.arange(len(x)), freq.long())
    target = (torch.arange(1024) < 512).float()
    for _ in range(500):
        ids = torch.cat(
            [pos[torch.randint(len(pos), (512,))], torch.randint(len(x), (512,))]
        )
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[ids]).flatten(), target
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net(x).sigmoid().detach().numpy().reshape(t.shape[1:])


def room(score, n):
    best = None
    for cut in np.linspace(0.01, 0.95, 95):
        count, l, st, _c = cv.connectedComponentsWithStats((score > cut).astype("B"))
        if count <= n:
            continue
        top = st[1:, 4].argsort()[::-1][:n] + 1
        a = st[top, 4]
        if a.min() < 0.5 * a.max():
            continue
        if best is None or a.sum() > best[0]:
            lookup = np.zeros(count, int)
            lookup[top] = np.arange(1, n + 1)
            best = (a.sum(), cut, lookup[l])
    return best


def assign(mask, ids, n):
    _c, a, l, keep = objects(mask)
    hist = np.bincount(
        (l * (n + 1) + ids).ravel(), minlength=(l.max() + 1) * (n + 1)
    ).reshape(-1, n + 1)[keep, 1:]
    where = hist.argmax(1)
    # A component completely outside every region is an unassigned extra.
    where[hist.sum(1) == 0] = n
    return where, a, l, keep


def predict(mask, ids, n, limit):
    where, a, l, keep = assign(mask, ids, n)
    counts = np.bincount(where, minlength=n + 1)
    missing = np.r_[False, counts[:n] == 0][ids]
    extra = np.isin(l, keep[(where == n) | (counts[where] > 1) | (a > limit)])
    return missing | extra


def example(mask, gray):
    c, _a, l, keep = objects(mask)
    for center, i in zip(c, keep, strict=True):
        pt = tuple(center.round().astype(int).tolist())
        f = cv.getRectSubPix((l == i).astype("B"), (49, 49), pt)
        g = cv.getRectSubPix(gray, (49, 49), pt)
        yield np.stack([f, g])


def synth(bank, n=10000, seed=42):
    """Remove one end along the major axis and recenter on the survivor."""
    data = []
    rng = np.random.default_rng(seed)
    y, x = np.indices((49, 49)) - 24
    coords = np.stack([x, y], -1)
    for z in rng.integers(len(bank), size=n):
        f, g = bank[z]
        axis = np.linalg.eigh(np.cov(coords[f > 0].T))[1][:, -1] * rng.choice([-1, 1])
        proj = coords @ axis
        cut = np.quantile(proj[f > 0], rng.uniform(0.35, 0.9))
        keep = (proj <= cut) & (f > 0)
        pt = coords[keep].mean(0).round().astype(int)

        def part(a, pt=pt):
            return cv.getRectSubPix(a.astype("B"), (41, 41), tuple((pt + 24).tolist()))

        diff = (f > 0) & ~keep
        data.append(np.stack([part(keep), part(g * keep), part(diff)]))
    return np.stack(data)


def encode(x):
    return nn.functional.avg_pool2d(x[:, :, 8:32, 8:32], 2).flatten(1)


@torch.random.fork_rng(devices=[])
def trainnet(data, seed, steps=800):
    torch.manual_seed(seed)
    x = torch.tensor(data[:, :2]).float()
    x[:, 1] /= 255
    y = torch.tensor(data[:, 2]).float().flatten(1)
    net = nn.Sequential(
        nn.Linear(288, 192),
        nn.SiLU(),
        nn.Linear(192, 96),
        nn.SiLU(),
        nn.Linear(96, 1681),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(steps):
        ids = torch.randint(len(x), (64,))
        z = net(encode(x[ids]))
        loss = nn.functional.binary_cross_entropy_with_logits(
            z, y[ids], pos_weight=torch.tensor(5.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def repair(net, mask, gray):
    c, a, _l, _keep = objects(mask)
    j = a.argmin()
    obs = list(example(mask, gray))[j]
    f = obs[0].astype(bool)
    pt = np.stack(np.where(f)[::-1], 1).mean(0).round().astype(int)
    data = np.stack(
        [
            cv.getRectSubPix(z, (41, 41), tuple(pt.tolist()))
            for z in [obs[0], obs[0] * obs[1]]
        ]
    )
    x = torch.tensor(data[None]).float()
    x[:, 1] /= 255
    z = net(encode(x)).sigmoid().detach().numpy().reshape(41, 41)
    center = c[j].round().astype(int) + pt - 24
    return cv.warpAffine(
        z,
        np.float32([[1, 0, center[0] - 20], [0, 1, center[1] - 20]]),
        mask.shape[::-1],
    )


@torch.no_grad()
def threshold(net, data):
    x = torch.tensor(data[:, :2]).float()
    x[:, 1] /= 255
    pred = net(encode(x)).sigmoid()
    truth = torch.tensor(data[:, 2]).bool().flatten(1)
    cuts = np.arange(0.05, 1, 0.05)
    scores = []
    for cut in cuts:
        mask = pred > float(cut)
        scores.append(
            float(
                (
                    2
                    * (mask & truth).sum(1)
                    / (mask.sum(1) + truth.sum(1)).clamp_min(1)
                ).mean()
            )
        )
    i = int(np.argmax(scores))
    return float(cuts[i]), scores[i]
