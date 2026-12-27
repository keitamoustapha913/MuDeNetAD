"""Discover regions by predicting patch locations, then measure their composition."""

import cv2 as cv
import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from torch import nn


def describe(im):
    x = cv.resize(im, (192, 192), interpolation=cv.INTER_AREA).astype("f")
    gray = cv.cvtColor(x, cv.COLOR_BGR2GRAY)
    tex = [np.abs(gray - cv.blur(gray, (s, s))) for s in (3, 7, 17)]
    z = np.dstack([x, *tex])
    return np.dstack([cv.blur(z, (s, s))[1::3, 1::3] for s in (3, 11)])


def partition(posterior, seed):
    h, w, c = posterior.shape
    _, labels = kmeans2(
        np.sqrt(posterior.reshape(-1, c).clip(0)), 6, minit="++", seed=seed, iter=20
    )
    masks = []
    for j in np.unique(labels):
        field = cv.GaussianBlur((labels.reshape(h, w) == j).astype("f"), (5, 5), 1)
        n, components, stats, _ = cv.connectedComponentsWithStats(np.uint8(field > 0.5))
        for i in range(1, n):
            size = stats[i, cv.CC_STAT_AREA] / (h * w)
            if 0.04 <= size <= 0.6:
                masks.append(components == i)
    return masks


def learn(train, seed, steps=450):
    n, h, w, c = train.shape
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        x = torch.from_numpy(train.reshape(-1, c))
        center = x.mean(0)
        scale = x.std(0).clamp_min(1.0)
        x = (x - center) / scale
        net = nn.Sequential(
            nn.Linear(c, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 64)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.006)
        for _ in range(steps):
            i = torch.randint(len(x), (1024,))
            y = (i // w % h * 8 // h) * 8 + (i % w) * 8 // w
            loss = nn.functional.cross_entropy(net(x[i]), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            avg = (
                torch.stack(
                    [
                        net(b).softmax(-1).reshape(-1, h, w, 64).sum(0)
                        for b in x.split(h * w * 16)
                    ]
                ).sum(0)
                / n
            )
        return partition(avg.numpy(), seed)


def composition(train, query, mask, seed):
    """Measure recurring appearances and their local concentration."""
    x = train[:, mask]
    if np.all(x == x[0, 0]):
        return np.zeros((len(query), 4))
    center = x.mean((0, 1))
    scale = x.std((0, 1)).clip(1)
    z = ((x - center) / scale).reshape(-1, x.shape[-1])
    rng = np.random.default_rng(seed)
    prototypes, _ = kmeans2(
        z[rng.choice(len(z), min(len(z), 12000), replace=False)],
        12,
        minit="++",
        seed=seed,
        iter=25,
    )

    def measure(photos):
        rows = []
        for batch in np.array_split(photos, (len(photos) + 31) // 32):
            a = (batch[:, mask] - center) / scale
            d = cdist(a.reshape(-1, a.shape[-1]), prototypes, "sqeuclidean").reshape(
                len(a), -1, len(prototypes)
            )
            p = np.exp(-0.5 * (d - d.min(2, keepdims=True))).astype("f")
            p /= p.sum(2, keepdims=True)
            mass = p.mean(1)
            smooth = []
            for v in p:
                f = np.zeros((*mask.shape, len(prototypes)), "f")
                f[mask] = v
                smooth.append(cv.blur(f, (5, 5))[mask])
            coherence = (np.stack(smooth) ** 2).mean(1)
            rows.append(np.stack([mass, coherence], 1))
        return np.concatenate(rows)

    normal = measure(train)
    obs = measure(query)
    diff = obs - normal.mean(0)
    z = diff / normal.std(0).clip(0.001)
    distance = []
    for j in range(2):
        cov = np.cov(normal[:, j].T)
        precision = np.linalg.inv(
            cov + np.eye(len(cov)) * max(1.0e-12, np.trace(cov) / len(cov) * 0.05)
        )
        distance.append(
            np.sqrt(np.einsum("ni,ij,nj->n", diff[:, j], precision, diff[:, j]))
        )
    return np.stack([*distance, (-z).max((1, 2)), np.abs(z).max((1, 2))], 1)


def propose(train, query, n, seed, *, masks=None):
    if n < 2 or n >= len(query):
        raise ValueError("Need validation and query images")
    if masks is None:
        masks = learn(train, seed)
    if not masks:
        return (
            np.zeros((len(query), 4)),
            np.zeros((len(query) - n, 4, *train.shape[1:3]), "f"),
            [],
        )
    values = np.stack([composition(train, query, m, seed) for m in masks], 2)
    relative = values / values[:n].max(0).clip(1.0e-6)
    return (
        relative.max(2),
        np.stack(masks).astype("f")[relative[n:].argmax(2)],
        [int(m.sum()) for m in masks],
    )


def choose(a, b, margin=1.5):
    """Require two independent fits to agree on a warning before choosing its region."""
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid score pairs")
    return np.where(np.minimum(a, b) > margin, np.where(a >= b, 42, 7), 0)


def inspect(prior, train, validation, images, margin=1.5):
    train = np.stack([describe(im) for im in train])
    val = [describe(im) for im in validation]
    query = np.stack(val + [describe(im) for im in images])
    n = len(val)
    scores = {}
    masks = {}
    for seed in (42, 7):
        values, fields, _ = propose(train, query, n, seed)
        scores[seed] = values[n:, 0]
        masks[seed] = fields[:, 0]
    choices = choose(scores[42], scores[7], margin)
    for i, (mask, seed) in enumerate(zip(prior, choices, strict=True)):
        if mask.any() or not seed:
            yield mask
        else:
            yield cv.resize(masks[seed][i], mask.shape[::-1]) > 0.5


def spatial_inspect(prior, train, validation, images, margin=1.5):
    """Apply regional composition checks only on the selector's spatial path."""
    from .site_route import discover_route

    train = list(train)
    validation = list(validation)
    if discover_route(train, validation)[0] == "spatial":
        yield from inspect(prior, train, validation, images, margin)
    else:
        yield from prior
