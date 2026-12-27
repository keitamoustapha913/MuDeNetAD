"""Learn replacement boundaries from synthetic edits to good product grids."""

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from torch import nn

from .bag_decoder import replace
from .block_predict import signals


def neighborhood(photo, start, size):
    """Grow a connected region along edges with small changes in appearance."""
    h, w, c = photo.shape
    ids = np.arange(h * w).reshape(h, w)
    a = np.r_[ids[:-1].ravel(), ids[:, :-1].ravel()]
    b = np.r_[ids[1:].ravel(), ids[:, 1:].ravel()]
    x = photo.reshape(h * w, c)
    cost = np.linalg.norm(x[a] - x[b], axis=1)
    weights = 1 + cost / max(1.0, np.median(cost))
    graph = csr_matrix((weights, (a, b)), shape=(h * w, h * w))
    distance = dijkstra(graph, directed=False, indices=start)
    chosen = np.argsort(distance, kind="stable")[:size]
    mask = np.zeros(h * w, bool)
    mask[chosen] = True
    return mask.reshape(h, w)


def simulate(photos, seed):
    """Translate a normal region into the footprint of a different material."""
    rng = np.random.default_rng(seed)
    n, h, w, _ = photos.shape
    out = photos.copy()
    labels = np.zeros((n, h, w), bool)
    for i, photo in enumerate(photos):
        size = round(np.exp(rng.uniform(np.log(3), np.log(h * w // 3))))
        mask = neighborhood(photo, rng.integers(h * w), size)
        y, x = np.where(mask)
        # Keep the donor intact where possible, including on elongated regions.
        dy = rng.integers(-y.min(), h - y.max())
        dx = rng.integers(-x.min(), w - x.max())
        if dy == dx == 0:
            dy, dx = rng.integers(1, h), rng.integers(1, w)
        donor = photo[(y + dy) % h, (x + dx) % w]
        out[i, y, x] = donor
        labels[i] = mask
    return out, torch.from_numpy(labels.astype("f"))


def examples(train, query):
    normal = train[-96:]
    boxes, target = replace(normal, 42)
    extra, regions = simulate(normal, 191)
    z, _ = signals(train[:-160], np.concatenate([train[-160:-96], boxes, query, extra]))
    return (z[64:160], target), (z[-96:], regions), z[160:-96]


def features(x):
    # The same relative peak can represent a faint swap or a very strong one.
    peak = x.amax((2, 3), keepdim=True).clamp_min(1e-6)
    return torch.cat([x, x / peak], 1)


def fit(sets, seed, steps=400):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Conv2d(8, 24, 1),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004)
        for i in range(steps):
            x, y = sets[i % len(sets)]
            idx = torch.randint(len(y), (16,))
            logits = model(features(x[idx]))[:, 0]
            target = y[idx]
            p = logits.sigmoid()
            overlap = (2 * (p * target).sum((1, 2)) + 1) / (
                (p + target).sum((1, 2)) + 1
            )
            loss = (
                1
                - overlap.mean()
                + nn.functional.binary_cross_entropy_with_logits(logits, target)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def predict(net, x):
    return torch.cat([net(features(b))[:, 0].sigmoid() for b in x.split(32)]).numpy()


def pairs(train, query):
    normal = train[-96:]
    changed, mask = simulate(normal, 191)
    strength = (
        np.random.default_rng(42)
        .uniform(0.1, 1.0, size=(len(normal), 1, 1, 1))
        .astype("f")
    )
    mild = normal + strength * (changed - normal)
    z, _ = signals(
        train[:-160], np.concatenate([train[-160:-96], changed, mild, query])
    )
    return (z[64:160], mask), (z[160:256], mask), z[256:]
