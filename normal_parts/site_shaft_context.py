"""Identify altered end surfaces from simulated changes to normal pairs."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import site_bare_ends as ends
from . import site_end_roles as roles
from .data import load_normals, read

POLICIES = ("boundary", "end_only", "with_shaft")


def patches(im, pp):
    """Rotate both ends inward, preserving the adjacent surface and shaft."""
    if not len(pp):
        return np.zeros((0, 2, 49, 81, 3), "B")
    y, x = np.mgrid[-24:25, -40:41]
    start = pp.reshape(-1, 2)
    axis = (pp[:, ::-1] - pp).reshape(-1, 2)
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    coord = (
        start[:, None, None]
        + x[..., None] * axis[:, None, None]
        + y[..., None] * axis[:, None, None, ::-1] * [1, -1]
    )
    return cv.remap(
        im, coord.reshape(-1, 81, 2).astype("f"), None, cv.INTER_LINEAR
    ).reshape(-1, 2, 49, 81, 3)


def features(z):
    g = z.mean(-1)
    y = g[:, :, 17:32, 47:76]
    side = g[:, :, [*range(3, 10), *range(39, 46)], 47:76]
    head = g[:, :, 5:44, 14:39]
    texture = np.abs(np.diff(y, axis=-1)).mean((2, 3))
    features = [
        y.mean((2, 3)),
        side.mean((2, 3)),
        texture,
        y.std((2, 3)),
        head.mean((2, 3)),
        head.std((2, 3)),
    ]
    for c in np.arange(16, 256, 32):
        features.append((np.abs(head - c) < 16).mean((2, 3)))
    return np.stack(features, -1).astype("f")


@torch.random.fork_rng(devices=[])
def fit(normal, short, seed, *, context):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fake = normal.copy().astype("f")
    f = fake[:, 0, 5:44, 14:39]
    f[:] = np.clip(
        f * rng.uniform(0.15, 0.55, (len(f), 1, 1, 1))
        + rng.uniform(100, 160, (len(f), 1, 1, 1)),
        0,
        255,
    )
    x = features(np.concatenate([short, normal]))
    y = features(fake)
    mu = x.mean((0, 1))
    sd = x.std((0, 1)).clip(0.001)

    def feat(z):
        t = (z - mu) / sd
        if not context:
            t[:, :, :4] = 0
        return torch.from_numpy(np.concatenate([t, t[:, ::-1, :4]], axis=2))

    net = nn.Sequential(
        nn.Linear(18, 24), nn.SiLU(), nn.Linear(24, 12), nn.SiLU(), nn.Linear(12, 1)
    )
    x = feat(x).flatten(0, 1)
    y = feat(y)[:, 0]
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(500):
        a, b = x[torch.randint(len(x), (128,))], y[torch.randint(len(y), (64,))]
        loss = F.softplus(net(a)).mean() + F.softplus(-net(b)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(z):
        return net(feat(features(z))).numpy()[:, :, 0]

    return predict


def candidates(image, sizes, scale):
    return ends.shortened_rows(ends.proposals(image), sizes, scale)


def learn(train, validation, sizes, seed):
    scale = min(sizes) / 6
    normal = []
    short = []
    held = []
    for image in train:
        pair = ends.teachers(image, sizes)
        if pair is not None:
            axis = pair[:, 1] - pair[:, 0]
            axis /= np.linalg.norm(axis, axis=1, keepdims=True)
            pair[:, 0] += axis * 1.6 * scale
            normal.extend(patches(image, pair))
        short.extend(patches(image, candidates(image, sizes, scale)))
    for image in validation:
        held.extend(patches(image, candidates(image, sizes, scale)))
    if not normal or not short or not held:
        return None
    normal, short, held = map(np.stack, (normal, short, held))
    models = []
    for context in [False, True]:
        predict = fit(normal, short, seed, context=context)
        limit = max(0, predict(short).max(), predict(held).max())
        models.append((predict, limit))
    return models


def choose(shape, pairs, scores, limit, scale):
    if scores.max() <= limit:
        return None
    j, k = np.unravel_index(scores.argmax(), scores.shape)
    return roles.extend(shape, pairs[j], k, 1.6 * scale, 2 * scale)


def inspect(root, paths, areas, sizes, seed):
    sizes = np.asarray(sizes, float)
    scale = min(sizes) / 6
    models = learn(
        load_normals(root / "train/good"),
        load_normals(root / "validation/good"),
        sizes,
        seed,
    )
    if models is None:
        return
    for path, area in zip(paths, areas, strict=True):
        if area:
            yield None, None
            continue
        image = read(path)
        pairs = candidates(image, sizes, scale)
        if not len(pairs):
            yield None, None
            continue
        x = patches(image, pairs)
        yield tuple(
            choose(image.shape[:2], pairs, predict(x), limit, scale)
            for predict, limit in models
        )
