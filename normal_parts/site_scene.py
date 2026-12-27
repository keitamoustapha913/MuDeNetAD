"""Learn whole-scene replacement versus local edits from normal grids."""

import numpy as np
from scipy.spatial.distance import cdist

from .block_extent import simulate


def edits(normal):
    local, _ = simulate(normal, 191)
    rng = np.random.default_rng(42)
    global_edits = []
    for i, photo in enumerate(normal):
        h, w, _ = photo.shape
        if i % 2:
            y, x = rng.integers([h, w])
            tile = np.roll(photo, (-y, -x), axis=(0, 1))[:3, :3]
            global_edits.append(np.tile(tile, ((h + 2) // 3, (w + 2) // 3, 1))[:h, :w])
        else:
            global_edits.append(
                np.roll(
                    photo,
                    (
                        rng.integers(h // 3, 2 * h // 3),
                        rng.integers(w // 3, 2 * w // 3),
                    ),
                    axis=(0, 1),
                )
            )
    return np.concatenate([normal, local]), np.stack(global_edits)


def features(bank, query):
    """Measure loss of normal appearance and position across distinct regions."""
    n, h, w, c = bank.shape
    scale = bank.std((0, 1, 2)).clip(3)
    ref = (bank / scale).reshape(n, -1, c)
    q = (query / scale).reshape(len(query), -1, c)
    center = np.median(ref, axis=0)
    # Highlight cells unlike the recurring background and cells that move often.
    rarity = cdist(center, center).mean(1)
    variability = np.linalg.norm(ref.std(0), axis=-1)
    distances = np.stack([cdist(center, photo) for photo in q])
    location = distances.diagonal(axis1=1, axis2=2)
    missing = distances.min(2)
    novel = distances.min(1)
    relative = location / (variability + 0.1)
    outputs = []
    for weight in (np.ones(h * w), rarity**2, variability**2):
        weights = (weight + 1e-5) / np.mean(weight + 1e-5)
        for value in (location, relative, missing, novel):
            v = np.log1p(value) * weights
            outputs.extend([v.mean(1), v.std(1), np.quantile(v, 0.9, axis=1)])
            # A local edit may remove one cluster while leaving others intact.
            blocks = (
                v.reshape(len(q), 4, h // 4, 4, w // 4).mean((2, 4)).reshape(len(q), 16)
            )
            outputs.extend(np.sort(blocks, axis=1)[:, [-1, -2, -4, -8]].T)
    return np.stack(outputs, 1).astype("f")


def prepare(train, query):
    real, fake = edits(train[-96:])
    x = features(train[:-96], np.concatenate([real, fake, query]))
    center = x[:96].mean(0)
    z = np.arcsinh((x - center) / x[:96].std(0).clip(0.01))
    return (z[:192, None], np.tile(z[192:288, None], (2, 1, 1))), z[288:]


def global_changes(scores, n):
    values = np.asarray(scores)
    if n < 2 or values.ndim != 1 or len(values) < n or not np.isfinite(values).all():
        raise ValueError("Invalid scene scores")
    return values[n:] > max(0.0, max(values[:n]))


def resize_warnings(masks, flags):
    for mask, flag in zip(masks, flags, strict=True):
        yield np.ones_like(mask, dtype=bool) if flag and mask.any() else mask


def inspect(inspector, net, train, validation, images):
    """Refine nonempty masks using normal training and validation grids."""
    import torch

    from .site_route import bank

    images = list(images)
    _, x = prepare(train, np.concatenate([validation, bank(images)]))
    with torch.no_grad():
        scores = net(torch.from_numpy(x)).flatten().numpy()
    yield from resize_warnings(
        inspector.inspect(images), global_changes(scores, len(validation))
    )
