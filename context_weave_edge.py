"""Learn whether a disagreement pixel resembles the core or the exterior."""

import cv2 as cv
import numpy as np
import torch

from boundary_affinity import simulate, train
from normal_parts.data import read


def features(im, base, other, idx):
    color = im.astype("f") / 64
    parts = []
    core = (base & other).astype("f")
    outside = (~(base | other)).astype("f")
    for w in (5, 13, 31):

        def avg(x, size=w):
            return cv.blur(x, (size, size))[idx]

        means = []
        for weights in (core, outside):
            area = avg(weights)[:, None]
            mean = avg(color * weights[..., None]) / area.clip(1e-6)
            means.append(mean)
            parts.extend([area, (color[idx] - mean) * (area > 0)])
        parts.append(abs(means[0] - means[1]))
    return np.concatenate(parts, axis=1)


def examples(roots, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for root in roots:
        paths = sorted((root / "train/good").glob("*.png"))
        for i in rng.permutation(len(paths))[:48]:
            image = read(paths[i])
            for _ in range(6):
                y, x = [rng.integers(s - 63) for s in image.shape[:2]]
                im, base, target = simulate(image[y : y + 64, x : x + 64], rng)
                # The fine review projects one decision onto blocks of four pixels.
                soft = cv.resize(
                    target.astype("f"), (16, 16), interpolation=cv.INTER_AREA
                )
                coarse = soft > rng.uniform(0.1, 0.9)
                other = (
                    cv.resize(
                        coarse.astype("B"), (64, 64), interpolation=cv.INTER_NEAREST
                    )
                    > 0
                )
                other = np.roll(other, rng.integers(-2, 3, 2), axis=(0, 1))
                idx = base & ~other
                if idx.any() and (base & other).any():
                    rows.append((features(im, base, other, idx), target[idx]))
    return tuple(map(np.concatenate, zip(*rows, strict=True)))


def learn(roots, seed):
    return train(examples(roots, seed), seed)


@torch.no_grad()
def predict(net, im, base, other, idx):
    z = features(im, base, other, idx)
    return net(torch.from_numpy(z))[:, 0].sigmoid().numpy()


def refine(nets, im, base, a, b, limit=0.05):
    from context_weave_vote import combine

    idx = base & ~combine(base, a, b, "trim")
    if not idx.any():
        return base
    votes = np.stack([predict(net, im, base, a | b, idx) for net in nets])
    result = base.copy()
    result[idx] = votes.max(0) >= limit
    return result
