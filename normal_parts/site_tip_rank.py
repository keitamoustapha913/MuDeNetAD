"""Learn which end of a shortened part still resembles a normal free tip."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .extent_dense import teachers
from .site_bare_ends import outline


def crop(im, pairs):
    """Sample both ends at native resolution to preserve narrow highlights."""
    y, x = np.mgrid[-13:14, -10:32]
    p = pairs.reshape(-1, 2)
    u = pairs[:, ::-1].reshape(-1, 2) - p
    u = u / np.maximum(np.linalg.norm(u, axis=1)[:, None], 1e-6)
    g = (
        p[:, None, None]
        + x[..., None] * u[:, None, None]
        + y[..., None] * u[:, None, None, ::-1] * [1, -1]
    )
    return (
        cv.remap(
            cv.cvtColor(im, cv.COLOR_BGR2GRAY),
            g.reshape(-1, 42, 2).astype("f"),
            None,
            cv.INTER_LINEAR,
        )
        .reshape(-1, 2, 27, 42)
        .astype("f")
    )


def features(x):
    """Compare transverse contrast near the tip with the same measure farther in."""
    y = x[:, 6:21, :].mean(1)
    idx = (y[:, 7:17] - y[:, 4:14]).argmax(1) + 6
    aligned = np.stack([a[:, j + 1 : j + 21] for a, j in zip(x, idx, strict=True)])
    result = []
    for w in [3, 7, 10]:
        spread = aligned[:, 13 - w : 14 + w].std(1)
        reference = np.maximum(spread[:, 10:].mean(1), 5)
        result.append(
            np.stack([spread[:, i : i + 3].max(1) / reference for i in [0, 5]], 1)
        )
    return np.stack(result, 2)


def encode(x):
    return torch.tensor(np.log(np.clip(x, 0.25, 4)), dtype=torch.float32)


def fit(x, seed, steps=150):
    """Rank the free tip above the interior of the same healthy component."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        a = encode(x)
        net = torch.nn.Sequential(
            torch.nn.Linear(a.shape[-1], 8), torch.nn.Tanh(), torch.nn.Linear(8, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        for _ in range(steps):
            v = net(a).squeeze(-1)
            loss = torch.nn.functional.softplus(v[:, 1] - v[:, 0]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


def project(pair, span, idx, prior):
    p, q = pair[idx], pair[1 - idx]
    length = np.linalg.norm(p - q)
    if length <= 0:
        return prior
    axis = (p - q) / length
    scale = span.dense[3]
    lengths = span.limits[0] * scale / 10
    missing = lengths[np.argmin(abs(lengths - length - 1.6 * scale))] - length
    if missing <= 0:
        return prior
    # Cover the full transverse search window used by paired_direction.sample.
    width = (span.dense[-1][0].shape[0] - 1) * scale / 20
    side = axis[::-1] * [1, -1] * width / 2
    end = p + axis * missing
    mask = np.zeros(prior.shape, "B")
    cv.fillConvexPoly(
        mask, np.rint([p - side, p + side, end + side, end - side]).astype("int32"), 1
    )
    return mask > 0


@dataclass
class TipRank:
    net: torch.nn.Module

    @classmethod
    def learn(cls, span, train, seed):
        sizes = span.limits[0] * span.dense[3] / 10
        rows = []
        for im in train:
            pairs = teachers(im, sizes)
            if pairs is not None:
                rows.append(crop(im, pairs)[:, 1])
        if not rows:
            return None
        return cls(fit(features(np.concatenate(rows)), seed))

    @torch.no_grad()
    def predict(self, bare, span, image, prior):
        if not prior.any() or cv.connectedComponents(prior.astype("B"))[0] != 3:
            return prior
        score, pair = bare.match(span, image)
        if pair is None or score <= bare.limit:
            return prior
        if not np.array_equal(
            prior, outline(prior.shape, pair, span.dense[3], bare.width)
        ):
            return prior
        # Recheck both endpoints independently to reduce sensitivity to
        # subpixel differences in the contour proposals.
        offsets = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
        shifts = np.stack(
            np.meshgrid(np.arange(len(offsets)), np.arange(len(offsets))), axis=-1
        ).reshape(-1, 2)
        patches = crop(image, pair[None] + offsets[shifts])
        x = features(patches.reshape(-1, 27, 42))[:, 0]
        scores = self.net(encode(x)).reshape(-1, 2)
        margin = (scores[:, 0] - scores[:, 1]).median()
        if not torch.isfinite(scores).all() or abs(margin.item()) < 1e-6:
            return prior
        return project(pair, span, int(margin.item() > 0), prior)
