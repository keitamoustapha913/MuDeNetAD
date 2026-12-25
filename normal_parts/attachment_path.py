"""Estimate the space occupied by a normal link and its local attachment cues."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .endpoint_surface import transform


def contact(box, side, count, height, index, u=1.0, v=0.0):
    y = 0.5 + (index + v - (count - 1) / 2) * height / (count * box[3])
    return transform(box, side, np.stack(np.broadcast_arrays(u, y), -1))


def learn_window(train, check, seed):
    """Use held-out local occupancy predictions to select a discriminative region."""
    if len(train) < 32 or len(check) < 8:
        return None

    def tensors(rows):
        patch, label = zip(*rows)
        x = torch.tensor(np.stack(patch), dtype=torch.float32) / 127.5 - 1
        return x, torch.from_numpy(np.asarray(label, dtype=bool))

    x, y = tensors(train)
    a, b = tensors(check)
    if any(t.all() or not t.any() for t in (y, b)):
        return None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        # Each aligned pixel has its own color classifier. Pooling positions
        # washes out small changes inside otherwise similar subdivisions.
        mean = x.mean(0)
        scale = x.std(0).clamp_min(0.05)
        x, a = (x - mean) / scale, (a - mean) / scale
        weights = nn.Parameter(torch.zeros_like(mean))
        bias = nn.Parameter(torch.zeros_like(mean[..., 0]))

        def net(patch):
            return (patch * weights).sum(-1, keepdim=True) + bias[..., None]

        opt = torch.optim.Adam([weights, bias], lr=0.05)
        for _ in range(100):
            idx = torch.randint(len(x), (128,))
            pred = net(x[idx]).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred, y[idx, None, None].float().expand_as(pred)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            scores = net(a).squeeze(-1).sigmoid()
            effect = (scores[b].mean(0) - scores[~b].mean(0)).numpy()
    effect = cv.GaussianBlur(effect, (3, 3), 0)
    if effect.max() < 0.1:
        return None
    _, _, stats, _ = cv.connectedComponentsWithStats(
        np.uint8(effect >= 0.5 * effect.max())
    )
    x, y, w, h, _ = max(stats[1:], key=lambda row: row[-1])
    if w < 2 or h < 2:
        return None
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]) / effect.shape[
        ::-1
    ] - [0, 0.5]


@dataclass
class AttachmentPath:
    spread: np.ndarray
    window: np.ndarray | None

    @classmethod
    def learn(cls, layout, train, check, seed):
        tubes = []

        def samples(rows, fit):
            v, u = np.mgrid[-0.5:0.5:16j, 0:1:48j]
            for im, boxes, kinds, codes, membership in rows:
                if not layout.relation.accepts(codes):
                    continue
                anchors = []
                for i, (box, k, code) in enumerate(
                    zip(boxes, kinds, codes, strict=True)
                ):
                    count = layout.counts[k]
                    index = code - layout.counts[:k].sum()
                    args = box, i, count, layout.heights[k]
                    anchors.append(contact(*args, index))
                    for j in range(count):
                        grid = contact(*args, j, u, v)
                        yield cv.remap(im, grid, None, cv.INTER_LINEAR), j == index
                if fit:
                    (x, y), (r, s) = anchors
                    if r <= x:
                        continue
                    yy, xx = np.nonzero(membership)
                    t = (xx - x) / (r - x)
                    residual = np.abs(yy - y - t * (s - y))
                    inside = (t >= 0) & (t <= 1)
                    tubes.append(np.stack((t[inside], residual[inside]), 1))

        patches = list(samples(train, True))
        if len(tubes) < 20:
            return None
        position, error = np.concatenate(tubes).T
        # Reject stray palette matches at the edges using the normal interior scale.
        center = error[(position > 0.25) & (position < 0.75)]
        if len(center) < 100:
            return None
        limit = 2 * np.quantile(center, 0.99)
        sections = np.minimum(31, (position * 32).astype(int))
        spread = []
        for i in range(32):
            values = error[(sections == i) & (error <= limit)]
            if len(values) < 20:
                return None
            spread.append(np.quantile(values, 0.99))
        return cls(
            np.asarray(spread), learn_window(patches, list(samples(check, False)), seed)
        )

    def mark(self, mask, layout, boxes, kinds, offsets=None):
        if len(boxes) != 2 or min(boxes[:, 3]) <= 0:
            return False
        starts = np.r_[0, layout.counts.cumsum()]
        observed = None
        if offsets is not None:
            # The external silhouette includes margins outside the active rows.
            core = boxes.copy()
            core[:, 3] = layout.heights[kinds]
            observed = layout.codes(layout.counts, kinds, core, offsets)
            if observed is None or layout.relation.accepts(observed):
                return False
        pairs = []
        for first in range(starts[kinds[0]], starts[kinds[0] + 1]):
            for second in layout.relation.expected([first, -1], 1):
                pair = np.array([first, second])
                if not starts[kinds[1]] <= second < starts[
                    kinds[1] + 1
                ] or not layout.relation.accepts(pair):
                    continue
                if observed is None or np.any(pair == observed):
                    pairs.append(pair)
        if not pairs or (
            observed is not None and not np.any(pairs == observed, axis=0).all()
        ):
            return False
        for pair in pairs:
            anchors = []
            for i, (box, k, code) in enumerate(zip(boxes, kinds, pair, strict=True)):
                args = box, i, layout.counts[k], layout.heights[k], code - starts[k]
                anchors.append(contact(*args))
                if self.window is not None:
                    polygon = contact(*args, *self.window.T)
                    cv.fillConvexPoly(mask, np.rint(polygon).astype("i"), 1)
            path = np.linspace(*anchors, len(self.spread))
            delta = np.column_stack([np.zeros_like(self.spread), self.spread])
            polygon = np.vstack([path - delta, (path + delta)[::-1]])
            cv.fillPoly(mask, [np.rint(polygon).astype("i")], 1)
        return True
