"""Reconcile repeated lengths and extra independently located mobile parts."""

from dataclasses import dataclass

import numpy as np
import torch

from .axis_balance import outline
from .extent_dense import observe, teachers
from .extent_sets import modes, proposals
from .moving_length import box, extent
from .paired_direction import sample


def fit(v, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        nn = torch.nn
        net = nn.Sequential(
            nn.Conv2d(1, 8, 5, 2, 2),
            nn.SiLU(),
            nn.Conv2d(8, 12, 5, 2, 2),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 8)),
            nn.Flatten(),
            nn.Linear(288, 1),
        )
        inputs = torch.from_numpy(v.reshape(-1, 49, 106)).float()[:, None] / 128 - 1
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(175):
            i = torch.randint(len(inputs), (24,))
            x = inputs[i]
            mat = torch.eye(2, 3)[None].repeat(len(i), 1, 1)
            mat[:, :, 2] = torch.randn(len(i), 2) * torch.tensor([0.03, 0.07])
            mat[:, 1, 0] = torch.randn(len(i)) * 0.12
            x = nn.functional.grid_sample(
                x,
                nn.functional.affine_grid(mat, x.shape, align_corners=True),
                padding_mode="border",
                align_corners=True,
            )
            x += torch.randn(len(x), 1, 1, 1) * 0.12
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x).flatten(), (i % 2).float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


def predict(net, v):
    with torch.no_grad():
        return (
            net(torch.from_numpy(np.stack(v)).float()[:, None] / 128 - 1)
            .numpy()
            .ravel()
        )


def training_views(train, sizes, scale):
    views = []
    for im in train[::3]:
        p = teachers(im, sizes)
        if p is None:
            continue
        d = p[:, 1] - p[:, 0]
        d = d / np.linalg.norm(d, axis=1)[:, None]
        c = p[:, 0] + 0.65 * scale * d
        a = np.rad2deg(np.arctan2(d[:, 1], d[:, 0]))
        views.append(sample(im, c, scale, a[:, None], compact=False)[0][:, 0])
    return np.asarray(views)


def normalize(t):
    x = t.astype("f") - t.mean((-1, -2), keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=(-1, -2), keepdims=True), 1)


def align(im, g, templates, scale, wide=False):
    centers = g[:, 24, 5]
    d = g[:, 24, 50] - centers
    angle = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    angles = (
        np.broadcast_to(np.arange(0, 360, 3), (len(g), 120))
        if wide
        else angle[:, None] + np.arange(-9, 10)[None]
    )
    views, grid = sample(im, centers, scale, angles, compact=False)
    step = 2 if wide else 1
    scores = np.einsum(
        "ijkl,nkl->ijn",
        normalize(views[:, :, ::step, :93:step]),
        normalize(templates[:, ::step, :93:step]),
    )
    best = scores.max(2).argmax(1)
    ids = np.arange(len(g))
    return scores.max(1), grid[ids, best], views[ids, best]


def independent(masks):
    for i, m in enumerate(masks):
        for other in masks[:i]:
            if (m & other).sum() >= 0.25 * min(m.sum(), other.sum()):
                return False
    return True


@dataclass
class Twin:
    span: object
    net: object
    templates: np.ndarray
    bounds: tuple
    head: tuple
    names = (
        "twin_width",
        "twin_align",
        "twin_template",
        "twin_inventory",
        "twin_rescan",
        "twin_anchor",
    )

    @classmethod
    def learn(cls, span, train, seed):
        if span is None or not len(train):
            return None
        sizes = modes([proposals(im) for im in train[::8]])
        if len(sizes) != 2:
            return None
        v = training_views(train, sizes, span.dense[3])
        if len(v) < 16:
            return None
        bounds = box(v.reshape(-1, 49, 106), np.tile(np.arange(2), len(v)))
        if bounds is None or bounds[0] < 2:
            return None
        templates = np.median(v, axis=0).astype("f")
        tip = extent(templates[:, :, : bounds[0]].mean((0, 1)))
        if tip is None:
            return None
        profile = templates[:, :, : tip[1]].mean((0, 2))
        ids = np.flatnonzero(profile > profile.min() + 0.25 * np.ptp(profile))
        if not len(ids):
            return None
        head = (0, ids.min(), tip[1], int(np.ptp(ids) + 1))
        return cls(span, fit(v, seed), templates, bounds, head)

    def shape(self, shape, grid, label):
        end = self.span.limits[0][label]
        shaft = outline(shape, grid[None], self.bounds, [(0, 1, end)])
        return shaft | outline(shape, grid[None], self.head, [(0, 0, self.head[2])])

    def repair(
        self, prior, scores, lengths, grid, logits, *, inventory=False, rescanned=False
    ):
        sc = scores
        expected, tol, third = self.span.limits
        idx = abs(lengths[:, None] - expected).argmin(1)
        valid = abs(lengths - expected[idx]) <= tol
        masks = [self.shape(prior.shape, a, i) for a, i in zip(grid, idx, strict=True)]
        if (
            inventory
            and sc[2] > self.span.weak
            and valid.all()
            and np.ptp(idx)
            and independent(masks)
        ):
            return np.logical_or.reduce(
                [m for m, i in zip(masks, idx, strict=True) if (idx == i).sum() > 1]
            )
        if idx[0] != idx[1] or sc[2] > third or not independent(masks[:2]):
            return prior
        if not valid[:2].all() and (
            logits is None or not idx[0] or np.min(logits[:2]) < 3
        ):
            return prior
        if logits is not None and np.any((logits[:2] * (2 * idx[:2] - 1)) < -5):
            return prior
        patches = [
            outline(prior.shape, grid, self.bounds, [(i, *expected)]) for i in range(2)
        ]
        hits = np.array([(p & prior).sum() for p in patches])
        unit = self.span.dense[3] ** 2
        if min(hits) < unit / 7:
            if logits is None or not np.array_equal(logits[:2] > 0, idx[:2]):
                return prior
            if not rescanned and min(logits[:2]) < 6:
                return prior
        return prior if hits.max() < 0.4 * unit else patches[0] | patches[1]

    def options(self, im, prior):
        scale = self.span.dense[3]
        if not 0 < prior.sum() < 22 * scale**2:
            return [prior] * len(self.names)
        return self.review(im, prior, observe(im, self.span.dense))

    def reorient(self, im, prior, scores, lengths, initial):
        """A lost endpoint can also invalidate the other part's direction."""
        expected, tolerance, _ = self.span.limits
        unchanged = [prior, prior]
        if (
            scores[1] <= self.span.weak
            or scores[2] > self.span.weak
            or min(lengths[:2]) >= min(expected) / 3
        ):
            return unchanged
        match, axes, views = align(
            im, initial[:2], self.templates, self.span.dense[3], wide=True
        )
        if match.max(1).min() <= 0.55:
            return unchanged
        logits = predict(self.net, views)
        labels = (logits > 0).astype(int)
        if np.ptp(labels) or min(abs(logits)) <= np.log(4):
            return unchanged
        label = labels[0]
        if not independent([self.shape(prior.shape, g, label) for g in axes]):
            return unchanged
        revised = outline(
            prior.shape, axes, self.bounds, [(i, *expected) for i in range(2)]
        )
        anchored = np.any(abs(lengths[:2] - expected[label]) <= tolerance)
        return [revised, revised if anchored else prior]

    def review(self, im, prior, record):
        scale = self.span.dense[3]
        scores, lengths, initial = (a[:3] for a in record)
        if len(scores) < 3 or scores[1] < self.span.weak:
            return [prior] * len(self.names)
        similarity, grid, views = align(im, initial, self.templates, scale)
        logits = predict(self.net, views)
        out = [
            self.repair(prior, scores, lengths, initial, None),
            self.repair(prior, scores, lengths, grid, logits),
        ]
        expected, _, third = self.span.limits
        # Search all directions for a collapsed endpoint only when the count is unambiguous.
        missing = (lengths < expected.min() / 3) & (scores > self.span.weak)
        search = missing.any() and not self.span.weak < scores[2] <= third
        if search:
            score, coords, crops = align(
                im, initial[missing], self.templates, scale, True
            )
            confidence = predict(self.net, crops)
        # Compare nearest templates with the same outline rules and neural measurements.
        for neural in (False, True):
            labels = (
                logits.copy()
                if neural
                else np.where(similarity[:, 1] > similarity[:, 0], 10.0, -10.0)
            )
            axes = grid.copy()
            ends = lengths.copy()
            rescanned = False
            if search:
                for j, i in enumerate(np.flatnonzero(missing)):
                    if score[j].max() <= 0.55 or (
                        neural and abs(confidence[j]) <= np.log(4)
                    ):
                        continue
                    axes[i] = coords[j]
                    labels[i] = (
                        confidence[j]
                        if neural
                        else (10.0 if score[j, 1] > score[j, 0] else -10.0)
                    )
                    ends[i] = expected[int(labels[i] > 0)]
                    rescanned |= i < 2
            out.append(
                self.repair(
                    prior,
                    scores,
                    ends,
                    axes,
                    labels,
                    inventory=True,
                    rescanned=rescanned,
                )
            )
        return out + self.reorient(im, out[-1], scores, lengths, initial)
