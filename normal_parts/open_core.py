"""Use paired normal examples to distinguish textured rims and empty centers."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .opening_scan import discover, openings
from .radial_profile import measure, profile, trace


def unwrap(gray, c, area):
    r = np.sqrt(area / np.pi)
    i, j = map(int, measure(gray, c, r)[:2])
    _, _, coords = profile(gray, c, r)
    edge = (j - i) // 4
    return cv.remap(
        gray.astype("f"),
        coords[:, i + edge : j - edge],
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT,
    )


def features(band):
    f = np.abs(np.fft.rfft(band, axis=0)).mean(1)[1:]
    grad = np.diff(np.vstack([band, band[:1]]), axis=0)
    rows = []
    for degree in (0, 1, 2):
        power = f * np.arange(1, len(f) + 1) ** degree
        rows.extend(
            [
                np.argmax(power),
                power.max(),
                power.max() / (np.linalg.norm(power) + 1e-5),
            ]
        )
    for plane in (grad, grad - np.roll(grad, 1, axis=0)):
        rows.extend(np.percentile(np.abs(plane).mean(1), [10, 25, 50, 75, 90]))
    return np.float32(rows)


def dataset(ims, seed):
    rng = np.random.default_rng(seed)
    for i, c, a, *_ in discover(ims) or []:
        b = unwrap(cv.cvtColor(ims[i], cv.COLOR_BGR2GRAY), c, a)
        angle = np.arange(len(b))[:, None] * 2 * np.pi / len(b)
        for _ in range(3):
            offset = np.linspace(0, rng.uniform(-4, 4), b.shape[1])
            wave = np.cos(
                angle * rng.integers(6, 56) + offset + rng.random() * 2 * np.pi
            )
            yield features(b), features((b + wave * rng.uniform(4, 32)).clip(0, 255))


def describe(tile, mask, steps=(1,)):
    gray = cv.cvtColor(tile, cv.COLOR_BGR2GRAY).astype("f")
    depth = cv.distanceTransform(np.pad(np.uint8(mask), 1), cv.DIST_L2, 5)[1:-1, 1:-1]
    core = depth > 0.5 * depth.max()
    signal = gray - np.median(gray[core])
    rows = []
    for part in (
        mask & (depth <= 1),
        mask & (depth > 1) & (depth <= 2),
        mask & (depth > 2) & (depth <= 3),
        core,
    ):
        z = signal[part]
        if not len(z):
            z = signal[core]
        rows.extend([z.mean(), z.std(), *np.percentile(z, [10, 90])])
    y, x = np.where(mask)
    for step in steps:
        values = []
        for dy, dx in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            keep = (~mask[y + dy, x + dx]) & mask[y - step * dy, x - step * dx]
            q, p = y[keep], x[keep]
            values.append(
                np.stack(
                    [
                        gray[q + dy, p + dx],
                        gray[q, p],
                        gray[q - step * dy, p - step * dx],
                    ]
                )
            )
        a, b, c = np.concatenate(values, axis=1)
        for z in [a - 2 * b + c, b - c, (b - c) / (1 + abs(a - c))]:
            rows.extend(
                np.percentile(z, [10, 25, 50, 75, 90]) if z.size else np.zeros(5)
            )
    return np.float32(rows)


def examples(train, seed, level, steps):
    rng = np.random.default_rng(seed)
    for i, _, _, part, (x, y) in discover(train) or []:
        h, w = part.shape
        if min(x, y, train.shape[1] - y - h, train.shape[2] - x - w) < 4:
            continue
        tile = train[i, y - 4 : y + h + 4, x - 4 : x + w + 4]
        mask = np.pad(part > 0, 4)
        blank = describe(tile, mask, steps)
        for factor in (1, 0.9, 0.95, 1.05, 1.1):
            area = cv.cvtColor(tile, cv.COLOR_BGR2GRAY) <= level * factor
            fill = area & (
                cv.dilate(mask.astype("uint8"), np.ones((5, 5), np.uint8)) > 0
            )
            if fill.sum() < 0.5 * mask.sum():
                continue
            patch = train[rng.integers(len(train))]
            a, b = rng.integers(
                np.array(patch.shape[:2]) - np.array(tile.shape[:2]) + 1
            )
            colors = patch[a : a + h + 8, b : b + w + 8][fill].astype("f")
            edited = tile.copy()
            edited[fill] = np.uint8(
                (tile[fill].mean(0) + colors - colors.mean(0)).clip(0, 255)
            )
            dark = np.uint8(cv.cvtColor(edited, cv.COLOR_BGR2GRAY) <= level)
            dark = cv.morphologyEx(dark, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
            _, labels, stats, _ = cv.connectedComponentsWithStats(dark)
            if len(stats) < 2:
                continue
            j = np.bincount(labels[mask], minlength=len(stats))[1:].argmax() + 1
            a, b, c, d, size = stats[j]
            if size < mask.sum() * 0.5 or min(a, b, w + 8 - a - c, h + 8 - b - d) < 4:
                continue
            yield blank, describe(edited, labels == j, steps)


def fit(x, seed, reverse=False):
    x = torch.tensor(x)
    mean = x.mean((0, 1))
    std = x.std((0, 1)).clamp(min=1e-4)
    x = (x - mean) / std
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[-1], 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.005)
        for _ in range(500):
            idx = torch.randint(len(x), (128,))
            logits = net(x[idx]).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits,
                torch.tensor([1.0, 0.0] if reverse else [0.0, 1.0]).expand_as(logits),
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def score(f):
        return net((torch.tensor(f) - mean) / std).squeeze(-1).detach().numpy()

    return score


def outline(gray, center, area):
    radius = np.sqrt(area / np.pi)
    anchor = measure(gray, center, radius)[1]
    _, slope, coords = profile(gray, center, radius)
    ids = trace(-slope, anchor, 4)
    poly = np.rint(coords[np.arange(len(ids)), ids]).astype(np.int32)
    return cv.fillPoly(np.zeros_like(gray), [poly], 1) > 0


def eligible(total, area, covered, rim_size, rim_covered):
    return (
        (total > 1.5 * area)
        & (total < 5 * area)
        & (covered >= 0.95 * area)
        & (rim_covered >= 0.95 * rim_size)
    )


class OpenCore:
    @classmethod
    def learn(cls, train, val, seed, *, wide=False):
        obj = cls()
        obj.steps = (1, 2, 3) if wide else (1,)
        gray = np.stack([cv.cvtColor(im[::5, ::5], cv.COLOR_BGR2GRAY) for im in train])
        obj.level = cv.threshold(gray.reshape(-1, 1), 0, 1, cv.THRESH_OTSU)[0]

        def learn_pair(source, reverse=False):
            data = list(source(train, seed))
            held = list(source(val, seed + 1))
            if not data or not held:
                return None
            fn = fit(np.stack(data), seed, reverse)
            scores = fn(np.stack(held))
            if reverse:
                scores = scores[:, ::-1]
            return (
                fn,
                float(scores[:, 0].max()),
                int((scores[:, 1] > scores[:, 0].max()).sum()),
                len(scores),
            )

        obj.ridge = learn_pair(dataset)
        obj.core = learn_pair(
            lambda ims, s: examples(ims, s, obj.level, obj.steps), True
        )
        return obj if obj.core and obj.ridge else None

    def candidates(self, image, union):
        for center, area, part, (x, y) in openings(image, self.level):
            h, w = part.shape
            if min(x, y, image.shape[0] - y - h, image.shape[1] - x - w) < 4:
                continue
            if cv.distanceTransform(np.pad(part, 1), cv.DIST_L2, 5).max() < 4:
                continue
            if union[y : y + h, x : x + w][part > 0].mean() < 0.95:
                continue
            full = np.zeros(image.shape[:2], bool)
            full[y : y + h, x : x + w] = part > 0
            rim = (cv.dilate(np.uint8(full), np.ones((9, 9), np.uint8)) > 0) & ~full
            if union[rim].mean() < 0.95:
                continue
            gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
            outer = outline(gray, center, area)
            if np.count_nonzero(outer & union) < 0.8 * outer.sum():
                continue
            band = features(unwrap(gray, center, area))
            inside = describe(
                image[y - 4 : y + h + 4, x - 4 : x + w + 4],
                np.pad(part > 0, 4),
                self.steps,
            )
            yield (
                full,
                rim,
                outer,
                float(self.ridge[0](band)),
                float(self.core[0](inside)),
            )

    def refine(self, image, prior):
        return refine(prior, self.candidates(image, prior), self.ridge[1], self.core[1])


def refine(prior, candidates, ridge_limit, core_limit):
    total = prior.sum()
    for full, rim, outer, ridge, core in candidates:
        if ridge <= ridge_limit or (prior & outer).sum() < 0.8 * outer.sum():
            continue
        if eligible(
            total, full.sum(), (prior & full).sum(), rim.sum(), (prior & rim).sum()
        ):
            return prior & outer & ~full if core > core_limit else prior & outer
    return prior


class CoreInspector:
    def __init__(self, prior, model):
        self.prior = prior
        self.route = prior.route
        self.model = model

    @classmethod
    def learn(cls, train, val, seed):
        from .placed_mask import PlacementInspector

        prior = PlacementInspector.learn(train, val, seed)
        return cls(
            prior, OpenCore.learn(train, val, seed) if prior.route == "mobile" else None
        )

    def predict(self, image):
        from .agreement_inspector import AgreementInspector, vote
        from .spatial_tip import find_stage

        prior = self.prior.predict(image)
        if self.model is None or not prior.any():
            return prior
        revised = self.model.refine(image, prior)
        if np.array_equal(revised, prior):
            return prior
        models = find_stage(self.prior, AgreementInspector).models
        # Avoid overriding a decision already corrected by an earlier stage.
        return (
            revised
            if np.array_equal(prior, vote([m.predict(image) for m in models]))
            else prior
        )
