"""Segment visible replacements using recolored, automatically labeled normal parts."""

import cv2 as cv
import numpy as np
import torch
from torch.nn import functional as F

from .discontinuity import SurfaceNet
from .landmark_support import field


def recolor(image, mask, rng):
    """Preserve shading and vary the hue and brightness of learned foreground."""
    color = rng.uniform(0, 1, 3)
    color *= rng.uniform(45, 255) / color.max()
    brightness = image.max(2).astype("f")
    tint = brightness[..., None] * color / 255
    alpha = cv.GaussianBlur(mask.astype("f"), (3, 3), 0.6)[..., None]
    return np.uint8(image * (1 - alpha) + tint * alpha)


def fit_parts(train, table, seed, steps=600):
    rng = np.random.default_rng(seed)
    masks = np.stack([field(table, im) > 0.5 for im in train])
    points = [np.column_stack(np.where(m)) for m in masks]
    n = 64
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = SurfaceNet().to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        x = np.empty((18, n, n, 3), np.uint8)
        y = np.empty((18, n, n), "f")
        for step in range(steps):
            if step == steps * 4 // 5:
                opt.param_groups[0]["lr"] = 0.0006
            for i, k in enumerate(rng.integers(len(train), size=len(x))):
                if i % 4 and len(points[k]):
                    v, u = (
                        points[k][rng.integers(len(points[k]))]
                        - rng.integers(n // 4, 3 * n // 4, 2)
                    ).clip(0, np.array(masks[k].shape) - n)
                else:
                    v, u = rng.integers(np.array(masks[k].shape) - n + 1)
                z = np.s_[v : v + n, u : u + n]
                y[i] = masks[k][z]
                x[i] = recolor(train[k][z], y[i], rng) if i % 5 else train[k][z]
            pred = net(torch.from_numpy(x))
            target = F.avg_pool2d(torch.from_numpy(y), 2)
            loss = F.binary_cross_entropy_with_logits(pred, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def aligned_samples(train, net):
    """Align the long axes of isolated foreground instances, up to a half turn."""
    samples = []
    for im in train[::12]:
        mask = cv.resize(net.raw(im), im.shape[1::-1]) > 0
        _, labels, stats, centers = cv.connectedComponentsWithStats(
            mask.astype("uint8")
        )
        for j in range(1, len(stats)):
            x, y, w, h, area = stats[j]
            if area < 16:
                continue
            pts = np.column_stack(np.where(labels[y : y + h, x : x + w] == j))[:, ::-1]
            axis = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
            samples.append(
                (im, centers[j], np.degrees(np.arctan2(axis[1], axis[0])), area)
            )
    if not samples:
        return None
    sizes = np.array([s[3] for s in samples])
    typical = np.median(sizes[sizes > np.percentile(sizes, 75) * 0.5])
    radius = round(np.sqrt(typical) * 1.1)
    crops = []
    for im, center, angle, area in samples:
        if 0.8 * typical < area < 1.2 * typical:
            affine = cv.getRotationMatrix2D(tuple(center), angle, 1)
            affine[:, 2] += radius - center
            crops.append(cv.warpAffine(im, affine, (2 * radius + 1,) * 2))
    return np.stack(crops) if crops else None


def templates(samples, steps=36):
    size = samples.shape[1]
    center = size // 2
    # Break the 180 degree ambiguity by iterating nearest prototype assignments.
    ref = samples[0].astype("f")
    images = samples.astype("f")
    for _ in range(5):
        distance = [
            np.abs(a - ref).mean((1, 2, 3)) for a in (images, images[:, ::-1, ::-1])
        ]
        images = np.where(
            (distance[0] < distance[1])[:, None, None, None],
            images,
            images[:, ::-1, ::-1],
        )
        ref = np.median(images, axis=0)
    bg = np.median(ref[0], axis=0)
    span = np.linalg.norm(ref - bg, axis=2)
    if span.max() == 0:
        return []
    _, mask = cv.threshold(np.uint8(255 * span / span.max()), 0, 1, cv.THRESH_OTSU)
    bank = []
    for angle in np.linspace(0, 360, steps, endpoint=False):
        affine = cv.getRotationMatrix2D((center, center), angle, 1)
        shape = cv.warpAffine(mask, affine, (size, size))
        color = cv.warpAffine(ref, affine, (size, size))
        if shape.any():
            bank.append((shape, color))
    return bank


def match(image, allowed, bank):
    """Find a normal part with high color agreement in the active region."""
    best = (-np.inf, None)
    x = image.astype("f")
    squared = (x * x).sum(2)
    allowed = allowed.astype("f")
    for shape, color in bank:
        # Mean squared error on template foreground, excluding the neighbors.
        weight = shape.astype("f")
        area = weight.sum()
        cost = cv.matchTemplate(squared, weight, cv.TM_CCORR)
        cost -= 2 * cv.matchTemplate(x, color * weight[:, :, None], cv.TM_CCORR)
        cost += ((color * color).sum(2) * weight).sum()
        cover = cv.matchTemplate(allowed, weight, cv.TM_CCORR)
        score = cover / area - cost / (area * 255**2)
        _, peak, _, (u, v) = cv.minMaxLoc(score)
        if peak > best[0]:
            component = np.zeros_like(allowed)
            component[v : v + shape.shape[0], u : u + shape.shape[1]] = shape > 0
            best = (peak, component)
    return best


def explain(image, region, bank):
    margin = bank[0][0].shape[0] // 2
    y, x = np.where(region)
    z = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
    im = cv.copyMakeBorder(
        image[z], margin, margin, margin, margin, cv.BORDER_REPLICATE
    )
    allowed = np.pad(region[z], margin)
    first, component = match(im, allowed, bank)
    if component is None:
        return None
    removal = cv.dilate(component.astype("uint8"), np.ones((7, 7), np.uint8)) > 0
    second, _ = match(im, allowed & ~removal, bank)
    result = np.zeros_like(region)
    result[z] = removal[margin:-margin, margin:-margin]
    return first, second, result


def calibrate(mass, val, bank):
    scores = []
    assignment = mass.assignments["learned"]
    for i, im in enumerate(val):
        offset, values = mass.features(im)
        labels, _ = assignment.observe(offset, values)
        region = (labels == 1 + i % len(assignment.typical)) & (values > 0)
        if region.any():
            scores.append(explain(im, region, bank)[0])
    if not scores:
        return None
    return [float(np.quantile(scores, q)) for q in (0, 0.05, 0.1)]


def largest(mask):
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("uint8"))
    return labels == (1 + stats[1:, 4].argmax()) if len(stats) > 1 else mask


def proposals(net, bank, image, region):
    first, second, remove = explain(image, region, bank)
    remaining = region & ~remove
    neural = cv.resize(net.raw(image), image.shape[1::-1]) > 0
    return (
        first,
        second,
        {
            "remaining": remaining,
            "largest": largest(remaining),
            "neural": remaining & neural,
            "part": largest(remaining & neural),
        },
    )


def limit_for(limits, factor=1.5):
    """Allow extra mismatch when two adjacent parts overlap."""
    return 1 - factor * (1 - limits[0])


class VisibleSurplus:
    def __init__(self, counts, net, bank, limits):
        self.counts = counts
        self.net = net
        self.bank = bank
        self.limits = limits

    @classmethod
    def learn(cls, counts, train, val, seed):
        net = fit_parts(train, counts.mass.table, seed)
        samples = aligned_samples(train, net)
        if samples is None:
            return None
        bank = templates(samples)
        if not bank:
            return None
        limits = calibrate(counts.mass, val, bank)
        return cls(counts, net, bank, limits) if limits else None

    def observe(self, image):
        from .mass_count import classify

        mass = self.counts.mass
        off, values = mass.features(image)
        labels, ratios = mass.assignments["learned"].observe(off, values)
        c = classify(self.counts.net, ratios)
        if (c == 2).sum() != 1 or (c == 0).any():
            return None
        region = (labels == c.argmax() + 1) & (values > 0)
        first, second, options = proposals(self.net, self.bank, image, region)
        return first, second, dict(options, original=region)

    def predict(self, image, prior):
        record = self.observe(image)
        if record is None:
            return prior
        first, second, masks = record
        if not np.array_equal(prior, masks["original"]):
            return prior
        if first >= limit_for(self.limits) > second and masks["part"].any():
            return masks["part"]
        return prior


class SurplusFallback:
    @classmethod
    def learn(cls, train, val, seed):
        from .stable_detail import DetailFallback

        self = cls()
        self.prior = DetailFallback.learn(train, val, seed)
        composition = self.prior.composition
        self.surplus = (
            VisibleSurplus.learn(composition.model, train, val, seed)
            if composition.route == "repeated"
            else None
        )
        return self

    def predict(self, image):
        prior = self.prior.predict(image)
        return (
            self.surplus.predict(image, prior)
            if self.surplus is not None and prior.any()
            else prior
        )
