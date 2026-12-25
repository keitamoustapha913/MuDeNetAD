"""Learn where an external link should be visible inside its two endpoints."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .contact_confidence import Confidence, features
from .span_range import supports


def observe(gap, image, row):
    frame, mask = gap.sample(image, row)
    lo, hi = gap.span.bounds
    radius = frame.half / 2
    v, u = np.mgrid[-1.6:1.6:65j, -1:0.18:25j]
    points = []
    for j, w in enumerate((mask[:, lo : lo + 10], mask[:, hi - 10 : hi])):
        center = frame.origin + j * frame.axis
        axis = frame.axis / np.linalg.norm(frame.axis) * (1 - 2 * j)
        grid = center + (axis * u[..., None] + frame.normal * v[..., None]) * radius
        a = cv.remap(image, np.float32(grid), None, cv.INTER_LINEAR)
        y = np.median(np.where(w)[0]) - frame.half if w.any() else np.nan
        points.append((a, y / radius * 20 + 32))
    return frame, mask, points


def tensors(points):
    x, y = zip(*points, strict=True)
    return torch.from_numpy(np.stack(x)).permute(
        0, 3, 1, 2
    ).float() / 128 - 1, torch.tensor(y).float()


def fit(x, y, seed, *, regularize=True, steps=650):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Conv2d(3, 12, 3, padding=(1, 0)),
            nn.SiLU(),
            nn.Conv2d(12, 16, 5, (1, 2), padding=(2, 0)),
            nn.SiLU(),
            nn.Conv2d(16, 12, 3, padding=(1, 0)),
            nn.SiLU(),
            nn.Conv2d(12, 1, (3, 8), padding=(1, 0)),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        target = torch.exp(-0.5 * ((torch.arange(65) - y[:, None]) / 3) ** 2)
        for i in range(steps):
            idx = torch.randint(len(x), (16,))
            v = x[idx]
            t = target[idx]
            if i % 2:
                v, t = v.flip(2), t.flip(1)
            z = net(v)[:, 0, :, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(z, t)
            if regularize:
                mass = z.sigmoid().sum(1)
                loss = (
                    loss
                    + 0.2 * nn.functional.softplus(1 - z.amax(1)).mean()
                    + 0.02 * ((mass - 7) / 3).square().mean()
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def response(net, x):
    return torch.cat(
        [
            (net(v)[:, 0, :, 0] + net(v.flip(2))[:, 0, :, 0].flip(1)) / 2
            for v in x.split(16)
        ]
    )


def interval(net, x):
    """Estimate the horizontal extent that supports a normal internal peak."""
    base = response(net, x).amax(1)
    effects = []
    for j in range(x.shape[-1]):
        a = x.clone()
        a[:, :, :, j] = x[:, :, :, j].mean(2, keepdim=True)
        effects.append(float((base - response(net, a).amax(1)).mean()))
    weights = np.maximum(effects, 0)
    if weights.sum() == 0:
        return None
    lo, hi = np.searchsorted(np.cumsum(weights), weights.sum() * np.array([0.2, 0.8]))
    return np.linspace(-1, 0.18, 25)[[lo, hi]]


def location(mids, side, other):
    return mids[side] + other - mids[1 - side]


def render(frame, side, offset, extent, width, shape):
    axis = frame.axis / np.linalg.norm(frame.axis) * (1 - 2 * side)
    center = frame.origin + side * frame.axis + frame.normal * offset
    points = [
        center + axis * x + frame.normal * y * width / 2
        for x, y in [(extent[0], -1), (extent[0], 1), (extent[1], 1), (extent[1], -1)]
    ]
    mask = np.zeros(shape, "uint8")
    cv.fillConvexPoly(mask, np.rint(points).astype("i"), 1)
    return mask > 0


@dataclass
class InnerContact:
    gap: object
    net: nn.Module
    extent: np.ndarray
    validation: dict
    pairs: np.ndarray
    confidence: Confidence
    peak_only: Confidence

    @classmethod
    def learn(cls, gap, train, val, rows, seed, *, regularize=True, shuffle=False):
        def collect(images, key):
            return tensors(
                [
                    item
                    for im, row in zip(images, rows[key], strict=True)
                    for item in observe(gap, im, row)[2]
                ]
            )

        x, y = collect(train, "train")
        if not torch.isfinite(y).all():
            return None
        if shuffle:
            y = y[np.random.default_rng(seed).permutation(len(y))]
        net = fit(x, y, seed, regularize=regularize)
        u, t = collect(val, "val")
        z = response(net, u)
        scores, idx = z.max(1)
        extent = interval(net, x[::6])
        if extent is None:
            return None
        report = {
            "negative": int((scores < 0).sum()),
            "total": len(t),
            "median_error": float((idx - t).abs().median()),
            "floor": float(scores.min()),
        }
        endpoints = [supports(mask, gap.span.bounds) for mask in gap.span.samples]
        if any(end is None for end in endpoints) or not torch.isfinite(t).all():
            return None
        endpoints = np.stack(endpoints)
        profiles = response(net, x).numpy()
        predicted = (profiles.argmax(1).reshape(-1, 2) - 32) * gap.span.half / 40
        offsets = predicted - (endpoints[:, :, 1] - gap.span.half)
        pairs = np.stack([endpoints[:, :, 0], offsets[:, ::-1], offsets], 2).reshape(
            -1, 3
        )
        return cls(
            gap,
            net,
            extent * gap.span.half / 2,
            report,
            pairs,
            Confidence.learn(profiles, z.numpy()),
            Confidence.learn(profiles, z.numpy(), peak_only=True),
        )

    def proposals(self, image, row):
        scores, masks, _ = self.assess(image, row)
        return scores, masks

    def assess(self, image, row):
        frame, mask, points = observe(self.gap, image, row)
        z = response(self.net, tensors(points)[0])
        score, idx = z.max(1)
        ends = supports(mask, self.gap.span.bounds)
        out = {}
        if ends is not None and (score < 0).sum() == 1:
            side = int(score.argmin())
            mid = ends[:, 1] - frame.half
            peak = (idx.numpy() - 32) * frame.half / 40
            y = location(mid, side, peak[1 - side])
            expected = estimate(self.pairs, ends[side, 0], y - mid[side]) + mid[side]
            for name, value in [
                ("partner", y),
                ("own", peak[side]),
                ("center", mid[side]),
                ("expected", expected),
            ]:
                out[name] = render(
                    frame, side, value, self.extent, self.gap.width, image.shape[:2]
                )
            for k, value in [("expected", expected), ("partner", y)]:
                extra = track(self.gap, frame, mask, side, value, image.shape[:2])
                out[k + "_track"] = out[k] | extra
        return score.tolist(), out, features(z.numpy())


def estimate(pairs, height, offset):
    """Retrieve similar normal opposite contacts and predict the local offset."""
    d = ((pairs[:, :2] - [height, offset]) / pairs[:, :2].std(0).clip(1)) ** 2
    return np.median(pairs[d.sum(1).argsort()[: round(np.sqrt(len(pairs)))], 2])


def track(gap, frame, mask, side, y, shape):
    plane = mask[:, :: 1 - 2 * side]
    width = gap.width
    stop = gap.span.bounds[0] if not side else 161 - gap.span.bounds[1]
    end = min(80, stop * 3)
    center = y + frame.half
    x = np.arange(len(mask))[:, None]
    out = np.zeros_like(plane)
    broad = np.flatnonzero(plane[:, : round(stop * 1.5)].sum(0) > width * 2)
    start = int(broad[-1] + 1) if len(broad) else stop
    path = plane[:, start:end]
    cols = np.flatnonzero(path.sum(0) >= width * 0.5)
    if not len(cols):
        return np.zeros(shape, bool)
    first = cols[0]
    tip = np.median(np.where(path[:, first : first + 3])[0])
    if first >= 1:
        mid = np.linspace(center, tip, first + 1)
        out[:, start - 1 : start + first] = abs(x - mid) <= width / 2
    else:
        for i in range(start, end):
            v = np.where(plane[:, i])[0]
            if len(v) > width * 2 or len(v) and abs(np.median(v) - center) < width:
                break
            out[:, i] = plane[:, i] | (abs(x[:, 0] - center) <= width / 2)
    return frame.project(shape, out[:, :: 1 - 2 * side])


def confident(scores, margin=1.0):
    """Require opposite evidence beyond the peak margin used during training."""
    return min(scores) < -margin and max(scores) > margin


def reliable(validation):
    """Require a visible peak and useful localization on normal endpoint pairs."""
    return (
        validation["negative"] <= 0.05 * validation["total"]
        and validation["median_error"] < 3
    )


@dataclass
class ContactDetector:
    prior: object
    detector: object = None
    model: InnerContact | None = None

    @classmethod
    def learn(cls, train, val, seed=42):
        from .crease_context import CreaseDetector
        from .join_extent import JoinDetector

        prior = CreaseDetector.learn(train, val, seed)
        stage = prior
        while not isinstance(stage, JoinDetector):
            stage = stage.prior
        if stage.model is None:
            return cls(prior)
        rows = {
            k: np.stack([np.column_stack(stage.detector.locate(im)) for im in images])
            for k, images in (("train", train), ("val", val))
        }
        model = InnerContact.learn(stage.model.gap, train, val, rows, seed)
        if model is None or not reliable(model.validation):
            return cls(prior)
        return cls(prior, stage.detector, model)

    def predict(self, image):
        before = self.prior.predict(image)
        if self.model is None or before.any():
            return before
        row = np.column_stack(self.detector.locate(image))
        _, masks, values = self.model.assess(image, row)
        if "expected_track" in masks and self.model.confidence.missing(values):
            return masks["expected_track"]
        return before
