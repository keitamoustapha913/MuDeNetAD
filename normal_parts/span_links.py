"""Learn shared attachment states and cross-view compatibility from normal spans."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize

from .code_pixels import Support, bins
from .context_absence import complete, envelope
from .material_span import Span


def measurements(frame, image, mask, bounds):
    lo, hi = bounds
    step = max(1, (hi - lo) // 24)
    ends = []
    for part, stop in [(mask, lo), (mask[:, ::-1], mask.shape[1] - hi)]:
        ys = np.where(part[:, : stop - 2])[0]
        if not len(ys):
            return None
        a, b = np.percentile(ys, [1, 99])
        mid = (a + b) / 2
        offsets = []
        for j in range(8):
            pos = stop + round(j * step / 2)
            y = np.where(part[:, pos : pos + step])[0]
            offsets.append(np.median(y) - mid if len(y) else 0.0)
        ends.append([b - a + 1, mid, *offsets])
    margin = (hi - lo) // 6
    y, x = np.where(mask[:, lo + margin : hi - margin])
    if not len(x):
        return None
    xy = (
        frame.origin
        + (x[:, None] + lo + margin) * frame.axis / 160
        + (y[:, None] - frame.half) * frame.normal
    )
    u, v = np.rint(xy).astype(int).T
    color = np.median(
        image[v.clip(0, len(image) - 1), u.clip(0, image.shape[1] - 1)], 0
    )
    return np.array(ends), color


@dataclass
class Embed:
    mean: torch.Tensor
    scale: torch.Tensor
    net: nn.Module

    @classmethod
    def make(cls, z):
        return cls(
            z.mean(0),
            z.std(0).clamp_min(0.01),
            nn.Sequential(
                nn.Linear(z.shape[1], 32),
                nn.SiLU(),
                nn.Linear(32, 32),
                nn.SiLU(),
                nn.Linear(32, 8),
            ),
        )

    def __call__(self, z):
        return normalize(
            self.net(
                (torch.as_tensor(z, dtype=torch.float32) - self.mean) / self.scale
            ),
            dim=-1,
        )


@dataclass
class Link:
    left: Embed
    right: Embed
    minimum: float
    retrieval: float

    @classmethod
    def fit(cls, a, b, val_a, val_b, seed, *, shared=False, shuffle=False):
        if shuffle:
            b = np.random.default_rng(seed).permutation(b)
        x, y = [torch.tensor(z, dtype=torch.float32) for z in (a, b)]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            left = Embed.make(torch.cat([x, y]) if shared else x)
            right = left if shared else Embed.make(y)
            params = list(left.net.parameters())
            if not shared:
                params.extend(right.net.parameters())
            opt = torch.optim.AdamW(params, lr=0.01)
            for _ in range(400):
                ids = torch.randint(len(x), (128,))
                score = (left(x[ids]) @ right(y[ids]).T) * 6
                loss = (
                    0.5 * (score.logsumexp(0) + score.logsumexp(1)).mean()
                    - score.diag().mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            s = left(val_a) @ right(val_b).T
            retrieval = float((s.diag() - s.mean(1)).mean())
            floor = float(min(s.diag().min(), (left(x) * right(y)).sum(1).min()))
        return cls(left, right, floor, retrieval)

    @torch.no_grad()
    def compatible(self, a, b):
        return (
            self.minimum <= 0
            or self.retrieval <= 0
            or float(self.left(a) @ self.right(b)) >= self.minimum
        )


def choose_position(views):
    # Favor the most reproducible position measurement on paired normal views.
    diff = views[:, 0, 2:-2] - views[:, 1, 2:-2]
    return (
        int(
            np.argmax(
                views[:, :, 2:-2].std((0, 1)) / np.maximum(np.abs(diff).max(0), 1)
            )
        )
        + 2
    )


def features(ends, index):
    return np.stack(
        [ends[..., 0], np.median(ends[..., index : index + 3], axis=-1)], axis=-1
    )


@dataclass
class SpanLinks:
    span: object
    views: np.ndarray
    colors: np.ndarray
    position: int
    agreement: Link
    identity: Link
    known_color: Support
    known_size: Support

    @classmethod
    def learn(cls, span, train, val, rows, seed, *, shuffle=False):
        def collect(ims, key):
            result = []
            for im, row in zip(ims, rows[key], strict=True):
                frame = Span.locate(span.centers, row[:-1, :2], span.half)
                mask = frame.sample(span.colors[bins(im)])
                item = measurements(frame, im, mask, span.bounds)
                if item is None:
                    return None
                result.append(item)
            return tuple(map(np.stack, zip(*result, strict=True)))

        training = collect(train, "train")
        held = collect(val, "val")
        if training is None or held is None:
            return None
        views, colors = training
        checks, other = held
        index = choose_position(views)
        x = features(views, index)
        u = features(checks, index)
        agreement = Link.fit(
            x[:, 0], x[:, 1], u[:, 0], u[:, 1], seed, shared=True, shuffle=shuffle
        )
        identity = Link.fit(
            views[:, :, 0].reshape(-1, 1),
            colors.repeat(2, axis=0),
            checks[:, :, 0].reshape(-1, 1),
            other.repeat(2, axis=0),
            seed,
            shuffle=shuffle,
        )
        return cls(
            span,
            views,
            colors,
            index,
            agreement,
            identity,
            Support.learn(colors, other),
            Support.learn(
                views[:, :, 0].reshape(-1, 1), checks[:, :, 0].reshape(-1, 1)
            ),
        )

    @torch.no_grad()
    def prior_paths(self, ends, *, learned=False):
        span = self.span
        lo, hi = span.bounds
        count = round(np.sqrt(len(self.views)))
        x = features(self.views, self.position)
        z = features(ends, self.position)
        d = (((x - z) / x.std(0).clip(1)) ** 2).sum(2)
        out = np.zeros_like(span.samples[0])
        v, u = np.mgrid[: len(out), lo:hi]
        for side, distance in enumerate(d.T):
            ids = distance.argsort()[:count]
            if learned:
                query = self.agreement.left(z[side])
                similarity = (self.agreement.right(x[:, 1 - side]) @ query).numpy()
                ids = np.flatnonzero(similarity >= self.agreement.minimum)
                if not len(ids):
                    ids = np.array([similarity.argmax()])
            frequency = np.zeros(v.shape, np.int32)
            for i in ids:
                a, b = self.views[i, :, 1] - ends[:, 1]
                grid = v + a + (b - a) * u / 160
                frequency += cv.remap(
                    np.uint8(span.samples[i]),
                    np.float32(u),
                    np.float32(grid),
                    cv.INTER_NEAREST,
                )
            out[:, lo:hi] |= envelope(frequency)
        return out

    def expected_size(self, color):
        ids = np.linalg.norm(self.colors - color, axis=1).argsort()[
            : round(np.sqrt(len(self.colors)))
        ]
        return np.median(self.views[ids, :, 0], axis=0)

    def change(self, frame, ends, color, image, mask, repairs=None):
        lo, hi = self.span.bounds
        expected = self.expected_size(color)
        if repairs is not None:
            return repairs.predict(self, frame, ends, image, mask, expected)
        observed = mask.copy()
        observed[:, :lo] = False
        observed[:, hi:] = False
        out = frame.project(image.shape[:2], observed)
        for i, (width, mid, *_) in enumerate(ends):
            center = frame.origin + i * frame.axis + (mid - frame.half) * frame.normal
            half = (lo if i == 0 else mask.shape[1] - hi) / 160 * frame.axis
            for sign in (-1, 1):
                a = center + sign * width / 2 * frame.normal
                b = center + sign * expected[i] / 2 * frame.normal
                polygon = np.rint([a - half, a + half, b + half, b - half]).astype(
                    np.int32
                )
                cv.fillConvexPoly(out.view(np.uint8), polygon, 1)
        return out

    def inspect(
        self, image, row, threshold, *, guard=True, repairs=None, confirm=False
    ):
        if not complete(row[:-1, 2], threshold):
            return None
        frame = Span.locate(self.span.centers, row[:-1, :2], self.span.half)
        mask = frame.sample(self.span.colors[bins(image)])
        lo, hi = self.span.bounds
        w = np.median(mask[:, lo:hi].sum(0))
        if not self.span.width[0] <= w <= self.span.width[1]:
            return None
        item = measurements(frame, image, mask, self.span.bounds)
        if item is None:
            return None
        ends, color = item
        if guard and (
            not self.known_color.accepts(color)
            or not all(self.known_size.accepts(e[:1]) for e in ends)
            or row[-1, 2] >= threshold
        ):
            return None
        a, b = features(ends, self.position)
        mismatch = not all(self.identity.compatible(e[:1], color) for e in ends)
        if mismatch and (
            not confirm
            or repairs is None
            or np.max(abs(ends[:, 0] - self.expected_size(color))) > repairs.tolerance
        ):
            return "identity", self.change(frame, ends, color, image, mask, repairs)
        if not self.agreement.compatible(a, b):
            return "position", frame.project(
                image.shape[:2], self.prior_paths(ends, learned=repairs is not None)
            )
        return None
