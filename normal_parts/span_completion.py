"""Predict a missing attachment from the surviving member of a learned pair."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .code_pixels import bins
from .material_span import Span
from .span_links import features, measurements


@dataclass
class Partner:
    net: nn.Module
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, pairs, seed, *, shuffle=False):
        mean = pairs.mean((0, 1))
        scale = pairs.std((0, 1)).clip(1)
        z = torch.tensor((pairs - mean) / scale, dtype=torch.float32)
        x = z.flatten(0, 1)
        y = z.flip(1).flatten(0, 1)
        if shuffle:
            y = y[np.random.default_rng(seed).permutation(len(y))]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 2))
            opt = torch.optim.AdamW(net.parameters(), lr=0.01)
            for _ in range(300):
                idx = torch.randint(len(x), (128,))
                loss = (net(x[idx]) - y[idx]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        return cls(net.eval(), mean, scale)

    @torch.no_grad()
    def predict(self, x):
        z = torch.tensor((x - self.mean) / self.scale, dtype=torch.float32)
        return self.net(z).numpy() * self.scale + self.mean


@dataclass
class Completion:
    links: object
    extent: tuple
    partner: Partner
    shuffled: Partner
    errors: np.ndarray
    background: float = -np.inf

    @classmethod
    def learn(cls, links, repairs, val, rows, seed):
        pairs = features(links.views, links.position)
        partner = Partner.fit(pairs, seed)
        shuffled = Partner.fit(pairs, seed, shuffle=True)
        checks = []
        span = links.span
        for image, row in zip(val, rows["val"], strict=True):
            frame = Span.locate(span.centers, row[:-1, :2], span.half)
            mask = frame.sample(span.colors[bins(image)])
            ends, _ = measurements(frame, image, mask, span.bounds)
            checks.append(features(ends, links.position))
        x = np.stack(checks)
        errors = np.stack(
            [
                np.mean((pred - x[:, ::-1]) ** 2, axis=(0, 1))
                for pred in (partner.predict(x), shuffled.predict(x), partner.mean)
            ]
        )
        if not (errors[0] < errors[2]).all():
            return None
        background = max(float(rows[k][:, -1, 2].max()) for k in ("train", "val"))
        return cls(links, repairs.extent, partner, shuffled, errors, background)

    def locate(self, image, point):
        span = self.links.span
        near = np.linalg.norm(span.centers - point, axis=1).argmin()
        axis = span.centers[1 - near] - span.centers[near]
        length = np.linalg.norm(axis)
        unit = axis / length
        normal = np.array([-unit[1], unit[0]])
        # Look past the usual distance to accommodate normal variation in length.
        v, u = np.mgrid[-span.half : span.half + 1, : round(length + span.half)]
        grid = point + u[..., None] * unit + v[..., None] * normal
        mask = (
            cv.remap(
                np.uint8(span.colors[bins(image)]),
                np.float32(grid),
                None,
                cv.INTER_NEAREST,
            )
            > 0
        )
        lo, hi = span.bounds
        stop = lo if near == 0 else 161 - hi
        step = max(1, (hi - lo) // 24)

        def band(a, b):
            return np.where(mask[:, round(length * a / 160) : round(length * b / 160)])[
                0
            ]

        ys = band(0, stop - 2)
        if not len(ys):
            return None
        low, high = np.percentile(ys, [1, 99])
        index = self.links.position - 2
        offsets = []
        for j in range(index, index + 3):
            start = stop + round(j * step / 2)
            line = band(start, start + step)
            if not len(line):
                return None
            offsets.append(np.median(line) - (low + high) / 2)
        # Discard isolated responses beyond the free end.
        width = np.mean(span.width)
        support = np.flatnonzero(mask.sum(0) >= width / 2)
        if not len(support) or support[-1] < length - span.half:
            return None
        end = support[-1]
        y = (
            np.median(np.where(mask[:, max(0, end - round(width)) : end + 1])[0])
            - span.half
        )
        tip = point + unit * end + normal * y
        return tip, unit, normal, np.array([high - low + 1, np.median(offsets)])

    def masks(self, image, row, threshold):
        visible = row[row[:, 2] >= threshold, :2]
        if len(visible) != 1:
            return {}
        found = self.locate(image, visible[0])
        if found is None:
            return {}
        tip, unit, normal, x = found
        extent = self.extent[1] - self.extent[0]
        output = {}
        for name, (size, offset) in (
            ("tip", self.partner.mean),
            ("permuted", self.shuffled.predict(x)),
            ("partner", self.partner.predict(x)),
        ):
            center = tip - normal * offset
            corners = [
                center + i * extent / 2 * unit + j * size / 2 * normal
                for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
            out = np.zeros(image.shape[:2], np.uint8)
            cv.fillConvexPoly(out, np.rint(corners).astype(np.int32), 1)
            output[name] = out > 0
        # A weak second response can still be stronger than every spare
        # detection on good images. Preserve the existing mask in that case.
        if np.sort(row[:, 2])[-2] <= self.background:
            output["vacant"] = output["partner"]
        return output
