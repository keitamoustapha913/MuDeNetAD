"""Learn occupied pixels from recurring components in normal mobile inventories."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from normal_parts import mobile_counts as mobile
from normal_parts import mobile_spectrum as spectrum
from normal_parts.live_mobile import gray


def contours(image, level, sign, centers):
    bright = image if sign == 1 else 255 - image
    binary = np.uint8(bright > level)
    out = np.zeros_like(binary)
    for c in cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        if any(
            cv.pointPolygonTest(c, (float(x), float(y)), False) >= 0 for x, y in centers
        ):
            cv.drawContours(out, [c], 0, 1, -1)
    return out


def examples(small, spec, discovery):
    level, _, pairs = discovery
    for i, parts in pairs.items():
        im = small[i]
        points = mobile.candidates(im, spec)
        if len(points) != spec[4]:
            continue
        centers = [*points, *[row[:2] for row in parts]]
        target = contours(im, level, spec[1], centers)
        if target.any():
            yield im, target


def network():
    layers = []
    channels = 1
    for d in (1, 2, 4, 8, 4, 2, 1):
        layers.extend([nn.Conv2d(channels, 12, 3, padding=d, dilation=d), nn.SiLU()])
        channels = 12
    return nn.Sequential(*layers, nn.Conv2d(channels, 1, 1))


@torch.random.fork_rng(devices=[])
def train(rows, seed, steps=300):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    images, targets = map(np.stack, zip(*rows, strict=True))
    positives = np.column_stack(np.where(targets))
    n, h, w = images.shape
    for _ in range(steps):
        b, y, x = positives[rng.integers(len(positives), size=10)].T.copy()
        b[:5] = rng.integers(n, size=5)
        y[:5] = rng.integers(h, size=5)
        x[:5] = rng.integers(w, size=5)
        i = (
            b[:, None, None],
            (y[:, None, None] + np.arange(-24, 24)[:, None]).clip(0, h - 1),
            (x[:, None, None] + np.arange(-24, 24)).clip(0, w - 1),
        )
        obs = torch.from_numpy(images[i]).float()[:, None] / 127.5 - 1
        truth = torch.from_numpy(targets[i]).float()[:, None]
        pred = model(obs)
        loss = nn.functional.binary_cross_entropy_with_logits(pred, truth)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def interior(image):
    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]]).astype(
        float
    )
    median = np.median(border)
    level = median + 6 * np.median(abs(border - median))
    c = cv.findContours(
        np.uint8(cv.blur(image, (5, 5)) > level),
        cv.RETR_EXTERNAL,
        cv.CHAIN_APPROX_SIMPLE,
    )[0]
    if not c:
        return np.ones(image.shape, bool)
    return (
        cv.drawContours(np.zeros_like(image), [max(c, key=cv.contourArea)], 0, 1, -1)
        > 0
    )


@dataclass
class Vacancy:
    margin: np.ndarray
    model: nn.Module

    @classmethod
    def prepare(cls, images):
        small = np.stack([mobile.gray_image(im) for im in images])
        spec = mobile.discover(small[:64])
        if len(spec) < 6:
            return None
        discovery = spectrum.discover(small, spec)
        if discovery is None:
            return None
        margin = spectrum.margins(small, np.stack([gray(im) for im in images]), spec)
        rows = list(examples(small, spec, discovery))
        if margin is None or len(rows) < 12:
            return None
        return margin, rows

    def region(self, image):
        raw = gray(image)
        box = spectrum.geometry(raw)
        return None if box is None else spectrum.enclosure(raw.shape, box, self.margin)

    @torch.no_grad()
    def occupied(self, image):
        im = torch.from_numpy(mobile.gray_image(image)).float() / 127.5 - 1
        prob = self.model(im[None, None])[0, 0].sigmoid().numpy()
        return cv.resize(prob, image.shape[1::-1]) > 0.5

    def predict(self, image, prior):
        if not prior.any():
            return prior
        region = self.region(image)
        if region is None or not np.array_equal(prior, region):
            return prior
        return region & interior(gray(image)) & ~self.occupied(image)
