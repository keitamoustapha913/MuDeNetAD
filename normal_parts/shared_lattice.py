"""Find interruptions in a repeating texture learned from intact scenes."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_strand as previous


def energy(im):
    """Normalized autocorrelation of the fine detail in a grayscale image."""
    a = im.astype("f")
    a -= cv.GaussianBlur(a, (0, 0), 5)
    f = cv.dft(a, flags=cv.DFT_COMPLEX_OUTPUT)
    z = cv.idft(cv.mulSpectrums(f, f, 0, conjB=True), flags=cv.DFT_REAL_OUTPUT)
    return np.fft.fftshift(z) / max(float(z[0, 0]), 1e-6)


def discover(images):
    """Keep distinct directions of strong repetition, ignoring mirrored peaks."""
    if not len(images) or min(images[0].shape[:2]) < 128:
        return []
    step = max(1, len(images) // 16)
    field = np.mean(
        [energy(cv.cvtColor(im, cv.COLOR_BGR2GRAY)) for im in images[::step]], 0
    )
    y, x = np.where((field == cv.dilate(field, np.ones((9, 9), "B"))) & (field > 0.5))
    h, w = np.array(field.shape) // 2
    peaks = []
    for i, j in zip(y, x, strict=True):
        u, v = int(j - w), int(i - h)
        if (u > 0 or (u == 0 and v > 0)) and 5 <= np.hypot(u, v) <= 32:
            peaks.append((field[i, j], u, v))
    offsets = [(u, v) for _, u, v in sorted(peaks, reverse=True)[:3]]
    if len(offsets) < 2 or np.linalg.matrix_rank(offsets) < 2:
        return []
    return offsets


def pattern(im, offsets):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    if not offsets:
        return np.dstack([g, np.zeros_like(g), np.zeros_like(g), np.ptp(im, 2)]).astype(
            "f"
        )
    a = []
    for u, v in offsets:
        for sign in (1, -1):
            b = np.roll(g, (sign * v, sign * u), (0, 1))
            a.append(b)
    ref = np.median(a, 0)
    return np.dstack([g, ref, abs(g - ref), np.ptp(im, 2)]).astype("f")


def reduce(a):
    return cv.resize(a, None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA)


def perturb(im, rng):
    h, w = im.shape[:2]
    mask = np.zeros((h, w), "B")
    x, y = rng.integers(30, [w - 30, h - 30])
    angle = rng.uniform(0, 180)
    dims = tuple(map(int, rng.integers(8, 40, size=2)))
    if rng.random() < 0.5:
        cv.ellipse(mask, (int(x), int(y)), dims, angle, 0, 360, 1, -1)
    else:
        corners = cv.boxPoints(
            ((float(x), float(y)), tuple(float(v * 2) for v in dims), angle)
        )
        cv.fillConvexPoly(mask, corners.astype("i"), 1)
    alpha = cv.GaussianBlur(mask.astype("f"), (0, 0), rng.uniform(0.5, 2))[
        ..., None
    ] * rng.uniform(0.75, 1)
    base = rng.uniform(20, 240)
    patch = (
        base
        + cv.resize(rng.standard_normal((12, 12)).astype("f"), (w, h))[..., None]
        * rng.uniform(0, 55)
        + rng.normal(0, 14, 3)
    )
    return np.clip(im * (1 - alpha) + patch * alpha, 0, 255).astype("B"), mask


def features(im, offsets, normal):
    return np.dstack([reduce(pattern(im, offsets)), normal]).transpose(2, 0, 1) / 100


@torch.random.fork_rng(devices=[])
def train(images, offsets, normal, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    xx = []
    yy = []
    for im in images:
        for j in range(4):
            h, w = im.shape[:2]
            y, x = rng.integers([0, 0], [(h - 128) // 2 + 1, (w - 128) // 2 + 1])
            crop = im[2 * y : 2 * y + 128, 2 * x : 2 * x + 128]
            patch, m = perturb(crop, rng)
            if not j:
                patch = crop
                m[:] = 0
            xx.append(features(patch, offsets, normal[y : y + 64, x : x + 64]))
            yy.append(reduce(m.astype("f")))
    x = torch.from_numpy(np.stack(xx))
    y = torch.from_numpy(np.stack(yy))
    net = nn.Sequential(
        nn.Conv2d(x.shape[1], 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=4, dilation=4),
        nn.SiLU(),
        nn.Conv2d(12, 1, 3, padding=1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for j in range(350):
        i = torch.randint(len(x), (8,))
        pred = net(x[i])[:, 0, 10:-10, 10:-10]
        loss = nn.functional.binary_cross_entropy_with_logits(
            pred, y[i, 10:-10, 10:-10]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def response(im, offsets, normal, net):
    z = net(torch.from_numpy(features(im, offsets, normal)[None]))[0, 0].numpy()
    return z


def area_map(mask, margin=0):
    """Return each component's pixel count, suppressing incomplete neighborhoods."""
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("B"))
    x, y, w, h, size = stats.T
    valid = (
        (x >= margin)
        & (y >= margin)
        & (x + w <= mask.shape[1] - margin)
        & (y + h <= mask.shape[0] - margin)
    )
    valid[0] = False
    return np.where(valid, size, 0)[labels]


@dataclass
class Lattice:
    offsets: list
    normal: np.ndarray
    net: nn.Module
    familiar: np.ndarray
    raw_limit: int
    limit: int
    margin: int

    @classmethod
    def learn(cls, images, valid, seed, *, plain=False):
        directions = discover(images)
        if not directions or not len(valid):
            return None
        # The largest displacement plus the network's eight-cell receptive radius.
        margin = int(np.ceil(np.max(np.abs(directions)) / 2)) + 8
        offsets = [] if plain else directions
        normal = np.mean([reduce(pattern(im, offsets))[:, :, 2:] for im in images], 0)
        net = train(images, offsets, normal, seed)
        masks = [response(im, offsets, normal, net) > 0 for im in [*images, *valid]]
        familiar = np.any(masks[: len(images)], 0)
        # Keep edge cases in calibration for the comparison with unrestricted growth.
        raw_limit = max(int(area_map(m).max()) for m in masks)
        limit = max(int(area_map(m & ~familiar).max()) for m in masks)
        return cls(offsets, normal, net, familiar, raw_limit, limit, margin)

    def options(self, image, prior):
        out = dict.fromkeys(("prior", "raw", "unrestricted", "joint"), prior)
        if prior.any():
            return out
        active = response(image, self.offsets, self.normal, self.net) > 0
        novel = active & ~self.familiar
        for key, mask, edge, limit in [
            ("raw", active, self.margin, self.raw_limit),
            ("unrestricted", novel, 0, self.limit),
            ("joint", novel, self.margin, self.limit),
        ]:
            accepted = area_map(mask, edge) > limit
            out[key] = cv.resize(accepted.astype("f"), image.shape[1::-1]) > 0.5
        return out


@dataclass
class Inspector:
    base: previous.Inspector
    lattice: Lattice | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            Lattice.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.lattice is None
            else self.lattice.options(image, prior)["joint"]
        )
