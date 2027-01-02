"""Find locally aligned repeating textures beyond the healthy range at each frequency."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import shared_rails as previous

SIDE = 32
STEP = 8
BANDS = range(3, 14)


def spectrum(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
    a = torch.from_numpy(gray - cv.GaussianBlur(gray, (0, 0), 2))
    cells = a.unfold(0, SIDE, STEP).unfold(1, SIDE, STEP)
    win = torch.hann_window(SIDE, periodic=False)
    power = torch.fft.rfft2(cells * (win[:, None] * win[None, :])).abs().square()
    yy = torch.fft.fftfreq(SIDE) * SIDE
    xx = torch.arange(SIDE // 2 + 1)
    power[..., torch.hypot(yy[:, None], xx) < BANDS.start] = 0
    flat = power.flatten(2)
    peak, idx = flat.max(-1)
    y = yy[idx // len(xx)]
    x = xx[idx % len(xx)]
    return torch.stack(
        [
            torch.hypot(x, y),
            torch.atan2(y, x),
            peak / (flat.sum(-1) + 1),
            torch.sqrt(peak) / 128,
        ],
        -1,
    ).numpy()


@dataclass
class Pattern:
    band: int
    score: float
    center: np.ndarray
    axes: np.ndarray
    offsets: np.ndarray


def clusters(
    field, depth, width, *, peak=0.105, amplitude=3, bands=BANDS, minimum=3, coherence=0
):
    h, w = field.shape[:2]
    region = depth[SIDE // 2 :: STEP, SIDE // 2 :: STEP][:h, :w] > width
    valid = (field[:, :, 2] > peak) & (field[:, :, 3] > amplitude) & region
    for band in bands:
        active = valid & (abs(field[:, :, 0] - band) <= 0.5)
        _, labels, stats, _ = cv.connectedComponentsWithStats(active.astype("B"))
        for j in np.flatnonzero(stats[1:, 4] >= minimum) + 1:
            y, x = np.where(labels == j)
            samples = field[y, x]
            # Opposite directions describe the same axis.
            direction = np.exp(2j * samples[:, 1]).mean()
            if abs(direction) < coherence:
                continue
            angle = np.angle(direction) / 2
            u = np.array([np.cos(angle), np.sin(angle)])
            axes = np.array([u, [-u[1], u[0]]])
            xy = np.c_[x, y] * STEP + SIDE // 2
            center = xy.mean(0)
            offsets = (xy - center) @ axes.T
            if np.ptp(offsets[:, 1]) > np.ptp(offsets[:, 0]) + STEP:
                continue
            score = float(np.sum(samples[:, 2]) * abs(direction) ** 2)
            yield Pattern(band, score, center, axes, offsets[:, 0])


def outlines(image, row, width):
    xx = np.arange(-width * 4, width * 4 + 1)
    coords = (
        row.center
        + np.arange(-width, width + 1)[:, None, None] * row.axes[1]
        + xx[:, None] * row.axes[0]
    )
    field = cv.remap(
        cv.cvtColor(image, cv.COLOR_BGR2GRAY), coords.astype("f"), None, cv.INTER_LINEAR
    ).astype("f")
    detail = abs(field - cv.GaussianBlur(field, (0, 0), 1.2))
    energy = cv.blur(detail[width * 2 // 3 : width * 4 // 3].mean(0)[:, None], (1, 7))[
        :, 0
    ]
    limit = np.median(energy[abs(xx) <= np.max(abs(row.offsets))]) * 0.35

    def paint(lo, hi, half):
        q = (
            np.array([[lo, -half], [hi, -half], [hi, half], [lo, half]]) @ row.axes
            + row.center
        )
        return (
            cv.fillConvexPoly(np.zeros(image.shape[:2], "B"), np.rint(q).astype("i"), 1)
            > 0
        )

    core = paint(row.offsets.min(), row.offsets.max(), width / 2)
    ends = []
    wide = np.zeros_like(core)
    for sign in (-1, 1):
        z = sign * xx
        start = (row.offsets * sign).max()
        end = z[(z > start) & (energy < limit)].min(initial=int(start + 2 * width))
        ends.append(end)
        if end - start > width:
            wide |= paint(sign * (end - width), sign * end, width * 0.8)
    extended = paint(-ends[0], ends[1], width / 2)
    return core, extended, extended | wide


@dataclass
class Rhythm:
    depth: np.ndarray
    width: int
    limits: np.ndarray

    @classmethod
    def learn(cls, rails, images, valid):
        if (
            rails is None
            or not len(images)
            or not len(valid)
            or min(rails.depth.shape) < SIDE
        ):
            return None
        limits = np.zeros(BANDS.stop)
        for image in [*images, *valid]:
            for row in clusters(spectrum(image), rails.depth, rails.width):
                limits[row.band] = max(limits[row.band], row.score)
        if not limits.any():
            return None
        return cls(rails.depth, rails.width, np.maximum(0.4, 1.5 * limits))

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "core", "extended", "complete"), prior)
        if prior.any():
            return result
        rows = clusters(spectrum(image), self.depth, self.width)
        row = max(rows, key=lambda r: r.score / self.limits[r.band], default=None)
        if row is not None and row.score > self.limits[row.band]:
            result["core"], result["extended"], result["complete"] = outlines(
                image, row, self.width
            )
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    rhythm: Rhythm | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(base, Rhythm.learn(base.rails, images, valid))

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.rhythm is None
            else self.rhythm.options(image, prior)["complete"]
        )
