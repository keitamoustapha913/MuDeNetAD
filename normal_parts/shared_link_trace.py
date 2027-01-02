"""Learn a grayscale path from colorful examples and check for local interruptions."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def strip(im, p):
    # Invert the orthogonal projection used by the pair detector.
    length = int((p.span - 1.4 * p.depth) / 2)
    radius = int(max(p.widths) * 0.8)
    if length < 10 or radius < 5:
        return None
    y, x = np.mgrid[-radius : radius + 1, -length : length + 1]
    u, v = p.along[0, 1] - p.along[0, 0], p.along[1, 0] - p.along[0, 0]
    a = x - p.along[0, 0]
    b = y - p.across[0, 0]
    xy = np.stack([u * a - v * b, v * a + u * b], -1).astype("f")
    small = cv.resize(im, p.along.shape[::-1], interpolation=cv.INTER_AREA)
    return cv.remap(small, xy, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT)


def features(pixels):
    gray = cv.cvtColor(pixels, cv.COLOR_BGR2GRAY).astype("f") / 255
    dx = abs(cv.Sobel(gray, cv.CV_32F, 1, 0)) / 4
    dy = abs(cv.Sobel(gray, cv.CV_32F, 0, 1)) / 4
    layers = []
    for size in [(7, 3), (9, 9)]:
        avg = cv.blur(gray, size)
        layers.extend(
            [
                cv.blur(dx, size),
                cv.blur(dy, size),
                np.sqrt(np.maximum(0, cv.blur(gray**2, size) - avg**2)),
            ]
        )
    return np.stack(layers, -1)


@torch.random.fork_rng(devices=[])
def classifier(strips, cut, seed, shuffle=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = []
    for pixels in strips:
        f = features(pixels)
        color = (np.ptp(pixels, axis=2) > 0.65 * cut).astype("B")
        inner = cv.erode(color, np.ones((3, 1), "B"))
        outer = cv.dilate(color, np.ones((11, 1), "B"))
        if not inner.any() or outer.all():
            continue
        for area in (outer == 0, inner > 0):
            ids = rng.choice(np.flatnonzero(area), 128)
            rows.append(f.reshape(-1, 6)[ids])
    if not rows:
        return None
    x = torch.from_numpy(np.stack(rows).reshape(-1, 6))
    y = (torch.arange(len(x)) // 128 % 2).float()
    net = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 1))
    if shuffle:
        y = y[torch.randperm(len(y))]
    opt = torch.optim.AdamW(net.parameters(), lr=0.025)
    for _ in range(400):
        ids = torch.randint(len(y), (512,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[ids]).flatten(), y[ids]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(pixels):
        return net(torch.from_numpy(features(pixels))).squeeze(-1).sigmoid().numpy()

    return predict


def trace(score):
    """Best path, moving at most one sample across at each step."""
    total = score[:, 0].copy()
    offsets = np.zeros(score.shape, "b")
    for j in range(1, score.shape[1]):
        prev = np.pad(total, 1, constant_values=-np.inf)
        choices = np.stack([prev[:-2] - 0.1, total, prev[2:] - 0.1])
        offsets[:, j] = choices.argmax(0) - 1
        total = score[:, j] + choices.max(0)
    path = np.empty(score.shape[1], int)
    path[-1] = total.argmax()
    for j in range(len(path) - 1, 0, -1):
        path[j - 1] = path[j] + offsets[path[j], j]
    return path


def analyze(pixels, predict):
    score = predict(pixels)
    path = trace(score)
    col = np.arange(len(path))
    color = np.median(pixels[path, col], axis=0) / 255
    return path, score[path, col].mean(), color


def gaps(pixels, cut):
    color = np.ptp(pixels, axis=2) > cut * 0.65
    valid = color.any(0)
    if valid.sum() < len(valid) / 2:
        return []
    y = np.where(color, np.arange(len(color))[:, None], 0).sum(0) / color.sum(0).clip(1)
    runs = np.flatnonzero(np.diff(np.r_[False, ~valid, False])).reshape(-1, 2)
    return [(lo, hi, y[lo - 1], y[hi]) for lo, hi in runs if lo > 0 and hi < len(y)]


def smoothness(pixels):
    return 1 - features(pixels)[:, :, 2]


def band(p, length, path, width):
    # The rectified strip is centered at zero in the pair frame.
    along = p.along + length // 2
    center = np.interp(along, np.arange(length), path)
    return (abs(p.along) <= (p.span - p.depth) / 2) & (
        abs(p.across - center) <= width / 2
    )


def interruption(p, pixels, cut, limit, width):
    detected = np.zeros(p.along.shape, bool)
    for lo, hi, left, right in gaps(pixels, cut):
        if hi - lo <= limit:
            continue
        pos = p.along + pixels.shape[1] // 2
        line = np.interp(pos, [lo - 1, hi], [left, right]) - len(pixels) // 2
        detected |= (pos >= lo - 1) & (pos <= hi) & (abs(p.across - line) <= width / 2)
    return detected


class PathCheck:
    def __init__(self, strips, n, predict):
        self.predict = predict
        info = [analyze(s, predict) for s in strips]
        self.colors = np.stack([r[2] for r in info[:n]])
        self.minimum = min(r[1] for r in info)
        self.limit = 1.5 * max(self.distance(r[2]) for r in info[n:])

    def distance(self, color):
        return np.linalg.norm(self.colors - color, axis=1).min()

    def locate(self, p, pixels, width):
        path, score, color = analyze(pixels, self.predict)
        if score >= self.minimum and self.distance(color) > self.limit:
            return band(p, len(path), path - len(pixels) // 2, width)
        return None


class Links:
    def __init__(self, images, healthy, n, cut, seed):
        self.cut = cut
        strips = [strip(im, p) for im, p in zip(images, healthy, strict=True)]
        self.checks = {}
        if any(s is None for s in strips):
            return
        self.width = float(np.median([p.density for p in healthy[:n]]))
        self.span = 0.85 * min(p.span for p in healthy)
        self.maximum = 1.25 * max(p.density for p in healthy)
        self.gap = max(
            (hi - lo for pixels in strips for lo, hi, *_ in gaps(pixels, cut)),
            default=0,
        )
        for name, predict in (
            ("smooth_path", smoothness),
            ("shuffled_path", classifier(strips[:n], cut, seed, True)),
            ("learned_path", classifier(strips[:n], cut, seed)),
        ):
            if predict is not None:
                self.checks[name] = PathCheck(strips, n, predict)

    def locate(self, im, p):
        result = dict.fromkeys(["gaps", *self.checks, "continuous"])
        if (
            not self.checks
            or isinstance(p, int)
            or p.span < self.span
            or p.density > self.maximum
        ):
            return result
        pixels = strip(im, p)
        if pixels is None:
            return result
        gap = interruption(p, pixels, self.cut, self.gap, self.width)
        if gap.any():
            result["gaps"] = gap
        for name, check in self.checks.items():
            result[name] = check.locate(p, pixels, self.width)
        result["continuous"] = (
            result["gaps"] if gap.any() else result.get("learned_path")
        )
        return result
