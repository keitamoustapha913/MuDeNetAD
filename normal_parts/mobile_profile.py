"""Learn to identify abnormal surface profiles along moving components."""

import cv2 as cv
import numpy as np
import torch
from torch import nn


def profile(gray, line, radius):
    a, b = line
    axis = (b - a) / np.linalg.norm(b - a)
    transverse = np.array([-axis[1], axis[0]])
    grid = (
        a
        + np.arange(round(np.linalg.norm(b - a)))[:, None, None] * axis
        + np.arange(-radius, radius + 1)[None, :, None] * transverse
    )
    return cv.remap(gray, grid.astype("f"), None, cv.INTER_LINEAR).astype(
        "f"
    ), transverse


def ridge(shape, line, values, normal, margin):
    """Expand around the median reflective ridge to estimate its width."""
    radius = values.shape[1] // 2
    median = np.median(values[:, radius - margin // 2 : radius], 0)
    # Expand around the reflective ridge until it approaches background.
    z = np.median(values, axis=0)
    left = right = int(median.argmax()) + radius - margin // 2
    floor = np.percentile(z, 10)
    limit = floor + 0.1 * (z[left] - floor)
    while left > 0 and z[left - 1] > limit:
        left -= 1
    while right + 1 < len(z) and z[right + 1] > limit:
        right += 1
    endpoints = np.int32(np.rint(line + ((left + right) / 2 - radius) * normal))
    mask = np.zeros(shape, "uint8")
    cv.line(mask, tuple(endpoints[0]), tuple(endpoints[1]), 1, right - left + 1)
    return mask > 0


def describe(values, length, margin):
    radius = values.shape[1] // 2
    band = values[:, radius - margin // 2 : radius]
    peak = np.median(band, axis=0).max()
    change = np.abs(np.diff(band, axis=0))
    floor = np.percentile(np.median(values, axis=0), 10)
    return np.float32(
        [length, peak, np.median(change.mean(1)), peak - floor, np.median(band.std(0))]
    )


def candidates(image, box, detector):
    x, y, w, h = box
    margin = round(min(w, h) / 18)
    if margin < 2:
        return []
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    roi = gray[y + margin : y + h - margin, x + margin : x + w - margin]
    lines = detector.detect(roi)[0]
    if lines is None:
        return []
    lines = lines.reshape(-1, 2, 2) + [x + margin, y + margin]
    lengths = np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1)
    rows = []
    for i in np.argsort(-lengths):
        if lengths[i] <= 3 * margin:
            break
        values, normal = profile(gray, lines[i], round(1.6 * margin))
        rows.append(
            (describe(values, lengths[i], margin), lines[i], values, normal, margin)
        )
    return rows


def fit(rows, seed, steps=300):
    """Distinguish normal descriptors from longer, smoother synthetic variants."""
    if len(rows) < 32:
        return None
    bright = rows[rows[:, 1] > np.percentile(rows[:, 1], 60)]
    if not len(bright):
        return None
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = nn.Sequential(
        nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 12), nn.SiLU(), nn.Linear(12, 1)
    )
    mean = rows.mean(0)
    std = rows.std(0).clip(1)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    labels = torch.tensor([1] * 64 + [-1] * 64)
    for _ in range(steps):
        true = rows[rng.integers(len(rows), size=64)]
        fake = bright[rng.integers(len(bright), size=64)].copy()
        fake[:, 0] *= rng.uniform(1.05, 1.9, 64)
        fake[:, 2] *= rng.uniform(0.08, 0.58, 64)
        fake[:, 4] *= rng.uniform(0.15, 1.0, 64)
        fake[:, [1, 3]] *= rng.uniform(0.65, 1.08, (64, 1))
        x = torch.from_numpy((np.vstack([true, fake]) - mean) / std)
        loss = nn.functional.softplus(model(x)[:, 0] * labels).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(), mean, std


def paired(a, b, margin):
    """Require nearby parallel edges with overlapping spans."""
    u = a[1] - a[0]
    v = b[1] - b[0]
    length = np.linalg.norm(u)
    axis = u / length
    if abs(v @ axis) < 0.97 * np.linalg.norm(v):
        return False
    if abs((b.mean(0) - a.mean(0)) @ [-axis[1], axis[0]]) > 2 * margin:
        return False
    lo, hi = np.sort((b - a[0]) @ axis)
    return min(length, hi) - max(0, lo) > 0.5 * min(length, hi - lo)


class MobileProfile:
    @classmethod
    def learn(cls, region, train, validation, seed):
        self = cls()
        self.box = cv.boundingRect(np.uint8(region))
        self.detector = cv.createLineSegmentDetector()
        descriptors = [
            row[0]
            for image in train
            for row in candidates(image, self.box, self.detector)
        ]
        trained = fit(np.float32(descriptors), seed)
        if trained is None:
            return None
        self.net, self.mean, self.std = trained
        self.limit = max(0.0, max(self.response(im)[0] for im in validation))
        return self

    @torch.no_grad()
    def response(self, im):
        rows = candidates(im, self.box, self.detector)
        if len(rows) < 2:
            return 0, None
        z = np.stack([r[0] for r in rows])
        logits = self.net(torch.from_numpy((z - self.mean) / self.std))[:, 0].numpy()
        order = np.argsort(-logits)
        # Each pair is only as convincing as its weaker edge.
        for j, index in enumerate(order):
            if logits[index] <= 0:
                break
            for other in order[:j]:
                if paired(rows[index][1], rows[other][1], rows[index][-1]):
                    longest = max((index, other), key=lambda i: z[i, 0])
                    return float(logits[index]), ridge(im.shape[:2], *rows[longest][1:])
        return 0, None

    def predict(self, im):
        score, mask = self.response(im)
        return mask if score > self.limit else None
