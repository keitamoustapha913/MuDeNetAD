"""Test whether the learned radial structure recurs at an unfamiliar scale."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from .site_arc_gap import collect, polar


def scan_scales(im, m, radii):
    window = 2 * round(1.8 * radii[1]) + 1
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    grad = np.stack(
        [cv.Sobel(gray, cv.CV_32F, int(i == 0), int(i == 1)) for i in range(2)], -1
    )
    mag = np.linalg.norm(grad, axis=2)
    y, x = np.where(
        (mag > 80)
        & (
            cv.dilate(m.boundary.astype("uint8"), np.ones((window, window), "uint8"))
            > 0
        )
    )
    u = grad[y, x] / mag[y, x, None]
    points = np.stack((x, y), 1).astype("f")
    w = np.minimum(400, mag[y, x]) / 400
    h, b = gray.shape
    out = []
    for scale in np.arange(1.5, 3.55, 0.125):
        votes = np.zeros(h * b)
        for sign, r in [(-1, radii[0]), (1, radii[1])]:
            c = np.rint(points + u * np.float32(sign * r * scale)).astype("int32")
            ok = (c >= 0).all(1) & (c[:, 0] < b) & (c[:, 1] < h)
            votes += np.bincount(
                c[ok, 1] * b + c[ok, 0], weights=w[ok], minlength=h * b
            )
        votes = cv.GaussianBlur(votes.reshape(h, b).astype("f"), (11, 11), 2)
        votes[~m.boundary] = 0
        _, v, _, (x1, y1) = cv.minMaxLoc(votes)
        out.append([v, scale, x1, y1])
    return np.array(out)


def fit(data, radii, seed):
    from torch import nn

    x = torch.from_numpy(np.median(data, axis=2)).flatten(0, 1) / 255
    lo, hi = radii
    length = 4 * hi
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        n = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3),
            nn.SiLU(),
            nn.Conv1d(16, 24, 7, padding=9, dilation=3),
            nn.SiLU(),
            nn.Conv1d(24, 16, 5, padding=12, dilation=6),
            nn.SiLU(),
            nn.Conv1d(16, 1, 1),
        )
        opt = torch.optim.AdamW(n.parameters(), lr=0.004)
        for _ in range(400):
            t = x[torch.randint(len(x), (64,))]
            a = torch.arange(length)[None, :]
            start = lo * (1 + torch.rand(64, 1) * 2)
            end = start + (hi - lo) * (1 + torch.rand(64, 1) * 6)
            z = torch.where(
                a < start,
                a / start * lo,
                torch.where(
                    a > end,
                    hi + (a - end),
                    lo + (a - start) / (end - start) * (hi - lo),
                ),
            ).clamp(0, t.shape[1] - 1)
            f = z.frac()
            v = t.gather(1, z.long()) * (1 - f) + t.gather(1, z.ceil().long()) * f
            v = (v - v.mean(1, keepdim=True)) / (0.03 + v.std(1, keepdim=True))
            logits = n(v[:, None])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, ((a >= start) & (a <= end)).float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return n.eval()


def anchored_band(logits, start):
    """Select the most likely contiguous band beginning at the detected opening."""
    band = np.zeros(len(logits), bool)
    if not 0 <= start < len(logits):
        return band
    # Relative to an empty band, each included radius contributes its log odds.
    gain = np.cumsum(logits[start:])
    stop = gain.argmax()
    if gain[stop] > 0:
        band[start : start + stop + 1] = True
    return band


@torch.no_grad()
def segment(im, pt, net, radii, *, start=None):
    length = 4 * radii[1]
    a = polar(im, pt[None], 2 * length)[0]
    profile = np.median(a, axis=0)
    if net is None:
        _, values = cv.threshold(profile.astype("uint8"), 0, 1, cv.THRESH_OTSU)
        band = values.flatten() > 0
    else:
        v = torch.from_numpy(profile) / 255
        logits = net(((v - v.mean()) / (0.03 + v.std()))[None, None])[0, 0]
        band = (
            logits.numpy() > 0
            if start is None
            else anchored_band(logits.numpy(), start)
        )
    y, x = np.ogrid[: im.shape[0], : im.shape[1]]
    d = np.rint(np.hypot(y - pt[1], x - pt[0])).astype(int)
    return (d < length) & band[d.clip(0, length - 1)]


@dataclass
class RadialScale:
    radii: tuple
    limit: float
    net: torch.nn.Module | None

    @classmethod
    def learn(cls, model, arc, train, validation, seed, method):
        if method not in ("direct", "learned"):
            raise ValueError(method)
        net = (
            fit(collect(train, model)[1], arc.radii, seed)
            if method == "learned"
            else None
        )
        limit = max(scan_scales(im, model, arc.radii)[:, 0].max() for im in validation)
        return cls(arc.radii, 1.5 * float(limit), net)

    def predict(self, model, image, prior):
        rows = scan_scales(image, model, self.radii)
        v, _, x, y = rows[rows[:, 0].argmax()]
        if v <= self.limit:
            return prior
        mask = segment(image, np.array([x, y]), self.net, self.radii)
        return mask if mask.any() else prior
