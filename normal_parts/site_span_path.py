"""Learn the thickness and local motion of a path between discovered supports."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .bridge import ends


def extract(bridge, image):
    im = bridge.orient(image)
    boxes = ends(im, bridge.cut, bridge.response)
    if len(boxes) != 2:
        return None
    lo = boxes[0][0] + boxes[0][2]
    hi = boxes[1][0]
    if hi - lo < bridge.gap * 0.75:
        return None
    strip = im[:, lo:hi]
    kernel = np.ones((3, 3), "B")
    foreground = (
        cv.morphologyEx(
            (bridge.response(strip) > bridge.cut / 2).astype("B"), cv.MORPH_OPEN, kernel
        )
        > 0
    )
    if foreground.sum() < bridge.width * strip.shape[1] * 0.4:
        return None
    colors = strip.astype("f")
    color = np.median(colors[foreground], axis=0)
    direction = color - color.mean()
    if np.linalg.norm(direction) < 20:
        return None
    strength = (colors @ direction) / (direction @ direction)
    selected = cv.morphologyEx((strength > 0.48).astype("B"), cv.MORPH_OPEN, kernel) > 0
    if not selected.any():
        return None
    return lo, selected


def profile(mask, width):
    """Interpolate the center across breaks while preserving zero thickness."""
    n = mask.sum(0)
    x = np.arange(len(n))
    keep = n > 0
    y = (np.arange(len(mask))[:, None] * mask).sum(0) / n.clip(1)
    y = np.interp(x, x[keep], y[keep])
    r = max(1, round(width / 4))
    left = y[(x - r).clip(min=0)]
    right = y[(x + r).clip(max=len(n) - 1)]
    features = (
        np.column_stack((n, abs(right - left), abs((right + left) * 0.5 - y))).astype(
            "f"
        )
        / width
    )
    return features, n, y


def synth(x):
    """Simulate thinning, overlapping paths and abrupt lateral shifts."""
    n = len(x)
    kind = torch.randint(3, (n,))
    z = x.clone()
    z[:, 0] = torch.where(kind == 0, z[:, 0] * torch.rand(n) * 0.45, z[:, 0])
    z[:, 0] += torch.where(kind == 1, 0.3 + torch.rand(n), 0.0)
    z[:, 1] += torch.where(kind == 2, 0.3 + torch.rand(n), 0.0)
    z[:, 2] += torch.where(kind == 2, torch.rand(n) * 0.4, 0.0)
    return z


def fit(x, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(3, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        t = torch.from_numpy(x)
        for _ in range(400):
            a = t[torch.randint(len(t), (512,))]
            g, b = net(torch.cat([a, synth(a)])).chunk(2)
            loss = nn.functional.softplus(g).mean() + nn.functional.softplus(-b).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


def outline(shape, n, y, flag, width):
    out = np.zeros(shape, bool)
    columns = np.flatnonzero(flag)
    if not len(columns):
        return out
    radius = max(1, round(width * 0.3))
    yy = np.arange(shape[0])[:, None]
    for run in np.split(columns, np.flatnonzero(np.diff(columns) > radius * 2) + 1):
        a = max(0, run[0] - radius)
        b = min(len(n), run[-1] + radius + 1)
        half = np.maximum(n[a:b], width) * 0.63
        out[:, a:b] = abs(yy - y[a:b]) <= half
    return out


@dataclass
class SpanPath:
    mode: str
    net: nn.Module | None
    lower: float
    upper: float
    shift: float
    limit: float

    @classmethod
    def learn(cls, bridge, train, validation, seed, mode):
        if mode not in ("direct", "learned", "both"):
            raise ValueError(mode)
        width = bridge.width
        border = max(1, round(width * 0.8))
        edge = max(1, round(width / 2))

        def collect(images):
            for image in images:
                found = extract(bridge, image)
                if found is not None and found[1].shape[1] > 2 * border:
                    yield profile(found[1], width)[0]

        healthy = list(collect(train))
        if not healthy:
            return None
        net = (
            None
            if mode == "direct"
            else fit(np.concatenate([x[border:-border] for x in healthy]), seed)
        )
        healthy.extend(collect(validation))
        thickness = np.concatenate([x[edge:-edge, 0] for x in healthy])
        shift = max(x[border:-border, 1].max() for x in healthy)
        model = cls(mode, net, thickness.min(), thickness.max(), shift, 0.0)
        if net is not None:
            model.limit = max(model.score(x[border:-border]).max() for x in healthy)
        return model

    @torch.no_grad()
    def score(self, features):
        return self.net(torch.from_numpy(features))[:, 0].numpy()

    def predict(self, bridge, image, prior):
        if prior.any():
            return prior
        found = extract(bridge, image)
        if found is None:
            return prior
        lo, mask = found
        width = bridge.width
        border = max(1, round(width * 0.8))
        if mask.shape[1] <= 2 * border:
            return prior
        features, n, y = profile(mask, width)
        flag = np.zeros(len(n), bool)
        if self.mode != "learned":
            edge = max(1, round(width / 2))
            t = features[edge:-edge, 0]
            flag[edge:-edge] = (t < self.lower) | (t > self.upper)
            flag[border:-border] |= features[border:-border, 1] > self.shift
        if self.net is not None:
            flag[border:-border] |= self.score(features[border:-border]) > self.limit
        out = np.zeros_like(prior)
        oriented = out.T if bridge.axis else out
        oriented[:, lo : lo + len(n)] = outline(mask.shape, n, y, flag, width)
        return out
