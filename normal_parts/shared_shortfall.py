"""Measure shaft ends independently before using the learned inventory."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch

from . import shared_experts as previous
from . import shared_residue as dense


def angleset(scale):
    angle = np.arange(144) * np.pi / 72
    u = np.c_[np.cos(angle), np.sin(angle)].astype("f")
    v = np.c_[-u[:, 1], u[:, 0]]
    along = np.arange(16, 66, 2)
    grid = (
        along[None, None, :, None] * u[:, None, None, :]
        + np.arange(-16, 17, 4)[None, :, None, None] * v[:, None, None, :]
    )
    return scale * grid.reshape(-1, len(along), 2).astype("f"), u, v


def independent(im, p, grid, scale):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    head = cv.blur(p[1], (7, 7))
    ys, xs = np.where((head == cv.dilate(head, np.ones((9, 9), "B"))) & (head > 0.5))
    out = []
    grid, u, v = grid
    for y, x in zip(ys, xs):
        q = np.array([x, y], dtype="f") * 4 + 1.5
        g = (
            cv.remap(gray, grid + q, None, cv.INTER_LINEAR)
            .reshape(len(u), 9, -1)
            .astype("f")
        )
        core = g[:, 2:7].mean(1)
        sides = (g[:, :2].mean(1) + g[:, -2:].mean(1)) / 2
        c = core - sides
        s = np.clip(c, -50, 120).mean(1)
        a = s.argmax()
        if s[a] < 18:
            continue
        mat = (
            q
            + scale * np.arange(-26, 181)[:, None] * u[a]
            + scale * np.arange(-24, 25)[:, None, None] * v[a]
        )
        z = cv.remap(gray, mat.astype("f"), None, cv.INTER_LINEAR).astype("f")
        out.append((q, u[a], head[y, x], s[a], z))
    return out


def strip_features(r):
    z = r[-1]
    diff = abs(z - cv.GaussianBlur(z, (0, 0), 1.2))
    return np.concatenate(
        [a[:48].reshape(6, 8, -1).mean(1) for a in ((z - 100) / 100, diff / 15)], 0
    )


def brightness_drop(r):
    z = r[-1]
    smooth = cv.blur(z[17:32].mean(0)[:, None], (1, 9))[:, 0]
    return smooth[20:-10] - smooth[30:]


@torch.random.fork_rng(devices=[])
def train(rs, ends, seed):
    torch.manual_seed(seed)
    x = []
    y = []
    for group in rs:
        for r in group:
            if r[2] < 0.85:
                continue
            drop = brightness_drop(r)
            j = drop[50:166].argmax() + 50
            if min(abs(j - t) for t in ends) > 8 or drop[j] < 40:
                continue
            x.append(strip_features(r))
            y.append((abs(np.arange(r[-1].shape[1]) - j - 25) < 5).astype("f"))
    if len(x) < 8:
        return None, 0
    x = torch.tensor(np.stack(x))
    y = torch.tensor(np.stack(y))
    mod = torch.nn.Sequential(
        torch.nn.Conv1d(12, 24, 7, padding=3),
        torch.nn.ReLU(),
        torch.nn.Conv1d(24, 16, 5, dilation=3, padding=6),
        torch.nn.ReLU(),
        torch.nn.Conv1d(16, 1, 1),
    )
    opt = torch.optim.Adam(mod.parameters(), lr=0.009)
    for _ in range(120):
        i = torch.randint(len(x), (24,))
        pred = mod(x[i])[:, 0, 60:-12]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            pred, y[i, 60:-12], pos_weight=torch.tensor(10.0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return mod.eval(), len(x)


@dataclass
class Tip:
    origin: np.ndarray
    axis: np.ndarray
    head: float
    contrast: float
    position: int
    drop: float


def locate(rows, net):
    if not rows:
        return []
    with torch.no_grad():
        scores = (
            net(torch.tensor(np.stack([strip_features(r) for r in rows])))[
                :, 0, 25:-12
            ].numpy()
            if net is not None
            else [brightness_drop(r) for r in rows]
        )
    result = []
    for r, z in zip(rows, scores, strict=True):
        pos = int(z[52:170].argmax()) + 52
        result.append(Tip(*r[:4], pos, float(brightness_drop(r)[pos])))
    return result


def early(tip, ends):
    return tip.head > 0.85 and tip.contrast > 45 and 58 <= tip.position < ends[0] - 17


def extent(tip, tips, ends):
    for other in tips:
        if (
            other.head > 0.8
            and other.contrast > 45
            and other.position > np.mean(ends)
            and np.linalg.norm(other.origin - tip.origin) > 25
        ):
            return ends[0]
    return ends[1]


def paint(mask, tip, end, scale):
    u = tip.axis
    v = np.array([-u[1], u[0]])
    poly = [
        tip.origin + scale * (x * u + y * v)
        for x, y in [(tip.position, -12), (end, -12), (end, 12), (tip.position, 12)]
    ]
    cv.fillConvexPoly(mask.view("B"), np.rint(poly).astype("i"), 1)


@dataclass
class Shortfall:
    residue: dense.Residue
    grid: tuple
    scale: float
    ends: tuple
    net: torch.nn.Module
    samples: int
    limits: dict

    @classmethod
    def learn(cls, residue, images, valid, seed):
        if residue is None or not len(valid) or not len(images):
            return None
        scale = residue.model.width / 33
        if scale <= 0:
            return None
        ends = tuple(round(length / scale - 15) for length in residue.model.lengths)
        if len(ends) != 2 or not 75 < ends[0] < ends[1] < 166:
            return None
        grid = angleset(scale)
        bank = [*images, *valid]
        maps = dense.predict_maps(residue.net, [dense.channels(im) for im in bank])
        rows = [
            independent(im, p, grid, scale) for im, p in zip(bank, maps, strict=True)
        ]
        net, count = train(rows[: len(images)], ends, seed)
        if net is None:
            return None
        limits = {}
        for key, model in [("direct", None), ("complete", net)]:
            limits[key] = max(
                [0.0]
                + [
                    t.drop
                    for group in rows
                    for t in locate(group, model)
                    if early(t, ends)
                ]
            )
        return cls(residue, grid, scale, ends, net, count, limits)

    def options(self, image, prior):
        result = dict.fromkeys(
            ("prior", "direct", "complete", "short", "fallback"), prior
        )
        if prior.any():
            return result
        p = dense.predict_maps(self.residue.net, [dense.channels(image)])[0]
        rows = independent(image, p, self.grid, self.scale)
        if sum(r[2] > 0.85 and r[3] > 45 for r in rows) > len(self.ends):
            return result
        for key, model in [("direct", None), ("complete", self.net)]:
            tips = locate(rows, model)
            full = np.zeros_like(prior)
            short = np.zeros_like(prior)
            for t in tips:
                if early(t, self.ends) and t.drop > self.limits[key]:
                    paint(full, t, extent(t, tips, self.ends), self.scale)
                    paint(short, t, self.ends[0], self.scale)
            result[key] = full
            if full.any():
                result["short"] = short
                result["fallback"] = full
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    shortfall: Shortfall | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        layer = base
        while layer is not None and not isinstance(layer, dense.Inspector):
            layer = getattr(layer, "base", None)
        return cls(
            base, Shortfall.learn(layer.residue if layer else None, images, valid, seed)
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.shortfall is None
            else self.shortfall.options(image, prior)["complete"]
        )
