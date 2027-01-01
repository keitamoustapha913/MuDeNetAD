"""Fit mobile parts with a dense neural model to uncover unexplained texture."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_headless as previous
from . import shared_lengths as length_model
from . import shared_roaming as roaming
from .shared_rhythm import spectrum


def channels(im):
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    h, w = g.shape
    a = g.reshape(h // 4, 4, w // 4, 4)
    return np.stack(
        [
            a.mean((1, 3)) / 100 - 1,
            a.std((1, 3)) / 30,
            cv.resize(
                abs(g - cv.GaussianBlur(g, (0, 0), 1.2)),
                (w // 4, h // 4),
                interpolation=cv.INTER_AREA,
            )
            / 10,
        ]
    )


def targets(im, rows, model):
    """Derive dense training labels from confident, complete template pairs."""
    parts = length_model.members(rows, model.sizes)
    if sorted(j for j, r in parts) != [0, 1]:
        return
    _, scores = model.matches(cv.cvtColor(im, cv.COLOR_BGR2GRAY), parts)
    if min(z[0] for z in scores) < 0.53:
        return
    y = np.zeros(tuple(n // 4 for n in im.shape[:2]), "B")
    for (j, (_, _, o, u)), (_, dx, dy) in zip(parts, scores):
        o = o + dx * u + dy * np.array([-u[1], u[0]])
        w = model.width
        for a, b, h, k in [(0, w, w / 2, 1), (w, model.lengths[j], w * 0.3, 2)]:
            q = (
                np.array([[a, -h], [b, -h], [b, h], [a, h]])
                @ np.stack([u, [-u[1], u[0]]])
                + o
            )
            cv.fillConvexPoly(y, np.rint((q - 1.5) / 4).astype("i"), k)
    return y


@torch.random.fork_rng(devices=[])
def train(xs, ys, seed):
    torch.manual_seed(seed)
    ids = [i for i, y in enumerate(ys) if y is not None]
    if not ids:
        return None
    x = torch.tensor(np.stack([xs[i] for i in ids]))
    y = torch.tensor(np.stack([ys[i] for i in ids])).long()
    net = nn.Sequential(
        nn.Conv2d(3, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(12, 12, 3, padding=2, dilation=2),
        nn.SiLU(),
        nn.Conv2d(12, 3, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.009)
    for _ in range(160):
        ix = torch.randint(len(ids), (4,))
        d = [k for k in (1, 2) if torch.rand(()) > 0.5]
        f = net(x[ix].flip([k + 1 for k in d]))
        loss = nn.functional.cross_entropy(
            f, y[ix].flip(d), weight=torch.tensor([1.0, 6.0, 4.0])
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def predict_maps(net, xs):
    with torch.no_grad():
        return np.concatenate(
            [
                net(torch.tensor(np.stack(xs[i : i + 8]))).softmax(1).numpy()
                for i in range(0, len(xs), 8)
            ]
        )


def sampling_grid(model):
    t = np.arange(96) * np.pi / 48
    axes = np.stack([np.c_[np.cos(t), np.sin(t)], np.c_[-np.sin(t), np.cos(t)]], 1)
    w = model.width / 4
    gs = []
    for l in model.lengths:
        xy = np.stack(
            np.meshgrid(np.arange(w * 0.5, l / 4 - w * 0.5, 0.9), np.arange(-2, 3)), 2
        ).reshape(-1, 2)
        gs.append((xy @ axes).astype("f"))
    return axes, gs, (np.asarray(model.lengths) - model.width * 0.5) / 8


def fit_pair(p, grid, xs):
    """Assign the two learned lengths to separate peaks in the predicted head map."""
    p = p.copy()
    p[2] = 0.35 * p[2] + np.clip(xs[0] + 0.13, 0, 0.8) + 0.5 * np.clip(xs[2], 0, 1.4)
    axes, gs, mids = grid
    head = cv.blur(p[1], (7, 7))
    y, x = np.where((head == cv.dilate(head, np.ones((9, 9), "B"))) & (head > 0.18))
    if len(y) < 2 or len(y) > 128:
        return []
    centers = np.c_[x, y].astype("f")
    a, b = [
        cv.remap(
            p[2],
            (centers[:, None, None] + g).reshape(-1, len(g[0]), 2),
            None,
            cv.INTER_LINEAR,
        )
        .mean(1)
        .reshape(len(x), -1)
        for g in gs
    ]
    # Choose two different heads, with each length once
    tail = (
        cv.remap(
            p[2],
            (
                centers[:, None, None]
                + gs[1].reshape(96, 5, -1, 2)[:, :, -11:].reshape(96, 55, 2)
            ).reshape(-1, 55, 2),
            None,
            cv.INTER_LINEAR,
        )
        .mean(1)
        .reshape(len(x), -1)
    )
    a = a - 0.35 * tail
    score = (a.max(1) + head[y, x])[:, None] + (b.max(1) + head[y, x])[None, :]
    for k, z in enumerate([a, b]):
        mid = centers + axes[z.argmax(1), 0] * mids[k]
        if k == 0:
            short = mid
        else:
            score[np.linalg.norm(short[:, None] - mid, axis=-1) < 10] = -1
    score[np.linalg.norm(centers[:, None] - centers, axis=-1) < 7] = -1
    i, j = np.unravel_index(score.argmax(), score.shape)
    return (
        [
            (centers[k] * 4 + 1.5, axes[z[k].argmax()], head[y[k], x[k]], z[k].max())
            for k, z in [(i, a), (j, b)]
        ]
        if score.max() > 0
        else []
    )


def uncovered(im, ms, cs, model, depth):
    w = model.width
    mask = np.zeros(im.shape[:2], "B")
    xy, _ = length_model.extras.native(
        im, cs[: model.model.types.moving.count], len(model.model.types.moving.template)
    )
    for pt in xy:
        cv.circle(mask, tuple(np.rint(pt).astype(int)), round(w * 0.89), 1, -1)
    for (c, a, _, _), l in zip(ms, model.lengths, strict=True):
        cv.circle(mask, tuple(np.rint(c).astype(int)), round(w * 0.83), 1, -1)
        end = l - w * 0.5 + 5
        half = w * 0.53
        q = np.array([[0, -half], [end, -half], [end, half], [0, half]]) @ a + c
        cv.fillConvexPoly(mask, np.rint(q).astype("i"), 1)
    return (mask == 0) & (depth > w * 0.9)


def remaining(im, ms, cs, model, depth):
    if (
        not ms
        or min(s for _, _, s, _ in ms) < 0.78
        or min(t for _, _, _, t in ms) < 0.18
    ):
        return []
    mask = uncovered(im, ms, cs, model, depth)
    g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
    energy = cv.blur(abs(g - cv.GaussianBlur(g, (0, 0), 1.2)), (7, 7))
    active = mask & (energy > 4)
    _, lab, stat, _ = cv.connectedComponentsWithStats(
        cv.dilate(active.astype("B"), np.ones((9, 9), "B"))
    )
    ids = np.flatnonzero(stat[1:, 4] > 180) + 1
    out = []
    for j in ids:
        y, x = np.where((lab == j) & active)
        score = np.maximum(energy[y, x] - 4, 0).sum()
        out.append((float(score), np.c_[x, y]))
    return sorted(out, reverse=True, key=lambda v: v[0])


def evidence(candidate, field, band):
    """Discount residual pixels whose texture matches healthy shafts."""
    score, xy = candidate
    x, y = xy.T
    f = field[
        np.clip((y - 12) // 8, 0, field.shape[0] - 1),
        np.clip((x - 12) // 8, 0, field.shape[1] - 1),
    ]
    regular = ((abs(f[:, 0] - band) < 1) & (f[:, 2] > 0.055)).mean()
    raw = np.sqrt(score * len(x))
    return np.array([raw, raw * (1 - regular)])


@dataclass
class Residue:
    model: length_model.Lengths
    depth: np.ndarray
    grid: tuple
    net: nn.Module
    band: float
    samples: int
    limits: np.ndarray

    @classmethod
    def learn(cls, model, depth, images, valid, seed):
        if (
            model is None
            or depth is None
            or not len(images)
            or not len(valid)
            or any(n % 4 or n < 32 for n in depth.shape)
            or min(model.lengths) <= model.width + 40
        ):
            return None
        labels = [targets(im, previous.proposals(im, model), model) for im in images]
        if sum(y is not None for y in labels) < 8:
            return None
        frequencies = []
        for im, y in zip(images, labels):
            if y is None:
                continue
            f = spectrum(im)
            frequencies.extend(f[y[4::2, 4::2][: f.shape[0], : f.shape[1]] == 2, 0])
        if not frequencies:
            return None
        net = train([channels(im) for im in images], labels, seed)
        result = cls(
            model,
            depth,
            sampling_grid(model),
            net,
            float(np.median(frequencies)),
            sum(y is not None for y in labels),
            np.full(2, 3.0 * model.width**2),
        )
        for im in [*images, *valid]:
            item = result.inspect(im)
            if item is not None:
                result.limits = np.maximum(result.limits, item[0])
        return result

    def inspect(self, image):
        moving = self.model.model.types.moving
        scores, cs = roaming.dense(moving.net, [roaming.thumb(image)], moving.template)
        if (
            scores.shape[1] > moving.count
            and scores[0, moving.count] > self.model.model.types.extra
        ):
            return None
        x = channels(image)
        p = predict_maps(self.net, [x])[0]
        matches = fit_pair(p, self.grid, x)
        rows = remaining(image, matches, cs[0], self.model, self.depth)
        if not rows:
            return None
        return evidence(rows[0], spectrum(image), self.band), rows[0][1]

    def options(self, image, prior):
        result = dict.fromkeys(("prior", "energy", "texture", "complete"), prior)
        if prior.any():
            return result
        item = self.inspect(image)
        if item is None:
            return result
        scores, xy = item
        raw = np.zeros(prior.shape, "B")
        raw[xy[:, 1], xy[:, 0]] = 1
        hull = cv.fillConvexPoly(raw.copy(), cv.convexHull(xy.astype("i")), 1) > 0
        if scores[0] > self.limits[0]:
            result["energy"] = hull
        if scores[1] > self.limits[1]:
            result["texture"] = raw > 0
            result["complete"] = hull
        return result


@dataclass
class Inspector:
    base: previous.Inspector
    residue: Residue | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        base = previous.Inspector.learn(sources, images, valid, seed)
        return cls(
            base,
            Residue.learn(
                base.headless.model if base.headless else None,
                base.headless.depth if base.headless else None,
                images,
                valid,
                seed,
            ),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return (
            prior
            if self.residue is None
            else self.residue.options(image, prior)["complete"]
        )
