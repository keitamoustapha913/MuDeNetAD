"""Learn partial substitutions from blends of registered normal appearances."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .data import pose, translate
from .discovery import appearance_modes
from .track_residual import extract


def attributes(x, mu, sd):
    return np.concatenate(
        [(x - mu) / (sd + 6), x / 128 - 1, mu / 128 - 1, sd / 32], axis=-1
    ).astype("f")


def learn_blends(clean, altered, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(12, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        x = torch.from_numpy(np.concatenate([clean, altered]))
        for _ in range(800):
            j = torch.randint(len(x), (1024,))
            pred = net(x[j])[:, 0]
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred, (j >= len(clean)).float()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()


class MaterialProfile:
    @classmethod
    def fit(cls, residual, aligned, seed):
        self = cls()
        self.residual = residual
        b = residual.band
        labels = appearance_modes(aligned, seed)
        if b is None or len(np.unique(labels)) < 2:
            return None
        self.labels = labels
        count = len(np.unique(labels))
        shape = (count, *b.cover.shape)
        sums = np.zeros((*shape, 3), "f")
        squares = np.zeros_like(sums)
        weight = np.zeros(shape, "f")
        samples = []
        rng = np.random.default_rng(seed)
        for z, k in zip(aligned, labels, strict=True):
            valid = b.cover & b.valid(z)
            x = b.orient(cv.blur(z, (7, 7))).astype("f")
            weight[k] += valid
            sums[k] += x * valid[:, :, None]
            squares[k] += x**2 * valid[:, :, None]
            y, u = np.nonzero(valid & b.inside)
            j = rng.integers(len(y), size=768)
            samples.append((y[j], u[j], x[y[j], u[j]]))
        self.mu = sums / weight.clip(1)[..., None]
        self.sd = np.sqrt((squares / weight.clip(1)[..., None] - self.mu**2).clip(0))
        self.valid = weight.min(0) >= 8
        clean = []
        altered = []
        for (y, u, x), k in zip(samples, labels, strict=True):
            j = self.valid[y, u]
            y, u, x = y[j], u[j], x[j]
            mu, sd = self.mu[k, y, u], self.sd[k, y, u]
            other = (k + rng.integers(1, count, len(y))) % count
            mix = rng.uniform(0.15, 1, (len(y), 1))
            change = (self.mu[other, y, u] - mu) * mix
            clean.append(attributes(x, mu, sd))
            altered.append(attributes((x + change).clip(0, 255), mu, sd))
        self.net = learn_blends(np.concatenate(clean), np.concatenate(altered), seed)
        return self

    @torch.no_grad()
    def observe(self, im):
        r = self.residual
        b = r.band
        shift = pose(im, r.tracks.template)
        z = translate(im, shift)
        _, crop = extract(z, r.main.part)
        sim, k = r.main.recognize(crop)
        valid = b.valid(z) & b.cover
        ok = valid & self.valid & b.inside
        x = b.orient(cv.blur(z, (7, 7))).astype("f")
        f = attributes(x[ok], self.mu[k][ok], self.sd[k][ok])
        score = np.zeros(ok.shape, "f")
        score[ok] = self.net(torch.from_numpy(f))[:, 0].sigmoid().numpy()
        dev = np.zeros_like(score)
        dev[ok] = np.abs(f[:, :3]).mean(1)
        return shift, sim / r.main.floor, valid, ok, score, dev


def interval(valid, ok, field, threshold):
    counts = ok.sum(1)
    rows = np.flatnonzero(counts)
    if not len(rows):
        return 0
    ratios = ((field > threshold) & ok).sum(1)[rows] / counts[rows]
    size = int(np.argmax(np.r_[0, (ratios - 0.5).cumsum()]))
    if size == 0:
        return 0
    return int(rows[size]) if size < len(rows) else len(valid)


def proposals(model, im):
    shift, sim, valid, ok, score, dev = model.observe(im)
    b = model.residual.band
    inside = cv.erode(b.cover.astype("B"), np.ones((9, 9), "B")) > 0
    y = np.arange(len(valid))[:, None]
    out = {}
    stats = {}
    for name, field, threshold in [
        ("soft", score, 0.5),
        ("firm", score, 0.85),
        ("hard", score, 0.97),
        ("stat", dev, 1.5),
    ]:
        end = interval(valid, ok, field, threshold)
        above = (field > threshold) & ok
        stats[name] = [int(above.sum()), end]
        if end:
            base = valid & (y < end)
            out[name] = base
            out[name + "in"] = base & inside
        out[name + "map"] = above

    def restore(v):
        if b.reverse:
            v = v[::-1]
        if b.axis:
            v = v.T
        return translate(np.uint8(v), tuple(-a for a in shift)) > 0

    return sim, stats, {k: restore(v) for k, v in out.items()}


def limits_from(cal):
    if not cal:
        raise ValueError("Missing normal validation data")
    return {
        k: max(row[k][0] for _, row in cal) for k in ("soft", "firm", "hard", "stat")
    }


def choose(sim, stats, sizes, limits, prior, area, patches, mode="full"):
    if mode == "before":
        return None
    if mode in ("soft", "stat"):
        if sim >= 0.95 and stats[mode][0] > limits[mode] and sizes.get(mode):
            return mode
        return None
    if sim < 0.95:
        local = patches.get("1.5_2", 0)
        if mode in ("full", "patch", "retain") and local and prior > 5 * local:
            return "patch"
        return None
    if (
        mode in ("full", "clear")
        and sim >= 1
        and prior > area
        and not patches
        and all(stats[k][0] <= limits[k] for k in limits)
    ):
        return "clear"
    hard = stats["hard"][0]
    if not prior:
        return (
            "hardmap"
            if mode in ("full", "empty", "retain") and hard > 1.25 * limits["hard"]
            else None
        )
    soft = stats["soft"][0]
    if soft <= limits["soft"] or not sizes.get("soft"):
        return None
    if (
        mode in ("full", "shrink", "retain")
        and sizes.get("hard")
        and prior > 3 * max(soft, stats["stat"][0], sizes["soft"])
    ):
        return "hard"
    if (
        mode in ("full", "extend", "retain")
        and hard > 0.8 * soft
        and min(hard, sizes["soft"]) > 1.15 * prior
    ):
        return "soft"
    return None


def predict(model, limits, im, prior):
    sim, stats, opts = proposals(model, im)
    _, patches = model.residual.options(im)
    selected = choose(
        sim,
        stats,
        {k: int(v.sum()) for k, v in opts.items()},
        limits,
        int(prior.sum()),
        int(model.residual.band.cover.sum()),
        {k: int(v.sum()) for k, v in patches.items()},
    )
    if selected == "clear":
        return np.zeros_like(prior)
    if selected == "patch":
        return patches["1.5_2"]
    return opts.get(selected, prior)
