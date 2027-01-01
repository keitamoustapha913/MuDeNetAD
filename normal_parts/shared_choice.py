"""Choose a mask using overlap estimates learned on healthy source edits."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn

from . import shared_atlas as at
from . import shared_pigment as pigment
from . import shared_tally as tally


def edit(im, other, rng, kind):
    h, w = im.shape[:2]
    truth = np.zeros((h, w), "B")
    if kind == 0:
        return im, truth.astype(bool)
    if kind == 1:
        crop = im.copy()
        side = int(rng.integers(10, min(h, w) // 4))
        y, x = rng.integers([h - side, w - side])
        center = (int(x + side // 2), int(y + side // 2))
        cv.ellipse(
            truth,
            center,
            (side // 2, int(rng.integers(2, side // 2 + 1))),
            float(rng.uniform(0, 180)),
            0,
            360,
            1,
            -1,
        )
        mask = truth.astype(bool)
        amount = rng.uniform(0.15, 1.0)
        crop[mask] = np.clip(
            (1 - amount) * crop[mask] + amount * rng.uniform(0, 255, 3), 0, 255
        )
        return crop, mask
    dh, dw = rng.integers([h // 10, w // 10], [h // 2, w // 2])
    y, x = rng.integers([h - dh, w - dw])
    dy, dx = rng.integers([h - dh, w - dw])
    truth[y : y + dh, x : x + dw] = 1
    crop = im.copy()
    crop[y : y + dh, x : x + dw] = other[dy : dy + dh, dx : dx + dw]
    return crop, truth.astype(bool)


def describe(z, d, coarse, fine, support, limit):
    values = [d, float(z.max()), float(z.mean()), float(support.max()), limit]
    for m in (coarse, fine, coarse & fine):
        values.extend([np.log1p(m.sum()), float(support[m].mean()) if m.any() else 0])
    return np.asarray(values, "f")


def proposals(prior, detail, image):
    z, d = prior.fields(torch.from_numpy(at.patches(image))[None])
    coarse = (z[0].numpy() > 0.1)[at.index_map(image.shape[:2])]
    support = pigment.evidence(detail.ref, image)
    fine = dict(detail.options(image)).get("network", np.zeros_like(coarse))
    x = describe(
        z, float(d[0]) / max(prior.limit, 1e-6), coarse, fine, support, detail.limit
    )
    return x, coarse, fine


def quality(m, truth):
    total = m.sum() + truth.sum()
    return 2 * (m & truth).sum() / total if total else 1.0


def exercises(prior, detail, images, seed):
    rng = np.random.default_rng(seed)
    ref = images[:48]
    valid = images[48:64]

    def codes(ims):
        return at.profiles(
            prior.encoder, torch.from_numpy(np.stack([at.patches(im) for im in ims]))
        )

    r = codes(ref)
    limit = float(tally.neighbors(r, codes(valid))[0].max())
    regional = tally.Composition(prior.encoder, prior.segmenter, r, limit, 0.0, False)
    colors = pigment.palette(ref)
    cutoff = max(float(pigment.evidence(colors, im).max()) for im in valid)
    small = pigment.Detail(colors, cutoff, detail.net)
    for i, im in enumerate(images[64::2]):
        for kind in (0, 1, 2):
            crop, truth = edit(im, images[64 + 2 * i - 1], rng, kind)
            x, a, b = proposals(regional, small, crop)
            yield x, [quality(m, truth) for m in (a, b, a | b)], bool(truth.any())


@torch.random.fork_rng(devices=[])
def fit(rows, seed):
    torch.manual_seed(seed)
    x, y, changed = [
        torch.tensor(np.asarray(a), dtype=torch.float32)
        for a in zip(*rows, strict=True)
    ]
    mean = x.mean(0)
    scale = x.std(0).clamp_min(0.01)
    x = (x - mean) / scale
    net = nn.Sequential(
        nn.Linear(x.shape[1], 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 3),
        nn.Sigmoid(),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(400):
        pred = net(x + torch.randn_like(x) * 0.04)
        loss = (
            (pred - y) ** 2 * changed[:, None] + pred.square() * (1 - changed[:, None])
        ).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval(), mean, scale


@torch.no_grad()
def estimates(model, x):
    net, mean, scale = model
    return net((torch.from_numpy(x) - mean) / scale).numpy()


def choices(x, a, b, scores):
    base = a if x[0] > 1 else np.zeros_like(a)
    yield "union", base | b
    yield "fine_first", b if b.any() else base
    candidates = (base, b, base | b)
    allowed = [i for i, m in enumerate(candidates) if m.any() and (i == 1 or x[0] > 1)]
    best = max(allowed, key=lambda i: scores[i]) if allowed else 0
    yield "choose", candidates[best]
    yield "filter", candidates[best] if scores[best] > 0.1 else np.zeros_like(a)


@dataclass
class Selector:
    prior: tally.Composition
    detail: pigment.Detail
    model: tuple

    @classmethod
    def from_images(cls, sources, target, valid, seed=42):
        """Fit using four source banks, target references and target calibration photos."""
        if (
            len(sources) != 4
            or any(len(x) < 96 for x in (*sources, target))
            or not len(valid)
        ):
            raise ValueError(
                "Expected four source banks and one target with 96 or more images each, plus validation images"
            )
        sources = [bank[:96] for bank in sources]
        inspector = pigment.Inspector.learn(sources, target[:96], valid, seed)
        return cls.learn(inspector.prior, inspector.model, sources, seed)

    @classmethod
    def learn(cls, prior, detail, sources, seed):
        rows = [
            r
            for i, images in enumerate(sources)
            for r in exercises(prior, detail, images, seed + i)
        ]
        return cls(prior, detail, fit(rows, seed))

    def options(self, image):
        x, a, b = proposals(self.prior, self.detail, image)
        yield from choices(x, a, b, estimates(self.model, x))

    def predict(self, image):
        return dict(self.options(image))["choose"]
