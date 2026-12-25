"""Reconstruct local defect extent from a coarse fragment and image evidence."""

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def patch(images, rng, side):
    im = images[rng.integers(len(images))]
    y, x = rng.integers(np.array(im.shape[:2]) - side + 1)
    return cv.resize(
        im[y : y + side, x : x + side], (64, 64), interpolation=cv.INTER_AREA
    ).astype("f")


def example(images, rng, *, fragments=True):
    side = int(rng.integers(40, min(161, *images.shape[1:3])))
    bg = patch(images, rng, side)
    donor = patch(images, rng, side)
    y, x = np.indices((64, 64), dtype="f") - 31.5
    angle = rng.uniform(-np.pi, np.pi)
    u = x * np.cos(angle) + y * np.sin(angle) + rng.uniform(-5, 5)
    v = y * np.cos(angle) - x * np.sin(angle) + rng.uniform(-5, 5)
    taper = rng.uniform(-0.02, 0.02)
    a = rng.uniform(9, 27)
    b = rng.uniform(3, a)
    texture = cv.resize(rng.standard_normal((7, 7)).astype("f"), (64, 64))
    distance = np.hypot(u / a, (v + taper * u * u) / b) + texture * rng.uniform(0, 0.22)
    mask = np.uint8(distance < 1)
    mode = rng.integers(4)
    if mode == 1:
        donor = bg * rng.uniform(0.25, 0.85)
    elif mode == 2:
        donor = rng.uniform(0, 255, (1, 1, 3))
    elif mode == 3:
        donor = bg + rng.normal(0, 60, 3)
    alpha = cv.GaussianBlur(
        mask.astype("f"), (11, 11), rng.uniform(0.4, 2.4)
    ) * rng.uniform(0.35, 1)
    mixed = bg + (donor.clip(0, 255) - bg) * alpha[..., None]
    offset = cv.resize(rng.normal(0, 1.6, (5, 5, 2)).astype("f"), (64, 64))
    seed = cv.remap(
        mask,
        (x + 31.5 + offset[:, :, 0]).astype("f"),
        (y + 31.5 + offset[:, :, 1]).astype("f"),
        cv.INTER_NEAREST,
    )
    phase = rng.random()
    size = 2 * int(rng.integers(1, 5)) + 1
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
    if phase < 0.25:
        seed = cv.dilate(seed, kernel)
    elif phase < 0.5:
        seed = cv.erode(seed, kernel)
    elif phase < 0.9:
        # Keep a partial observation, sometimes displaced from the center.
        partial = seed & (
            (distance < rng.uniform(0.45, 0.95)) & (u / a < rng.uniform(-0.1, 1))
        )
        if fragments:
            seed = partial
    if not seed.any():
        seed = mask.copy()
    return inputs(np.float32(mixed), seed), mask


def inputs(image, seed):
    im = image.astype("f")
    local = im - cv.GaussianBlur(im, (9, 9), 2)
    return np.dstack((im / 128 - 1, local / 32, seed.astype("f") * 2 - 1))


def network():
    layers = []
    for i, d in enumerate((1, 1, 2, 4, 4, 2, 1)):
        layers.extend(
            (nn.Conv2d(7 if not i else 16, 16, 3, dilation=d, padding=d), nn.SiLU())
        )
    return nn.Sequential(*layers, nn.Conv2d(16, 1, 1)).to(
        memory_format=torch.channels_last
    )


def fit(images, seed, *, steps=900, fragments=True):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    for step in range(steps):
        if step == steps * 4 // 5:
            optimizer.param_groups[0]["lr"] = 0.0008
        data, target = map(
            np.stack,
            zip(*(example(images, rng, fragments=fragments) for _ in range(12))),
        )
        x = torch.from_numpy(data).permute(0, 3, 1, 2)
        y = torch.from_numpy(target).float()
        logits = model(x)[:, 0]
        loss = F.binary_cross_entropy_with_logits(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def view(image, mask):
    """Cover both the visible fragment and a margin of nearby texture."""
    x, y, w, h = cv.boundingRect(np.uint8(mask))
    side = max(40, 2 * max(w, h))
    start = (x - (side - w) // 2, y - (side - h) // 2)
    left, top = start
    yy, xx = np.mgrid[top : top + side, left : left + side]
    region = image[yy.clip(0, len(image) - 1), xx.clip(0, image.shape[1] - 1)]
    seed = mask[yy.clip(0, len(image) - 1), xx.clip(0, image.shape[1] - 1)]
    region = cv.resize(region, (64, 64), interpolation=cv.INTER_AREA)
    seed = cv.resize(np.float32(seed), (64, 64), interpolation=cv.INTER_AREA) > 0.5
    return inputs(region, seed), start, side


@torch.no_grad()
def score(net, image, mask, *, rotate=True):
    data, (x, y), side = view(image, mask)
    turns = range(4) if rotate else range(1)
    batch = np.stack([np.rot90(data, k) for k in turns])
    out = net(torch.from_numpy(batch).permute(0, 3, 1, 2))[:, 0].numpy()
    mean = np.mean([np.rot90(a, -k) for k, a in enumerate(out)], axis=0)
    full = np.full(mask.shape, -np.inf, "f")
    y0, x0 = max(0, y), max(0, x)
    bottom, right = min(len(mask), y + side), min(mask.shape[1], x + side)
    full[y0:bottom, x0:right] = cv.resize(mean, (side, side))[
        y0 - y : bottom - y, x0 - x : right - x
    ]
    return full


def alternatives(net, image, mask):
    if not mask.any():
        return {}
    z = score(net, image, mask)
    out = {}
    for k in (-1, 0, 1, 2, 3):
        m = z > k
        out[f"grow{k}"] = mask | m
        out[f"new{k}"] = m
    out["single"] = mask | (score(net, image, mask, rotate=False) > 0)
    return out


@torch.no_grad()
def probe(images, models, seed, n=512):
    report = {}
    for kind in ("fragment", "jitter"):
        # The same clean and edited crops in both sets isolate the seed-mask error.
        rng = np.random.default_rng(seed + 1234)
        x, y = map(
            np.stack,
            zip(
                *(example(images, rng, fragments=kind == "fragment") for _ in range(n))
            ),
        )
        original = x[:, :, :, -1] > 0

        def dice(m, y=y):
            return float(
                (2 * (m & y).sum((1, 2)) / (m.sum((1, 2)) + y.sum((1, 2)))).mean()
            )

        scores = {"prior": dice(original)}
        for name, net in models.items():
            raw = torch.cat(
                [
                    net(batch)
                    for batch in torch.from_numpy(x).permute(0, 3, 1, 2).split(16)
                ]
            )[:, 0].numpy()
            scores[name] = dice(raw > 0)
            scores[name + "_grow"] = dice(original | (raw > 0))
        report[kind] = scores
    return report


# The crop spans twice the longest axis. Training windows end at 160 pixels.
LIMIT = 80


def train_models(train, val, seed):
    models = {
        k: fit(train, seed, fragments=k == "fragment") for k in ("fragment", "jitter")
    }
    return models, probe(val, models, seed)


def enable_growth(report):
    """Require both models to improve both probes and the edge model to win."""
    return all(
        scores["jitter_grow"] > scores["fragment_grow"] > scores["prior"]
        for scores in (report["fragment"], report["jitter"])
    )


class FragmentContext:
    def __init__(self, prior, model, *, edge_model=None):
        self.prior = prior
        self.model = model
        self.edge_model = edge_model if edge_model is not None else model

    @classmethod
    def learn(cls, train, val, seed=42):
        from .component_shadow import ShadowContext

        prior = ShadowContext.learn(train, val, seed)
        models, report = train_models(train, val, seed)
        return cls(
            prior,
            models["jitter"] if enable_growth(report) else None,
            edge_model=models["jitter"],
        )

    def predict(self, image):
        mask = self.prior.predict(image)
        if self.model is None or not mask.any():
            return mask
        _, _, w, h = cv.boundingRect(np.uint8(mask))
        if max(w, h) > LIMIT:
            return mask
        return mask | (score(self.model, image, mask) > 0)
