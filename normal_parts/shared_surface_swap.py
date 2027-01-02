"""Learn local surface incompatibility from healthy components and donor patches."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import shared_filaments as previous
from .shared_blends import Blends, select
from .shared_experts import groups
from .shared_portions import Portions
from .shared_scars import scarin


def exchange(image, donor, rng):
    """Paste an irregular patch while sometimes retaining the original mean color."""
    h, w = image.shape[:2]
    y, x = rng.integers(0, h), rng.integers(0, w)
    a, b = rng.uniform(3, 18, 2)
    theta = rng.uniform(0, np.pi)
    dy, dx = np.ogrid[-y : h - y, -x : w - x]
    radius = ((dx * np.cos(theta) + dy * np.sin(theta)) / a) ** 2 + (
        (dy * np.cos(theta) - dx * np.sin(theta)) / b
    ) ** 2
    field = cv.resize(rng.standard_normal((16, 16)).astype("f"), (w, h))
    patch = radius < 1 + 0.28 * field
    patch[y, x] = True
    alpha = cv.GaussianBlur(patch.astype("f"), (0, 0), rng.uniform(0.35, 1.3))[
        ..., None
    ]
    src = donor.astype("f")
    if rng.random() < 0.5:
        src += image[patch].mean(0) - src[patch].mean(0)
    return np.clip(image * (1 - alpha) + src * alpha, 0, 255).astype("B"), patch


@torch.random.fork_rng(devices=[])
def train(bank, donors, seed, steps=350, *, edit=exchange):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Conv2d(6, 16, 5, 2, 2),
        nn.BatchNorm2d(16),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=1),
        nn.BatchNorm2d(16),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=2, dilation=2),
        nn.BatchNorm2d(16),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=4, dilation=4),
        nn.BatchNorm2d(16),
        nn.SiLU(),
        nn.Conv2d(16, 1, 1),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(steps):
        pairs = [
            edit(bank[i], donors[j], rng)
            for i, j in zip(
                rng.integers(len(bank), size=12),
                rng.integers(len(donors), size=12),
                strict=True,
            )
        ]
        x, y = zip(*pairs, strict=True)
        logits = net(scarin(x))[:, 0]
        truth = torch.from_numpy(np.stack(y)[:, ::2, ::2]).float()
        loss = F.binary_cross_entropy_with_logits(
            logits, truth, pos_weight=torch.tensor(6.0)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()


def sample(images, parts, seed):
    rng = np.random.default_rng(seed)
    bank = {}
    donors = []
    for im in images:
        for role, crops in groups(im, parts):
            bank.setdefault(role, []).extend(c[-1] for c in crops)
        for _ in range(8):
            y, x = rng.integers(np.array(im.shape[:2]) - 79)
            donors.append(im[y : y + 80, x : x + 80])
    return bank, donors


@torch.no_grad()
def response(net, crops):
    k = len(crops)
    batch = [np.rot90(c[-1], i) for i in range(4) for c in crops]
    scores = net(scarin(batch))[:, 0]
    z = scores.reshape(4, k, *scores.shape[-2:]).numpy()
    return np.mean([np.rot90(a, -i, axes=(1, 2)) for i, a in enumerate(z)], 0)


def calibrate(records):
    stack = np.stack(records)
    avg = np.mean(stack, 0)
    std = np.maximum(np.std(stack, 0), 0.5)
    return avg, std


def fields(z, ref):
    avg, std = ref
    return {
        "raw": cv.blur(z, (3, 3)),
        "wide": cv.blur(z, (7, 7)),
        "relative": cv.blur(z - avg, (7, 7)),
        "scaled": cv.blur((z - avg) / std, (7, 7)),
    }


def outline(z, trigger, side):
    """Grow from accepted seeds through positive local evidence only."""
    if not trigger.any():
        return None
    _, labels = cv.connectedComponents((cv.blur(z, (3, 3)) > 0).astype("B"))
    good = np.unique(labels[trigger])
    if not np.any(good):
        return None
    return cv.resize(np.isin(labels, good[good != 0]).astype("f"), (side, side)) > 0.5


def triggers(z, ref, limits):
    maps = fields(z, ref)
    accepted = {name: m > limits[name] for name, m in maps.items()}
    accepted["agree"] = accepted["wide"] & accepted["scaled"]
    accepted["strong"] = maps["wide"] > limits["wide"] + 0.25 * abs(limits["wide"])
    return accepted


@dataclass
class Swap:
    parts: list
    net: nn.Module
    references: dict
    limits: dict

    @classmethod
    def learn(cls, images, valid, seed, *, edit=exchange, steps=350):
        regions = select(images, Blends.learn(images, valid, seed))
        parts = Portions.learn(regions, images, valid, seed)
        if not parts:
            return None
        bank, donors = sample(images, parts, seed)
        if not bank:
            return None
        net = train(
            [im for crops in bank.values() for im in crops],
            donors,
            seed,
            steps=steps,
            edit=edit,
        )
        references = {}
        limits = {}
        for role, crops in bank.items():
            scores = np.concatenate(
                [
                    response(net, [(0, 0, 80, im) for im in crops[i : i + 8]])
                    for i in range(0, len(crops), 8)
                ]
            )
            references[role] = calibrate(scores)
            limits[role] = {}
            for z in scores:
                update(limits[role], fields(z, references[role]))
        for im in valid:
            for role, crops in groups(im, parts):
                if role in references:
                    for z in response(net, crops):
                        update(limits[role], fields(z, references[role]))
        return cls(parts, net, references, limits)

    def options(self, image, prior):
        return self.from_groups(groups(image, self.parts), prior)

    def from_groups(self, items, prior):
        masks = dict.fromkeys(
            ("prior", "raw", "wide", "relative", "scaled", "agree", "strong"), prior
        )
        if prior.any():
            return masks
        for role, crops in items:
            if role not in self.references:
                continue
            for (a, b, side, _), z in zip(
                crops, response(self.net, crops), strict=True
            ):
                for name, trigger in triggers(
                    z, self.references[role], self.limits[role]
                ).items():
                    patch = outline(z, trigger, side)
                    if patch is not None:
                        if masks[name] is prior:
                            masks[name] = prior.copy()
                        masks[name][b : b + side, a : a + side] |= patch
        return masks


def update(limits, values):
    for name, m in values.items():
        limits[name] = max(limits.get(name, -np.inf), float(m.max()))


@dataclass
class Inspector:
    base: previous.Inspector
    swap: Swap | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        return cls(
            previous.Inspector.learn(sources, images, valid, seed),
            Swap.learn(images, valid, seed),
        )

    def predict(self, image):
        prior = self.base.predict(image)
        return prior if self.swap is None else self.swap.options(image, prior)["agree"]
