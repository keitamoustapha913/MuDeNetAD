"""Estimate which pixels of a connected warning belong to a synthetic change."""

from collections.abc import Callable
from dataclasses import dataclass

import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import shared_surface_rank as rank
from . import shared_surface_swap as swap
from .shared_experts import groups
from .shared_surface_rank import candidates


def features(z, ref):
    avg, std = ref
    field = cv.blur(z, (3, 3))
    scaled = (z - avg) / std
    wide = cv.blur(z, (7, 7))
    for mask, d in candidates(z, ref):
        local = np.column_stack(
            [
                z[mask],
                field[mask],
                wide[mask],
                scaled[mask],
                field[mask] / d[2],
                cv.distanceTransform(np.pad(mask.astype("B"), 1), cv.DIST_L2, 5)[
                    1:-1, 1:-1
                ][mask],
            ]
        )
        yield (
            mask,
            np.column_stack([local, np.broadcast_to(d, (len(local), len(d)))]).astype(
                "f"
            ),
        )


@torch.random.fork_rng(devices=[])
def train(records, refs, seed):
    torch.manual_seed(seed)
    rows = [(x, target[m]) for r, z, target in records for m, x in features(z, refs[r])]
    if not rows:
        return None
    x, y = [
        torch.from_numpy(np.concatenate(a)).float() for a in zip(*rows, strict=True)
    ]
    if not y.any() or y.all():
        return None
    mean = x.mean(0)
    std = x.std(0).clamp_min(0.001)
    x = (x - mean) / std
    net = nn.Sequential(
        nn.Linear(x.size(1), 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.005)
    for _ in range(500):
        idx = torch.randint(len(y), (1024,))
        loss = F.binary_cross_entropy_with_logits(net(x[idx]).flatten(), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(x):
        return net((torch.from_numpy(x) - mean) / std).flatten().sigmoid().numpy()

    return predict


def calibrate(records, refs, predict):
    """Choose a cutoff by mean Dice across synthetic validation edits."""
    grid = np.arange(1, 20) / 20
    totals = np.zeros((2, len(grid)))
    for role, z, target in records:
        if role not in refs or not target.any():
            continue
        maps = np.zeros((2, *z.shape), "f")
        for mask, x in features(z, refs[role]):
            maps[:, mask] = np.stack([x[:, 4], predict(x)])
        marked = maps[:, :, :, None] > grid
        hits = marked[:, target].sum(1)
        totals += 2 * hits / (target.sum() + marked.sum((1, 2)))
    if not totals[1].any():
        return None
    return grid[totals.argmax(1)]


@dataclass
class Extent:
    detector: rank.Rank
    predict_pixels: Callable
    cuts: np.ndarray

    @classmethod
    def learn(cls, detector, images, valid, seed):
        model = detector.swap
        bank, donors = swap.sample(images, model.parts, seed)
        predict = train(
            rank.examples(model.net, bank, donors, seed), model.references, seed
        )
        if predict is None:
            return None
        held, _ = swap.sample(valid, model.parts, seed)
        cuts = calibrate(
            rank.examples(model.net, held, donors, seed + 1), model.references, predict
        )
        return cls(detector, predict, cuts) if cuts is not None else None

    def options(self, image, prior):
        outputs = dict.fromkeys(("prior", "relative", "fixed", "learned"), prior)
        if prior.any():
            return outputs
        model = self.detector.swap
        first = model.options(image, prior)["agree"]
        agreed = first.any()
        original = first if agreed else self.detector.options(image, first)["core"]
        if not original.any():
            return outputs
        outputs["prior"] = original
        for role, crops in groups(image, model.parts):
            if role not in model.references:
                continue
            for (a, b, s, _), z in zip(
                crops, swap.response(model.net, crops), strict=True
            ):
                if not original[b : b + s, a : a + s].any():
                    continue
                ref = model.references[role]
                trigger = swap.triggers(z, ref, model.limits[role])["agree"]
                for mask, x in features(z, ref):
                    if agreed:
                        if not (trigger & mask).any():
                            continue
                    else:
                        d = x[0, 6:]
                        if role not in self.detector.limits or not np.all(
                            np.array([self.detector.score(d), d[0]])
                            > self.detector.limits[role]
                        ):
                            continue
                    maps = np.zeros((*z.shape, 2), "f")
                    maps[mask] = np.column_stack([x[:, 4], self.predict_pixels(x)])
                    relative, learned = cv.split(cv.resize(maps, (s, s)))
                    for name, patch in (
                        ("relative", relative > self.cuts[0]),
                        ("fixed", learned > 0.5),
                        ("learned", learned > self.cuts[1]),
                    ):
                        if outputs[name] is prior:
                            outputs[name] = prior.copy()
                        outputs[name][b : b + s, a : a + s] |= patch
        for name, mask in outputs.items():
            if not mask.any():
                outputs[name] = original
        return outputs


@dataclass
class Inspector:
    previous: rank.Inspector
    extent: Extent | None

    @classmethod
    def learn(cls, sources, images, valid, seed):
        previous = rank.Inspector.learn(sources, images, valid, seed)
        extent = (
            Extent.learn(previous.rank, images, valid, seed) if previous.rank else None
        )
        return cls(previous, extent)

    def predict(self, image):
        if self.extent is None:
            return self.previous.predict(image)
        # Rebuild both surface masks from the same input they originally received.
        before_surfaces = self.previous.base.base.predict(image)
        return self.extent.options(image, before_surfaces)["learned"]
