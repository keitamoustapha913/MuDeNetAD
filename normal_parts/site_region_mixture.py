"""Learn recurring groups of patches within an automatically identified region."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from torch import nn

from localization_metrics import load_mask

from . import site_shrink
from .data import load_normals, read
from .five_product_audit import metrics
from .repeatable import Repeatable, features
from .site_region_presence import outline


def fit(x, seed, k=6, balanced=True):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.from_numpy(x)
        mean = x.mean((0, 1))
        std = x.std((0, 1)).clamp_min(1)
        x = (x - mean) / std
        net = nn.Sequential(nn.Linear(x.size(-1), 32), nn.SiLU(), nn.Linear(32, k))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(400):
            idx = torch.randint(len(x), (16, 1))
            j = torch.randint(x.size(1), (16, 128))
            p = net(x[idx, j]).softmax(-1)
            freq = p.mean(1)
            loss = (p * (1 - p)).sum(-1).mean() + (k * freq.mean(0) - 1).square().mean()
            if balanced:
                loss = loss + 0.25 * (k * freq - 1).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval(), mean, std


@torch.no_grad()
def measure(model, bank):
    net, mean, std = model
    x = torch.from_numpy(bank)
    p = net((x - mean) / std).softmax(-1)
    return p.mean(1).numpy()


def collect(images, masks, seed, count=2048):
    rng = np.random.default_rng(seed)
    ids = [rng.choice(np.flatnonzero(m), count, replace=m.sum() < count) for m in masks]
    return np.stack([features(im).reshape(-1, 14)[ids] for im in images])


def score(healthy, observed):
    low = healthy.min(0)
    ratio = np.divide(observed, low, out=np.ones_like(observed), where=low > 1e-4)
    return (ratio.min(-1) < 0.5), (observed > healthy.max(0)).any(-1)


def learn_checks(train, val, masks, seed):
    a, b = [collect(images, masks, seed) for images in (train, val)]
    checks = []
    for balanced in (False, True):
        group = []
        for i in range(len(masks)):
            model = fit(a[:, i], seed, balanced=balanced)
            healthy = np.concatenate([measure(model, d[:, i]) for d in (a, b)])
            group.append((model, healthy))
        checks.append(group)
    return checks


def evaluate(checks, x):
    """Return flags indexed by training objective, shortage/excess, image and region."""
    return np.stack(
        [
            np.stack(
                [
                    score(bank, measure(model, x[:, i]))
                    for i, (model, bank) in enumerate(group)
                ],
                axis=-1,
            )
            for group in checks
        ]
    )


class Mixture:
    """Check for absent appearances in an otherwise occupied region."""

    names = ("shortage", "balanced", "surplus", "consensus", "refined")

    def __init__(self, box, train, val, seed):
        self.box = box
        self.seed = seed
        self.masks = [r.mask for r in box.groups["core"]]
        self.checks = learn_checks(train, val, self.masks, seed)
        self.shrink = site_shrink.learn(train, val, seed)

    def flags(self, im):
        x = collect([im], self.masks, self.seed)
        (raw, _), (balanced, high) = evaluate(self.checks, x)[:, :, 0]
        return raw, balanced, balanced & high, raw & balanced

    def options(self, im, prior):
        if prior.any():
            return [prior] * 4 + [site_shrink.refine(self.shrink, im, prior)]
        proposals = [
            outline(prior.shape, self.box, None, (0, 0), flags)
            for flags in self.flags(im)
        ]
        return proposals + [proposals[-1]]


def run(root, seed):
    train, val = [load_normals(root / g / "good") for g in ("train", "validation")]
    base = Repeatable.learn(train, val, seed)
    if base is None:
        return
    masks = [r.mask for r in base.groups["core"]]
    paths = sorted(root.glob("test/*/*.png"))
    test = [read(p) for p in paths]
    checks = learn_checks(train, val, masks, seed)
    options = []
    for low, high in evaluate(checks, collect(test, masks, seed)):
        options.extend([low, low & high])
    labels = ["reference", "raw", "raw_both", "balanced", "balanced_both"]
    rows = {label: [] for label in labels}
    for i, (p, im) in enumerate(zip(paths, test, strict=True)):
        g = p.parent.name
        blank = np.zeros(im.shape[:2], bool)
        prior = base.options(im)[1].get("core_1", blank)
        truth = load_mask(root, g, p, blank.shape) if g != "good" else blank
        decisions = [prior] + [
            prior if prior.any() else outline(blank.shape, base, None, (0, 0), flags[i])
            for flags in options
        ]
        for label, out in zip(labels, decisions, strict=True):
            rows[label].append(
                (g, (int(truth.sum()), int((truth & out).sum()), int(out.sum())))
            )
    for label, group in rows.items():
        recovered = [
            p.stem
            for p, (g, (_, h, _)), (_, (_, old, _)) in zip(
                paths, group, rows["reference"], strict=True
            )
            if g == "logical_anomalies" and h and not old
        ]
        print(
            seed,
            label,
            [
                metrics(
                    [(g, v) for g, v in group if g != drop],
                    80 if drop == "structural_anomalies" else 85,
                )
                for drop in ("structural_anomalies", "logical_anomalies")
            ],
            recovered,
            flush=True,
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for seed in (42, 7):
        run(Path(sys.argv[1]), seed)
