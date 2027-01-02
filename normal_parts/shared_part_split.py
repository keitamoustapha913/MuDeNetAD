"""Learn breaks in the interior of a repeating material from simulated gaps."""

import cv2 as cv
import numpy as np
import torch
from torch import nn

from .shared_pair_selection import candidates
from .shared_part_rows import rectify


def profile(x, region, axis, step, cut):
    strong = region & (x > cut * 1.7)
    if strong.sum() < step**2 / 2:
        return None
    center, basis, size = rectify(strong, axis)
    half = int(np.ceil(size[1] / 2 + step / 2))
    r = step // 3
    y, z = np.mgrid[-half : half + 1, -r : r + 1]
    xy = (np.stack([z, y], -1) @ basis.T + center).astype("f")
    signal = cv.remap(x, xy, None, cv.INTER_LINEAR).mean(1)
    ids = np.flatnonzero(signal > cut * 1.4)
    if len(ids) < step:
        return None
    values = (signal[ids[0] : ids[-1] + 1] / 255).astype("f")
    return values, center, basis[:, 1], ids[0] - half


def windows(signal, step):
    return np.lib.stride_tricks.sliding_window_view(signal, step)


def synthetic(profiles, step, seed):
    rng = np.random.default_rng(seed)
    clean = np.concatenate([windows(x, step) for x in profiles])
    original = clean[rng.integers(len(clean), size=4096)].copy()
    corrupted = original.copy()
    for row in corrupted:
        width = rng.integers(1, step // 2 + 1)
        start = rng.integers(1, step - width)
        row[start : start + width] *= rng.uniform(0, 0.6)
    return original, corrupted


@torch.random.fork_rng(devices=[])
def train(original, corrupted, seed, random=False):
    torch.manual_seed(seed)
    x = torch.from_numpy(np.vstack([original, corrupted]))
    y = torch.arange(len(x)) >= len(original)
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.SiLU(), nn.Linear(32, 1))
    if random:
        y = y[torch.randperm(len(y))]
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(500):
        idx = torch.randint(len(y), (512,))
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[idx]).flatten(), y[idx].float()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def score(w):
        return net(torch.tensor(w)).flatten().numpy()

    return score


def relative(x):
    return x / np.maximum(x.max(1, keepdims=True), 1e-6)


@torch.random.fork_rng(devices=[])
def segment(original, corrupted, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(relative(np.vstack([original, corrupted])))
    y = torch.from_numpy(
        np.vstack([np.zeros_like(original), original != corrupted])
    ).float()
    step = x.shape[1]
    net = nn.Sequential(nn.Linear(step, 64), nn.SiLU(), nn.Linear(64, step))
    opt = torch.optim.AdamW(net.parameters(), lr=0.01)
    for _ in range(500):
        idx = torch.randint(len(y), (512,))
        loss = nn.functional.binary_cross_entropy_with_logits(net(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def score(w):
        return net(torch.from_numpy(relative(w))).numpy()

    return score


def narrow(region, record, step, segmenter, stretch):
    signal, center, direction, origin = record
    if len(signal) - round(len(signal) / step) * step > stretch:
        return region
    scores = segmenter(windows(signal, step))
    row, col = np.unravel_index(scores.argmax(), scores.shape)
    pos = origin + row + col
    xy = np.indices(region.shape)[::-1].transpose(1, 2, 0)
    return region & (abs((xy - center) @ direction - pos) <= step / 2)


class Splits:
    archive = "shared_pair_selection_results.txt"
    baseline = "fill_empty"

    def __init__(self, images, xs, n, inventory, sections, seed):
        self.methods = {}
        self.details = []
        self.inventory = inventory
        self.step = sections.step
        if not inventory.methods or self.step is None or self.step < 4:
            return
        data = [self.extract(im, x) for im, x in zip(images, xs, strict=True)]
        groups = [
            [s[0] for group in split for _, s in group]
            for split in (data[:n], data[n:])
        ]
        if any(
            len(part) < count
            for part, count in zip(groups, (n, len(images) - n), strict=True)
        ):
            return
        original, corrupted = synthetic(groups[0], self.step, seed)
        _, probe = synthetic(groups[1], self.step, seed + 1)
        self.segmenter = segment(original, corrupted, seed)
        self.stretch = max(
            len(s) - round(len(s) / self.step) * self.step
            for group in groups
            for s in group
        )
        self.scores = {
            "minimum_signal": lambda w: -w.min(1),
            "shuffled_split": train(original, corrupted, seed, True),
            "neural_split": train(original, corrupted, seed),
            "relative_split": lambda w: self.segmenter(w).max(1),
        }
        self.methods = (*self.scores, "stretched", "confirmed_split")
        self.details.append(f"stretch_limit {self.stretch}")
        self.limits = {}
        for name, score in self.scores.items():
            limit = max(
                score(windows(s, self.step)).max() for group in groups for s in group
            )
            self.limits[name] = limit
            hits = int((score(probe) > limit).sum())
            self.details.append(
                f"split {name} {len(groups[0])} {len(groups[1])} {limit:.5f} {hits} {len(probe)}"
            )

    def extract(self, im, x):
        model = self.inventory.body
        labels, ids, _ = candidates(model.predict(im), x, self.inventory.k)
        result = []
        for i in ids[:2]:
            region = labels == i
            s = profile(x, region, model.base.axes[:, 0], self.step, model.base.cut)
            if s is not None:
                result.append((region, s))
        return result

    def locate(self, im, x, prior):
        outputs = dict.fromkeys(self.methods, None)
        if prior.any() or not self.methods:
            return outputs
        data = self.extract(im, x)
        extended = [
            region
            for region, (signal, *_) in data
            if len(signal) - round(len(signal) / self.step) * self.step > self.stretch
        ]
        if len(extended) == 1:
            outputs["stretched"] = extended[0]
        for name, score in self.scores.items():
            suspects = [
                (region, s)
                for region, s in data
                if score(windows(s[0], self.step)).max() > self.limits[name]
            ]
            if len(suspects) == 1:
                region, record = suspects[0]
                if name == "relative_split" and region is outputs["stretched"]:
                    outputs["confirmed_split"] = region
                outputs[name] = (
                    narrow(region, record, self.step, self.segmenter, self.stretch)
                    if name == "relative_split"
                    else region
                )
        return outputs
