"""Discover type counts from repeated mobile patterns without component labels."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .aligned_surplus import place, project
from .mobile_parts import gray_grid, ranked, train_centers
from .nested import CountNet
from .patch_break import align, fit, patches
from .patch_search import PatchSearch


def embed(z, k):
    x = torch.tensor(z, dtype=torch.float32).reshape(-1, 1, 48, 48)
    x = F.avg_pool2d(x, 3)
    x = (x - x.mean((2, 3), keepdim=True)) / x.std((2, 3), keepdim=True).clamp_min(1)
    return x.reshape(-1, k, 16, 16)


def fit_net(x, k, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Flatten(2), nn.Linear(256, 48), nn.SiLU(), nn.Linear(48, k))
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    for j in range(600):
        z = x[torch.randint(len(x), (64,))]
        y = z.rot90(int(torch.randint(4, ())), (-1, -2))
        if torch.rand(()) > 0.5:
            y = y.flip(-1)
        a, b = net(z).softmax(-1), net(y + 0.1 * torch.randn_like(y)).softmax(-1)
        loss = CountNet.objective((a + b) / 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def classify(net, x):
    prob = torch.stack([net(x.rot90(i, (-1, -2))).softmax(-1) for i in range(4)]).mean(
        0
    )
    confidence, labels = prob.max(-1)
    counts = F.one_hot(labels, prob.shape[-1]).sum(1)
    return labels.numpy(), counts.numpy(), confidence.min(1).values.numpy()


def discover(x, validation, seed):
    for k in range(x.shape[1], 1, -1):
        net = fit_net(x, k, seed)
        labels, counts, confidence = classify(net, x)
        expected = np.median(counts, axis=0)
        if (
            expected.min() < 1
            or expected.sum() != x.shape[1]
            or (counts == expected).all(1).mean() < 0.95
        ):
            continue
        _, held, _ = classify(net, validation)
        if (held == expected).all(1).mean() >= 0.95:
            return net, expected, labels, float(confidence.min())
    return None


@dataclass
class MovingTypes:
    search: PatchSearch
    center: nn.Module
    template: np.ndarray
    kinds: nn.Module
    expected: np.ndarray
    confidence: float
    prototypes: np.ndarray
    examples: torch.Tensor
    distance: float
    low: float
    high: float
    validation: dict

    @staticmethod
    @torch.no_grad()
    def locate(search, center, image):
        field = center(torch.from_numpy(gray_grid(image)[None]))[0].numpy()
        return ranked(field, round(1.2 * search.outer), search.count, image.shape)

    @classmethod
    def learn(cls, train, val, seed):
        with torch.random.fork_rng(devices=[]):
            search = PatchSearch.learn(train)
            if search is None:
                return None
            points = np.stack([search.locate(im)[:-1, :2] for im in train])
            center = train_centers(train, points, seed)
            rows, checks = [
                np.stack([cls.locate(search, center, im) for im in images])
                for images in (train, val)
            ]
            low, high = checks[:, -1, 2].max(), checks[:, -2, 2].min()
            if not np.isfinite([low, high]).all() or low >= high:
                return None
            template, tiles = fit(patches(train, rows))
            held = align(patches(val, checks), template)[0]
            x, y = [embed(z, search.count) for z in (tiles, held)]
            result = discover(x, y, seed)
            if result is None:
                return None
            net, expected, labels, conf = result
            prototypes = np.stack(
                [
                    np.median(tiles[labels.ravel() == i], axis=0).astype("uint8")
                    for i in range(len(expected))
                ]
            )
            examples = x.flatten(0, 1).flatten(1)
            distance = float(
                torch.cdist(y.flatten(0, 1).flatten(1), examples).min(1).values.max()
            )
            kinds, counts, _ = classify(net, y)
            rng = np.random.default_rng(seed)
            shuffled = []
            for _ in range(100):
                random = rng.permutation(kinds.ravel()).reshape(kinds.shape)
                shuffled.append(
                    int((np.eye(len(expected))[random].sum(1) == expected).all(1).sum())
                )
            report = {
                "expected": expected.tolist(),
                "valid": int((counts == expected).all(1).sum()),
                "total": len(y),
                "shuffled_max": max(shuffled),
                "shuffled_mean": float(np.mean(shuffled)),
                "confidence": conf,
                "distance": distance,
                "low": float(low),
                "high": float(high),
            }
            if report["valid"] <= max(shuffled):
                return None
            return cls(
                search,
                center,
                template,
                net,
                expected,
                conf,
                prototypes,
                examples,
                distance,
                low,
                high,
                report,
            )

    def inspect(self, image):
        peaks = self.locate(self.search, self.center, image)
        if peaks[-2, 2] <= self.low:
            return "missing", None
        if peaks[-2, 2] < self.high:
            return "uncertain", None
        surplus = peaks[-1, 2] >= self.high
        if not surplus:
            peaks = peaks[:-1]
        raw = patches([image], [peaks], spare=False)[0]
        tiles = align(raw, self.template)[0]
        x = embed(tiles, len(peaks))
        labels, counts, confidence = classify(self.kinds, x)
        if np.array_equal(counts[0], self.expected):
            return "normal", None
        if (
            confidence[0] < self.confidence
            or torch.cdist(x[0].flatten(1), self.examples).min(1).values.max()
            > self.distance
        ):
            return ("uncertain" if surplus else "unverified"), None
        if not surplus:
            return "substitution", None
        mask = np.zeros(image.shape[:2], bool)
        for i, label in enumerate(labels[0]):
            if counts[0, label] > self.expected[label]:
                delta, crop = place(raw[i], self.prototypes[label])
                mask |= project(mask.shape, crop, peaks[i, :2] + delta)
        return "extra", mask
