"""Learn an additive component measurement that is stable across normal sets."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .aligned_surplus import place, project
from .free_space import FreeSpace
from .mobile_parts import movement_region, train_centers
from .moving_types import MovingTypes, embed
from .patch_break import align, fit, patches
from .patch_search import PatchSearch


class BalanceNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.encode(x.flatten(2)).squeeze(-1)

    @classmethod
    def learn(cls, patches, seed, *, shuffle=False, steps=500):
        torch.manual_seed(seed)
        n, k, h, w = patches.shape
        net = cls(h * w)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for _ in range(steps):
            batch = patches[torch.randint(n, (64,))]
            order = torch.randperm(64 * k)
            if shuffle:
                batch = batch.flatten(0, 1)[order].view_as(batch)
            rotated = batch.rot90(int(torch.randint(4, ())), (-1, -2))
            rotated = rotated + torch.randn_like(rotated) * 0.1
            a, b = net(batch), net(rotated)
            values = (a + b) * 0.5
            loss = (
                values.sum(1).var() / k
                + (values.std() - 1).square()
                + values.mean().square()
                + (a - b).square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        return net.eval()

    @torch.no_grad()
    def measure(self, x):
        return (
            torch.stack([self(x.rot90(i, (-1, -2))) for i in range(4)]).mean(0).numpy()
        )


def score(train, observed):
    return abs(observed.sum(1) - np.median(train.sum(1))) / max(
        float(train.std()), 1e-6
    )


@dataclass
class BalancedParts:
    search: PatchSearch
    center: nn.Module
    space: FreeSpace
    template: np.ndarray
    examples: torch.Tensor
    tiles: np.ndarray
    low: float
    high: float
    distance: float
    models: dict
    validation: dict

    @classmethod
    def learn(cls, train, val, seed):
        search = PatchSearch.learn(train)
        if search is None:
            return None
        points = np.stack([search.locate(im)[:-1, :2] for im in train])
        center = train_centers(train, points, seed)

        def locate(ims):
            return np.stack([MovingTypes.locate(search, center, im) for im in ims])

        rows = locate(train)
        checks = locate(val)
        high = checks[:, -2, 2].min()
        low = checks[:, -1, 2].max()
        if not np.isfinite([low, high]).all() or low >= high:
            return None
        radius = search.outer * max(train.shape[1:3]) / 192
        region = movement_region(train, rows[:, :-1, :2], radius, seed)
        if region is None:
            return None
        space = FreeSpace.learn(
            train, SimpleNamespace(region=region, radius=radius), seed
        )
        if space is None:
            return None
        template, tiles = fit(patches(train, rows))
        x = embed(tiles, search.count)
        y = embed(align(patches(val, checks), template)[0], search.count)
        bank = x.flatten(0, 1).flatten(1)
        limit = torch.cdist(y.flatten(0, 1).flatten(1), bank).amin(1).max().item()
        models = {}
        results = {}
        for name in ["normal", "shuffle"]:
            net = BalanceNet.learn(x, seed, shuffle=name == "shuffle")
            own = net.measure(x)
            held = net.measure(y)
            cutoff = score(own, held).max()
            models[name] = (net, own, cutoff)
            rng = np.random.default_rng(seed)
            random = np.stack(
                [
                    rng.permutation(held.flatten()).reshape(held.shape)
                    for _ in range(100)
                ]
            )
            results[name] = {
                "cutoff": float(cutoff),
                "spread": float(held.sum(1).std() / held.std()),
                "shuffled_spread": float(random.sum(2).std() / held.std()),
                "quantiles": np.quantile(own, [0, 0.25, 0.5, 0.75, 1]).tolist(),
                "positive": np.bincount(
                    (held > 0).sum(1), minlength=search.count + 1
                ).tolist(),
            }
        return cls(
            search,
            center,
            space,
            template,
            bank,
            tiles,
            low,
            high,
            limit,
            models,
            results,
        )

    def inspect(self, image):
        peaks = MovingTypes.locate(self.search, self.center, image)
        short = peaks[-2, 2] <= self.low
        extra = peaks[-1, 2] >= self.high
        full = peaks[-2, 2] >= self.high and not extra
        raw = patches([image], [peaks], spare=False)[0]
        x = embed(align(raw, self.template)[0], len(peaks))
        distances = torch.cdist(x[0].flatten(1), self.examples)
        familiar = distances[:-1].amin(1).max().item() <= self.distance
        flags = {"count": short}
        scores = {}
        for name, (net, own, cutoff) in self.models.items():
            value = score(own, net.measure(x[:, :-1]))[0]
            scores[name] = value
            flags[name] = short or (full and value > cutoff)
            flags[name + "_verified"] = short or (full and value > cutoff and familiar)
        blank = np.zeros(image.shape[:2], bool)
        area = self.space.predict(image) if any(flags.values()) else blank
        masks = {k: area if flag else blank for k, flag in flags.items()}
        for name in ("all", "best", "restore", "novel"):
            masks[name] = masks["normal"]
        if extra:
            net, own, cutoff = self.models["normal"]
            costs = removals(own, net.measure(x)[0])
            regions = []
            for patch, point, dist in zip(raw, peaks, distances, strict=True):
                # Estimate the object silhouette without discretizing its type.
                nearest = dist.topk(min(15, len(dist)), largest=False).indices.numpy()
                reference = np.median(self.tiles[nearest], 0).astype("uint8")
                delta, crop = place(patch, reference)
                regions.append(project(blank.shape, crop, point[:2] + delta))
            regions = np.stack(regions)
            masks["all"] = regions.any(0)
            masks["best"] = regions[costs.argmin()]
            masks["restore"] = regions[costs <= cutoff].any(0)
            active = resolve(costs, cutoff, distances.amin(1).numpy(), self.distance)
            masks["novel"] = regions[active].any(0)
        return masks, scores

    def predict(self, image):
        return self.inspect(image)[0]["restore"]


def removals(reference, values):
    """Measure inventory error after each possible single removal."""
    keep = ~np.eye(len(values), dtype=bool)
    return score(
        reference, np.broadcast_to(values, keep.shape)[keep].reshape(len(values), -1)
    )


def resolve(costs, cutoff, distances, limit):
    """Prefer a unique unfamiliar part only if its removal restores balance."""
    active = costs <= cutoff
    unusual = distances > limit
    if unusual.sum() == 1 and (active & unusual).any():
        return unusual
    return active
