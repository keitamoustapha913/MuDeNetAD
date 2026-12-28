"""Narrow a region warning when another learned material occupies only part of it."""

import cv2 as cv
import numpy as np
import torch

from .repeatable import features


@torch.no_grad()
def probabilities(model, im):
    net, mean, std = model
    return net((torch.from_numpy(features(im)) - mean) / std).softmax(-1).numpy()


def largest(change, mask):
    active = (change > 0.5) & mask
    n, labels, stats, _ = cv.connectedComponentsWithStats(active.astype("uint8"))
    if n == 1:
        return active
    return labels == 1 + stats[1:, cv.CC_STAT_AREA].argmax()


def spread(change, mask):
    return (change[mask] > 0.3).mean()


def full(mask, shape):
    return (
        cv.resize(mask.astype("uint8"), shape[::-1], interpolation=cv.INTER_NEAREST) > 0
    )


def material_change(p, mean, i):
    # Exclude the region's own material and the background class.
    delta = p[:, :, :-1] - mean[:, :, :-1]
    delta[:, :, i] = 0
    return cv.blur(delta.max(2), (7, 7))


def stats(p, change, mask, patch, i):
    rest = mask & ~patch
    return [
        patch.sum() / mask.sum(),
        p[rest, i].mean(),
        p[patch, i].mean(),
        p[rest, -1].mean(),
        change[rest].mean(),
        change[rest].std(),
        change[patch].mean(),
        change[patch].std(),
    ]


def simulate(bank, mean, masks, seed, count=1600):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(count):
        i, j = rng.choice(len(masks), 2, replace=False)
        mask = masks[i]
        p = bank[rng.integers(len(bank))].copy()
        # Local transfer, full replacement, missing material or diffuse mixing.
        mode = rng.integers(4)
        size = rng.integers(2, 9)
        field = cv.resize(
            rng.standard_normal((size, size)).astype("f"),
            mask.shape[::-1],
            interpolation=cv.INTER_CUBIC,
        )
        swap = mask & (field >= np.quantile(field[mask], rng.uniform(0.05, 0.95)))
        if mode == 1:
            swap = mask
        if mode == 2:
            p[mask] = np.eye(p.shape[2])[-1]
        pool = bank[rng.integers(len(bank))][masks[j]]
        p[swap] = pool[rng.integers(len(pool), size=swap.sum())]
        truth = mask if mode in (1, 2, 3) else swap
        if mode == 3:
            # Spread the change throughout the surrounding material.
            rest = mask & ~swap
            alpha = rng.uniform(0.15, 0.65)
            p[rest] = (1 - alpha) * p[rest] + alpha * pool[
                rng.integers(len(pool), size=rest.sum())
            ]
        change = material_change(p, mean, i)
        patch = largest(change, mask)
        if not patch.any() or not (mask & ~patch).any():
            continue
        gain = 2 * (patch & truth).sum() / (
            patch.sum() + truth.sum()
        ) - 2 * truth.sum() / (mask.sum() + truth.sum())
        rows.append(stats(p, change, mask, patch, i) + [gain])
    return np.array(rows, dtype="f")


def learn_gain(rows, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        x = torch.from_numpy(rows[:, :-1])
        mean = x.mean(0)
        std = x.std(0).clamp_min(0.001)
        x = (x - mean) / std
        y = torch.from_numpy(rows[:, -1:])
        model = torch.nn.Sequential(
            torch.nn.Linear(x.size(1), 16), torch.nn.SiLU(), torch.nn.Linear(16, 1)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.01)
        for _ in range(300):
            idx = torch.randint(len(x), (128,))
            loss = (model(x[idx]) - y[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        return model.eval(), mean, std


@torch.no_grad()
def gain(net, features):
    model, mean, std = net
    return model((torch.tensor(features, dtype=torch.float32) - mean) / std).item()


class Transfer:
    names = ("transfer", "retained", "compact", "gain", "cautious")

    comparisons = names + ("compact_surplus", "cautious_surplus")

    def compare(self, im, baseline, refined, surplus):
        results = self.options(im, refined)
        alternate = results if baseline.any() else self.options(im, surplus)
        return results + [
            alternate[self.names.index(label)] for label in ("compact", "cautious")
        ]

    def __init__(self, region, train, val, seed):
        self.model = region.model
        self.masks = [part.mask for part in region.box.groups["learned"]]
        bank = np.stack([probabilities(self.model, im) for im in train])
        self.mean = bank.mean(0)
        self.limit = np.zeros(len(self.masks), int)
        self.scatter = np.zeros(len(self.masks))
        validation = np.stack([probabilities(self.model, im) for im in val])
        rows = simulate(bank, self.mean, self.masks, seed)
        self.net = learn_gain(rows, seed) if len(rows) > 1 else None
        calibration = simulate(validation, self.mean, self.masks, seed + 1, 400)
        errors = [
            gain(self.net, row[:-1]) - row[-1]
            for row in calibration
            if self.net is not None
        ]
        self.margin = max(0.0, np.quantile(errors, 0.95)) if errors else np.inf
        for group in (bank, validation):
            for p in group:
                for i in range(len(self.masks)):
                    change = material_change(p, self.mean, i)
                    mask = self.masks[i]
                    self.limit[i] = max(self.limit[i], largest(change, mask).sum())
                    self.scatter[i] = max(self.scatter[i], spread(change, mask))

    def options(self, im, prior):
        for i, mask in enumerate(self.masks):
            if not np.array_equal(prior, full(mask, prior.shape)):
                continue
            p = probabilities(self.model, im)
            change = material_change(p, self.mean, i)
            patch = largest(change, mask)
            rest = mask & ~patch
            if patch.sum() <= self.limit[i] or not rest.any():
                break
            narrowed = full(patch, prior.shape)
            retained = narrowed if p[rest, i].mean() > 0.5 else prior
            compact = (
                patch.sum() < rest.sum() and spread(change, rest) <= self.scatter[i]
            )
            estimate = (
                gain(self.net, stats(p, change, mask, patch, i))
                if self.net is not None
                else 0.0
            )
            return [
                narrowed,
                retained,
                retained if compact else prior,
                narrowed if estimate > 0 else prior,
                narrowed if estimate > self.margin else prior,
            ]
        return [prior] * len(self.names)
