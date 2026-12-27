"""Learn whether the expected lengths recur across brightness levels."""

from dataclasses import dataclass

import numpy as np
import torch

from .extent_sets import modes, proposals


def geometry(rows, sizes):
    bank = []
    for size in sizes:
        near = np.concatenate(
            [r[abs(r[:, 0] - size) < 0.055 * min(sizes), 0] for r in rows]
        )
        if not len(near):
            return None
        center = np.median(near)
        q = np.concatenate([r[abs(r[:, 0] - center) < 0.03 * center, :2] for r in rows])
        if not len(q):
            return None
        mu = np.median(q, axis=0)
        scale = np.median(abs(q - mu), axis=0) * 1.4826
        if not np.all(scale > 0):
            return None
        bank.append((mu, scale))
    return bank


def features(r, bank, offset=0):
    """Count a contour at most once at each threshold for each learned size."""
    mu, scale = map(np.stack, zip(*bank, strict=True))
    z = (r[:, :2, None] - mu.T[None] - np.array([offset, 0])[None, :, None]) / scale.T[
        None
    ]
    score = np.exp(-0.5 * z * z).prod(1)
    levels, idx = np.unique(r[:, 5], return_inverse=True)
    peak = np.zeros((len(levels), len(bank)))
    np.maximum.at(peak, idx, score)
    top = np.sort(np.vstack([peak, np.zeros((3, len(bank)))]), axis=0)[-3:].T
    return np.concatenate([peak.sum(0)[:, None], top], 1).astype("f")


def examples(rows, bank, gap):
    return np.stack(
        [[features(r, bank, i) for i in [0, -gap / 2, gap / 2]] for r in rows]
    )


def fit(x, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(4, 8), torch.nn.SiLU(), torch.nn.Linear(8, 1)
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.025)
        inputs = torch.tensor(np.log1p(x))
        target = torch.zeros(inputs.shape[:-1])
        target[:, 0] = 1
        for _ in range(250):
            opt.zero_grad()
            logits = net(inputs).squeeze(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, x):
    return net(torch.tensor(np.log1p(x))).numpy()[..., 0]


@dataclass
class ContourPair:
    bank: list
    net: torch.nn.Module
    validation: list

    @classmethod
    def learn(cls, train, val, seed):
        rows = [proposals(im) for im in train]
        sizes = modes(rows[::8])
        if len(sizes) != 2:
            return None
        bank = geometry(rows, sizes)
        if bank is None:
            return None
        gap = np.ptp(sizes)
        net = fit(examples(rows, bank, gap), seed)
        check = predict(net, examples([proposals(im) for im in val], bank, gap))
        accepted = int((check[:, 0].min(1) > 0).sum())
        shifted = int((check[:, 1:].max((1, 2)) > 0).sum())
        if accepted <= shifted:
            return None
        return cls(bank, net, [len(val), accepted, shifted])

    def measure(self, image):
        x = features(proposals(image), self.bank)
        return float(predict(self.net, x).min()), float(x[:, 0].min())


def clear(score, strength, extra, length, isolated, method="combined"):
    if method == "strength":
        return strength >= 1 and extra <= 0 and (length or isolated)
    if method == "unguarded":
        return score > 0 and (length or isolated)
    if method not in ("length", "isolated", "combined"):
        raise ValueError(method)
    return (
        score > 0
        and extra <= 0
        and ((length and method != "isolated") or (isolated and method != "length"))
    )


def inspect(model, image, prior, extra, length_masks, local_masks, other):
    """Use frozen earlier predictions from both initializations."""
    if model is None or not prior.any():
        return prior
    length = any(np.array_equal(prior, m) for m in length_masks)
    isolated = not other.any() and any(np.array_equal(prior, m) for m in local_masks)
    if not (length or isolated):
        return prior
    if clear(*model.measure(image), extra, length, isolated):
        return np.zeros_like(prior)
    return prior
