"""Learn whether a variable number of moving patches is visible."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from moving_patches import bands, peaks, thumbnail
from set_dependence import fit
from set_localization import conflicts, project, rule


def samples(model, images, r):
    points = []
    data = []
    for im in images:
        small = thumbnail(im)
        rows = peaks(small, model.patch, 2 * model.count)
        xy = (rows[:, :2] + 0.5) * np.array(im.shape[1::-1]) / np.array(
            small.shape[::-1]
        ) - 0.5
        points.append(xy)
        data.append(bands(im, xy, r))
    return np.stack(points), np.stack(data)


def learn_visibility(data, seed):
    """Treat top matches as provisional positives and runners-up as negatives."""
    x = torch.tensor(data, dtype=torch.float32)
    mean = x.mean((0, 1))
    std = x.std((0, 1), unbiased=False).clamp_min(0.001)
    x = (x - mean) / std
    labels = torch.zeros_like(x[:, :, :1])
    labels[:, : x.shape[1] // 2] = 1
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[-1], 32), nn.SiLU(), nn.Linear(32, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=0.01)
        for _ in range(150):
            logits = net(x + torch.randn_like(x) * 0.04)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def predict(z):
        return net((torch.as_tensor(z, dtype=torch.float32) - mean) / std)[
            :, :, 0
        ].numpy()

    return predict


def support(shape, points, r):
    """Union of observed locations, including each object's estimated extent."""
    return project(shape, points.reshape(-1, 2), np.ones(points.size // 2, bool), r)


def suppress(xy, scores, distance):
    """Keep the strongest match where candidate interiors overlap."""
    result = scores.copy()
    for points, row in zip(xy, result, strict=True):
        for j in np.argsort(-row):
            if row[j] == -np.inf:
                continue
            near = np.linalg.norm(points - points[j], axis=1) < distance
            near[j] = False
            row[near] = -np.inf
    return result


@dataclass
class Inventory:
    presence: object
    encoder: object
    cutoff: float
    count: int
    settings: dict
    distance: float

    @classmethod
    def learn(cls, x, v, seed, valid_points, distance):
        k = x.shape[1] // 2
        presence = learn_visibility(x, seed)
        scores = suppress(valid_points, presence(v), distance)
        val = np.sort(scores, axis=1)[:, ::-1]
        lower, upper = val[:, k].max(), val[:, k - 1].min()
        if not np.isfinite([lower, upper]).all() or lower >= upper:
            return None
        cutoff = float((lower + upper) / 2)
        enc = fit(x[:, :k], seed)
        active = v[scores > cutoff].reshape(len(v), k, -1)
        settings = rule(enc(x[:, :k]), enc(active))
        settings["match"] = False
        return cls(presence, enc, cutoff, k, settings, distance)

    def predict(self, xy, x, region, r):
        visible = suppress(xy, self.presence(x), self.distance) > self.cutoff
        probs = self.encoder(x)
        for points, items, keep in zip(xy, probs, visible, strict=True):
            if keep.sum() < self.count:
                yield "missing", region
                continue
            if keep.sum() == self.count:
                flags = conflicts(items[keep][None], self.settings)[0]
                yield (
                    "normal" if not flags.any() else "exchange",
                    project(region.shape, points[keep], flags, r),
                )
                continue
            flags = keep.copy()
            target = self.settings["count"]
            if target is not None:
                ids = items[:, 0] > 0.5
                flags &= ((ids & keep).sum() > target) & ids | (
                    ((~ids) & keep).sum() > self.count - target
                ) & ~ids
            yield "extra", project(region.shape, points, flags, r)
