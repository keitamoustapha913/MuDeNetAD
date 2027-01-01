"""Learn compatibility between measurements before reducing them to a region score."""

import numpy as np
import torch
from torch.nn import functional as F

from .shared_field_regions import Decision
from .shared_field_variation import Variation
from .shared_texture_consistency import train


def location_errors(z, mu, var):
    difference = z - mu
    squared = difference**2 / var
    return squared.mean(-1), squared.max(-1), difference / np.sqrt(var)


class Coupling:
    def __init__(self, rows, seed):
        self.center = rows.mean(0)
        self.scale = rows.std(0).clamp_min(0.01)
        self.net = train((rows - self.center) / self.scale, seed)

    @torch.no_grad()
    def score(self, x):
        logits = self.net((x - self.center) / self.scale).squeeze(-1)
        return F.softplus(logits).numpy()


class Channels:
    def __init__(self, field, features, seed):
        self.center = field.center
        self.scale = field.scale
        self.mu, self.var = field.refs[f"net{seed}"]
        raw = torch.from_numpy(np.stack([v[::2, ::2] for v in features]))
        z = (raw - torch.from_numpy(self.center)) / torch.from_numpy(self.scale)
        delta = (z - torch.from_numpy(self.mu[::2, ::2])) / torch.from_numpy(
            np.sqrt(self.var[::2, ::2])
        )
        self.spatial = Coupling(delta.flatten(0, 2), seed)
        self.global_model = Coupling(raw.flatten(0, 2), seed)

    def maps(self, x):
        avg, peak, delta = location_errors(
            (x - self.center) / self.scale, self.mu, self.var
        )
        return {
            "mean": avg,
            "peak": peak,
            "spatial": self.spatial.score(torch.from_numpy(delta)),
            "unplaced": self.global_model.score(torch.from_numpy(x)),
        }


class Review:
    def __init__(self, valid):
        self.decision = Decision(valid)
        self.variation = Variation(valid)

    def detect(self, m):
        for key, _, mask, score, limits in self.decision.candidates(m):
            if key.endswith("_sum") and score > limits[0]:
                return mask
        return next(self.variation.detect(m))[1]


def choose(*masks):
    return next((m for m in masks if m.any()), masks[-1])


def combine(predictions):
    base = predictions["mean"]
    result = dict(predictions)
    for name in ("peak", "spatial", "unplaced"):
        result["add_" + name] = choose(base, predictions[name])
    result["paired"] = choose(base, predictions["spatial"], predictions["unplaced"])
    result["all"] = choose(result["paired"], predictions["peak"])
    return result
