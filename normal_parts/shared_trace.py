"""Predict a thin extension from its aligned body using healthy traces."""

import numpy as np
import torch
from torch import nn

from . import grid_fragment as fragment
from . import grid_path as path
from . import grid_rim as rim
from .live_grid import restore, shrink


@torch.random.fork_rng(devices=[])
def regress(batch, seed):
    _, paths, mass, x, _, _ = batch
    keep = (mass > 0.65) & (abs(paths[:, -1]) < 6)
    if keep.sum() < 32:
        return None
    torch.manual_seed(seed)
    xx = torch.tensor(x[keep], dtype=torch.float32)
    y = torch.tensor(paths[keep], dtype=torch.float32)
    basis = torch.tensor(path.design(y.shape[1]), dtype=torch.float32)
    basis[1] /= y.shape[1]
    model = nn.Sequential(nn.Linear(xx.shape[1], 64), nn.SiLU(), nn.Linear(64, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(600):
        ids = torch.randint(len(y), (128,))
        loss = nn.functional.smooth_l1_loss(model(xx[ids]) @ basis, y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(features):
        return model(torch.tensor(features, dtype=torch.float32)).numpy() / [
            1,
            y.shape[1],
        ]

    return predict


class Trace:
    @classmethod
    def learn(cls, train, valid, seed, controls=False):
        from .shared_cells import discover

        if discover(train) is None:
            return None
        a, b = [np.stack([shrink(im) for im in group]) for group in (train, valid)]
        fit = fragment.fit(a, b, seed)
        if fit is None:
            return None
        obj = cls()
        obj.xy, obj.model, obj.decoder, obj.limit, _ = fit
        obj.axes = {
            "net": path.fit_path(
                a, b, obj.xy, obj.model, lambda batch: regress(batch, seed)
            )
        }
        if controls:
            obj.axes["linear"] = path.fit_path(a, b, obj.xy, obj.model)
        obj.geo = rim.geometry(obj.model)
        if obj.geo is None:
            return None
        ends = [[], []]
        for group in (a, b):
            for _, side, value, _ in rim.widths(group, obj.xy, obj.geo, obj.model[0]):
                ends[side].append(value)
        obj.widths = [0.98 * min(values, default=0) for values in ends]
        return obj

    def options(self, image):
        small = shrink(image)
        shape = tuple(2 * n for n in small.shape[:2])
        batch = small[None]
        for _, side, v, M in rim.widths(batch, self.xy, self.geo, self.model[0]):
            if v < self.widths[side]:
                mask = rim.end_mask(self.model[0], side, M, shape)
                yield "end", (v, restore(mask, image.shape[:2]))
        match = fragment.search(batch, self.xy, self.model).get(0)
        if match is not None and match[0] > self.limit:
            raw = fragment.predict(small, self.model, match, self.decoder)[-1][1]
            clipped = rim.clip(small, self.xy, match[1], raw)
            if clipped.any() and not np.array_equal(raw, clipped):
                yield "clip", (int(raw.sum()), restore(clipped, image.shape[:2]))
        for key, fit in self.axes.items():
            if fit is not None:
                hit = path.proposals(batch, self.xy, self.model, fit).get(0)
                if hit is not None:
                    yield (
                        key,
                        (float(max(hit[:2])), restore(hit[-1][-1], image.shape[:2])),
                    )


def choose(prior, options, method="net"):
    if method in options:
        return method
    if "clip" in options and prior == options["clip"][0]:
        return "clip"
    if "end" in options and not prior:
        return "end"
    return None


class TraceReview:
    def __init__(self, prior, trace):
        self.prior = prior
        self.trace = trace

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_explain import InsertReview

        return cls(
            InsertReview.learn(train, valid, seed), Trace.learn(train, valid, seed)
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.trace is None:
            return prior
        opts = dict(self.trace.options(image))
        key = choose(prior.sum(), {k: (v, m.sum()) for k, (v, m) in opts.items()})
        return prior if key is None else opts[key][1]
