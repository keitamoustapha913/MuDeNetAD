"""Estimate when neighboring materials have become dispersed across their shared container."""

import cv2 as cv
import numpy as np
import torch

from .materials import coverage_level, saturation
from .repeatable import Repeatable
from .shared_origin import fit


class Scatter:
    @classmethod
    def learn(cls, train, valid, seed):
        base = Repeatable.learn(train, valid, seed)
        if base is None:
            return None
        obj = cls()
        obj.parts = []
        obj.base = base
        obj.level = coverage_level(train)[0]
        regions = np.stack([r.mask for r in base.groups["learned"]])
        for r in base.groups["whole"]:
            cell = r.mask
            children = np.flatnonzero((regions & cell).any((1, 2)))
            if len(children) == 2:
                obj.parts.append((cell, children))
        if not obj.parts:
            return None
        labels = np.zeros(cell.shape, np.int64)
        for i, m in enumerate(regions, 1):
            labels[m] = i
        obj.net = fit(np.stack([base.encode(im) for im in train[::3]]), labels, seed)
        obj.limits = np.max([obj.measure(im) for im in valid], 0)
        return obj

    @torch.no_grad()
    def measure(self, im):
        prob = self.net(torch.from_numpy(self.base.encode(im))).softmax(-1).numpy()
        scores = []
        for cell, ids in self.parts:
            pair = prob[..., ids + 1]
            local = cv.blur(pair, (7, 7))
            scatter = ((local[cell] > 0.2) & (local[cell] < 0.8)).mean()
            share = pair[cell].mean(0).min()
            first, second = [self.base.groups["learned"][i].mask for i in ids]
            foreign = []
            for j, m in enumerate((first, second)):
                depth = cv.distanceTransform(m.astype("B"), cv.DIST_L2, 5)
                core = depth > 0.3 * depth.max()
                foreign.append(float((local[core, 1 - j] > 0.6).mean()))
            scores.append([scatter, share, *foreign])
        return np.array(scores)

    def options(self, im):
        for j, ((cell, _), (spread, share, a, b)) in enumerate(
            zip(self.parts, self.measure(im), strict=True)
        ):
            mask = (
                cv.resize(
                    cell.astype("B"), im.shape[1::-1], interpolation=cv.INTER_NEAREST
                )
                > 0
            )
            yield f"{j}_a", (a, mask)
            yield f"{j}_b", (b, mask)
            yield f"{j}_whole", (float(share), mask)
            field = cv.blur((saturation(im) > self.level).astype("f"), (17, 17))
            for cutoff in (25, 50, 75):
                active = mask & (field > cutoff / 100)
                if active.any():
                    yield (
                        f"{j}_{cutoff}",
                        (float(spread / self.limits[j, 0].clip(1e-6)), active),
                    )


def select(prior, options, method="50", rule="reciprocal"):
    for key, (share, area) in options.items():
        if not key.endswith("_whole") or not area / 3 < prior <= area:
            continue
        prefix = key[:-5]
        if prefix + method not in options or prefix + "25" not in options:
            continue
        a, b = [options[prefix + k][0] for k in ("a", "b")]
        dispersed = options[prefix + "25"][0] > 1 and share > 0.2
        reciprocal = a * b > 0.15**2
        active = options.get(prefix + "50", (0, 0))[1]
        if rule == "spread":
            if dispersed:
                return prefix + method
        elif (
            share > 0.1
            and active > area * 0.75
            and (prior == area or (rule == "reciprocal" and reciprocal))
        ):
            return prefix + method
    return None


class ScatterReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_patchwork import MaterialReview

        return cls(
            MaterialReview.learn(train, valid, seed), Scatter.learn(train, valid, seed)
        )

    def predict(self, im):
        prior = self.prior.predict(im)
        if self.model is None:
            return prior
        options = dict(self.model.options(im))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        return prior if key is None else options[key][1]
