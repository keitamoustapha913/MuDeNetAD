"""Combine learned angular gap and deformation evidence on repeated parts."""

import numpy as np

from .peak_set import discover
from .site_bend_rim import circle, contraction, fit, polar, predict, sector
from .site_rim_gap import arcfit, arcscore, limits, sample


class Flex:
    @classmethod
    def learn(cls, train, valid, seed):
        if not len(train) or not len(valid):
            return None
        self = cls()
        pop = self.pop = discover(train[::8])
        n = pop.count
        if not n or pop.separation <= 1:
            return None
        bank, cal = [
            np.stack([sample(im, pop, False)[1][:n] for im in images])
            for images in (train[::4], valid)
        ]
        self.bounds = limits(bank)
        if self.bounds is None:
            return None
        lo, hi = self.bounds
        self.bright = float(np.median(bank[:, :, lo:hi].mean((2, 3))))
        self.bend = fit(bank, seed)
        self.gap = arcfit(bank, n, seed)
        profiles = np.concatenate([bank, cal])
        score = predict(self.bend, profiles)
        self.shift = contraction(profiles, score).max()
        self.joint = (score * arcscore(self.gap, profiles)).mean(-1).max()
        q, support = circle(profiles)
        ok = support.sum(-1) > 64
        if not ok.any():
            return None
        self.high = q[..., 0][ok].max()
        self.total = score[len(bank) :].sum(-1).max()
        return self

    def options(self, image):
        peaks, views = sample(image, self.pop, False)
        v = views[: self.pop.count]
        score = predict(self.bend, v[None])[0]
        gap = arcscore(self.gap, v)
        q, support = circle(v)
        move = contraction(v, score)
        lo, hi = self.bounds
        size = float(np.pi * (hi**2 - lo**2) * (self.pop.radius / 10) ** 2)
        masks = {}

        def add(key, m):
            if m.any():
                if key in masks:
                    masks[key] |= m
                else:
                    masks[key] = m

        for i, k in enumerate(support.sum(1)):
            if k <= 64:
                continue
            inward = move[i] > self.shift
            wide = q[i, 0] > self.high and score[i].sum() > self.total
            joint = (score[i] * gap[i]).mean() > self.joint
            if not (inward or wide or joint):
                continue
            center = peaks[i, 1:] + q[i, [2, 1]] * self.pop.radius / 10
            r, a = polar(image.shape[:2], center, self.pop)
            ring = (r >= lo) & (r <= hi)
            if inward:
                m = (r >= lo - 3) & (r <= hi) & sector(score[i])[a]
                add("inward", m)
                if k < len(score[i]):
                    add("partial", m)
            if wide:
                add("wide", ring)
            if joint:
                if k < len(score[i]):
                    add("broken", ring & (gap[i] > 0.5)[a])
                if k < len(score[i]):
                    outside = v[i, round(hi * 1.4) : round(hi * 2.2)][
                        :, support[i] == 0
                    ]
                    if outside.size and outside.mean() < self.bright:
                        add("exposed", ring & (gap[i] > 0.5)[a])
                add("gap", ring & (gap[i] > 0.5)[a])
                add("joint", ring & ((score[i] * gap[i]) > 0.5)[a])
        for key, m in masks.items():
            yield key, (size, m)


def select(prior, options, method="selected"):
    if method not in ("selected", "unfiltered"):
        return method if method in options and not prior else None
    if "wide" in options and 0 < prior < options["wide"][0] * 0.6:
        return "wide"
    if "partial" in options and prior < options["partial"][1] / 3:
        return "partial"
    key = "exposed" if method == "selected" else "broken"
    if not prior and key in options:
        return key
    return None


class FlexReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_portable import PortableReview

        prior = PortableReview.learn(train, valid, seed)
        return cls(
            prior,
            Flex.learn(train, valid, seed) if prior.model is not None else None,
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None:
            return prior
        options = dict(self.model.options(image))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        if key is None:
            return prior
        return options[key][1]
