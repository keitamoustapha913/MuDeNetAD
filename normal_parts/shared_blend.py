"""Recognize two-way transfers between regions using learned patch origins."""

from itertools import combinations

import cv2 as cv
import numpy as np
import torch

from .material_exchange import calibrate, fit_partial
from .patch_origin import inputs
from .shared_origin import Review


def pair_features(p, regions, pairs):
    fractions = np.stack([p[m].mean(0) for m in regions])
    return np.stack(
        [[fractions[i, [i + 1, j + 1]], fractions[j, [j + 1, i + 1]]] for i, j in pairs]
    )


class Blend:
    @classmethod
    def learn(cls, train, valid, seed):
        review = Review.learn(train, valid, seed)
        return cls(review, train, valid, seed) if review is not None else None

    def __init__(self, review, train, valid, seed):
        self.review = review
        self.pairs = list(combinations(range(len(review.masks)), 2))
        source = np.stack([self.observe(im) for im in train[::4]])
        held = np.stack([self.observe(im) for im in valid])
        self.models = []
        for x, v in zip(
            source.transpose(1, 0, 2, 3, 4), held.transpose(1, 0, 2, 3, 4), strict=True
        ):
            net = fit_partial(x.reshape(-1, 2, 1, 2), seed)
            peak = np.stack([self.scores(net, a) for a in v]).max(0)
            typical = calibrate(net, v[:, :, :, None, :], seed)
            self.models.append((net, peak, typical))

    @torch.no_grad()
    def observe(self, image):
        origin = self.review.origin
        x = torch.from_numpy((inputs(image) - origin.center) / origin.spread)
        p = origin.net(x).softmax(-1).numpy()
        hard = np.eye(p.shape[-1], dtype="f")[p.argmax(-1)]
        return np.stack(
            [pair_features(v, origin.regions, self.pairs) for v in (p, hard)]
        )

    @staticmethod
    @torch.no_grad()
    def scores(net, a):
        logits = net(torch.from_numpy(a.reshape(-1, 4)))[:, 0].numpy()
        return np.stack([logits, np.minimum(a[:, 0, 1], a[:, 1, 1])], 1)

    def options(self, image):
        out = {}
        for name, (net, peak, typical), v in zip(
            ("soft", "hard"), self.models, self.observe(image), strict=True
        ):
            scores = self.scores(net, v)
            high, reciprocal = (scores > peak).T
            neural = high & (scores[:, 0] > 0)
            strong = high & (scores[:, 0] > (peak[:, 0] + typical) / 2)
            for key, enabled in (
                ("transfer", reciprocal),
                ("net", neural),
                ("both", neural & reciprocal),
                ("calibrated", strong & reciprocal),
            ):
                if enabled.any():
                    col = int(key == "transfer")
                    a, b = self.pairs[
                        np.where(enabled, scores[:, col], -np.inf).argmax()
                    ]
                    out[name + "_" + key] = self.review.masks[a] | self.review.masks[b]
        return out


def shared_coverage(prior, regions, proposal):
    shares = [(prior & m).sum() / m.sum() for m in regions if (m & proposal).any()]
    return min(shares, default=0.0)


class Texture:
    def __init__(self, model, train, valid, seed):
        from .material_patch import features, response
        from .site_item_density import fit

        bank = np.stack([features(im) for im in train[::2]])
        held = [features(im) for im in valid]
        self.parts = []
        for mask in model.review.masks:
            region = (
                cv.resize(
                    mask.astype("B"),
                    bank.shape[1:3][::-1],
                    interpolation=cv.INTER_NEAREST,
                )
                > 0
            )
            nets = [fit(bank[:, region].copy(), seed, steps=600)]
            limit = max(float(response(v, region, nets).max()) for v in held)
            self.parts.append((region, nets, limit))

    def options(self, image):
        from .material_patch import proposals

        result = proposals(image, self.parts)
        if result is None:
            return {}
        return dict(zip(("rough", "grown", "guarded"), result[1], strict=True))


class ReviewedBlend:
    @classmethod
    def learn(cls, train, valid, seed):
        blend = Blend.learn(train, valid, seed)
        if blend is None:
            return None
        return cls(blend, Texture(blend, train, valid, seed))

    def __init__(self, blend, texture):
        self.blend = blend
        self.texture = texture

    def predict(self, image):
        prior = self.blend.review.predict(image)
        if not prior.any():
            return self.texture.options(image).get("rough", prior)
        pair = self.blend.options(image).get("soft_net")
        if (
            pair is not None
            and shared_coverage(prior, self.blend.review.masks, pair) > 0.05
        ):
            return pair
        return prior
