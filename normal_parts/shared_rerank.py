"""Recheck mobile role alarms using all candidate parts in a learned frame."""

import numpy as np
import torch

from moving_modes import classify, crops, outline, prepare
from moving_modes import train as classify_net
from moving_roles import Roles, samples


class Rerank:
    @classmethod
    def learn(cls, train, valid, seed):
        data = prepare(train)
        if data is None:
            return None
        self = cls()
        self.space, self.centers, self.expected, self.widths, x, y = data
        self.net = classify_net(x, y, seed)
        training = samples(self.space, int(self.expected.sum()), train)
        if training is None:
            return None
        self.roles = Roles(training, seed)
        self.limit = max(
            self.roles.measure(im, self.space.extract(im)[1])[0] for im in valid
        )
        return self

    @torch.no_grad()
    def options(self, im):
        parts = self.space.extract(im)[1]
        if len(parts) < self.expected.sum():
            return
        score, old = self.roles.measure(im, parts)
        hard = classify(parts, self.centers, self.space.radius)
        x = torch.from_numpy(crops(im, parts, self.centers.max()))[:, None]
        prob = ((self.net(x) + self.net(x.flip(-1))) / 2).softmax(1).numpy()
        neural = prob.argmax(1)
        for key, labels in [
            ("length", hard),
            ("net", neural),
            ("agree", np.where(hard == neural, hard, 0)),
        ]:
            counts = np.bincount(labels, minlength=len(self.expected) + 1)[1:]
            kept = np.flatnonzero(labels)
            confidence = float(prob[kept, labels[kept]].min()) if len(kept) else 0
            if np.array_equal(counts, self.expected):
                if score > self.limit and old.any():
                    yield key + "clear", (confidence, old)
            elif counts.sum() >= self.expected.sum():
                mask = outline(
                    im.shape[:2],
                    parts,
                    labels,
                    self.expected,
                    self.centers,
                    self.widths,
                )
                if mask.any():
                    yield key + "outline", (confidence, mask)


def select(area, options, method="selected", fill=False):
    if method == "selected":
        if area:
            return select(area, options, "net")
        key = "agreeoutline"
        return key if options.get(key, (0, 0))[0] > 0.9 else None
    key = method + "clear"
    if area and key in options and area == options[key][1]:
        return key
    key = method + "outline"
    if fill and not area and key in options:
        return key
    return None


class RerankReview:
    def __init__(self, prior, model):
        self.prior = prior
        self.model = model

    @classmethod
    def learn(cls, train, valid, seed):
        from .shared_annulus import AnnulusReview

        prior = AnnulusReview.learn(train, valid, seed)
        return cls(
            prior, Rerank.learn(train, valid, seed) if prior.model is not None else None
        )

    def predict(self, image):
        prior = self.prior.predict(image)
        if self.model is None:
            return prior
        options = dict(self.model.options(image))
        key = select(prior.sum(), {k: (s, m.sum()) for k, (s, m) in options.items()})
        if key is None:
            return prior
        mask = options[key][1]
        if key.endswith("clear"):
            return np.zeros_like(prior) if np.array_equal(mask, prior) else prior
        return mask
