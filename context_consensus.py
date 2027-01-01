"""Average complementary estimates before calibrating a regional alarm."""

import cv2 as cv
import numpy as np

from context_annulus import fit, measure
from context_density import maps, observe, project
from context_peer import Peer


def regions(masks):
    votes = np.sum(masks, axis=0)
    _, labels = cv.connectedComponents((votes > 0).astype("B"))
    for label in np.unique(labels[votes >= 2]):
        area = labels == label
        yield area, int(votes[area].max())


def evidence(models, valid, view, mask):
    y, x = np.where(mask)
    estimates = []
    for model in models:
        a = measure(model, valid, y, x)[:, :, 2]
        b = measure(model, view[None], y, x)[:, :, 2]
        estimates.append(np.concatenate([a, b]))
    fields = np.stack(estimates)
    peaks = fields.max(2)
    individual = peaks[:, -1] / peaks[:, :-1].max(1).clip(1e-6)
    mean = fields.mean(0)
    ratios = []
    for values in (mean.max(1), mean.mean(1), np.sqrt((mean**2).mean(1))):
        ratios.append(float(values[-1] / max(values[:-1].max(), 1e-6)))
    return individual.tolist() + ratios


class Consensus:
    def __init__(self, train, valid, seeds):
        self.peer = Peer.learn(train, valid, seeds)
        bank = train[..., :5].contiguous()
        self.valid = valid[..., :5].contiguous()
        self.models = [fit(bank, s, 3) for s in seeds]

    def inspect(self, image):
        v = observe(image)
        shape = image.shape[:2]
        masks = [rule.predict(next(maps(m, v[None]))) for m, rule in self.peer.models]
        proposals = []
        for area, votes in regions(masks):
            distance = float(self.peer.support.scores(v, area)[2] / self.peer.limits[2])
            if distance > 1:
                scores = evidence(self.models, self.valid, v[..., :5], area)
                proposals.append((votes, distance, scores, project(area, shape)))
        return masks, proposals


def confirmed(votes, ratios):
    return votes >= 3 and sum(x > 1 for x in ratios[:4]) >= 2


def predict(models, image, prior):
    """Use the first group's outlines when the second also warns on the photo."""
    if prior.any():
        return prior
    first, second = models
    result = np.zeros(image.shape[:2], bool)
    for votes, _, ratios, area in first.inspect(image)[1]:
        if confirmed(votes, ratios):
            result |= area
    if result.any() and any(confirmed(n, z) for n, _, z, _ in second.inspect(image)[1]):
        return result
    return prior
