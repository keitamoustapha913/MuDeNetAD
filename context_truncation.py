"""Predict the removed end of an aligned region from artificial truncations."""

import cv2 as cv
import numpy as np
import torch

from context_census_review import ranked
from context_extent import ExtentReview, eligible
from context_surplus import train
from normal_parts.motif_space import extension, match_lengths


def tile(im, part, width, removed=0):
    _, length, _, center, axis, _ = part
    v, u = np.mgrid[-1:1:24j, -1:1:32j]
    along = ((1 - abs(removed)) * u - removed) * length / 2
    pts = (
        center
        + axis * along[..., None]
        + np.array([-axis[1], axis[0]]) * v[..., None] * width * 0.6
    )
    patch = cv.remap(
        im, pts.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT
    )
    return cv.cvtColor(patch, cv.COLOR_BGR2GRAY).astype("f") / 127.5 - 1


def examples(review, images):
    width = 2 * review.rule.tolerance
    pairs = []
    for im in images:
        _, ranked_parts = ranked(review.review, im)
        for confidence, part in ranked_parts:
            if (
                confidence <= review.rule.cutoff
                or min(abs(review.rule.lengths - part[1])) > width / 2
            ):
                continue
            for fraction in (0.2, 0.4):
                pairs.append(
                    [tile(im, part, width, sign * fraction) for sign in (1, -1)]
                )
    return torch.from_numpy(np.asarray(pairs))[:, :, None] if pairs else None


@torch.no_grad()
def logits(net, x):
    return ((net(x) + net(x.flip(-2))) / 2).flatten()


class Direction:
    def __init__(self, review, models, offsets=None):
        self.review = review
        self.models = models
        self.offsets = offsets

    @classmethod
    def learn(cls, images, valid, seeds=(42, 7)):
        review = ExtentReview.learn(images, valid)
        if review is None:
            return None
        x = examples(review, images)
        if x is None:
            return None
        models = [train(x[:, 0], x[:, 1], s) for s in seeds]
        held = examples(review, valid)
        if held is None:
            return None
        offsets = np.array(
            [
                [float(logits(net, held[:, i]).median()) for i in range(2)]
                for net in models
            ]
        )
        return cls(review, models, offsets)

    def propose(self, im):
        _, items = ranked(self.review.review, im)
        rule = self.review.rule
        values = [(s, p[1], p[2]) for s, p in items]
        if not eligible(values, rule.cutoff):
            return None
        lengths = np.array([p[1] for _, p in items])
        targets = match_lengths(lengths, rule.lengths, rule.tolerance)
        missing = [
            (p, t)
            for (_, p), t in zip(items, targets, strict=True)
            if p[1] + rule.tolerance < t
        ]
        if not missing:
            return None
        width = 2 * rule.tolerance
        x = torch.from_numpy(np.stack([tile(im, p, width) for p, _ in missing]))[
            :, None
        ]
        votes = torch.stack([logits(m, x) for m in self.models]).numpy()
        masks = []
        policies = [(scores, False) for scores in [*votes, votes.mean(0)]]
        if self.offsets is not None:
            centered = (votes - self.offsets.mean(1)[:, None]).mean(0)
            policies.extend([(centered, False), (centered, True)])
        for scores, resolve in policies:
            region = np.zeros(im.shape[:2], "uint8")
            for (p, t), score in zip(missing, scores, strict=True):
                if (
                    resolve
                    and score >= 0
                    and min(scores) < 0
                    and abs(p[1] - rule.lengths).min() <= rule.tolerance
                ):
                    continue
                extension(region, p[3], p[4] if score >= 0 else -p[4], p[1], t, width)
            masks.append(region > 0)
        return votes, masks

    def refine(self, im, prior):
        if prior.any():
            return prior
        result = self.propose(im)
        return prior if result is None else result[1][-1]
