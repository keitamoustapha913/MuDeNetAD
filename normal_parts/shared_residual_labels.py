"""Measure whether both aligned pieces support a length conflict."""

import torch

from .shared_residual_lengths import Lengths, confidence, fit


def quality(matches):
    return min(d[0] for d in matches)


def weights(y, discount):
    valid = y.sum(-1, keepdim=True) == 1
    w = torch.where(valid, 1.0, discount)
    return w / w.mean()


class Review(Lengths):
    methods = (
        "prior",
        "templates",
        "original",
        "reduced",
        "masked",
        "match",
        "complete",
        "confirmed",
    )

    def train_review(self, x, y, train, seed, matches):
        self.bounds = {}
        q = torch.tensor([quality(d) for d in matches])
        for key, discount in [("original", None), ("reduced", 0.25), ("masked", 0.0)]:
            weight = None if discount is None else weights(y[:train], discount)
            net = fit(x[:train], y[:train], seed, label_weight=weight)
            self.nets[key] = net
            scores = confidence(net, x, y)
            self.bounds[key] = float(scores.max())
            if key == "original":
                self.bounds["complete"] = float((scores * q).max())
                self.bounds["match"] = float((q * (y[:, 0] == y[:, 1])).max())

    def accepted(self, d, x, y):
        q = quality(d)
        scores = {key: confidence(net, x, y) for key, net in self.nets.items()}
        scores["match"] = torch.tensor(q)
        scores["complete"] = scores["original"] * q
        accepted = {key for key, s in scores.items() if s > self.bounds[key]}
        if "original" in accepted or {"masked", "complete"} <= accepted:
            accepted.add("confirmed")
        return accepted
