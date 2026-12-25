"""Learn whether a landmark predicts its surroundings better than a shuffled control."""

from dataclasses import dataclass

import numpy as np
import torch

from .context_views import collect, features
from .landmark_targets import correspondence
from .linked_scan import LinkedScan
from .neural_cut import NeuralCut, confirmed_prediction
from .paired_code import fit_pair, reliable
from .partial_context import PartialContext


def preference(similarity):
    """Fraction of mismatched contexts beaten by each true context, with half ties."""
    margin = np.diag(similarity)[:, None] - similarity
    return ((margin > 0).sum(1) + 0.5 * ((margin == 0).sum(1) - 1)) / (len(margin) - 1)


def supported(summary):
    return [
        i
        for i, (real, control) in enumerate(summary)
        if real["reliable"] and real["mean"] - control["mean"] > 2 * real["se"]
    ]


def validation(train, val, rows, seed):
    points = rows["train"][:, :-1, :2]
    centers = correspondence(points).mean(0)
    radius = max(1, round(float(rows["radius"]) * max(train.shape[1:3]) / 96))
    patches, y = collect(train, points, centers, radius)
    checks, v = collect(val, rows["val"][:, :-1, :2], centers, radius)
    x, u = features(patches), features(checks)
    shuffled = np.random.default_rng(seed).permutation(y)
    result = []
    for j in range(len(centers)):
        pair = []
        for target in (y, shuffled):
            a, b = fit_pair(x[:, j], target, seed)
            with torch.no_grad():
                scores = (a(u[:, j]) @ b(v).T).numpy()
            keep, stats = reliable(scores)
            z = preference(scores)
            pair.append(
                {
                    "reliable": bool(keep),
                    "stats": stats,
                    "mean": float(z.mean()),
                    "se": float(z.std() / np.sqrt(len(z))),
                }
            )
        result.append(pair)
    return result


@dataclass
class ContextRoute:
    scan: LinkedScan
    partial: PartialContext | None = None
    boundary: NeuralCut | None = None

    @classmethod
    def learn(cls, train, val, rows, seed, *, refine_single=False):
        evidence = validation(train, val, rows, seed)
        links = supported(evidence)
        record = {"evidence": evidence, "links": links}
        if not links:
            return None, record
        scan = LinkedScan.learn(train, val, rows, seed)
        if scan is None or sorted(scan.code.networks) != links:
            return None, record
        record["span"] = scan.span is not None
        partial = None
        if refine_single and len(links) == 1:
            partial = PartialContext.learn(scan.code, train, val, rows, seed)
        boundary = None
        if partial is not None and partial.boundary is not None:
            boundary = NeuralCut.learn(partial, train, val, rows, seed)
        return cls(scan, partial, boundary), record

    def predict(self, image, row):
        prior = self.scan.masks(image, row)["path"]
        if self.partial is None:
            return prior
        if self.boundary is not None:
            return confirmed_prediction(self.partial, self.boundary, image, row, prior)
        return self.partial.predict(image, row, prior)
