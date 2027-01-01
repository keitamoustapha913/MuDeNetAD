"""Ask two normal-trained networks which of two separate regions is more unusual."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from completion_check import inspect_archive
from local_outline import outline
from normal_parts.data import load_normals
from patch_context import ContextReview, neighborhood, reduce_image


@torch.no_grad()
def evidence(net, image, mask):
    """Integrate positive log odds with fractional coverage on the neural grid."""
    weights = cv.resize(
        mask.astype("f"), image.shape[1::-1], interpolation=cv.INTER_AREA
    )
    y, x = torch.from_numpy(weights).nonzero(as_tuple=True)
    if not len(y):
        raise ValueError("Empty region")
    samples = neighborhood(
        torch.as_tensor(image)[None], torch.zeros_like(y), y, x, net.offsets
    )
    logits = net.logit(samples, y, x)
    w = torch.from_numpy(weights)[y, x]
    total = (logits.relu() * w).sum()
    return float(total), float(total / w.sum())


def compare(models, reduced, peak, prior, proposal):
    if prior.dtype != bool or proposal.dtype != bool or prior.shape != proposal.shape:
        raise ValueError("Expected aligned binary masks")
    if not prior.any() or not proposal.any() or (prior & proposal).any():
        return {}
    if len(models) != 2:
        raise ValueError("Expected two independent fits")
    if not all(net.score(reduced, peak) > cutoff for net, cutoff in models):
        return {}
    paired = [
        (evidence(net, reduced, prior), evidence(net, reduced, proposal))
        for net, _ in models
    ]
    answers = {"peak": proposal}
    for i, name in enumerate(("total", "mean")):
        if all(b[i] > a[i] for a, b in paired):
            answers[name] = proposal
    return answers


class RegionReview:
    def __init__(self, root):
        self.fit = ContextReview(
            load_normals(root / "train/good"), load_normals(root / "validation/good")
        )

    def candidates(self, image, prior, refs=()):
        if not prior.any():
            return {}
        detector = self.fit.detector
        field = detector.field(image)
        proposal = outline(field, detector.scale, detector.limit, prior.shape)
        peak = np.unravel_index((field / detector.scale).argmax(), field.shape)
        return compare(self.fit.models, reduce_image(image), peak, prior, proposal)

    def predict(self, image, prior):
        return self.candidates(image, prior).get("total", prior)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:6]))
    for archive in map(Path, sys.argv[6:]):
        with lzma.open(archive, "rb") as stream:
            product, seed, _ = json.loads(stream.readline())
        root = next(r for r in roots if r.name == product)
        print(
            json.dumps(
                inspect_archive(archive, roots, RegionReview(root).candidates),
                allow_nan=False,
            ),
            flush=True,
        )
