"""Review mobile predictions using simulated damage to healthy outlines."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_border import Border
from .shared_dense_detail import summary
from .shared_dense_silhouette import fit, options, predict, reduced, reference
from .shared_palette_refine_report import load_prior, unpack
from .shared_rimloss import background


def predictions(root, seed, archive):
    train = list(map(read, sorted(root.glob("train/good/*.png"))[:96]))
    valid = list(map(read, sorted(root.glob("validation/good/*.png"))))
    test = sorted(root.glob("test/*/*.png"))
    shape = train[0].shape[:2]
    prior = [
        unpack(archive[root.name, seed, str(p.relative_to(root))], shape) for p in test
    ]
    model = Border.learn(train, valid, seed)
    if model is None:
        raise ValueError("No stable border for this collection")

    def support(im):
        return reduced(~background(im, model.fp.center, model.fp.radius))

    x = np.stack(list(map(support, train + valid)))
    ref = reference(x[: len(train)])
    net = fit(x[: len(train)], ref, seed)
    limit = max(cv.blur(p, (3, 3)).max() for p in predict(net, x, ref))
    probs = predict(net, np.stack([support(read(p)) for p in test]), ref)
    outputs = {}
    for path, old, p in zip(test, prior, probs, strict=True):
        im = read(path)
        loss = model.fp.predict(im)
        edge = model.options(im, np.zeros(shape, bool))["complete"]
        for name, m in options(old, loss, edge, p, limit):
            outputs.setdefault(name, []).append(m)
    return train, valid, test, model.fp, outputs


def report(root, seed, test, outputs):
    shape = next(iter(outputs.values()))[0].shape
    labels = [p.parent.name for p in test]
    truth = [
        np.zeros(shape, bool) if l == "good" else load_mask(root, l, p, shape)
        for p, l in zip(test, labels, strict=True)
    ]
    for name, masks in outputs.items():
        yield from summary(root, seed, name, masks, truth, labels)


def evaluate(root, seed, archive):
    _, _, test, _, outputs = predictions(root, seed, archive)
    yield from report(root, seed, test, outputs)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for line in evaluate(Path(sys.argv[3]), int(sys.argv[1]), load_prior(sys.argv[2])):
        print(line, flush=True)
