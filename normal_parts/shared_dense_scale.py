"""Measure detail loss and spatial calibration in the shared surface network."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_dense_damage import adapt, sample_crops
from .shared_dense_transfer import metrics, sources


def frame(image, edge):
    """Use the earlier rectangular input as a control alongside proportional views."""
    h, w = image.shape[:2]
    size = (
        (160, 128)
        if edge is None
        else (round(w * edge / max(h, w)), round(h * edge / max(h, w)))
    )
    return cv.resize(image, size, interpolation=cv.INTER_AREA)


def channels(image):
    """Compute the same border-corrected local means as the training input."""
    x = image.astype("f") / 127.5 - 1
    fields = [x]
    for width, gain in ((5, 5), (17, 2)):
        total = cv.boxFilter(
            x, -1, (width, width), normalize=False, borderType=cv.BORDER_CONSTANT
        )
        count = cv.boxFilter(
            np.ones(x.shape[:2], "f"),
            -1,
            (width, width),
            normalize=False,
            borderType=cv.BORDER_CONSTANT,
        )
        fields.append((x - total / count[:, :, None]) * gain)
    return torch.from_numpy(np.dstack(fields)).permute(2, 0, 1)


@torch.no_grad()
def extract(net, image):
    x = channels(image)[None]
    early = net[:4](x)
    late = net[4:-1](early)
    score = net[-1](late)
    return torch.cat([score, early, late], 1)[0].numpy()


def moments(net, images, edge):
    total = square = None
    for image in images:
        x = extract(net, frame(image, edge))
        if total is None:
            total = np.zeros_like(x)
            square = np.zeros_like(x)
        total += x
        square += x * x
    mu = total / len(images)
    var = np.maximum(square / len(images) - mu * mu, 0)
    scale = np.sqrt(var + 0.1 * var.mean((1, 2), keepdims=True) + 1e-6)
    return mu, scale


def maps(features, reference):
    mean, scale = reference
    z = (features - mean) / scale
    out = {"raw": features[0], "center": z[0]}
    for name, group in [("early", z[1:17]), ("late", z[17:])]:
        out[name] = cv.blur(np.sqrt(np.mean(group * group, 0)), (3, 3))
    return out


def test_examples(root):
    test = []
    truth = []
    for p in sorted(root.glob("test/*/*.png")):
        label = p.parent.name
        if label not in ("good", "structural_anomalies"):
            continue
        im = read(p)
        test.append(im)
        truth.append(
            np.zeros(im.shape[:2], bool)
            if label == "good"
            else load_mask(root, label, p, im.shape[:2])
        )
    return test, truth


def evaluate(root, net, seed, train):
    valid = [read(p) for p in sorted(root.glob("validation/good/*.png"))]
    test, truth = test_examples(root)
    for edge in (None, 160, 320, 640):
        ref = moments(net, train, edge)
        limits = {}
        for image in valid:
            for name, field in maps(extract(net, frame(image, edge)), ref).items():
                limits[name] = max(limits.get(name, 0.0), float(field.max()))
        rows = {k: [] for k in limits}
        for image in test:
            for name, field in maps(extract(net, frame(image, edge)), ref).items():
                rows[name].append(field.copy())
        for name, fields in rows.items():
            limit = limits[name]
            threshold = limit / 2 if name != "raw" else 0
            values = [a - threshold for a in fields]
            yield f"{root.name} {seed} {edge or 'rectangle'} {name} {metrics(values, truth, limit - threshold)}"


def main(report):
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[1:]))
    for root in roots:
        train = [read(p) for p in sorted(root.glob("train/good/*.png"))[:96]]
        for seed in (42, 7):
            net = adapt(sources(roots, root, seed), sample_crops(train, seed), seed)
            for line in report(root, net, seed, train):
                print(line, flush=True)


if __name__ == "__main__":
    main(evaluate)
