"""Discover persistently textured regions and measure missing material."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .logical_scan_check import count
from .role_vacancy_check import GROUPS
from .shared_coverage import features, fit


def texture(im):
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
    residual = cv.absdiff(gray, cv.blur(gray, (7, 7)))
    return cv.resize(residual, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)


def discover(samples):
    smooth = cv.blur(np.median(samples, 0).astype("f"), (7, 7))
    mask = cv.morphologyEx(
        np.uint8(smooth > np.median(smooth)), cv.MORPH_OPEN, np.ones((9, 9), "B")
    )
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    if n == 1:
        return None
    return labels == (1 + stats[1:, 4].argmax())


@torch.no_grad()
def visible(net, x):
    return net(torch.from_numpy(x)).numpy()[:, :, 0] >= 0


def calibrate(region, train, valid):
    frequency = train.mean(0)
    core = frequency > 0.5
    agreement = float(np.sum(core & region) / np.sum(core | region))
    if agreement < 0.75:
        return agreement, None
    limit = max(float((~v[core]).mean()) for v in [*train, *valid])
    return agreement, (core, frequency, limit)


def propose(view, reference, shape):
    core, frequency, limit = reference
    loss = float((~view[core]).mean())
    if loss <= limit:
        return None

    def up(mask):
        return cv.resize(mask.astype("f"), shape[::-1]) > 0.5

    return loss, [up((frequency > t) & ~view) for t in (0.5, 0.25)]


def connected(view, core, shape):
    # Close small gaps and fill holes before measuring the outside boundary.
    filled = cv.morphologyEx(view.astype("B"), cv.MORPH_CLOSE, np.ones((3, 3), "B"))
    contours = cv.findContours(filled, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    cv.drawContours(filled, contours, -1, 1, -1)
    expected = cv.resize(core.astype("f"), shape[::-1]) > 0.5
    present = np.uint8(cv.resize(filled.astype("f"), shape[::-1]) > 0.5)
    for width in (1, 7):
        material = cv.erode(present, np.ones((width, width), "B"))
        missing = np.uint8(expected & (material == 0))
        n, labels, stats, _ = cv.connectedComponentsWithStats(missing)
        yield labels == (1 + stats[1:, 4].argmax()) if n > 1 else missing.astype(bool)


def collect(root):
    paths = sorted(root.glob("train/good/*.png"))
    region = discover(np.stack([texture(read(p)) for p in paths]))
    if region is None:
        return None
    sample = [read(p) for p in paths[::4]]
    nets = {str(s): fit(s, region, sample) for s in (42, 7)}

    def predict(paths):
        outputs = {s: [] for s in nets}
        for p in paths:
            x = features(read(p))
            for s, net in nets.items():
                outputs[s].append(visible(net, x))
        return {s: np.stack(a) for s, a in outputs.items()}

    train = predict(paths)
    valid = predict(sorted(root.glob("validation/good/*.png")))
    records = {}
    models = {}
    for s in nets:
        agreement, reference = calibrate(region, train[s], valid[s])
        records[s] = {"agreement": agreement, "region": int(region.sum())}
        if reference is not None:
            models[s] = reference
            records[s].update(limit=reference[-1], images={}, connected={})
    if not models:
        return records
    for group in GROUPS:
        for path in sorted((root / "test" / group).glob("*.png")):
            im = read(path)
            x = features(im)
            for s, ref in models.items():
                view = visible(nets[s], x)
                result = propose(view, ref, im.shape[:2])
                if result is None:
                    continue
                peak, masks = result
                components = list(connected(view, ref[0], im.shape[:2]))
                truth = (
                    np.zeros_like(masks[0])
                    if group == "good"
                    else load_mask(root, group, path, im.shape[:2])
                )
                records[s]["connected"][group + "/" + path.stem] = [
                    count(m, truth)[1:] for m in components
                ]
                records[s]["images"][group + "/" + path.stem] = [
                    peak,
                    int(truth.sum()),
                    [count(m, truth)[1:] for m in masks],
                ]
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(json.dumps({p.name: collect(p) for p in args.roots}, allow_nan=False))
