"""Check which alarms benefit from recognizing end damage and compact stains."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_dense_cap as model
from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_erasure_report import occupancy
from .shared_dense_objects import objects
from .shared_dense_repaint_report import summarize
from .shared_palette_refine_report import load_prior, unpack
from .shared_pigment import evidence, palette


def evaluate(root, seed, masks, out):
    test = sorted(root.glob("test/*/*.png"))
    train = sorted(root.glob("train/good/*.png"))[:96]
    valid = sorted(root.glob("validation/good/*.png"))
    h = len(train) + len(valid)
    prior = load_prior(f"shared_dense_fleck_{root.name}_{seed}.txt.xz")
    images = list(map(read, train + valid))
    ref = palette(images[:96])
    limit = max(evidence(ref, im).max() for im in images[96:])
    typical = 4 * np.median(np.concatenate([objects(m)[1] for m in masks[:96]]))
    rows = [
        np.stack([crop for crop, _ in model.crops(im, m)])
        for im, m in zip(images, masks[:h], strict=True)
    ]
    count = int(np.median(list(map(len, rows[:96]))))
    x = np.concatenate(rows[:96])
    peaks = model.ends(x)
    tips = model.outlines(x, peaks)
    net = model.fit(x, seed)
    healthy = np.concatenate(rows)
    low = model.ratio(healthy, peaks[0]).min()
    high = model.scores(net, healthy).max(0)
    threshold = np.array([high[0], max(4, high[1])])
    yield f"{root.name} {seed} count {count} peaks {peaks} ratio {low:.4f} margins {high[0]:.3f} {high[1]:.3f} color {limit:.4f}"
    stats = {}
    saved = []
    for p, m in zip(test, masks[h:], strict=True):
        im = read(p)
        shape = im.shape[:2]
        old = unpack(prior[root.name, seed, p.relative_to(root).as_posix()], shape)
        pred = dict.fromkeys(("prior", "network", "guard", "color", "joint"), old)
        obs = list(model.crops(im, m))
        if len(obs) == count:
            x = np.stack([a for a, _ in obs])
            scores = model.scores(net, x)
            j, k = np.unravel_index(scores.argmax(), scores.shape)
            if scores[j, k] > threshold[k]:
                pred["network"] = model.review(
                    old, obs[j][1], tips[k], peaks[1], k == 1
                )
                if k == 1 or model.ratio(x[j : j + 1], peaks[0])[0] < low:
                    pred["guard"] = pred["network"]
        pred["joint"] = pred["guard"]
        color = model.pigment(im, ref, limit, typical)
        if color is not None:
            pred["color"] = pred["joint"] = color
        saved.append(pred["joint"])
        label = p.parent.name
        truth = (
            np.zeros(shape, bool)
            if label == "good"
            else load_mask(root, label, p, shape)
        )
        if not np.array_equal(old, saved[-1]):
            kind = "color" if color is not None else "end"
            yield f"{root.name} {seed} {p.relative_to(root)} {kind} prior {old.sum()} new {saved[-1].sum()} overlap {(truth & saved[-1]).sum()} actual {truth.sum()}"
        for name, f in pred.items():
            stats.setdefault(name, []).append(
                (label, int((truth & f).sum()), int(truth.sum()), int(f.sum()))
            )
    for name, rows in stats.items():
        for group in ("logical_anomalies", "structural_anomalies", "combined"):
            yield f"{root.name} {seed} {name} {group} {summarize(rows, group)}"
    with lzma.open(out / f"shared_dense_cap_{root.name}_{seed}.txt.xz", "xt") as stream:
        write_masks(root, seed, saved, stream)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[2:]))
    for (root, seed), (_, masks, _) in occupancy(roots).items():
        for line in evaluate(root, seed, masks, Path(sys.argv[1])):
            print(line, flush=True)
