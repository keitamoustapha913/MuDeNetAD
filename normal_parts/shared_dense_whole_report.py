"""Compare shape, brightness and learned direction checks on frozen predictions."""

import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_dense_fragment_pose as fragment
from . import shared_dense_whole as model
from .data import read
from .shared_dense_archive import write_masks
from .shared_dense_erasure_report import occupancy
from .shared_dense_repaint_report import summarize
from .shared_palette_refine_report import load_prior, unpack


def gray(p):
    return cv.cvtColor(read(p), cv.COLOR_BGR2GRAY)


def views(images, masks):
    return np.stack(
        [z for im, m in zip(images, masks, strict=True) for z in fragment.views(im, m)]
    )


def evaluate(root, seed, masks, out):
    test = sorted(root.glob("test/*/*.png"))
    train = sorted(root.glob("train/good/*.png"))[:96]
    valid = sorted(root.glob("validation/good/*.png"))
    if len(masks) != len(train) + len(valid) + len(test):
        raise ValueError("Mismatched foreground collection")
    prior = load_prior(f"shared_dense_curve_{root.name}_{seed}.txt.xz")
    images = list(map(gray, train))
    typical, t, full, net = fragment.learn(masks[:96], images, seed)
    bank = model.patterns(t)
    cal = views(map(gray, valid), masks[96 : 96 + len(valid)])
    neural = model.confidence(net, cal)
    simple = model.brightness(cal)
    limit = model.cutoff(neural[::2])
    direct = model.cutoff(simple[::2])
    yield f"{root.name} {seed} positive pairs {len(cal) // 2} neural {limit:.5f} reverse accepted {(neural[1::2] >= limit).sum()} brightness {direct:.5f} reverse accepted {(simple[1::2] >= direct).sum()}"
    stats = {}
    saved = []
    candidates = []
    shape = read(test[0]).shape[:2]
    for j, p in enumerate(test):
        old = unpack(prior[root.name, seed, p.relative_to(root).as_posix()], shape)
        pred = dict.fromkeys(("prior", "shape", "direct", "rigid", "aligned"), old)
        match = (
            model.match(old, bank) if 3 * typical <= old.sum() <= 7 * typical else None
        )
        if match is not None and match[0] > 0.7:
            score, mat = match
            image = gray(p)
            crop = fragment.patch(image, mat)
            prob = model.confidence(net, crop[None])[0]
            strength = model.brightness(crop[None])[0]
            rigid, aligned = model.complete(t, full, mat, image, old)
            pred["shape"] = aligned
            if strength >= direct:
                pred["direct"] = aligned
            if prob >= limit:
                pred["rigid"] = rigid
                pred["aligned"] = aligned
            yield f"{root.name} {seed} {p.relative_to(root)} shape {score:.3f} brightness {strength:.3f} neural {prob:.5f} prior {old.sum()} saved {pred['aligned'].sum()}"
            candidates.append((j, crop))
        saved.append(pred["aligned"])
        label = p.parent.name
        truth = (
            np.zeros(shape, bool)
            if label == "good"
            else load_mask(root, label, p, shape)
        )
        for name, f in pred.items():
            stats.setdefault(name, []).append(
                (label, int((truth & f).sum()), int(truth.sum()), int(f.sum()))
            )
    for name, rows in stats.items():
        for group in ("logical_anomalies", "structural_anomalies", "combined"):
            yield f"{root.name} {seed} {name} {group} {summarize(rows, group)}"
    if candidates:
        pairs = views(images, masks[:96])
        crops = np.stack([crop for _, crop in candidates])
        for start in range(10):
            alt = fragment.train(pairs, start)
            cut = model.cutoff(model.confidence(alt, cal[::2]))
            selected = model.confidence(alt, crops) >= cut
            rows = stats["prior"].copy()
            for (j, _), use in zip(candidates, selected, strict=True):
                if use:
                    rows[j] = stats["shape"][j]
            yield f"{root.name} {seed} classifier {start} cut {cut:.5f} accepted {selected.sum()} {summarize(rows, 'structural_anomalies')}"
    with lzma.open(
        out / f"shared_dense_whole_{root.name}_{seed}.txt.xz", "xt"
    ) as stream:
        write_masks(root, seed, saved, stream)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = list(map(Path, sys.argv[2:]))
    for (root, seed), (_, masks, _) in occupancy(roots).items():
        for line in evaluate(root, seed, masks, Path(sys.argv[1])):
            print(line, flush=True)
