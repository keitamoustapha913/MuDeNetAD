"""Generate candidate descriptors from normal-trained patch networks."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .annulus import bands, outline, training_rows
from .annulus_results import ARCHIVE
from .annulus_results import read as load
from .contour_transfer import block
from .data import read
from .filament import filament
from .rind import fit
from .rupture import disrupt
from .rupture_check import PAIRS, save
from .sieve import describe


def simulate(im, sub, rng, index):
    # Put the simulated change near a position chosen by the normal model.
    center = 4 * np.argwhere(sub)[rng.integers(sub.sum())]
    y, x = np.clip(center - 40, 0, np.array(im.shape[:2]) - 80)
    change, alpha = (disrupt, block, filament)[index % 3](
        im[y : y + 80, x : x + 80], rng
    )
    altered = im.copy()
    altered[y : y + 80, x : x + 80] = change
    truth = np.zeros(im.shape[:2], bool)
    truth[y : y + 80, x : x + 80] = alpha > 0.5
    return altered, truth


def label(im, truth, opts):
    proposals = []
    for x, mask in opts:
        pred = outline(im, mask)
        proposals.append([x, int((truth & pred).sum()), int(pred.sum())])
    return [int(truth.sum()), proposals]


def run(root, folder):
    train = sorted(root.glob("train/good/*.png"))
    rows, sub = training_rows([read(p) for p in train[::4]])
    nets = {s: fit(rows, pair, 20) for s, pair in PAIRS.items()}
    old = load(ARCHIVE)
    records = {s: {"normal": [], "synthetic": [], "cal": [], "test": {}} for s in nets}

    def extract(im):
        a = bands(im, sub)
        return {s: describe(net, sub, a) for s, net in nets.items()}

    rng = np.random.default_rng(42)
    for i, p in enumerate(train[1::4]):
        im = read(p)
        for s, opts in extract(im).items():
            records[s]["normal"].append([x for x, _ in opts])
        alt, truth = simulate(im, sub, rng, i)
        for s, opts in extract(alt).items():
            records[s]["synthetic"].append(label(alt, truth, opts))
    print(root.name, "training examples", len(train[1::4]), flush=True)
    for i, p in enumerate(sorted(root.glob("validation/good/*.png"))):
        for s, opts in extract(read(p)).items():
            records[s]["cal"].append([x for x, _ in opts])
            np.testing.assert_allclose(
                opts[0][0][0] if opts else 0,
                old[s]["200"][root.name]["cal"][i][2],
                rtol=1e-4,
                atol=1e-4,
            )
    for p in sorted(root.glob("test/*/*.png")):
        im = read(p)
        predictions = extract(im)
        g = p.parent.name
        k = g + "/" + p.stem
        truth = (
            load_mask(root, g, p, im.shape[:2])
            if g != "good"
            else np.zeros(im.shape[:2], bool)
        )
        for s, opts in predictions.items():
            row = label(im, truth, opts)
            t, v, b = old[s]["200"][root.name]["images"][k]
            np.testing.assert_allclose(
                opts[0][0][0] if opts else 0, v[2], rtol=1e-4, atol=1e-4
            )
            if t != row[0] or (b and b[2] != row[1][0][1:]):
                raise ValueError("Different proposal")
            records[s]["test"][k] = row
    for s, r in records.items():
        save(folder, root.name, s, "sieve", r)
    print(root.name, "finished", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    for r in sys.argv[2:]:
        run(Path(r), Path(sys.argv[1]))
