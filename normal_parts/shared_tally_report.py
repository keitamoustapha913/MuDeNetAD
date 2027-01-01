"""Compare transfer of local and regional evidence with target weights frozen."""

import sys
from pathlib import Path

import cv2 as cv
import torch
from scipy.stats import rankdata

from .shared_atlas import train
from .shared_atlas_report import batch, dice, testset
from .shared_tally import Composition, mass


def auc(scores, positive, negative):
    vals = scores[positive | negative]
    n = positive.sum()
    return (
        rankdata(vals)[positive[positive | negative]].mean() - (n + 1) / 2
    ) / negative.sum()


def measure(model, test):
    x, y, g, area = test
    z, d = model.fields(x)
    good = g == "good"
    for mode in ("neighbors", "mass"):
        mask = model.masks(z, d, mode).numpy()
        scores = (d if mode == "neighbors" else mass(z)).numpy()
        pred = mask @ area
        actual = y.sum(1)
        hit = (mask * y).sum(1)
        out = []
        for group in ("logical_anomalies", "structural_anomalies"):
            ids = g == group
            use = ids | good
            out.extend(
                [
                    100 * auc(scores, ids, good),
                    dice(actual[use], hit[use], pred[use]),
                    int((hit[ids] > 0).sum()),
                ]
            )
        out.extend([dice(actual, hit, pred), int((pred[good] > 0).sum())])
        yield mode, " ".join(str(v) if isinstance(v, int) else f"{v:.3f}" for v in out)


def fold(banks, valid, test, j, seed):
    sources = [a for i, a in enumerate(banks) if i != j]
    encoder = train(sources, seed)
    for label, local in [("local", True), ("regional", False)]:
        model = Composition.fit(encoder, sources, banks[j], valid, seed, local)
        for mode, values in measure(model, test):
            yield label + "_" + mode, values


def run(roots, seed):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    banks = [batch(sorted((root / "train/good").glob("*.png"))[:96]) for root in roots]
    for j, root in enumerate(roots):
        valid = batch(sorted((root / "validation/good").glob("*.png")))
        test = testset(root)
        for label, values in fold(banks, valid, test, j, seed):
            yield f"{seed} {root.name} {label} {values}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, seed, *paths = sys.argv[1:]
    path = Path(f"shared_tally_{int(seed)}.txt")
    lines = []
    for line in run(list(map(Path, paths)), int(seed)):
        print(line, flush=True)
        lines.append(line)
    result = "\n".join(lines) + "\n"
    if mode == "write":
        path.write_text(result)
    elif mode != "verify" or result != path.read_text():
        raise ValueError("Expected verify with matching results or write")
