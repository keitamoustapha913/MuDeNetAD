"""Audit regional alarms and compare direct and learned color outlines."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from . import shared_atlas as at
from . import shared_tally as tally
from .data import read
from .shared_atlas_report import dice
from .shared_pigment import Detail, sample


def grid(ims):
    return torch.tensor(np.stack([at.patches(im) for im in ims]))


def recount(rows):
    g = np.array([r[0] for r in rows])
    actual, hit, pred = np.array([r[1:] for r in rows]).T
    good = g == "good"
    out = []
    for label in ("logical_anomalies", "structural_anomalies"):
        ids = g == label
        use = ids | good
        out.extend([dice(actual[use], hit[use], pred[use]), int((hit[ids] > 0).sum())])
    out.extend([dice(actual, hit, pred), int((pred[good] > 0).sum())])
    return " ".join(str(v) if isinstance(v, int) else f"{v:.3f}" for v in out)


def audit(prior, queries, touched):
    # Post-hoc diagnostic only. No replacement is used by the inspector.
    q = at.profiles(prior.encoder, queries)
    d, idx = tally.neighbors(prior.ref, q)
    replacement = tally.normprofile(prior.ref, idx)
    mask = torch.tensor(np.stack(touched)).bool()
    margin = (
        torch.nn.functional.max_pool2d(mask.float().reshape(-1, 1, 32, 32), 3, 1, 1)
        .flatten(1)
        .bool()
    )
    out = [int((d > prior.limit).sum())]
    for region in [mask, margin, margin.roll(529, 1)]:
        updated = torch.where(region[..., None], replacement, q)
        after, _ = tally.neighbors(prior.ref, updated)
        out.append(int((after > prior.limit).sum()))
    return " ".join(map(str, out))


def fold(root, prior, model):
    rows = {k: [] for k in ("prior", "raw", "network", "combined")}
    touched = []
    queries = []
    for path in sorted((root / "test").glob("*/*.png")):
        image = read(path)
        base = prior.predict(image)
        opts = dict(model.options(image))
        empty = np.zeros_like(base)
        learned = opts.get("network", empty)
        predictions = (base, base | opts.get("raw", empty), learned, base | learned)
        g = path.parent.name
        truth = load_mask(root, g, path, base.shape) if g != "good" else empty
        if g == "structural_anomalies":
            queries.append(at.patches(image))
            touched.append(
                np.bincount(at.index_map(base.shape)[truth], minlength=1024) > 0
            )
        for subset, m in zip(rows.values(), predictions, strict=True):
            subset.append((g, truth.sum(), (m & truth).sum(), m.sum()))
    yield "audit", audit(prior, torch.tensor(np.stack(queries)), touched)
    for label, results in rows.items():
        yield label, recount(results)


def run(roots, seed):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    images = [
        np.stack([read(p) for p in sorted((root / "train/good").glob("*.png"))[:96]])
        for root in roots
    ]
    banks = [grid(ims) for ims in images]
    samples = [sample(ims, seed) for ims in images]
    for j, root in enumerate(roots):
        valid = np.stack(
            [read(p) for p in sorted((root / "validation/good").glob("*.png"))]
        )
        prior = tally.Composition.learn(
            [x for i, x in enumerate(banks) if i != j], banks[j], grid(valid), seed
        )
        model = Detail.learn(
            [x for i, x in enumerate(samples) if i != j], images[j], valid, seed
        )
        for label, values in fold(root, prior, model):
            yield f"{seed} {root.name} {label} {values}"


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, seed, *paths = sys.argv[1:]
    path = Path(f"shared_pigment_{int(seed)}.txt")
    lines = []
    for line in run(list(map(Path, paths)), int(seed)):
        print(line, flush=True)
        lines.append(line)
    result = "\n".join(lines) + "\n"
    if mode == "write":
        path.write_text(result)
    elif mode != "verify" or result != path.read_text():
        raise ValueError("Expected verify with matching results or write")
