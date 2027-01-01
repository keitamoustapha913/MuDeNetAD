"""Audit masked outline recovery and its effect on real localization."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_outline_cache import key
from .shared_pigment_report import recount
from .shared_residual_repair_report import differences
from .shared_silhouette_completion import Outline, gray, threshold


def probe(model, valid):
    rng = np.random.default_rng(42)
    counts = {}
    y, x = np.where(np.abs(model.center) < 1.5)
    for g in valid:
        mask = model.mask(g)
        j = rng.integers(len(y))
        disk = np.zeros_like(mask)
        cv.circle(disk, (int(x[j] * 4), int(y[j] * 4)), 48, 1, -1)
        hidden = mask * (1 - disk)
        for name, ref in model.predict(hidden):
            hit = (ref > 0) & (disk > 0)
            counts.setdefault(name, np.zeros(2, dtype=np.int64))
            counts[name] += [
                (hit & (mask > 0)).sum(),
                hit.sum() + int((disk * mask).sum()),
            ]
    return {k: 200 * h / n for k, (h, n) in counts.items()}


def evaluate(root, cache, model, seed):
    prefix = f"{root.name} {seed}"
    rows = {}
    missed = {}
    for path in sorted(root.glob("test/*/*.png")):
        image = read(path)
        shape = image.shape[:2]
        prior = (
            np.unpackbits(
                cache[key(prefix, path)], count=image.shape[0] * image.shape[1]
            ).reshape(shape)
            > 0
        )
        predictions = model.options(gray(image), prior)
        label = path.parent.name
        truth = (
            load_mask(root, label, path, shape)
            if label != "good"
            else np.zeros(shape, bool)
        )
        for method, p in dict(baseline=prior, **predictions).items():
            if label == "structural_anomalies" and not (truth & p).any():
                missed.setdefault(method, []).append((int(truth.sum()), path.stem))
            rows.setdefault(method, []).append(
                (label, truth.sum(), (truth & p).sum(), p.sum())
            )
    archived = Path("shared_residual_material_results.txt").read_text().splitlines()
    if not any(
        line.startswith(prefix + " ")
        and " both_grown " + recount(rows["baseline"]) + " " in line
        for line in archived
    ):
        raise ValueError("Material baseline mismatch")
    for method, group in rows.items():
        avg = np.mean(
            [
                200 * h / (a + p)
                for label, a, h, p in group
                if label == "structural_anomalies"
            ]
        )
        yield f"{prefix} {method} {recount(group)} {avg:.3f}"
        losses = sorted(missed.get(method, []), reverse=True)
        largest = " ".join(f"{index}={size}" for size, index in losses[:5])
        yield f"{prefix} missed {method} {len(losses)} {sum(size for size, _ in losses)} {largest}".rstrip()
        for line in differences(rows["baseline"], group):
            yield f"{prefix} change {method} {line}"


def run(roots, cache):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    for root in roots:
        train = [gray(read(p)) for p in sorted(root.glob("train/good/*.png"))[:96]]
        cut = threshold(train)
        if cut is None:
            yield f"{root.name} inactive"
            continue
        valid = [gray(read(p)) for p in sorted(root.glob("validation/good/*.png"))]
        for seed in [42, 7]:
            model = Outline(train, cut, seed)
            model.calibrate(train + valid)
            recovery = probe(model, valid)
            yield f"{root.name} {seed} selected {max(recovery, key=recovery.get)}"
            for name, dice in recovery.items():
                yield f"{root.name} {seed} recovery {name} {cut:.1f} {model.limit[name]:.3f} {dice:.3f}"
            yield from evaluate(root, cache, model, seed)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, cache, *roots = sys.argv[1:]
    with np.load(cache) as masks:
        lines = []
        for line in run(list(map(Path, roots)), masks):
            print(line, flush=True)
            lines.append(line)
    file = Path("shared_silhouette_completion_results.txt")
    text = "\n".join(lines) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
