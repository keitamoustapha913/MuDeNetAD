"""Probe center recovery with partial erasure on healthy validation photographs."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import shared_occurrences as occ
from . import shared_residual_repair as repair
from .data import read


def cover(image, center, fraction, turn):
    """Cover a fraction of a candidate patch with the local median color."""
    im = image.copy()
    h, w = im.shape[:2]
    y, x = (center + 0.5) * [h / 110, w / 160]
    r = round(7 * (w / 160 + h / 110) / 2)
    roi = im[max(0, round(y) - r) : round(y) + r, max(0, round(x) - r) : round(x) + r]
    if fraction:
        tile = np.rot90(roi, turn % 4)
        tile[: round(fraction * len(tile))] = np.median(tile, axis=(0, 1))
    return im


def cases(images, points, fraction):
    for i, (im, ps) in enumerate(zip(images, points, strict=True)):
        for j, c in enumerate(ps):
            yield (
                repair.encode(cover(im, c, fraction, i + j)),
                np.delete(ps, j, axis=0),
                c,
            )


def probe(training, validation, points, seed):
    n = len(training)
    c = repair.centers(points)
    x = torch.from_numpy(np.stack([repair.encode(im) for im in training]))
    models = []
    for cut in (0.0, 0.9):
        net = repair.fit(x, c[:n], seed, cut=cut)
        scores, _ = repair.proposals(x, c[:n], net)
        models.append((net, float(np.quantile(scores[:, 0].numpy(), 0.99))))
    for fraction in (0.0, 1 / 3, 1 / 2, 1.0):
        data, other, truth = map(
            np.stack, zip(*cases(validation, c[n:], fraction), strict=True)
        )
        values = []
        for net, t in models:
            scores, coords = repair.proposals(torch.from_numpy(data), other, net)
            close = np.linalg.norm(coords[:, 0] - truth, axis=-1) <= 3.5
            above = scores[:, 0].numpy() > t
            values.extend(
                [int(close.sum()), int((close & above).sum()), int(above.sum())]
            )
        yield f"{seed} {fraction:.3f} {len(data)} " + " ".join(map(str, values))


def run(root):
    train = sorted((root / "train/good").glob("*.png"))[:96]
    valid = sorted((root / "validation/good").glob("*.png"))
    x = occ.gray(train)
    _, w, n = occ.discover(x)
    for seed in [42, 7]:
        net = occ.train(x, w, n, seed)
        _, pts = occ.fine(occ.gray(train + valid, 2), net, w.shape[-1])
        yield from probe(
            list(map(read, train)), list(map(read, valid)), pts[:, :n].numpy(), seed
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    mode, path = sys.argv[1:]
    result = []
    for line in run(Path(path)):
        print(line, flush=True)
        result.append(line)
    file = Path("shared_residual_occlusion_results.txt")
    text = "\n".join(result) + "\n"
    if mode == "write":
        file.write_text(text)
    elif mode != "verify" or text != file.read_text():
        raise ValueError("Report mismatch")
