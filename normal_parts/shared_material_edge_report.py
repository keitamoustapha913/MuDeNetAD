"""Measure the effect of learning which reference frame to use for a material edge."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_material_edge import Boundary
from .shared_nested_motion import Inspector
from .shared_pigment_report import recount
from .shared_texture_consistency_report import add


def translation_alarms(checks, valid, pixels):
    # Test the new check alone, so existing warnings cannot suppress it.
    matrix = np.eye(2, 3, dtype="f")
    matrix[1 - checks.chosen.rotation % 2, 2] = pixels
    blank = np.zeros(valid.shape[1:3], bool)
    count = np.zeros(2, dtype=int)
    for im in valid:
        moved = cv.warpAffine(
            im, matrix, blank.shape[::-1], borderMode=cv.BORDER_REPLICATE
        )
        outputs = checks.options(moved, blank)
        count += [outputs[k].any() for k in ("unguarded", "joint")]
    return "/".join(map(str, count))


def run(roots, seed, cache=None):
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    previous = {
        row[1]: " ".join(row[3:9])
        for row in (
            line.split()
            for line in Path(f"shared_nested_motion_{seed}.txt")
            .read_text()
            .splitlines()
        )
        if row[2] in ("joint", "unchanged")
    }
    if previous.keys() != {root.name for root in roots}:
        raise ValueError("Unexpected product list")
    images = [
        np.stack([read(p) for p in sorted(root.glob("train/good/*.png"))[:96]])
        for root in roots
    ]
    for j, root in enumerate(roots):
        valid = np.stack([read(p) for p in sorted(root.glob("validation/good/*.png"))])
        checks = Boundary.learn(images[j], valid, seed)
        if not checks:
            print(seed, root.name, "unchanged", previous[root.name], flush=True)
            continue
        if cache is None:
            model = Inspector.learn(
                [x for i, x in enumerate(images) if i != j], images[j], valid, seed
            )

        print(
            seed,
            root.name,
            "translation",
            *(translation_alarms(checks, valid, d) for d in (-24, 0, 24)),
            len(valid),
            flush=True,
        )
        rows = {}
        for path in sorted(root.glob("test/*/*.png")):
            im = read(path)
            if cache is None:
                prior = model.predict(im)
            else:
                prior = (
                    np.unpackbits(
                        cache[str(path.relative_to(root))],
                        count=im.shape[0] * im.shape[1],
                    )
                    .reshape(im.shape[:2])
                    .astype(bool)
                )
            label = path.parent.name
            truth = (
                load_mask(root, label, path, im.shape[:2])
                if label != "good"
                else np.zeros_like(prior)
            )
            outputs = checks.options(im, prior)
            add(rows, label, truth, outputs)
        if recount(rows["prior"]) != previous[root.name]:
            raise ValueError((root.name, recount(rows["prior"]), previous[root.name]))
        for key, row in rows.items():
            logical = [e for e in row if e[0] == "logical_anomalies"]
            mean_logical = np.mean([200 * h / (a + p) for _, a, h, p in logical])
            damage = [e for e in row if e[0] == "structural_anomalies"]
            avg = np.mean([200 * h / (a + p) for _, a, h, p in damage])
            wrong = sum(h == 0 and p > 0 for _, a, h, p in damage)
            print(
                seed,
                root.name,
                key,
                recount(row),
                f"{avg:.3f}",
                wrong,
                f"{mean_logical:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed, *roots = sys.argv[1:]
    run(list(map(Path, roots)), int(seed))
