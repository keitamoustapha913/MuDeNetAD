"""Compare attachment, path and contact predictions across five products."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_contact_path import Contact
from .shared_pigment_report import recount
from .shared_repeat_pose import Inspector
from .shared_texture_consistency_report import add


def run(roots, seed, cache=None):
    evaluate(roots, seed, cache, "shared_repeat_pose", Inspector, Contact.learn)


def evaluate(
    roots,
    seed,
    cache,
    archive,
    base,
    fit,
    *,
    audit=None,
    fit_on_base=None,
    audit_fit=None,
):
    """Refit eligible collections and verify retained metrics against the prior stage."""
    if len(roots) != 5 or len({p.resolve() for p in roots}) != 5:
        raise ValueError("Provide five distinct roots")
    previous = {
        row[1]: " ".join(row[3:9])
        for row in (
            line.split()
            for line in Path(f"{archive}_{seed}.txt").read_text().splitlines()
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
        checks = fit(images[j], valid, seed)
        if checks is None:
            print(seed, root.name, "unchanged", previous[root.name], flush=True)
            continue
        if cache is None:
            model = base.learn(
                [x for i, x in enumerate(images) if i != j], images[j], valid, seed
            )

        if fit_on_base is not None:
            checks = fit_on_base(
                model if cache is None else None, images[j], valid, seed
            )
            if checks is None:
                raise ValueError("Missing dependent inspection model")
        if audit_fit is not None:
            audit_fit(root, checks, len(images[j]), seed)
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
            if audit is not None:
                audit(checks, im, label, truth, outputs)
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
