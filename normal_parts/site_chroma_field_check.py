"""Measure the same spatial color check on every previously empty inventory mask."""

import argparse
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .five_product_audit import audit
from .site_chroma_field import ChromaField
from .site_inventory_audit import SOURCES, load


def compare(roots):
    if len(roots) != len(SOURCES) or {r.name for r in roots} != set(SOURCES):
        raise ValueError("Provide all five collections")
    output = {(s, m): {} for s in (42, 7) for m in ("direct", "learned", "neural")}
    for root in roots:
        train = load_normals(root / "train/good")
        validation = load_normals(root / "validation/good")
        runs = load(Path(__file__).resolve().parents[1] / SOURCES[root.name])
        for seed, rows in runs.items():
            field = ChromaField.learn(train, validation, seed)
            print(
                root.name,
                seed,
                (field.limit, int(field.core.sum())) if field else "abstain",
                flush=True,
            )
            for mode in ("direct", "learned", "neural"):
                output[seed, mode][root.name] = rows.copy()
            if field is None:
                continue
            direct = replace(field, net=None)
            neural = replace(field)
            neural.calibrate_neural(train, validation)
            print(root.name, seed, "neural limit", neural.neural_limit, flush=True)
            for key, (a, _, p) in rows.items():
                if p:
                    continue
                path = root / "test" / (key + ".png")
                image = read(path)
                blank = np.zeros(image.shape[:2], bool)
                for mode, model in (
                    ("direct", direct),
                    ("learned", field),
                    ("neural", neural),
                ):
                    mask = model.predict(image, blank)
                    if not mask.any():
                        continue
                    truth = (
                        blank
                        if not a
                        else load_mask(root, path.parent.name, path, mask.shape)
                    )
                    if truth.sum() != a:
                        raise ValueError(key)
                    hit = int((mask & truth).sum())
                    output[seed, mode][root.name][key] = (a, hit, int(mask.sum()))
                    print(
                        "changed",
                        root.name,
                        seed,
                        key,
                        mode,
                        int(mask.sum()),
                        a,
                        hit,
                        flush=True,
                    )
    for (seed, mode), products in output.items():
        for product, group, metrics in audit(products):
            print(seed, mode, product, group, metrics, flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    compare(parser.parse_args().roots)
