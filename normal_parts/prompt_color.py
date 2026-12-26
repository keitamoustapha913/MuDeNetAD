"""Restrict a neural extension to independently unusual colors near a warning."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .color_abundance import RelativeAbundance
from .data import load_normals, read
from .discontinuity import SurfaceNet
from .patch_balance_results import read as archive
from .prompt_check import score, segment
from .warning_cache import paths, unpack


def extend(mask, support, proposed):
    if not (mask & support).any():
        return mask
    _, labels = cv.connectedComponents(np.uint8(support & proposed))
    keep = np.unique(labels[mask])
    return mask | np.isin(labels, keep[keep != 0])


def expand(mask, supports, probability, threshold=0.5):
    fine = supports.get("0_1_0.25")
    middle = supports.get("1_1_0.25")
    result = mask if fine is None else extend(mask, fine, fine)
    if probability is not None and middle is not None:
        result = extend(result, middle, probability > threshold)
    return result


def evaluate(root, folder, *, combined=False):
    color = RelativeAbundance.learn(
        *(load_normals(root / group / "good") for group in ("train", "validation"))
    )
    base = archive(Path("normal_parts_abundance_live.json.xz"))
    models = {}
    for s in ("42", "7", "13", "31"):
        net = SurfaceNet(4)
        net.load_state_dict(torch.load(folder / f"{s}.pt", weights_only=True))
        models[s] = net.eval()
    out = {}
    for seed, record in base.items():
        rows = out[seed] = {}
        with lzma.open(folder / f"{seed}.bin.xz", "rb") as stream:
            for path in paths(root):
                key = path.parent.name + "/" + path.stem
                im = read(path)
                mask = unpack(
                    stream.read((im.shape[0] * im.shape[1] + 7) // 8), im.shape[:2]
                )
                truth = (
                    load_mask(root, path.parent.name, path, mask.shape)
                    if path.parent.name != "good"
                    else np.zeros_like(mask)
                )
                if score(mask, truth) != record["images"][key]:
                    raise ValueError(f"Different integrated counts on {seed}/{key}")
                rows[key] = {}
                if not mask.any():
                    continue
                supports = color.masks(im)
                if not supports:
                    continue
                predictions = {
                    name: segment(model, im, mask) for name, model in models.items()
                }
                if combined:
                    rows[key]["fine"] = score(expand(mask, supports, None), truth)
                    for name, p in predictions.items():
                        for level in (0.5, 0.75):
                            rows[key][f"{name}_{level}"] = score(
                                expand(mask, supports, p, level), truth
                            )
                    continue
                for i in range(3):
                    support = supports.get(f"{i}_1_0.25")
                    if support is None or not (mask & support).any():
                        continue
                    rows[key][str(i)] = {
                        "color": score(extend(mask, support, support), truth)
                    }
                    for name, p in predictions.items():
                        new = mask if p is None else extend(mask, support, p > 0.5)
                        rows[key][str(i)][name] = score(new, truth)
            if stream.read(1) or rows.keys() != record["images"].keys():
                raise ValueError("Incomplete test set")
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    report = evaluate(
        Path(sys.argv[1]), Path(sys.argv[2]), combined="--combined" in sys.argv[4:]
    )
    with lzma.open(sys.argv[3], "xt") as stream:
        json.dump(report, stream, allow_nan=False)
