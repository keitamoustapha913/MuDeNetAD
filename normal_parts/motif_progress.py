"""Recount missing material from verified paired symmetry masks."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv

from .abundance_progress import verified_rows
from .data import load_normals
from .displaced_results import incoming
from .fragment_progress import summarize_products
from .motif_gap import MotifGap, select
from .patch_balance_results import read
from .repair_audit import change
from .substance_results import evaluate, summarize
from .turn_progress import progress as previous
from .warning_cache import pack, score, verified_masks


def choices(old, record):
    limits = record["limits"]
    if (
        set(limits) != {"train", "val"}
        or limits["train"].keys() != limits["val"].keys()
    ):
        raise ValueError("Missing normal calibration")
    variants = {}
    for split, values in limits.items():
        modes = evaluate(old, dict(record, limits=values))
        variants[split] = {n: r["silent"] for n, r in modes.items()}
    final = old.copy()
    for k, row in old.items():
        if row[2]:
            continue
        for n in ("dark_1", "flat_1"):
            if all(v[n][k][2] for v in variants.values()):
                final[k] = variants["train"][n][k]
                break
    return final, variants


def verify(root, cache, out, records):
    model = MotifGap.learn(
        *(load_normals(root / g / "good") for g in ("train", "validation"))
    )
    for seed, old in incoming(Path(".")).items():
        if records[seed]["limits"] != model.limits:
            raise ValueError("Calibration changed")
        expected, _ = choices(old, records[seed])
        with lzma.open(out / f"{seed}.bin.xz", "xb") as stream:
            for k, im, prior, truth in verified_masks(
                root, cache, seed, {"images": old}
            ):
                mask = select(prior, model.limits, model.responses(im))
                if score(mask, truth) != expected[k]:
                    raise ValueError(f"Different prediction at {k}")
                stream.write(pack(mask))


def progress(root):
    previous(root)
    products, _ = verified_rows(root)
    material = read(root / "normal_parts_density_live.json.xz")
    records = read(root / "normal_parts_motif_gap.json.xz")
    controls = read(root / "normal_parts_spare_motif.json.xz")
    effects = {}
    for s, old in incoming(root).items():
        rows, variants = choices(old, records[s])
        effects[s] = {
            "change": change(old, rows),
            "images": {k: r for k, r in rows.items() if old[k] != r},
            "original": {
                n: summarize(v["silent"]) for n, v in evaluate(old, controls[s]).items()
            },
            "connected": {
                g: {n: summarize(r) for n, r in v.items()} for g, v in variants.items()
            },
        }
        products[s]["breakfast_box"] = material[s]["images"]
        products[s]["screw_bag"] = rows
    return summarize_products(products) | {"motif": effects}


if __name__ == "__main__":
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", nargs=3, type=Path, metavar=("ROOT", "CACHE", "OUT"))
    args = parser.parse_args()
    if args.refit:
        verify(*args.refit, read(Path("normal_parts_motif_gap.json.xz")))
    print(json.dumps(progress(Path(".")), allow_nan=False))
