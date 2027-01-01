"""Apply shared boundary predictions after the learned inventory review."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import torch

from boundary_affinity import examples, train
from boundary_support import review
from completion_check import inspect_archive
from normal_parts.live_evaluate import report
from partial_inventory import PartialReview
from partial_inventory_live import expected


def predictions(net, reviewer, image, mask):
    inventory = reviewer.predict(image, mask)
    variants = review(net, image, inventory)
    return {
        "inventory": inventory,
        "trim95": variants["trim95"],
        "whole": variants["whole"],
    }


def tables(data, lines, changes):
    product, _, updates = data
    result = {key: {} for key in ("prior", "inventory", "trim95", "whole")}
    for line in lines:
        p, key, n, _, _, h, a = line.split()
        if p != product:
            continue
        base = list(map(int, (n, h, a)))
        if key in result["prior"]:
            raise ValueError("Duplicate photograph")
        result["prior"][key] = base
        row = updates.get(key, dict.fromkeys(("inventory", "trim95", "whole"), base))
        if set(row) != set(result) - {"prior"} or row["inventory"] != changes.get(
            key, base
        ):
            raise ValueError("Unexpected inventory result")
        if row["whole"] not in (row["inventory"], row["trim95"]):
            raise ValueError("Unexpected guard decision")
        for method, triple in row.items():
            if triple[0] != base[0] or bool(triple[2]) != bool(base[2]):
                raise ValueError("Alarm or annotation changed")
            if triple[1] > row["inventory"][1] or triple[2] > row["inventory"][2]:
                raise ValueError("Unexpected addition")
            result[method][key] = triple
    if not (set(updates) | set(changes)) <= set(result["prior"]):
        raise ValueError("Unpaired changes")
    return result


def measure(archive, roots, net):
    with lzma.open(archive, "rb") as stream:
        product, seed, _ = json.loads(stream.readline())
    root = next(r for r in roots if r.name == product)
    reviewer = PartialReview.fit(root, seed)
    data = inspect_archive(
        archive, roots, lambda image, mask, _: predictions(net, reviewer, image, mask)
    )
    lines = Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
    variants = tables(data, lines, expected(product, seed))
    scores = {}
    for method, records in variants.items():
        scores[method] = {
            group: [
                s[k]
                for k in (
                    "actual_pixels",
                    "correct_pixels",
                    "predicted_pixels",
                    "count",
                    "overlap",
                    "mean",
                    "healthy",
                    "healthy_alarms",
                )
            ]
            for group, s in report({product: records})["all"].items()
        }
    return product, seed, scores


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--archives", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    model = train(examples(args.roots, args.seed), args.seed)
    for archive in args.archives:
        print(
            json.dumps(
                [args.seed, *measure(archive, args.roots, model)], allow_nan=False
            ),
            flush=True,
        )
