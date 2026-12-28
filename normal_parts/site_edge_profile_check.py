"""Compare pooled and held-out edge recognition on identical synthetic strips."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from . import site_edge_profile as edge
from . import site_strand, site_thread
from .data import load_normals, read
from .five_product_audit import COUNTS


def evaluate(roots, seeds=(42, 7)):
    if len(roots) != len(COUNTS) or {r.name for r in roots} != COUNTS.keys():
        raise ValueError("Supply the five collections once each")
    rng = np.random.default_rng(42)
    strip_rng = np.random.default_rng(42)
    data = {}
    strips = []
    for root in roots:
        train = load_normals(root / "train/good")
        data[root] = edge.training(train, rng)
        strips.append(site_strand.samples(train, strip_rng))
        del train
    pooled = {s: edge.fit_profile(list(data.values()), s) for s in seeds}
    bank = torch.cat(strips)
    del strips
    nets = {s: site_strand.fit(bank, s) for s in seeds}
    del bank
    rng = np.random.default_rng(23)
    results = {}
    for root in roots:
        val = [
            edge.profiles(im, site_thread.segments(im))
            for im in load_normals(root / "validation/good")
        ]
        healthy = np.concatenate([data[root][0], *val])
        models = {(s, "pooled"): pooled[s] for s in seeds}
        for s in seeds:
            models[s, "excluded"] = edge.fit_profile(
                [v for k, v in data.items() if k != root], s
            )
            models[s, "healthy_only"] = edge.fit_profile(
                [(a, b if k != root else b[:0]) for k, (a, b) in data.items()], s
            )
        limits = {k: edge.calibrate(net, healthy) for k, net in models.items()}
        del healthy
        rows = {k: [] for k in models}
        for path in sorted((root / "test/good").glob("*.png")):
            image = read(path)
            clean = edge.profiles(image, site_thread.segments(image))
            alt, ends, width = site_thread.insert(image, rng)
            lines = site_thread.segments(alt)
            samples = edge.profiles(alt, lines)
            match = site_thread.matching(lines, ends, width)
            for k, net in models.items():
                scores = edge.response_profile(net, samples)
                alarm = edge.response_profile(net, clean).max(initial=0) > limits[k]
                aligned = scores.max(initial=0) > limits[k] and match[scores.argmax()]
                # Only the classifier is held out. Report pixel Dice for pooled training.
                row = [int(alarm), int(aligned)]
                if k[1] == "pooled":
                    mask = edge.outline(alt, lines, scores, limits[k], nets[k[0]])
                    row.extend([int(mask.any()), edge.measure(alt, ends, width, mask)])
                rows[k].append(row)
        if len(rows[next(iter(rows))]) != COUNTS[root.name][0]:
            raise ValueError(f"Incomplete healthy test collection at {root}")
        results[root.name] = {k: np.asarray(v) for k, v in rows.items()}
    return results


def report(results):
    for name in [*results, "all"]:
        for k in next(iter(results.values())):
            rows = np.concatenate(
                [v[k] for n, v in results.items() if name == "all" or n == name]
            )
            print(
                name,
                *k,
                len(rows),
                "healthy alarms",
                int(rows[:, 0].sum()),
                "aligned",
                int(rows[:, 1].sum()),
                end="",
            )
            if k[1] == "pooled":
                print(
                    " overlap",
                    np.count_nonzero(rows[:, 3]),
                    "mean Dice",
                    round(rows[:, 3].mean(), 2),
                    end="",
                )
            print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=5, type=Path)
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    report(evaluate(parser.parse_args().roots))
