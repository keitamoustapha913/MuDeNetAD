"""Test pair discrimination on synthetic images and replay benchmark warnings."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals, read
from .extent_mass_results import read as archive
from .site_bruise_check import recount
from .site_pit import Pits, landmarks
from .site_valley import attach, examples, fit, logits, patches, ridge, trace


def disks(cubes, seed):
    """Render separate disks and joined capsules before smoothing and sampling."""
    rng = np.random.default_rng(seed)
    rows = []
    for im in cubes:
        g = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")
        for _ in range(3):
            a = rng.integers(24, 72, 2)
            angle = rng.uniform(0, 2 * np.pi)
            direction = np.array([np.sin(angle), np.cos(angle)])
            r = int(rng.integers(2, 9))
            distance = int(rng.integers(2 * r + 3, 2 * r + 25))
            b = np.rint(a + distance * direction).astype(int)
            if np.any((b < 10) | (b > 85)):
                b = np.rint(a - distance * direction).astype(int)
            if np.any((b < 10) | (b > 85)):
                continue
            mask = np.zeros_like(g)
            for p in (a, b):
                cv.circle(mask, tuple(p), r, 1, -1)
            attenuation = rng.uniform(0.35, 0.9)
            noise = rng.normal(0, 2, g.shape).astype("f")
            for label in (True, False):
                if not label:
                    cv.line(mask, tuple(a), tuple(b), 1, 2 * r)
                image = cv.GaussianBlur(
                    g * (1 - attenuation * mask) + noise, (9, 9), 1.6
                )
                rows.append((trace(image, a, b), np.linalg.norm(a - b), label))
    x, d, y = zip(*rows)
    return np.stack(x), np.array(d), np.array(y)


def calibrate(scores, y):
    return min(
        np.percentile(scores, np.arange(101)), key=lambda t: np.mean((scores > t) != y)
    )


def evaluate(net, cut, data):
    x, d, y = data
    return [
        int(np.sum(p == y)) for p in (d > 16, ridge(x) > cut, logits(net, x) > 0)
    ] + [len(y)]


def train_pool(roots):
    rng = np.random.default_rng(42)
    return np.concatenate(
        [patches(load_normals(r / "train/good"), rng, 1) for r in roots]
    )


def benchmark(cubes, dev):
    nets = {}
    for seed in (42, 7, 13, 31):
        x, _, y = examples(cubes, seed)
        net = fit(x, y, seed)
        cut = calibrate(ridge(x), y)
        stats = {k: evaluate(net, cut, v) for k, v in dev.items()}
        print(seed, len(x), stats, np.sum(list(stats.values()), axis=0), flush=True)
        nets[seed] = net
    return nets


def verify(root, train, val, model, nets, reference):
    for seed in (42, 7):
        inspector = Pits.train_on(model, train, val, seed)
        for start in (seed, 13 if seed == 42 else 31):
            review = attach(inspector, train, val, nets[start])
            rows = {tag: {} for tag in reference[str(seed)]}
            for p in sorted(root.glob("test/*/*.png")):
                for tag, mask in review.options(read(p)).items():
                    if mask.any():
                        rows[tag].update(recount([p], root, [mask]))
            if rows != reference[str(seed)]:
                raise ValueError(f"Different counts for {root.name}, {seed}, {start}")
            print(seed, start, review.limit, "verified", flush=True)


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    args = sys.argv[1:]
    full = "--verify" in args
    rotate = "--rotate" in args
    roots = [Path(v) for v in args if v not in ("--rotate", "--verify")]
    if len(roots) != 5 or len({p.name for p in roots}) != 5:
        raise ValueError(
            "Provide the held-out directory followed by four different training directories"
        )
    pool = train_pool(roots[1:])
    dev = {
        r.name: disks(
            patches(load_normals(r / "validation/good"), np.random.default_rng(7)), 707
        )
        for r in roots
    }
    nets = benchmark(pool, dev)
    if rotate:
        # Keep a single patch per photo in memory. Each fit sees four collections.
        sources = {
            r.name: patches(
                load_normals(r / "train/good"), np.random.default_rng(42), 1
            )
            for r in roots
        }
        for name in sources:
            held_out = np.concatenate([a for k, a in sources.items() if k != name])
            benchmark(held_out, {name: dev[name]})
    if full:
        data = archive("site_pit_review")
        if data.keys() != dev.keys():
            raise ValueError("Different products")
        for r in roots:
            train, val = [load_normals(r / g / "good") for g in ("train", "validation")]
            model = landmarks(train, val)
            if (model is None) != (data[r.name] is None):
                raise ValueError("Different landmark discovery")
            if model is not None:
                verify(r, train, val, model, nets, data[r.name])
            print(r.name, "checked", flush=True)
