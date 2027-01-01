"""Measure simulated completion separately from verified inspector masks."""

import argparse
import json
import lzma
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from completion_net import examples, proposals, simulate, train
from localization_metrics import load_mask
from normal_parts.data import read
from normal_parts.warning_cache import score, unpack


def synthetic(net, root):
    rng = np.random.default_rng(180)
    results = {}
    for im in examples([root], "validation", 180, 20):
        im, prior, target = simulate(im, rng)
        outputs = {"prior": prior, **proposals(net, im, prior)}
        group = "complete" if np.array_equal(prior, target) else "partial"
        for k, m in outputs.items():
            n, h, a = score(m, target)
            results.setdefault(group, {}).setdefault(k, []).append(200 * h / (n + a))
    return {
        g: [len(d["prior"]), {k: round(float(np.mean(v)), 3) for k, v in d.items()}]
        for g, d in results.items()
    }


def evaluate(net, archive, roots, *, reference_loader=None, paired_net=None):
    def review(im, prior, refs):
        masks = proposals(net, im, prior, references=refs)
        if paired_net is not None:
            masks["paired"] = proposals(paired_net, im, prior)["half"]
        if any((prior & ~m).any() for m in masks.values()):
            raise ValueError("Warning shrank")
        return masks

    return inspect_archive(archive, roots, review, reference_loader)


def inspect_archive(archive, roots, review, reference_loader=None):
    with lzma.open(archive, "rb") as f:
        product, seed, keys = json.loads(f.readline())
        root = next(r for r in roots if r.name == product)
        ref = {
            k: list(map(int, (n, h, a)))
            for p, k, n, _, _, h, a in map(
                str.split, Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
            )
            if p == product
        }
        if len(keys) != len(ref) or set(keys) != set(ref):
            raise ValueError("Unexpected photograph list")
        refs = reference_loader(root) if reference_loader else ()
        rows = {}
        for key in keys:
            path = root / "test" / (key + ".png")
            im = read(path)
            prior = unpack(f.read((im.shape[0] * im.shape[1] + 7) // 8), im.shape[:2])
            masks = review(im, prior, refs)
            truth = (
                load_mask(root, path.parent.name, path, prior.shape)
                if path.parent.name != "good"
                else np.zeros_like(prior)
            )
            if score(prior, truth) != ref[key]:
                raise ValueError("Prior mismatch " + key)
            if any(not np.array_equal(m, prior) for m in masks.values()):
                rows[key] = {k: score(m, truth) for k, m in masks.items()}
        if f.read(1):
            raise ValueError("Trailing masks")
    return [product, seed, rows]


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument("--healthy-pairs", action="store_true")
    parser.add_argument("--archives", nargs="+", type=Path)
    args = parser.parse_args()
    patches = examples(args.roots, "train", args.seed, 64)
    net = train(patches, args.seed, healthy_pairs=args.healthy_pairs)
    if args.archives:
        for path in args.archives:
            print(
                json.dumps(evaluate(net, path, args.roots), allow_nan=False), flush=True
            )
    else:
        for root in args.roots:
            print(
                json.dumps(
                    [args.seed, root.name, synthetic(net, root)], allow_nan=False
                ),
                flush=True,
            )
