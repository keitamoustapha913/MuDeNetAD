"""Compare a transferred neural rule with peak local excess on the same images."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .site_pooled_patch import Envelope, altered, examples, scores, transfer
from .site_pooled_patch_local import LocalPeaks


def images(paths):
    for path in paths:
        yield read(path, 320)


def synthetic_control(paths, maps, limits, seed=123):
    """Use a fresh synthetic positive on each untouched healthy test photo."""
    rng = np.random.default_rng(seed)
    trials = []
    for image in images(paths):
        edited, mask = altered(image, rng)
        row = []
        for m, limit in zip(maps(edited), limits, strict=True):
            hit = mask.flat[m.argmax()]
            predicted = m > limit
            row.append(
                [
                    hit,
                    hit and predicted.any(),
                    200 * (predicted & mask).sum() / (predicted.sum() + mask.sum()),
                ]
            )
        trials.append(row)
    return np.mean(trials, axis=0)


def benchmark(
    roots,
    *,
    local=False,
    support=1,
    synthetic=False,
    paired=False,
    hard_pairs=False,
    palette=False,
    mask_palette=False,
    surround=False,
    relative=False,
):
    if mask_palette and not (palette or surround):
        raise ValueError("Masking requires the palette feature")
    if support < 1 or support % 2 == 0:
        raise ValueError("Support width must be positive and odd")
    roots = [root.resolve() for root in roots]
    if len(set(roots)) != len(roots) or len(roots) < 2:
        raise ValueError("Provide distinct source and target collections")
    references = {}
    sources = {seed: {} for seed in (42, 7)}
    for root in roots:
        train = sorted((root / "train/good").glob("*.png"))
        if len(train) < 50:
            raise ValueError(root)
        reference = Envelope.learn(
            images(train[:-48]), palette=palette, surround=surround, relative=relative
        )
        references[root] = reference
        for seed, source in sources.items():
            source[root] = examples(
                reference,
                images(train[-48:]),
                seed,
                paired=paired or hard_pairs,
                hard_pairs=hard_pairs,
            )
            if mask_palette:
                source[root][:, :, 16] = 0
        print("prepared", root.name, flush=True)
    for root in roots:
        ref = references[root]
        nets = [transfer(sources[s], root, s) for s in sources]

        def maps(im, ref=ref, nets=nets):
            x = ref.inputs(im)
            color = cv.blur(x[:, :, 16], (3, 3)) if ref.distances is not None else None
            if mask_palette:
                x[:, :, 16] = 0
            direct, first = scores(x, nets[0])
            if color is not None:
                direct = color
            return direct, first, scores(x, nets[1])[1]

        if local:
            held = sorted((root / "train/good").glob("*.png"))[-48:]
            reference_scores = LocalPeaks(
                [np.stack(maps(im), axis=-1) for im in images(held)]
            )
            raw = maps

            def adjusted(im, raw=raw, ref_scores=reference_scores):
                return np.moveaxis(ref_scores.score(raw(im)), -1, 0)

            maps = adjusted
        if support > 1:

            def pooled(im, scorer=maps):
                return [cv.blur(m, (support, support)) for m in scorer(im)]

            maps = pooled

        validation = sorted((root / "validation/good").glob("*.png"))
        limits = np.max(
            [[m.max() for m in maps(im)] for im in images(validation)], axis=0
        )
        print(root.name, "limits", limits, flush=True)
        if synthetic:
            paths = sorted((root / "test/good").glob("*.png"))
            print(
                "synthetic",
                root.name,
                len(paths),
                synthetic_control(paths, maps, limits).tolist(),
                flush=True,
            )
            continue
        for group in ("good", "structural_anomalies"):
            rows = []
            for path in sorted((root / "test" / group).glob("*.png")):
                im = read(path, 320)
                shape = read(path).shape[:2]
                truth = (
                    load_mask(root, group, path, shape)
                    if group != "good"
                    else np.zeros(shape, bool)
                )
                per_image = []
                for m, limit in zip(maps(im), limits):
                    peak = cv.resize(m, shape[::-1], interpolation=cv.INTER_NEAREST)
                    hit = truth.flat[peak.argmax()]
                    alarm = m.max() > limit
                    predicted = peak > limit
                    per_image.append(
                        [
                            int(alarm),
                            int(hit),
                            int(hit and alarm),
                            int(predicted.sum()),
                            int(truth.sum()),
                            int((predicted & truth).sum()),
                        ]
                    )
                rows.append(per_image)
                print("counts", root.name, group, path.stem, per_image, flush=True)
            print(
                root.name, group, len(rows), np.sum(rows, axis=0).tolist(), flush=True
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--support", type=int, default=1)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--hard-pairs", action="store_true")
    parser.add_argument("--palette", action="store_true")
    parser.add_argument("--mask-palette", action="store_true")
    parser.add_argument("--surround", action="store_true")
    parser.add_argument("--relative", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    benchmark(
        args.roots,
        local=args.local,
        support=args.support,
        synthetic=args.synthetic,
        paired=args.paired,
        hard_pairs=args.hard_pairs,
        palette=args.palette,
        surround=args.surround,
        relative=args.relative,
        mask_palette=args.mask_palette,
    )
