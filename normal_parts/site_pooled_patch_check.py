"""Compare a transferred neural rule with peak local excess on the same images."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .site_pooled_patch import Envelope, examples, scores, transfer


def images(paths):
    for path in paths:
        yield read(path, 320)


def benchmark(roots):
    roots = [root.resolve() for root in roots]
    if len(set(roots)) != len(roots) or len(roots) < 2:
        raise ValueError("Provide distinct source and target collections")
    references = {}
    sources = {seed: {} for seed in (42, 7)}
    for root in roots:
        train = sorted((root / "train/good").glob("*.png"))
        if len(train) < 50:
            raise ValueError(root)
        reference = Envelope.learn(images(train[:-48]))
        references[root] = reference
        for seed, source in sources.items():
            source[root] = examples(reference, images(train[-48:]), seed)
        print("prepared", root.name, flush=True)
    for root in roots:
        ref = references[root]
        nets = [transfer(sources[s], root, s) for s in sources]

        def maps(im, ref=ref, nets=nets):
            x = ref.inputs(im)
            direct, first = scores(x, nets[0])
            return direct, first, scores(x, nets[1])[1]

        validation = sorted((root / "validation/good").glob("*.png"))
        limits = np.max(
            [[m.max() for m in maps(im)] for im in images(validation)], axis=0
        )
        print(root.name, "limits", limits, flush=True)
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
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    benchmark(args.roots)
