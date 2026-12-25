"""Fit one proposal ranker across products, then evaluate held-out photographs."""

import argparse
import json
from itertools import islice
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .dense_paste import DensePaste, crops
from .dense_paste_check import images
from .outline_pairs import paste
from .response_candidates import Ranker, proposals
from .role_vacancy_check import GROUPS
from .spatial_response import NormalResponse, extract


def training(root, model, examples):
    train = images(root, "train/good")
    profile = NormalResponse.fit(
        np.stack([extract(model, im)[1] for _, im in islice(train, 64)])
    )
    rng = np.random.default_rng(97)
    for _, im in islice(train, 128):
        for features, _ in proposals(model, profile, im):
            examples.append((features, 0.0))
        pair = paste(im, rng)
        if pair is None:
            continue
        edited, truth = pair
        area = truth.sum()
        for features, mask in proposals(model, profile, edited):
            examples.append(
                (features, float(2 * (mask & truth).sum() / (area + mask.sum())))
            )
    return profile


def check(root, model, profile, ranker):
    def predict(im):
        return ranker.candidates(model, profile, im)

    def record(im, truth):
        return [
            int(truth.sum()),
            [
                [int((mask & truth).sum()), int(mask.sum()), f[0], score]
                for f, mask, score in predict(im)
            ],
        ]

    validation = []
    for _, im in images(root, "validation/good"):
        items = predict(im)
        validation.append([items[0][0][0], max(s for _, _, s in items)])
    real, stress = {}, {}
    rng = np.random.default_rng(167)
    for group in GROUPS:
        for path, im in images(root, "test/" + group):
            if group == "good":
                truth = np.zeros(im.shape[:2], bool)
                example = paste(im, rng)
                if example is not None:
                    stress[path.stem] = record(*example)
            else:
                truth = load_mask(root, group, path, im.shape[:2])
            real[group + "/" + path.stem] = record(im, truth)
    return {"validation": validation, "images": real, "stress": stress}


def run(roots, seed, checkpoint=None):
    if checkpoint:
        model = DensePaste().to(memory_format=torch.channels_last)
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
        model.eval()
    else:
        sets = [crops(im for _, im in images(r, "train/good")) for r in roots]
        model = DensePaste.fit(sets, seed)
    examples = []
    profiles = {r: training(r, model, examples) for r in roots}
    ranker = Ranker.fit(examples, seed)
    return {r.name: check(r, model, profiles[r], ranker) for r in roots}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            run(args.roots, args.seed, args.checkpoint),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
