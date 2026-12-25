"""Compare identical local-change training with and without normal profiles."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .dense_paste import DensePaste, crops
from .dense_paste_check import images
from .outline_pairs import paste
from .response_decoder import Decoder, decode, features, relative, samples
from .role_vacancy_check import GROUPS
from .spatial_response import NormalResponse


def check(root, model, profile, heads):
    shifted = NormalResponse(
        np.roll(profile.mean, len(profile.mean) // 2, axis=0),
        np.roll(profile.scale, len(profile.scale) // 2, axis=0),
    )

    def predict(im):
        x = features(model, im)
        data = relative(profile, x)
        predictions = {
            name: decode(head.field(data), im.shape[:2]) for name, head in heads.items()
        }

        predictions["shifted"] = decode(
            heads["relative"].field(relative(shifted, x)), im.shape[:2]
        )
        return predictions

    def record(im, truth):
        return [
            int(truth.sum()),
            {
                name: [
                    peak,
                    int((mask & truth).sum()),
                    int(mask.sum()),
                    int((all_mask & truth).sum()),
                    int(all_mask.sum()),
                ]
                for name, (peak, mask, all_mask) in predict(im).items()
            },
        ]

    validation = [
        {name: pred[0] for name, pred in predict(im).items()}
        for _, im in images(root, "validation/good")
    ]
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
        model = DensePaste.fit(
            [crops(im for _, im in images(r, "train/good")) for r in roots], seed
        )
    profiles, sets = zip(
        *(samples(model, (im for _, im in images(r, "train/good"))) for r in roots),
        strict=True,
    )
    heads = {
        k: Decoder.fit(sets, seed, spatial=k == "relative")
        for k in ("plain", "relative")
    }
    return {
        r.name: check(r, model, p, heads) for r, p in zip(roots, profiles, strict=True)
    }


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
