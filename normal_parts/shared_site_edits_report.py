"""Evaluate neural site edits after qualification on healthy photographs."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .shared_field_regions import resize
from .shared_mobile_sites import Sites, chroma, discover, learn
from .shared_pigment_report import recount
from .shared_site_edits import challenge, crops, infer, localize, regions, train_net
from .shared_texture_consistency_report import add


def evaluate(root, soft, dedicated):
    train = [chroma(read(p)) for p in sorted(root.glob("train/good/*.png"))[:96]]
    valid = [chroma(read(p)) for p in sorted(root.glob("validation/good/*.png"))]
    if not train or not valid:
        raise ValueError("Missing healthy photos")
    cut, n, a, b, active = discover(train, valid)
    eligible = active and a == len(train) and b == len(valid)
    print(root.name, n, a, b, int(eligible), flush=True)
    if not eligible:
        return
    for seed in (42, 7):
        ids = learn(train, cut, n, seed)["neural"]
        base = Sites(train, valid, ids, cut)
        if not base.active:
            raise ValueError("Unstable assignment")
        boxes = regions(ids)
        net = train_net(
            np.concatenate([crops(x > cut, boxes) for x in train]),
            seed,
            soft=soft,
            dedicated=dedicated,
        )
        limit = infer(net, np.concatenate([crops(x > cut, boxes) for x in valid]))[
            0
        ].max(0)
        valid_bank = np.concatenate([crops(x > cut, boxes) for x in valid])
        for smooth in (False, True):
            n_test, hits, dice = challenge(net, valid_bank, limit, seed, smooth)
            print(
                root.name,
                seed,
                "synthetic",
                int(smooth),
                n_test,
                hits,
                f"{dice:.3f}",
                flush=True,
            )
        rows = {}
        for path in sorted(root.glob("test/*/*.png")):
            im = read(path)
            shape = im.shape[:2]
            x = chroma(im)
            material = x > cut
            whole, damage = localize(
                material, boxes, *infer(net, crops(material, boxes)), limit
            )
            fixed = base.predict(x)
            masks = {
                "fixed": fixed,
                "whole": whole,
                "partial": damage,
                "joint": whole | damage,
                "fallback": fixed if fixed.any() else damage,
            }
            label = path.parent.name
            truth = (
                load_mask(root, label, path, shape)
                if label != "good"
                else np.zeros(shape, bool)
            )
            add(rows, label, truth, {k: resize(v, shape) for k, v in masks.items()})
        for method, group in rows.items():
            means = [
                np.mean(
                    [200 * h / (a + p) for label, a, h, p in group if label == target]
                )
                for target in ("logical_anomalies", "structural_anomalies")
            ]
            print(
                root.name,
                seed,
                method,
                recount(group),
                *(f"{m:.3f}" for m in means),
                flush=True,
            )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edge", choices=("hard", "soft", "dedicated"))
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    for folder in args.roots:
        evaluate(folder, args.edge == "soft", args.edge == "dedicated")
