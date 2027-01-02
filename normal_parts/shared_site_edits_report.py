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
from .shared_site_detail import brightness, features
from .shared_site_edits import challenge, crops, infer, localize, regions, train_net
from .shared_texture_consistency_report import add


def vacancy_audit(net, bank, limit):
    """Pair completely blank inputs with the same vacancies on real backgrounds."""
    blank = np.zeros_like(bank)
    local = bank.copy()
    local[:, 1:] *= bank[:, :1] == 0
    local[:, 0] = 0

    def alarms(x):
        scores, _ = infer(net, x)
        return (scores.argmax(1) == 0) & (scores[:, 0] > max(0, limit[0]))

    # All blank inputs are identical.
    plain = bool(alarms(blank[:1])[0])
    detected = alarms(local)
    return len(bank), int(plain) * len(bank), int(detected.sum())


def evaluate(
    root, soft, dedicated, detail=None, preserve="none", audit=False, collect=None
):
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
        if detail:
            light = np.stack(
                [
                    brightness(read(p), boxes)
                    for p in sorted(root.glob("train/good/*.png"))[:96]
                ]
            )
            background = np.median(light, axis=0)
            train_bank = np.concatenate(
                [
                    features(x > cut, boxes, v - background, detail)
                    for x, v in zip(train, light, strict=True)
                ]
            )
            valid_bank = np.concatenate(
                [
                    features(
                        x > cut, boxes, brightness(read(p), boxes) - background, detail
                    )
                    for x, p in zip(
                        valid, sorted(root.glob("validation/good/*.png")), strict=True
                    )
                ]
            )
        else:
            train_bank = np.concatenate([crops(x > cut, boxes) for x in train])
            valid_bank = np.concatenate([crops(x > cut, boxes) for x in valid])
        net = train_net(
            train_bank, seed, soft=soft, dedicated=dedicated, preserve=preserve
        )
        limit = infer(net, valid_bank)[0].max(0)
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
        if audit:
            print(
                root.name,
                seed,
                "vacancies",
                *vacancy_audit(net, valid_bank, limit),
                flush=True,
            )
        if preserve != "none" or audit:
            n_test, hits, dice = challenge(net, valid_bank, limit, seed, False, "all")
            print(root.name, seed, "local_cut", n_test, hits, f"{dice:.3f}", flush=True)
        rows = {}
        for path in sorted(root.glob("test/*/*.png")):
            im = read(path)
            shape = im.shape[:2]
            x = chroma(im)
            material = x > cut
            site_input = (
                features(material, boxes, brightness(im, boxes) - background, detail)
                if detail
                else crops(material, boxes)
            )
            whole, damage = localize(material, boxes, *infer(net, site_input), limit)
            fixed = base.predict(x)
            masks = {
                "fixed": fixed,
                "whole": whole,
                "partial": damage,
                "joint": whole | damage,
                "fallback": fixed if fixed.any() else damage,
            }
            if collect is not None:
                collect(seed, path, resize(masks["joint"], shape))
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
    parser.add_argument("--detail", choices=("control", "mean", "fine", "foreground"))
    parser.add_argument(
        "--preserve", choices=("none", "vacancy", "cut", "both", "all"), default="none"
    )
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    if (args.preserve != "none" or args.audit) and args.detail != "fine":
        parser.error("Use --detail fine for background comparisons")
    for folder in args.roots:
        evaluate(
            folder,
            args.edge == "soft",
            args.edge == "dedicated",
            args.detail,
            args.preserve,
            args.audit,
        )
