"""Measure single-deficit masks on original and translated real test images."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .role_camera_check import translate
from .role_vacancy import RoleVacancy
from .vacancy import Vacancy

GROUPS = ("good", "logical_anomalies", "structural_anomalies")


def translate_mask(mask, delta):
    dx, dy = delta
    return (
        cv.warpAffine(
            np.uint8(mask),
            np.float32([[1, 0, dx], [0, 1, dy]]),
            mask.shape[::-1],
            flags=cv.INTER_NEAREST,
        )
        > 0
    )


def detect(train, root, seed, *, fraction=0.1, draw=None, groups=GROUPS):
    detector = learn_landmarks(train, seed, refine=True)
    rng = np.random.default_rng(seed if draw is None else draw)

    def locate(im):
        return np.column_stack(detector.locate(im))

    out = {
        "radius": getattr(detector, "radius", 3),
        "train": np.stack([locate(im) for im in train]),
    }
    for key in ("val", *groups):
        images = load_normals(
            root / ("validation/good" if key == "val" else "test/" + key)
        )
        delta = rng.choice([-1, 1], (len(images), 2)) * np.rint(
            np.array(images.shape[1:3][::-1]) * fraction
        ).astype(int)
        out[key] = np.stack([locate(im) for im in images])
        out[key + "_shift"] = np.stack(
            [locate(translate(im, d)) for im, d in zip(images, delta, strict=True)]
        )
        out[key + "_delta"] = delta
    return out


def evaluate(root, model, rows, shift):
    result = {
        "method": model.selected,
        "prior": model.policy.baseline["selected"],
        "limits": model.limits,
        "groups": {},
    }
    for group in GROUPS:
        paths = sorted((root / "test" / group).glob("*.png"))
        observations = rows[group + "_shift"] if shift else rows[group]
        records = {}
        for path, row, delta in zip(
            paths, observations, rows[group + "_delta"], strict=True
        ):
            if not model.candidate(row):
                continue
            image = read(path)
            truth = (
                np.zeros(image.shape[:2], bool)
                if group == "good"
                else load_mask(root, group, path, image.shape[:2])
            )
            if shift:
                image = translate(image, delta)
                truth = translate_mask(truth, delta)
            item = {"foreground": int(truth.sum())}
            for name, (center, mask, score) in model.proposals(image, row).items():
                projected = model.vacancy.project(truth.shape, center, mask)
                item[name] = [
                    int((projected & truth).sum()),
                    int(projected.sum()),
                    score,
                ]
            records[path.stem] = item
        result["groups"][group] = {"images": len(paths), "candidates": records}
    return result


def check(root, seed, rows=None):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    if rows is None:
        rows = detect(train, root, seed)
    radius = float(rows["radius"])
    vacancy = Vacancy.learn(train, validation, rows["train"], rows["val"], radius, seed)
    if vacancy is None:
        return {"usable": False}
    model = RoleVacancy.learn(
        vacancy, train, rows["train"], validation, rows["val"], radius, seed
    )
    moved = [
        translate(im, d) for im, d in zip(validation, rows["val_delta"], strict=True)
    ]
    adapted = RoleVacancy.calibrate(
        vacancy,
        model.policy.visual,
        model.policy.coordinates,
        rows["train"][:, :-1, :2],
        moved,
        rows["val_shift"],
        model.radius,
        model.frame,
    )
    return {
        "usable": True,
        "original": evaluate(root, model, rows, False),
        "shifted": evaluate(root, adapted, rows, True),
    }


def metrics(rows):
    if not rows:
        return {"images": 0}
    h, p, t = map(sum, zip(*rows, strict=True))
    dice = [2 * a / (b + c) for a, b, c in rows if c]
    return {
        "images": len(rows),
        "predicted": p,
        "hits": h,
        "foreground": t,
        "alarms": sum(int(b > 0) for _, b, _ in rows),
        "dice": 2 * h / (p + t) if p + t else None,
        "mean": float(np.mean(dice)) if dice else None,
    }


def summarize(records, condition, group, method, gate):
    rows = []
    for entry in records:
        if not entry["usable"]:
            continue
        report = entry[condition]
        label = report["method"] if method == "selected" else method
        for item in report["groups"][group]["candidates"].values():
            h, p, score = item[label]
            if gate and score >= report["limits"][label]:
                h, p = 0, 0
            rows.append((h, p, item["foreground"]))
    return metrics(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    print(
        json.dumps(
            {r.name: {str(s): check(r, s) for s in (42, 7)} for r in args.roots},
            allow_nan=False,
        )
    )
