"""Replay empty scan decisions and compare stationary masks with and without alignment."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import load_normals, read
from .frame_offset import FrameOffset
from .registered_structure import predict
from .role_camera_check import translate
from .role_vacancy_check import GROUPS, translate_mask
from .stationary import Stationary


def active(record):
    limits = record["mass"]["learned"]
    return limits is not None and limits["limit"] is not None


def check(root, seed, baseline):
    if not baseline["usable"] or not any(
        active(baseline[k]) for k in ("original", "shifted")
    ):
        return {"usable": False}
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    model = Stationary.learn(train, validation, seed)
    if model is None:
        return {"usable": False}
    frame = FrameOffset.learn(train)
    out = {
        "usable": True,
        "normal": model.normal,
        "edited": model.edited,
        "limit": model.limit,
    }
    for condition in ("original", "shifted"):
        record = baseline[condition]
        if not active(record):
            continue
        rng = np.random.default_rng(seed)
        rng.choice([-1, 1], (len(validation), 2))
        shift = np.rint(np.array(train.shape[1:3][::-1]) * 0.1).astype(int)
        result = {"raw": {}, "aligned": {}}
        for group in GROUPS:
            paths = sorted((root / "test" / group).glob("*.png"))
            deltas = rng.choice([-1, 1], (len(paths), 2)) * shift
            for path, d in zip(paths, deltas, strict=True):
                key = group + "/" + path.stem
                item = record["images"][key]
                if item.get("learned_union", [0, 0])[1]:
                    continue
                image = read(path)
                truth = (
                    load_mask(root, group, path, image.shape[:2])
                    if group != "good"
                    else np.zeros(image.shape[:2], bool)
                )
                if condition == "shifted":
                    image = translate(image, d)
                    truth = translate_mask(truth, d)
                if int(truth.sum()) != item["foreground"]:
                    raise ValueError(f"Different annotation for {key}")
                for label, mask in (
                    ("raw", model.predict(image)),
                    ("aligned", predict(model, frame, image)),
                ):
                    if mask is not None and mask.any():
                        result[label][key] = [
                            int((mask & truth).sum()),
                            int(mask.sum()),
                            int(truth.sum()),
                        ]
        out[condition] = result
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    records = json.loads(args.archive.read_text())
    print(
        json.dumps(
            {
                r.name: {str(s): check(r, s, records[r.name][str(s)]) for s in (42, 7)}
                for r in args.roots
            },
            allow_nan=False,
        )
    )
