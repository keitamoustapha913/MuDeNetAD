"""Find faint repeating patterns in locations where normal contents move."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .data import load_normals
from .fine_surface_check import evaluate_detector
from .mobile_wave import evidence
from .mobile_wave import train as train_wave


def moving(train):
    sample = np.stack(
        [
            cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            for im in train[:: max(1, len(train) // 80)]
        ]
    )
    std = sample.std(0).astype("f")
    motion = np.uint8(cv.blur(std, (15, 15)))
    _, binary = cv.threshold(motion, 0, 1, cv.THRESH_OTSU)
    n, labels, stats, _ = cv.connectedComponentsWithStats(binary)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, 4]))
    box = tuple(int(x) for x in stats[i, :4])
    if min(box[2:]) < 96:
        return None
    area = labels == i
    return box, area, float(np.median(sample[:, area]))


class DimRepetition:
    def __init__(self, net, area, light):
        self.net = net
        self.area = area
        self.limits = {"brightness": light}

    @classmethod
    def learn(cls, train, val, seed):
        support = moving(train)
        if support is None:
            return None
        box, area, light = support
        with torch.random.fork_rng(devices=[]):
            net = train_wave(train, box, seed)
        model = cls(net, area, light)
        model.limits["box"] = box
        for tag, group in (("train", train), ("val", val)):
            maxima = np.zeros(3)
            for image in group:
                for _, scores in model.parts(image):
                    maxima = np.maximum(maxima, scores)
            model.limits[tag] = maxima.tolist()
        return model

    @torch.no_grad()
    def logits(self, image):
        return self.net(torch.from_numpy(evidence(image)[None]))[0].numpy()

    def parts(self, image):
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        logits = self.logits(image)
        values = cv.resize(logits, gray.shape[::-1])
        _, lab, stats, _ = cv.connectedComponentsWithStats(
            np.uint8((values > -1) & self.area)
        )
        for i in np.flatnonzero(stats[1:, 4] >= 16) + 1:
            x, y, w, h, _ = stats[i]
            window = np.s_[y : y + h, x : x + w]
            part = lab[window] == i
            if np.median(gray[window][part]) >= self.limits["brightness"]:
                continue
            confidence = np.maximum(values[window][part], 0)
            if not confidence.any():
                continue
            scores = [
                float(confidence.max()),
                float(confidence.sum()),
                float(confidence.mean()),
            ]
            yield (window, part), scores

    def masks(self, image):
        out = {}
        for (window, part), scores in self.parts(image):
            for split in ("train", "val"):
                for name, s, t in zip(
                    ("peak", "mass", "mean"), scores, self.limits[split], strict=True
                ):
                    if s > t:
                        mask = out.setdefault(
                            f"{split}_{name}", np.zeros_like(self.area)
                        )
                        mask[window] |= part
        return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    root = Path(sys.argv[2])
    model = DimRepetition.learn(
        *(load_normals(root / group / "good") for group in ("train", "validation")),
        seed,
    )
    if model is None:
        raise ValueError("No large moving region")
    report = evaluate_detector(root, model)
    with lzma.open(Path(sys.argv[3]) / f"{seed}.json.xz", "xt") as stream:
        json.dump(report, stream, allow_nan=False)
