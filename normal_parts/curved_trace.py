"""Follow a bright extension along outward arcs in the learned component frame."""

import argparse
import json
import lzma
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from .data import load_normals
from .end_profile import Profile
from .fine_surface_check import evaluate_detector


def path(view, end, level):
    gray = view.astype("f").mean(2)
    angles = np.deg2rad(np.arange(-85, 86, 1))
    radii = np.arange(2, end - 11)[:, None]
    x = np.float32(12 + np.cos(angles) * radii)
    y = np.float32(24 + np.sin(angles) * radii)
    contrast = gray - cv.blur(gray, (9, 9))
    light = cv.remap(gray, x, y, cv.INTER_LINEAR)
    detail = cv.remap(contrast, x, y, cv.INTER_LINEAR)
    energy = (
        np.clip(detail / level, 0, 1) + 0.4 * (light > level) - 0.25 * np.abs(angles)
    )
    energy[(y < 1) | (y > 46)] = -2
    cost = energy[0] - np.abs(angles)
    links = []
    ids = np.arange(len(angles))
    for j in range(1, len(radii)):
        step = round(60 / radii[j, 0])
        moves = np.arange(-step, step + 1)[:, None]
        choices = (ids + moves).clip(0, len(ids) - 1)
        scores = cost[choices] - 0.03 * abs(moves)
        best = scores.argmax(0)
        links.append(choices[best, ids])
        cost = scores[best, ids] + energy[j]
    chain = [int(cost.argmax())]
    for link in reversed(links):
        chain.append(link[chain[-1]])
    ix = (np.arange(len(radii)), chain[::-1])
    points = np.column_stack([x[ix], y[ix]])
    offset = abs(points[:, 1] - 24)
    evidence = (light[ix] > level) & (detail[ix] > level * 0.2)
    tail = np.flatnonzero(evidence)
    if evidence.mean() < 0.75:
        return 0, points[:0]
    points = points[: tail[-1] + 1]
    strength = evidence.mean() * float(np.quantile(offset[tail], 0.9))
    return strength, points


@dataclass
class Curve:
    profile: Profile
    limits: dict

    def masks(self, image):
        scores, proposals = self.profile.analyze(image)
        out = {}
        for i in (2, 3):
            if scores[i] <= self.limits["thresholds"]["all"][i]:
                continue
            mat, _, _ = proposals[i]
            view = cv.warpAffine(
                image, mat, (64, 48), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
            )
            end = self.limits["end"]
            strength, points = path(view, end, self.limits["light"])
            if not len(points):
                continue
            offset = abs(points[:, 1] - 24)
            for margin in (0.75, 1, 2):
                moved = np.flatnonzero(offset > margin)
                if not len(moved):
                    continue
                start = max(0, moved[0] - 2)
                for thickness in (2, 3):
                    mask = np.zeros(image.shape[:2], np.uint8)
                    for line in (
                        points[start:],
                        np.array([[14 + start, 24], [end, 24]]),
                    ):
                        xy = np.int32(np.rint(line @ mat[:, :2].T + mat[:, 2]))
                        cv.polylines(mask, [xy], False, 1, thickness)
                    for cutoff in (2, 3, 4):
                        if strength > cutoff:
                            out[f"{cutoff}_{margin}_{thickness}"] = mask > 0
        return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    profile = Profile.learn(
        *(load_normals(args.root / group / "good") for group in ("train", "validation"))
    )
    if profile is None:
        raise ValueError("No recurring extension")
    record = evaluate_detector(args.root, Curve(profile, profile.limits))
    with lzma.open(args.output, "xt") as stream:
        json.dump(record, stream, allow_nan=False)
