"""Probe the extent check with healthy photos and local resizing controls."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from .bridge import ends
from .data import load_normals
from .site_border_link import BorderLink
from .site_expansion import Expansion


def resize_support(im, bridge, box, side, delta):
    x, y, w, h = box
    edge = x if side else x + w
    left = max(0, edge if side else edge - bridge.depth)
    right = min(im.shape[1], edge + bridge.depth if side else edge)
    top = max(0, y - round(bridge.pitch))
    bottom = min(im.shape[0], y + h + round(bridge.pitch))
    center = y + h / 2
    yy, xx = np.mgrid[top:bottom, left:right].astype("f")
    source = center + (yy - center) * h / (h + delta)
    changed = im.copy()
    changed[top:bottom, left:right] = cv.remap(
        im, xx, source, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT
    )
    return changed


def probe(bridge, check, validation):
    counts = {}
    for image in validation:
        im = bridge.orient(image)
        boxes = ends(im, bridge.cut, bridge.response)
        if len(boxes) != 2:
            continue
        for side, box in enumerate(boxes):
            for label, delta in (
                ("original", 0),
                ("small", round(bridge.width / 5)),
                ("large", round(bridge.pitch / 3)),
                ("contract", -round(bridge.pitch / 3)),
            ):
                if not delta and side:
                    continue
                warped = resize_support(im, bridge, box, side, delta) if delta else im
                raw = warped.swapaxes(0, 1) if bridge.axis else warped
                mask = check.predict(bridge, raw, np.zeros(raw.shape[:2], bool))
                oriented = mask.T if bridge.axis else mask
                x, y, w, h = box
                hit = oriented[y : y + h, x : x + w].any() if delta else oriented.any()
                result = counts.setdefault(label, [0, 0])
                result[0] += int(hit)
                result[1] += 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    tr = load_normals(root / "train/good")
    va = load_normals(root / "validation/good")
    for seed in (42, 7):
        model = BorderLink.learn(tr, va, seed)
        if model is None:
            raise ValueError("No paired supports found")
        check = Expansion.learn(model.bridge, tr)
        if check is None:
            raise ValueError("No paired training measurements")
        print(seed, check.limit, probe(model.bridge, check, va), flush=True)
