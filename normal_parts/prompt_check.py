"""Measure prompted segmentation against the exact earlier mobile masks."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .discontinuity import SurfaceNet
from .patch_balance_results import read as archive
from .warning_cache import paths, unpack


def segment(net, image, mask):
    area = int(mask.sum())
    if not area or area > mask.size * 0.05:
        return None
    y, x = np.where(mask)
    side = round(np.sqrt(area) * 4)
    if max(np.ptp(x), np.ptp(y)) >= side:
        return None
    scale = 80 / side
    matrix = np.float32(
        [[scale, 0, 39.5 - scale * x.mean()], [0, scale, 39.5 - scale * y.mean()]]
    )
    tile = cv.warpAffine(
        np.dstack((image, np.uint8(mask) * 255)),
        matrix,
        (80, 80),
        borderMode=cv.BORDER_REFLECT,
    )
    views = np.stack([np.rot90(tile, i) for i in range(4)])
    with torch.no_grad():
        raw = net(torch.from_numpy(views)).sigmoid().numpy()
    mean = np.mean([np.rot90(r, -i) for i, r in enumerate(raw)], axis=0)
    full = cv.warpAffine(
        cv.resize(mean, (80, 80)),
        matrix,
        image.shape[1::-1],
        flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
    )
    return full


def score(mask, truth):
    return [int(truth.sum()), int((mask & truth).sum()), int(mask.sum())]


def evaluate(root, folder):
    base = archive(Path("normal_parts_abundance_live.json.xz"))
    models = {}
    for s in ("42", "7", "13", "31"):
        net = SurfaceNet(4)
        net.load_state_dict(torch.load(folder / f"{s}.pt", weights_only=True))
        models[s] = net.eval()
    out = {}
    for seed, record in base.items():
        rows = out[seed] = {}
        with lzma.open(folder / f"{seed}.bin.xz", "rb") as stream:
            for path in paths(root):
                key = path.parent.name + "/" + path.stem
                im = read(path)
                mask = unpack(
                    stream.read((im.shape[0] * im.shape[1] + 7) // 8), im.shape[:2]
                )
                truth = (
                    load_mask(root, path.parent.name, path, mask.shape)
                    if path.parent.name != "good"
                    else np.zeros_like(mask)
                )
                if score(mask, truth) != record["images"][key]:
                    raise ValueError(f"Different integrated counts on {seed}/{key}")
                rows[key] = {}
                for s, net in models.items():
                    p = segment(net, im, mask)
                    if p is None:
                        continue
                    rows[key][s] = {}
                    for cutoff in (0.25, 0.5, 0.75):
                        result = p > cutoff
                        rows[key][s][str(cutoff)] = [
                            *score(result, truth)[1:],
                            int((result & mask).sum()),
                        ]
            if stream.read(1):
                raise ValueError("Unexpected trailing predictions")
        if rows.keys() != record["images"].keys():
            raise ValueError("Incomplete test set")
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    report = evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
    with lzma.open(sys.argv[3], "xt") as stream:
        json.dump(report, stream, allow_nan=False)
