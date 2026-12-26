"""Compare confidence and overlap criteria on the verified incoming warnings."""

import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals
from .edge_progress import comparison
from .outline_pool import crop
from .radial_profile import confidence, learn, outlines
from .warning_cache import score, verified_masks


def check(dataset, cache):
    train = load_normals(dataset / "train/good")
    models = {s: learn(train, int(s)) for s in ("42", "7", "13", "31")}
    inventory = json.loads(
        Path("normal_parts_shared_composition_results.json").read_text()
    )
    out = {}
    for s, rows in comparison(Path("."))[0].items():
        out[s] = {}
        for k, im, m, t in verified_masks(dataset, cache, s, {"images": rows}):
            if crop(m) is None or inventory[s]["screw_bag"]["images"][k][2]:
                continue
            out[s][k] = []
            for v, scale, inner, outer in outlines(im, m):
                band = outer & ~inner
                agreement = float((m & band).sum() / (m | band).sum())
                if agreement < 0.25:
                    continue
                conf = {key: confidence(net, v) for key, net in models.items()}
                out[s][k].append(
                    [
                        scale,
                        agreement,
                        conf,
                        score(band, t),
                        score(m | band, t),
                        [
                            score(
                                (
                                    m
                                    & (
                                        cv.dilate(
                                            outer.astype("uint8"),
                                            cv.getStructuringElement(
                                                cv.MORPH_ELLIPSE, (2 * d + 1,) * 2
                                            ),
                                        )
                                        > 0
                                    )
                                )
                                | band,
                                t,
                            )
                            for d in (0, 2, 4)
                        ],
                    ]
                )
    return out


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    data = check(Path(sys.argv[1]), Path(sys.argv[2]))
    with lzma.open(sys.argv[3], "xt") as f:
        json.dump(data, f, allow_nan=False)
