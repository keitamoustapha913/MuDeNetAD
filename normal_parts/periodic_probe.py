"""Audit shared frequency responses in dim patches without changing predictions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from .data import read
from .periodic_response import response
from .smooth_probe import audit_proposals


def check_texture(root, box, ceiling, proposals, net):
    """Measure overlap with independently learned texture before map fusion."""
    from .mobile_texture import features

    counts = {}
    for key in proposals:
        image = read(root / "test" / (key + ".png"))
        _, mask = response(image, box, ceiling)
        raw = net.raw(features(image)[0])
        support = cv.resize(raw, image.shape[1::-1]) > 0
        counts[key] = {
            "area": int(mask.sum()),
            "supported": int((mask & support).sum()),
        }
    return counts


def probe(root, output, *, verify_texture=False):
    run = json.loads((output / "report.json").read_text())
    if run.get("inventory_method") != "mobile" or run["split"] != "all":
        raise ValueError("Expected a complete mobile inventory evaluation")
    box = run["regions"][0]
    x, y, w, h = box
    brightness = [
        cv.cvtColor(read(path), cv.COLOR_BGR2GRAY)[y : y + h : 4, x : x + w : 4].copy()
        for path in sorted((root / "train/good").glob("*.png"))
    ]
    ceiling = float(np.percentile(brightness, 98))
    result = audit_proposals(
        root, output, run, lambda path: response(read(path), box, ceiling)
    )
    if verify_texture:
        import torch

        from .attachment_check import fit

        torch.set_num_threads(2)
        _, net, _ = fit(root, run["seed"])
        result["texture"] = check_texture(root, box, ceiling, result["proposals"], net)
    return dict(ceiling=ceiling, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--verify-texture",
        action="store_true",
        help="Refit the neural texture model and audit support inside periodic proposals",
    )
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(
        json.dumps(
            probe(args.root, args.output, verify_texture=args.verify_texture),
            indent=2,
            allow_nan=False,
        )
    )
