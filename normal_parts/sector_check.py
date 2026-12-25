"""Refit normal mobile components and audit arc and fallback decisions."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .area_landmarks import learn_landmarks
from .data import load_normals, read
from .landmark_inventory import LandmarkInventory
from .mobile_parts import MobileInventory
from .mobile_sector import MobileSector, corrupt, radial_views
from .paired_extent import PairedExtent
from .paired_profiles import PairedProfiles


@torch.no_grad()
def synthetic(net, data, seed):
    """Measure erased-angle recovery and a half-turn alignment control."""
    torch.manual_seed(seed)
    x = torch.from_numpy(data.reshape(-1, 128, 18)).transpose(1, 2) / 128 - 1
    corrupted, target = corrupt(x)
    prediction = net(corrupted)[:, 0] > 0
    return {
        "pairs": len(target),
        "erased": int(target.sum()),
        "predicted": int(prediction.sum()),
        "hits": int((prediction * target).sum()),
        "opposite_hits": int((prediction.roll(64, 1) * target).sum()),
    }


def fit(train, validation, seed):
    landmarks = learn_landmarks(train, seed, refine=True)
    if landmarks is None or landmarks.count != 2:
        raise ValueError("Expected paired landmarks")
    inventory = LandmarkInventory.learn(landmarks, validation)
    if inventory is None or inventory.fixed:
        raise ValueError("Expected a mobile inventory")
    mobile = MobileInventory.learn(inventory, train, validation, seed, checked=True)
    pair = PairedProfiles.learn(inventory, train, validation, seed)
    if mobile is None or pair is None:
        raise ValueError("Expected mobile parts and paired profiles")
    pair.extent = PairedExtent.learn(inventory, pair.box, train, validation, seed)
    sector = MobileSector.learn(mobile, train, validation, seed)
    if sector is None or pair.extent is None:
        raise ValueError("Unstable normal calibration")
    return mobile, pair, sector


def compare(pair, image):
    """Return whether a normal length vetoed a fallback alarm."""
    pair.accept_normal = False
    try:
        fallback = pair.predict(image)
    finally:
        pair.accept_normal = True
    return fallback is not None and pair.predict(image) is None


def check(root, prior):
    report = json.loads((prior / "report.json").read_text())
    if (
        report.get("inventory_method") != "mobile"
        or "mobile_sector" in report
        or report.get("split") != "all"
        or report["paired_profiles"].get("accept_normal")
    ):
        raise ValueError("Use the full mobile run with both corrections disabled")
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    seed = report["seed"]
    mobile, pair, sector = fit(train, validation, seed)
    data = np.stack(
        [radial_views(im, mobile.locate(im)[:-1], mobile.radius) for im in validation]
    )
    result = {
        "seed": seed,
        "synthetic": synthetic(sector.net, data, seed),
        "validation_vetoes": [
            i for i, im in enumerate(validation) if compare(pair, im)
        ],
        "vetoes": [],
        "proposals": {},
    }
    for key, row in report["per_image"].items():
        if row["events"] not in [[], ["unexplained_detail"], ["paired_appearance"]]:
            continue
        path = root / "test" / (key + ".png")
        image = read(path)
        if row["events"] == ["paired_appearance"] and compare(pair, image):
            result["vetoes"].append(key)
        points = mobile.locate(image)[:-1]
        masks = {}
        for name, rank, contrast in [
            ("network", False, False),
            ("rank", True, False),
            ("contrast", False, True),
            ("both", True, True),
        ]:
            mask = sector.predict(
                image, points, check_rank=rank, check_contrast=contrast
            )
            if mask is not None:
                masks[name] = mask
        if not masks:
            continue
        group = key.split("/")[0]
        truth = (
            load_mask(root, group, path, image.shape[:2])
            if group != "good"
            else np.zeros(image.shape[:2], bool)
        )
        result["proposals"][key] = {
            name: {
                "predicted": int(mask.sum()),
                "hits": int((truth & mask).sum()),
                "foreground": int(truth.sum()),
            }
            for name, mask in masks.items()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.prior), indent=2, allow_nan=False))
