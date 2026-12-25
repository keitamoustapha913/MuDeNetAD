"""Compare learned and raw features with identical normal reference examples."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from .data import load_normals, read
from .mobile_excess import MobileExcess
from .mobile_parts import radial
from .shared_inventory import SharedInventory


class RawExcess(MobileExcess):
    def encode(self, codes):
        return (codes - self.types.mean) / self.types.scale


def check(root, report):
    train = load_normals(root / "train/good")
    validation = load_normals(root / "validation/good")
    inventory = SharedInventory(train, report["seed"])
    inventory.calibrate(validation)
    mobile = inventory.mobile
    output = {}
    for cls in (MobileExcess, RawExcess):
        model = cls.learn(mobile, train, validation)
        cases = {}
        for key, row in report["per_image"].items():
            if row["events"] != ["extra"]:
                continue
            image = read(root / "test" / (key + ".png"))
            original, event = mobile.predict(image)
            if event != "extra" or int(original.sum()) != row["predicted"]:
                raise ValueError(
                    f"Supply a matching baseline report, mismatch at {key}"
                )
            codes = radial(image, mobile.locate(image), mobile.radius)
            cases[key] = {
                "maximum": float(model.distance(codes).max()),
                "isolated": model.select(codes)[2],
            }
        output[cls.__name__] = {"limit": model.limit, "cases": cases}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    print(
        json.dumps(
            check(args.root, json.loads(args.baseline.read_text())),
            indent=2,
            allow_nan=False,
        )
    )
