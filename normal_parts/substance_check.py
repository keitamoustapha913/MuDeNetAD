import json
import lzma
import sys
from pathlib import Path

import cv2 as cv
import torch

from .anchor_progress import compare
from .data import load_normals
from .dim_repetition import moving
from .dual_inventory import DualInventory
from .patch_balance import BalancedPatches
from .patch_mass import fill_empty, regional_limit
from .patch_mass_results import read, replay
from .substance import Substance
from .warning_cache import score, verified_masks


def run(root, cache, seed, *, turn=False):
    train, val = (load_normals(root / g / "good") for g in ("train", "validation"))
    inventory = DualInventory.learn(train, val, seed, check_surplus=True)
    area = moving(train)[1]
    if turn:
        from .turn_support import TurnSupport, pair_limit

        model = TurnSupport.learn(inventory, train, val, area)
    else:
        model = Substance.learn(inventory, train, val, area, seed)
    print(seed, model.limits, flush=True)
    old = compare(Path("."))[0][str(seed)]
    patches = BalancedPatches.learn(train, val, seed)
    limit = regional_limit(patches, val)
    expected = replay(
        old["images"], read(Path("normal_parts_patch_mass.json.xz"))[str(seed)]
    )["mass"]
    rows = {}
    for key, im, mask, truth in verified_masks(root, cache, seed, old):
        prior = fill_empty(mask, patches, limit, im)
        if score(prior, truth) != expected[key]:
            raise ValueError("Earlier prediction changed")
        rows[key] = {
            name: [mass, score(m, truth), score(prior & m, truth)]
            for name, (mass, m) in model.responses(im).items()
        }
    data = {"limits": model.limits, "images": rows}
    if turn:
        data["pair_limit"] = pair_limit(train)
    return data


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    data = run(
        Path(sys.argv[2]), Path(sys.argv[3]), seed, turn="--turn" in sys.argv[5:]
    )
    with lzma.open(Path(sys.argv[4]) / f"{seed}.json.xz", "xt") as f:
        json.dump(data, f, allow_nan=False)
