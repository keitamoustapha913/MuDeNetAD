"""Learn center proposals on the five healthy collections and eligible tests."""

import argparse
from pathlib import Path

import cv2 as cv
import torch

from .shared_center_heatmap import Centers
from .shared_contact_path_report import evaluate
from .shared_occupancy_strip import find_model
from .shared_roaming import Moving
from .shared_spoke_groups import Inspector


def run(roots, seed, cache=None, cached_model=None, *, audit=None, narrow=False):
    def fit(base, images, valid, seed):
        model = find_model(base) if base is not None else cached_model
        return Centers.learn(model, images, valid, seed, narrow=narrow)

    evaluate(
        roots,
        seed,
        cache,
        "shared_spoke_groups",
        Inspector,
        Moving.learn,
        fit_on_base=fit,
        audit=audit,
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("roots", nargs=5, type=Path)
    parser.add_argument(
        "--narrow",
        action="store_true",
        help="Use narrower smoothing on the earlier detector",
    )
    args = parser.parse_args()
    run(args.roots, args.seed, narrow=args.narrow)
