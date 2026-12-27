"""Refit pooled and leave-one-collection-out classifiers on synthetic examples."""

import sys
from pathlib import Path

import cv2 as cv
import torch

from . import site_thread as st
from .extent_mass_results import read
from .site_bruise_check import recount


def evaluate(roots, sets, photosets):
    result = {}
    for seed in (42, 7):
        models = {
            "pooled": st.fit(sets, seed),
            "no_context": st.fit(sets, seed, (0, 2, 3, 5)),
        }
        rows = {}
        for i, root in enumerate(roots):
            record, photos = sets[i], photosets[i]
            held = st.fit(sets[:i] + sets[i + 1 :], seed)
            methods = {}
            for label, net in {
                **models,
                "single": models["pooled"],
                "transfer": held,
            }.items():
                limit = st.calibrate(net, record)
                out = {}
                for k, (a, x) in photos.items():
                    mask = st.propose(
                        net, limit, a, x, record[3].shape, single=label == "single"
                    )
                    if mask.any():
                        out.update(
                            recount([root / "test" / (k + ".png")], root, [mask])
                        )
                methods[label] = out
            rows[root.name] = methods
        result[str(seed)] = rows
    return result


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    roots = [Path(path) for path in sys.argv[1:]]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(5) as pool:
        sets = list(pool.map(st.collect, roots))
        photosets = list(pool.map(st.query, roots, [s[3] for s in sets]))
    if evaluate(roots, sets, photosets) != read("site_thread"):
        raise ValueError("Different context proposals")
    print("Verified both starts and all controls")
