import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from context_density import maps, project
from context_density_audit import summarize, supplement
from context_density_check import load_mask, read, score, views
from context_mass import Regional, Spatial
from moving_evidence_audit import load, report
from moving_modes_report import baseline, update
from moving_modes_report import load as saved
from moving_support import METHODS
from moving_support_check import archive


def inventory(seed):
    bits = saved("moving_support_results.txt")[str(seed)][1]
    key = "pair" + str(seed)
    rows = {
        k: (
            {"union": v[key][1]}
            if bits.get(k, 0) & (1 << METHODS.index("union"))
            else {}
        )
        for k, v in archive().items()
    }
    return update(baseline(seed), rows, "union")[0]


def check(root):
    train = views(sorted((root / "train/good").glob("*.png")))
    valid = views(sorted((root / "validation/good").glob("*.png")))
    paths = sorted((root / "test").glob("*/*.png"))
    test = views(paths)
    keys = [p.parent.name + "/" + p.stem for p in paths]
    shape = read(paths[0]).shape[:2]
    truth = [
        load_mask(root, p.parent.name, p, shape)
        if p.parent.name != "good"
        else np.zeros(shape, bool)
        for p in paths
    ]
    ref = next(r for r in load("context_density_results.txt") if r[0] == root.name)
    assert ref[3] == {k: int(m.sum()) for k, m in zip(keys, truth, strict=True)}
    for seed in (42, 7):
        model = Regional.train(train, valid, seed)
        spatial = Spatial(model.model, train, valid)
        result = {}
        for k, f, t in zip(keys, maps(model.model, test), truth, strict=True):
            for name, m in [*model.options(f).items(), *spatial.options(f)]:
                result.setdefault(name, {})[k] = (
                    score(project(m, shape), t) if m.any() else [ref[3][k], 0, 0]
                )
        assert {k: v for k, v in result["peak"].items() if v[2]} == ref[4][
            str(seed) + "_0"
        ][2]
        local = ref[4][str(seed) + "_1"][2]
        result["position"] = {k: local.get(k, [n, 0, 0]) for k, n in ref[3].items()}
        result["expanded_first"] = supplement(result["expanded"], result["position"])
        result["position_first"] = supplement(result["position"], result["expanded"])
        yield seed, result


def run(roots):
    combined = {}
    for root in roots:
        for seed, result in check(root):
            prior = inventory(seed) if root.name == "screw_bag" else None
            for name, rows in result.items():
                combined.setdefault((seed, name), {})[root.name] = rows
                print(
                    root.name,
                    seed,
                    name,
                    *summarize(report({root.name: rows})["all"]),
                    flush=True,
                )
                if prior is not None:
                    print(
                        "plus",
                        seed,
                        name,
                        *summarize(report({"bags": supplement(prior, rows)})["all"]),
                        flush=True,
                    )
    for (seed, name), products in combined.items():
        print("pooled", seed, name, *summarize(report(products)["all"]))


if __name__ == "__main__":
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    run(list(map(Path, sys.argv[1:])))
