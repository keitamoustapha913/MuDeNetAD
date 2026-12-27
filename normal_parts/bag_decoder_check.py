"""Evaluate shared match selection with and without unique assignments."""

import json
import sys
from pathlib import Path

import cv2 as cv
import torch

from .bag_decoder import features, learn, score
from .distant_prediction_results import measure
from .five_product_audit import COUNTS
from .link_check import collect, score_maps


def gate(records, method, scores, n):
    if len(scores) != n + len(records) or n < 1:
        raise ValueError("Invalid image scores")
    ceiling = max(scores[:n])
    gated = {}
    for (key, (t, maps)), value in zip(records.items(), scores[n:], strict=True):
        _, point, _, _, hit, area = maps[method]
        selected = [hit, area] if value > ceiling else [0, 0]
        gated[key] = [t, {method: [float(value), point, *selected, hit, area]}]
    return measure(gated, method)


def run(roots):
    roots = sorted(roots, key=lambda r: r.name)
    if [r.name for r in roots] != sorted(COUNTS):
        raise ValueError("Expected all five datasets")
    sets = []
    batches = []
    for root in roots:
        train, query, n, paths, shape = collect(root)
        pair, x, energy = features(train, query)
        sets.append(pair)
        batches.append((x, n, paths, shape, energy))
        print(root.name, "features", flush=True)
    models = {f"{c}_{s}": learn(sets, s, c) for c in [1, 5, 9] for s in [42, 7]}
    out = {}
    for i, root in enumerate(roots):
        x, n, paths, shape, energy = batches[i]
        models["transfer"] = learn(sets[:i] + sets[i + 1 :], 42, 9)
        fields = {k: score(model, x, n) for k, model in models.items()}
        records = score_maps(root, paths, shape, fields)
        out[root.name] = {k: measure(records, k) for k in fields}
        for method in ["1_42", "1_7", "9_42", "9_7", "transfer"]:
            for name, values in energy.items():
                out[root.name][method + "_" + name] = gate(records, method, values, n)
        print(
            root.name,
            [(k, v["pointing"], round(v["auc"], 2)) for k, v in out[root.name].items()],
            flush=True,
        )
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    results = run([Path(p) for p in sys.argv[1:]])
    Path("normal_parts_bag_gate.json").write_text(json.dumps(results, allow_nan=False))
