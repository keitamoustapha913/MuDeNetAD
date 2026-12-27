"""Evaluate shared edge weights on normal validation and test photographs."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .dense_paste_check import images
from .distant_prediction import calibrate
from .distant_prediction_results import measure
from .five_product_audit import COUNTS
from .grid_context import SIZE, describe
from .link_graph import Graph, decorrelate, learn, reliable_fields
from .role_vacancy_check import GROUPS


def collect(root, descriptor=describe):
    train = np.stack([descriptor(im) for _, im in images(root, "train/good")])
    query = [descriptor(im) for _, im in images(root, "validation/good")]
    n = len(query)
    paths = []
    for group in GROUPS:
        for path, im in images(root, "test/" + group):
            paths.append(path)
            query.append(descriptor(im))
    return train, np.stack(query), n, paths, im.shape[:2]


def shuffled(train):
    rng = np.random.default_rng(191)
    order = rng.random(train.shape[:3]).argsort(0)
    return np.take_along_axis(train, order[..., None], axis=0)


def prepare(train, white=False):
    split = len(train) * 2 // 3
    refs, queries = train[:split], train[split:]
    if white:
        refs, queries = decorrelate(refs, queries)
    g = Graph.fit(refs)
    return g, g.normalize(queries)


@torch.no_grad()
def residuals(train, query, models, excluded):
    graph = Graph.fit(train)
    z = graph.normalize(query)
    result = {"spatial": z}
    for mode, g in [
        ("near", graph),
        ("far", Graph.fit(train, gap=2)),
        ("broken", Graph.fit(shuffled(train))),
    ]:
        for seed, model in models.items():
            result[mode + seed] = z - g.predict(z, model(g.edges))
    result["transfer"] = z - graph.predict(z, excluded(graph.edges))
    weights = graph.edges[..., 0] / graph.sources.size(1)
    result["average"] = z - graph.predict(z, weights)
    return {k: v.view(-1, *graph.shape) for k, v in result.items()}


def check(root, batch, models, excluded):
    train, query, n, paths, shape = batch
    errors = {}
    for prefix, nets in models.items():
        ref, values = decorrelate(train, query) if prefix else (train, query)
        group = residuals(np.asarray(ref), np.asarray(values), nets, excluded[prefix])
        errors.update({prefix + k: v for k, v in group.items()})
    fields = {k: calibrate(v[:n], v[n:]) for k, v in errors.items()}
    for prefix in models:
        for mode in ("near42", "near7", "far42", "far7", "transfer", "average"):
            fields[prefix + "reliable_" + mode] = reliable_fields(
                errors[prefix + "spatial"], errors[prefix + mode], n
            )
    records = score_maps(root, paths, shape, fields)
    return {
        k: dict(
            measure(records, k),
            mse=float(errors[k.replace("reliable_", "")][:n].square().mean()),
        )
        for k in fields
    }


def score_maps(root, paths, shape, fields):
    y, x = np.int32(
        (np.indices((SIZE, SIZE)) + 0.5) * np.array(shape)[:, None, None] / SIZE
    )
    records = {}
    for i, path in enumerate(paths):
        group = path.parent.name
        truth = (
            load_mask(root, group, path, shape)
            if group != "good"
            else np.zeros(shape, bool)
        )
        maps = {}
        for name, (peaks, grids) in fields.items():
            grid = grids[i]
            full = cv.resize(grid, shape[::-1])
            peak = float(grid.max())
            mask = full > max(peaks)
            proposal = full > peak * 0.5
            maps[name] = [
                peak,
                int(truth[y, x].flat[grid.argmax()]),
                int((truth & mask).sum()),
                int(mask.sum()),
                int((truth & proposal).sum()),
                int(proposal.sum()),
            ]
        records[group + "/" + path.stem] = [int(truth.sum()), maps]
    if (
        tuple(
            sum(k.startswith(g + "/") for k in records)
            for g in ("good", "logical_anomalies", "structural_anomalies")
        )
        != COUNTS[root.name]
    ):
        raise ValueError("Incomplete test set")
    return records


def run(roots):
    roots = sorted(roots, key=lambda r: r.name)
    if [r.name for r in roots] != sorted(COUNTS):
        raise ValueError("Expected all five datasets")
    batches = [collect(root) for root in roots]
    sets = {p: [prepare(b[0], bool(p)) for b in batches] for p in ("", "white_")}
    models = {
        p: {s: learn(group, int(s)) for s in ("42", "7")} for p, group in sets.items()
    }
    out = {}
    for i, root in enumerate(roots):
        excluded = {
            p: learn(group[:i] + group[i + 1 :], 42) for p, group in sets.items()
        }
        out[root.name] = check(root, batches[i], models, excluded)
        print(
            root.name,
            {
                k: (v["pointing"], round(v["proposal"], 2), round(v["mse"], 3))
                for k, v in out[root.name].items()
            },
            flush=True,
        )
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    results = run([Path(p) for p in sys.argv[1:]])
    Path("normal_parts_link_graph_results.json").write_text(
        json.dumps(results, allow_nan=False)
    )
