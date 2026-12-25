"""Compare spatial and masked predictions with the same dense coverage."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from localization_metrics import load_mask

from .data import read
from .evidence_context_results import verify
from .grid_context import SIZE, GridContext, describe
from .logical_scan_results import summarize
from .set_context_check import auc


def evaluate(root, seeds, prior):
    def data(folder):
        return np.stack(
            [describe(read(p)) for p in sorted((root / folder).glob("*.png"))]
        )

    train = data("train/good")
    val = data("validation/good")
    groups = ["good", "logical_anomalies", "structural_anomalies"]
    paths = [p for g in groups for p in sorted((root / "test" / g).glob("*.png"))]
    shape = read(paths[0]).shape[:2]
    x = torch.from_numpy(np.stack([describe(read(p)) for p in paths]))
    annotations = [
        load_mask(root, p.parent.name, p, shape)
        if p.parent.name != "good"
        else np.zeros(shape, bool)
        for p in paths
    ]
    runs = {}
    for seed in seeds:
        model = GridContext.learn(train, val, seed)
        fields = model.fields(x).numpy()
        results = {}
        for j, name in enumerate(("spatial", "masked")):
            rows = {}
            excluded = {}
            maxima = {g: [] for g in groups}
            pointing = {g: 0 for g in groups}
            possible = pointing.copy()
            for p, field, truth in zip(paths, fields[j], annotations, strict=True):
                group = p.parent.name
                maxima[group].append(field.max())
                y, xs = np.int32(
                    (np.indices((SIZE, SIZE)) + 0.5)
                    * np.array(shape)[:, None, None]
                    / SIZE
                )
                possible[group] += int(truth[y, xs].any())
                pointing[group] += int(truth[y, xs].flat[field.argmax()])
                full = cv.resize(field, shape[::-1])
                mask = full > float(model.limit[j])
                adjusted = full > float(model.independent_limit[j])
                excluded[group + "/" + p.stem] = [
                    int(truth.sum()),
                    int((adjusted & truth).sum()),
                    int(adjusted.sum()),
                ]
                rows[group + "/" + p.stem] = [
                    int(truth.sum()),
                    int((mask & truth).sum()),
                    int(mask.sum()),
                ]
            previous = prior[str(seed)]
            if rows.keys() != previous.keys() or any(
                v[0] != previous[k][0] for k, v in rows.items()
            ):
                raise ValueError("Different image set or annotations")
            changes = {k: v for k, v in rows.items() if not previous[k][2] and v[2]}
            fewer = {k: v for k, v in excluded.items() if not previous[k][2] and v[2]}
            results[name] = {
                "limits": [float(model.limit[j]), float(model.independent_limit[j])],
                "excluded": summarize(excluded),
                "excluded_changes": fewer,
                "excluded_fallback": summarize(previous | fewer),
                "changes": changes,
                "fallback": summarize(previous | changes),
                "pointing": pointing,
                "possible": possible,
                "report": summarize(rows),
                "auc": {g: auc(maxima["good"], maxima[g]) for g in groups[1:]},
            }
        runs[str(seed)] = results
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(1)
    prior = verify(
        json.loads(Path("normal_parts_evidence_context_results.json").read_text()),
        Path("."),
    )
    print(
        json.dumps(
            {r.name: evaluate(r, [42, 7], prior[r.name]) for r in args.roots},
            separators=(",", ":"),
            allow_nan=False,
        )
    )
