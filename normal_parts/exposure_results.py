"""Audit unchanged logical masks and clean exposure stress tests."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .landmark_contrast import DRAWS, passes
from .landmark_contrast_results import metrics, replay
from .verified_pair_results import validate


def selected(item, k, m):
    gain = torch.tensor(item["gain"])
    counts = item["counts"]
    if (
        gain.shape != (k, m)
        or not torch.isfinite(gain).all()
        or gain.abs().max() > 2.00001
        or len(counts) != k
        or any(type(c) is not int or not 0 <= c <= DRAWS for c in counts)
    ):
        raise ValueError("Invalid validation evidence")
    active = (gain.mean(1) > 2 * gain.std(1) / np.sqrt(m)) & passes(
        torch.tensor(counts)
    )
    return set(active.nonzero().flatten().tolist())


def stress(rows, slots):
    alarms = [0, 0, 0]
    flips = 0
    for key, flags in rows.items():
        if not key.startswith("good/"):
            continue
        observed = [slots.intersection(a) for a in flags[:3]]
        for i, s in enumerate(observed):
            alarms[i] += bool(s)
        flips += any(a != observed[0] for a in observed[1:])
    return [*alarms, flips]


def audit(record, base, context, old, *, repeat=False):
    expected = (
        {"original", "normalized", "coupled", "augmented"}
        if repeat
        else {"original", "augmented", "shuffled"}
    )
    if set(record) != expected:
        raise ValueError("Missing training mode")
    _, previous = replay(old, base, context, permutation=True)
    prior = previous["prior"]
    k = base["count"]
    all_slots = set(range(k))
    fixed = selected(record["original"], k, len(context["counts"]))
    result = {}
    rows = {"prior": prior}
    for mode, item in record.items():
        slots = selected(item, k, len(context["counts"]))
        extra = item["rows"]
        if not extra.keys() <= prior.keys():
            raise ValueError("Extra test image")
        predictions = {}
        for key, (t, _, _) in prior.items():
            entry = extra.get(key, [[], [], []])
            if len(entry) not in (3, 4) or any(
                a != sorted(set(a)) or not set(a) <= all_slots for a in entry[:3]
            ):
                raise ValueError("Invalid landmark flags")
            if bool(slots.intersection(entry[0])) != (len(entry) == 4):
                raise ValueError("Mask inconsistent with selected slots")
            predictions[key] = entry[3] if len(entry) == 4 else [t, 0, 0]
            validate(predictions[key], t)
        if not repeat and mode == "original" and predictions != previous["paired"]:
            raise ValueError("Original masks differ from earlier fit")
        rows[mode] = predictions
        rows[mode + "_joint"] = {
            key: r if r[2] else predictions[key] for key, r in prior.items()
        }
        result[mode] = {
            "slots": sorted(slots),
            "active": stress(extra, slots),
            "fixed": stress(extra, fixed),
            "all": stress(extra, all_slots),
        }
    return result, rows


def run(root, archive):
    def load(name):
        return json.loads((root / f"normal_parts_{name}_results.json").read_text())

    base = load("ray_inventory")
    context = load("ray_context")
    old = load("landmark_contrast")
    data = (
        {s: json.loads((archive / f"{s}.json").read_text()) for s in base}
        if archive.is_dir()
        else json.loads(archive.read_text())
    )
    if data.keys() != base.keys() or any(
        data[s].keys() != b.keys() for s, b in base.items()
    ):
        raise ValueError("Incomplete evaluation")
    out = {}
    for s, products in base.items():
        out[s] = {}
        total = {}
        for p, b in products.items():
            evidence, rows = audit(data[s][p], b, context[s][p], old[s][p])
            out[s][p] = {
                "stress": evidence,
                "metrics": {m: metrics(r) for m, r in rows.items()},
            }
            for mode, r in rows.items():
                total.setdefault(mode, {}).update({(p, k): v for k, v in r.items()})
        out[s]["overall"] = {m: metrics(r) for m, r in total.items()}
    return data if archive.is_dir() else out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_exposure_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
