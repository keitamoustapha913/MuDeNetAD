"""Audit logical masks added to the previous normal-only selector."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .ray_context import supported
from .verified_pair_results import validate


def metrics(rows):
    t, h, p = map(sum, zip(*rows.values(), strict=True))
    dice = [2 * b / (a + c) for a, b, c in rows.values() if a]
    return {
        "mean": 100 * sum(dice) / len(dice),
        "pooled": 200 * h / (t + p),
        "misses": dice.count(0),
        "defects": len(dice),
        "alarms": sum(a == 0 and c > 0 for a, b, c in rows.values()),
    }


def replay(record, base, context):
    if set(record) != {"paired", "shuffled"}:
        raise ValueError("Missing control")
    use = supported(context["brier"])
    prior = {}
    for k, (t, maps) in base["images"].items():
        if k.startswith(("logical_anomalies/", "good/")):
            prior[k] = (
                [t, *maps["learned"][1:]]
                if use
                else context["images"].get(k, [t, 0, 0])
            )
            validate(prior[k], t)
    rows = {"prior": prior}
    selected = {}
    for mode, item in record.items():
        g = torch.tensor(item["gain"], dtype=torch.float32)
        if (
            tuple(g.shape) != (base["count"], len(context["counts"]))
            or not torch.isfinite(g).all()
            or g.abs().max() > 2.00001
        ):
            raise ValueError("Invalid validation gains")
        active = g.mean(1) > 2 * g.std(1) / np.sqrt(g.size(1))
        selected[mode] = active.nonzero().flatten().tolist()
        extra = item["images"]
        if not extra.keys() <= prior.keys() or (extra and not active.any()):
            raise ValueError("Unsupported predictions")
        for k, r in extra.items():
            validate(r, prior[k][0])
        rows[mode] = {k: extra.get(k, [r[0], 0, 0]) for k, r in prior.items()}
        rows[mode + "_joint"] = {
            k: r if r[2] else rows[mode][k] for k, r in prior.items()
        }
    return selected, rows


def run(root, archive):
    base = json.loads((root / "normal_parts_ray_inventory_results.json").read_text())
    context = json.loads((root / "normal_parts_ray_context_results.json").read_text())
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
    for seed, products in base.items():
        all_rows = {}
        out[seed] = {}
        for product, b in products.items():
            selected, rows = replay(data[seed][product], b, context[seed][product])
            out[seed][product] = {
                "selected": selected,
                "metrics": {m: metrics(r) for m, r in rows.items()},
            }
            for mode, r in rows.items():
                all_rows.setdefault(mode, {}).update(
                    {(product, k): v for k, v in r.items()}
                )
        out[seed]["overall"] = {m: metrics(r) for m, r in all_rows.items()}
    return data if archive.is_dir() else out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path("normal_parts_landmark_contrast_results.json"),
    )
    print(
        json.dumps(
            run(Path("."), parser.parse_args().archive),
            allow_nan=False,
            separators=(",", ":"),
        )
    )
