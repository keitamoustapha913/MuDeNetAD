"""Audit logical masks added to the previous normal-only selector."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .landmark_contrast import DRAWS, passes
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


def replay(record, base, context, *, permutation=False):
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
        if permutation:
            counts = item["counts"]
            if len(counts) != len(active) or any(
                type(c) is not int or not 0 <= c <= DRAWS for c in counts
            ):
                raise ValueError("Invalid permutation counts")
            active &= passes(torch.tensor(counts))
        selected[mode] = active.nonzero().flatten().tolist()
        extra = item["retained" if permutation else "images"]
        if not extra.keys() <= prior.keys() or (extra and not active.any()):
            raise ValueError("Unsupported predictions")
        for k, r in extra.items():
            validate(r, prior[k][0])
        rows[mode] = {k: extra.get(k, [r[0], 0, 0]) for k, r in prior.items()}
        rows[mode + "_joint"] = {
            k: r if r[2] else rows[mode][k] for k, r in prior.items()
        }
    return selected, rows


def combine(archive, seed):
    data = json.loads((archive / f"{seed}.json").read_text())
    repeat = json.loads((archive / f"{seed}_permutation.json").read_text())
    if data.keys() != repeat.keys():
        raise ValueError("Different refit coverage")
    for p, modes in data.items():
        for mode, item in modes.items():
            rerun = repeat[p][mode]
            if item["gain"] != rerun["gain"]:
                raise ValueError("Validation scores changed on refit")
            item.update(counts=rerun["counts"], retained=rerun["images"])
    return data


def run(root, archive):
    base = json.loads((root / "normal_parts_ray_inventory_results.json").read_text())
    context = json.loads((root / "normal_parts_ray_context_results.json").read_text())
    data = (
        {s: combine(archive, s) for s in base}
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
            retained, filtered = replay(
                data[seed][product], b, context[seed][product], permutation=True
            )
            selected.update({"filtered_" + k: v for k, v in retained.items()})
            rows.update(
                {"filtered_" + k: v for k, v in filtered.items() if k != "prior"}
            )
            for mode in ("paired", "shuffled"):
                for k, (_, h, n) in rows["filtered_" + mode].items():
                    _, old_h, old_n = rows[mode][k]
                    if h > old_h or n - h > old_n - old_h:
                        raise ValueError("Filtered predictions grew")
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
