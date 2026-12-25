"""Compare vacancy methods over identical logical and clean image sets."""

import argparse
import json
from pathlib import Path


def recount(scan, single, condition, method):
    if not scan["usable"]:
        return None
    if not single["usable"]:
        raise ValueError("Missing comparison model")
    prior = single[condition]
    images = scan[condition]["images"]
    for group, info in prior["groups"].items():
        keys = {k.split("/")[1] for k in images if k.startswith(group + "/")}
        if len(keys) != info["images"] or not keys.issuperset(info["candidates"]):
            raise ValueError(f"Incomplete image set for {group}")
    hits = predicted = foreground = clean = structural = multi = overlap = 0
    values = []
    for key, item in scan[condition]["images"].items():
        group, stem = key.split("/")
        if method == "single":
            candidate = prior["groups"][group]["candidates"].get(stem)
            h = p = 0
            if candidate is not None:
                if candidate["foreground"] != item["foreground"]:
                    raise ValueError("Mismatched ground truth")
                for name in (prior["method"], "spatial"):
                    if candidate[name][2] < prior["limits"][name]:
                        h, p = candidate[name][:2]
                        break
        else:
            h, p, roles = item.get(method, (0, 0, []))
            multi += int(group == "logical_anomalies" and len(roles) > 1 and h > 0)
        if group == "structural_anomalies":
            structural += int(p > 0)
            continue
        hits += h
        predicted += p
        foreground += item["foreground"]
        if group == "good":
            clean += int(p > 0)
        elif item["foreground"]:
            values.append(2 * h / (p + item["foreground"]))
            overlap += int(h > 0)
    return {
        "dice": 2 * hits / (predicted + foreground) if foreground else None,
        "mean": sum(values) / len(values) if values else None,
        "logical": len(values),
        "overlap": overlap,
        "multiple_with_overlap": multi,
        "clean_alarms": clean,
        "structural_alarms": structural,
    }


def compare(scans, singles):
    return {
        product: {
            seed: {
                condition: {
                    m: recount(run, singles[product][seed], condition, m)
                    for m in ("single", "spatial", "neutral", "pooled", "zero")
                }
                for condition in ("original", "shifted")
            }
            for seed, run in records.items()
        }
        for product, records in scans.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scans", type=Path)
    parser.add_argument("singles", type=Path)
    args = parser.parse_args()
    records = json.loads(args.singles.read_text())
    print(
        json.dumps(
            compare(json.loads(args.scans.read_text()), records.get("runs", records)),
            allow_nan=False,
            indent=2,
        )
    )
