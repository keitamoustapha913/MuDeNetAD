"""Recount logical pixel overlap, including false positives on normal images."""

import argparse
import json
from pathlib import Path


def summarize(images, combined):
    hits = predicted = truth = clean = structural = 0
    individual = []
    for key, (t, h, p, a, b, _) in images.items():
        if not (0 <= h <= min(p, t) and h <= a <= min(b, t) and 0 <= a - h <= b - p):
            raise ValueError("Impossible union counts")
        if combined:
            h, p = a, b
        if key.startswith("structural_anomalies/"):
            structural += int(p > 0)
            continue
        if key.startswith("good/"):
            clean += int(p > 0)
        elif t:
            individual.append(2 * h / (p + t))
        hits += h
        predicted += p
        truth += t
    if not individual:
        return None
    return {
        "dice": round(200 * hits / (predicted + truth), 2),
        "mean": round(100 * sum(individual) / len(individual), 2),
        "overlap": sum(x > 0 for x in individual),
        "clean": clean,
        "structural": structural,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    for name, runs in json.loads(parser.parse_args().archive.read_text()).items():
        for seed, record in runs.items():
            print(
                name,
                seed,
                record["links"],
                record["control"],
                *(summarize(record["images"], v) for v in (False, True)),
            )
