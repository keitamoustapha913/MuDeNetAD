"""Measure how much a pooled localization target depends on individual images."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from .audit import GOALS
from .benchmark import summarize


def sensitivity(counts, group, target):
    """Count the extra false pixels needed to fail and list decisive single omissions."""
    cut = Fraction(str(target))
    if not 0 < cut < 1:
        raise ValueError("Expected a target strictly between zero and one")
    contributions = {}
    denominator = {}
    for key, (hits, predicted, truth) in counts.items():
        if group != "combined" and key.split("/")[0] not in ("good", group):
            continue
        denominator[key] = predicted + truth
        contributions[key] = (
            2 * hits * cut.denominator - cut.numerator * denominator[key]
        )
    total = sum(denominator.values())
    if not total:
        raise ValueError("Empty pixel denominator")
    margin = sum(contributions.values())
    # Equality fails the strict target. Exclude undefined leave-one-out scores.
    flips = sorted(
        k
        for k, v in contributions.items()
        if margin > 0 and v >= margin and denominator[k] < total
    )
    return {
        "extra_false_pixels_to_fail": max(
            0, (margin + cut.numerator - 1) // cut.numerator
        ),
        "single_omissions_to_fail": flips,
        "clean_false_pixels": sum(
            counts[k][1] for k in contributions if k.startswith("good/")
        ),
    }


def assess(runs):
    summarize(runs)
    return {
        product: {
            seed: {g: sensitivity(record["counts"], g, t) for g, t in GOALS.items()}
            for seed, record in records.items()
        }
        for product, records in runs.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(json.loads(args.archive.read_text())["runs"]), indent=2))
