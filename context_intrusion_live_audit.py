"""Verify direct initial decisions and quantify the effect of added pixels."""

import json
from pathlib import Path

from context_absence_audit import summary
from context_chip_live_audit import PAIRS


def checked(data, previous):
    if data[:3] != previous[:3] or data[-1].keys() != previous[-1].keys():
        raise ValueError("Different evaluation")
    outputs = [{}, {}, {}]
    for key, (route, initial, changes) in data[-1].items():
        old_route, variants = previous[-1][key]
        if route != old_route or initial != variants[0]:
            raise ValueError("Inconsistent initial inspection")
        if not changes.keys() <= {"1", "2"} or (changes and route != "cells"):
            raise ValueError("Unexpected review")
        n, h, p = initial
        for i, out in enumerate(outputs):
            new = changes.get(str(i), initial)
            actual, correct, predicted = new
            if (
                n != actual
                or not h <= correct <= min(actual, predicted)
                or not 0 <= correct - h <= predicted - p
                or predicted > 3 * p
            ):
                raise ValueError("Invalid extension")
            out[key] = new
    return outputs


def audit():
    for seed, confirmation in PAIRS:
        data, previous = [
            json.loads(Path(f"context_{name}_live_{seed}.txt").read_text())
            for name in ("intrusion", "chip")
        ]
        if data[:3] != ["pushpins", seed, confirmation]:
            raise ValueError("Unexpected configuration")
        outputs = checked(data, previous)
        for label, rows in zip(("start", "single", "pair"), outputs, strict=True):
            deltas = {}
            for key, (_, h, p) in rows.items():
                _, h0, p0 = outputs[0][key]
                if p != p0:
                    deltas[key] = (h - h0, p - p0 - (h - h0))
            yield seed, label, *summary({data[0]: rows}), deltas


if __name__ == "__main__":
    for row in audit():
        print(*row)
