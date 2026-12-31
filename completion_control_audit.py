"""Verify repeated visual fits, identical prompts and complete matched controls."""

import json
import sys
from pathlib import Path
from statistics import mean


def audit(rows, reference):
    actual = {(seed, blind): (ellipses, lines) for seed, blind, ellipses, lines in rows}
    expected = {(s, b) for s in (42, 7) for b in (True, False)}
    if len(rows) != 4 or set(actual) != expected:
        raise ValueError("Incomplete controls")
    for seed in [42, 7]:
        baseline = {p: r for s, p, r in reference if s == seed}
        if len(baseline) != 5 or actual[seed, False][0] != baseline:
            raise ValueError("Visual fit changed")
        for blind in [True, False]:
            ellipses, lines = actual[seed, blind]
            if set(ellipses) != set(baseline) or set(lines) != set(baseline):
                raise ValueError("Missing collection")
            for p, r in baseline.items():
                if lines[p][:2] != actual[seed, False][1][p][:2]:
                    raise ValueError("Different stroke prompts")
                for group in ("partial", "complete"):
                    n, v = ellipses[p][group]
                    if n != r[group][0] or any(
                        v[k] != r[group][1][k] for k in ("prior", "dilate")
                    ):
                        raise ValueError("Different ellipse prompts")
            yield (
                seed,
                blind,
                [
                    round(mean(r[g][1]["half"] for r in ellipses.values()), 3)
                    for g in ("partial", "complete")
                ],
                [round(mean(c), 3) for c in zip(*lines.values(), strict=True)],
            )


if __name__ == "__main__":
    reference = list(
        map(json.loads, Path("completion_simulated.txt").read_text().splitlines())
    )
    for result in audit(list(map(json.loads, sys.stdin)), reference):
        print(*result)
