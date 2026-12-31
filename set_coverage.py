"""Bound the gain from replacing outlines while preserving the alerted photo set."""

import json
import sys
from pathlib import Path


def ceiling(measurement):
    summary = measurement["logical"]
    alerted = measurement["alerts"]
    if any(not (0 <= h <= min(n, p) and p > 0) for n, h, p in alerted.values()):
        raise ValueError("Invalid alert counts")
    actual = summary["actual_pixels"]
    covered = sum(n for n, _, _ in alerted.values())
    if not 0 <= covered <= actual or actual == 0:
        raise ValueError("Inconsistent annotation counts")
    if (
        sum(h for _, h, _ in alerted.values()) != summary["correct_pixels"]
        or sum(p for _, _, p in alerted.values()) != summary["predicted_pixels"]
    ):
        raise ValueError("Incomplete alert list")
    limit = 200 * covered / (actual + covered)
    return {
        "measured": summary["pooled"],
        "perfect_on_alerted": limit,
        "unalerted_pixels": actual - covered,
        "max_outline_gain": limit - summary["pooled"],
        "can_exceed_target": limit > summary["target"],
    }


if __name__ == "__main__":
    for line in Path(sys.argv[1]).read_text().splitlines():
        name, payload = json.loads(line)
        print(
            json.dumps(
                [
                    name,
                    {
                        s: {k: ceiling(v) for k, v in run.items()}
                        for s, run in payload["results"].items()
                    },
                ],
                allow_nan=False,
            )
        )
