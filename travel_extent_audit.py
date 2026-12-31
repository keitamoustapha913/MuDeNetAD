"""Check the broader set of warnings before comparing learned travel boundaries."""

import argparse
from pathlib import Path

from travel_audit import records, replay

METHODS = {"learned", "expanded", "range", "padded"}


def verify(reference, current, seed):
    if reference.keys() != current.keys():
        raise ValueError("Missing collection")
    for p, r in reference.items():
        if r["42"] is None:
            if current[p] != r:
                raise ValueError("Changed routing")
            continue
        a, _, keys = r[str(seed)]
        b, _, other = current[p][str(seed)]
        if a != b or keys.keys() != other.keys():
            raise ValueError("Changed broad warning decision")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--planes", action="store_true")
    mode.add_argument("--edges", action="store_true")
    parser.add_argument("reports", nargs=2)
    args = parser.parse_args()
    methods = (
        {"range", "near", "diameter"}
        if args.edges
        else {"tight", "spacing", "radius", "half"}
        if args.planes
        else METHODS
    )
    reference, current = map(records, args.reports)
    for seed in [42, 7]:
        verify(reference, current, seed)
        lines = Path(f"paired_fresh_{seed}.txt").read_text().splitlines()
        if len(lines) != 1568:
            raise ValueError("Incomplete paired report")
        for m, (effects, r) in sorted(
            replay(current, seed, lines, methods=methods).items()
        ):
            bag = r["products"]["screw_bag"]["logical_anomalies"]
            print(
                seed,
                m,
                effects,
                r["passed"],
                round(bag["pooled"], 4),
                round(bag["mean"], 3),
                [round(v["pooled"], 4) for v in r["all"].values()],
            )
