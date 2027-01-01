"""Audit top candidates against direct fits and count first matching ranks."""

import json
from pathlib import Path

from material_likelihood_report import audit


def ranks(rows, originals, seed):
    list(audit(seed, originals))
    for row, source in zip(rows, originals, strict=True):
        product, s, rules, healthy, details = row
        if (
            [product, s] != source[:2]
            or details.keys() != source[5].keys()
            or rules[0] != source[3][1]
            or [v[0] for v in healthy] != [v[1] for v in source[4]]
        ):
            raise ValueError("Original calibration or photographs changed")
        for i, (_, limit) in enumerate(rules):
            matches = {}
            alarms = 0
            recovered = 0
            for key, options in details.items():
                direct = source[5][key][1]
                if options[0][0] != direct:
                    raise ValueError("Original region changed")
                top, rank, last = options[i]
                n = direct[1][0]
                for value, (a, h, p) in (top, last):
                    if a != n or not 0 <= h <= min(n, p) or not 0 <= value <= top[0]:
                        raise ValueError("Invalid region")
                if (
                    bool(rank) != bool(last[1][1])
                    or (rank == 1) != bool(top[1][1])
                    or (rank == 1 and last != top)
                ):
                    raise ValueError("Incorrect rank")
                if rank is not None:
                    matches[key] = rank
                if top[0] > limit:
                    alarms += 1
                    recovered += int(rank == 1)
            yield (
                product,
                seed,
                i,
                sum(v[i] > limit for v in healthy),
                alarms,
                recovered,
                matches,
            )


if __name__ == "__main__":
    for seed in (42, 7):
        a, b = [
            list(
                map(
                    json.loads,
                    Path(f"material_{tag}_{seed}.txt").read_text().splitlines(),
                )
            )
            for tag in ("ranking", "likelihood")
        ]
        for entry in ranks(a, b, seed):
            print(*entry)
