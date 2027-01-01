"""Recount warnings added to empty masks after the confirmed damage review."""

import json
from pathlib import Path

from normal_parts.live_evaluate import report


def load(path):
    return json.loads(Path(path).read_text())


def baseline(seed):
    old = load("moving_inspector_results.txt")[str(seed)]
    changes = load("moving_erasure_results.txt")[str(seed)][-1]
    if changes.keys() != old.keys():
        raise ValueError("Different photo coverage")
    return {k: changes[k].get("confirmed", row) for k, row in old.items()}


def update(base, rows, method):
    validation = {k: v for k, v in rows.items() if k.startswith("validation/good/")}
    test = {k[5:]: v for k, v in rows.items() if k.startswith("test/")}
    if (
        test.keys() != base.keys()
        or len(validation) != 60
        or len(rows) != len(validation) + len(base)
    ):
        raise ValueError("Incomplete replay")
    updated = base.copy()
    for k, options in test.items():
        if method not in options:
            continue
        n, h, p = options[method]
        if n != base[k][0] or not 0 <= h <= min(n, p) or not p:
            raise ValueError("Incorrect counts")
        if not base[k][2]:
            updated[k] = options[method]
    return updated, sum(method in opts for opts in validation.values())


def summary(rows):
    a, b, c = report({"mobile": rows})["all"].values()
    return [
        a["overlap"],
        b["overlap"],
        c["healthy_alarms"],
        *[
            round(v, 3)
            for v in (a["pooled"], a["mean"], b["pooled"], b["mean"], c["pooled"])
        ],
    ]


if __name__ == "__main__":
    product, centers, counts, widths, rows = load("moving_modes_results.txt")
    print(product, centers, counts, widths)
    for seed in [42, 7]:
        base = baseline(seed)
        print(seed, "baseline", summary(base))
        for mode in ("length", "net" + str(seed), "agree" + str(seed)):
            revised, alarms = update(base, rows, mode)
            print(seed, mode, alarms, summary(revised))


def filtered():
    rows = load("moving_modes_filter_results.txt")[-1]
    old = load("moving_modes_results.txt")[-1]
    if old.keys() != rows.keys():
        raise ValueError("Photo sets differ")
    for seed in (42, 7):
        name = "agree" + str(seed)
        if any(v.get(name) != old[k].get(name) for k, v in rows.items()):
            raise ValueError("Agreement counts differ after refit")
        base = baseline(seed)
        for mode in (
            "exchange",
            "p01",
            "p05",
            "p10",
            "p01_extra",
            "p05_extra",
            "p10_extra",
        ):
            revised, alarms = update(base, rows, mode + str(seed))
            yield seed, mode, alarms, summary(revised)


if __name__ == "__main__":
    for record in filtered():
        print(*record)
