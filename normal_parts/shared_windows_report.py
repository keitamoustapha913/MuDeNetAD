"""Recount standalone and empty-mask reviews without selecting by product."""

import json
from pathlib import Path

from moving_roles_report import data, merge

from .live_evaluate import report
from .shared_totals_report import scores, summary
from .shared_windows import NAMES


def read(seed):
    fixed, mobile = data(seed)
    base = merge(fixed, mobile, seed, "calibrated", "exclusive")
    rows = {}
    for line in Path(f"shared_windows_{seed}.txt").read_text().splitlines():
        p, s, images = json.loads(line)
        if p in rows or s != seed or images.keys() != base[p].keys():
            raise ValueError("Invalid collection")
        for key, (n, options) in images.items():
            if n != base[p][key][0] or not options.keys() <= set(NAMES):
                raise ValueError("Invalid photo")
            if any(not (0 <= h <= min(n, a) and a > 0) for h, a in options.values()):
                raise ValueError("Invalid area")
        rows[p] = images
    if rows.keys() != base.keys():
        raise ValueError("Missing collection")
    return base, rows


def review(base, rows, name, *, first=False, corroborate=False):
    def choose(old, options):
        if old[2] and not first:
            return old
        if corroborate and not ({"pixel", "wide"} & options.keys()):
            return old
        return [old[0], *options[name]] if name in options else old

    return {
        p: {key: choose(old, rows[p][key][1]) for key, old in images.items()}
        for p, images in base.items()
    }


if __name__ == "__main__":
    for seed in (42, 7):
        base, rows = read(seed)
        for product, images in base.items():
            changes = [
                (h - old[1], a - old[2])
                for k, old in images.items()
                if old[2]
                and k.startswith("logical")
                and "medium" in rows[product][k][1]
                for h, a in [rows[product][k][1]["medium"]]
            ]
            print(
                product,
                "replacements, hit and area changes",
                len(changes),
                sum(h for h, _ in changes),
                sum(a for _, a in changes),
            )
        print(seed, "base", summary(report(base)["all"]))
        for name in NAMES:
            combined = report(review(base, rows, name))
            print(name, summary(scores(rows, name)["all"]), summary(combined["all"]))
            if name == "medium":
                for p, metrics in combined["products"].items():
                    print(p, summary(metrics))

        for first, corroborate in ((True, False), (False, True), (True, True)):
            metrics = report(
                review(base, rows, "medium", first=first, corroborate=corroborate)
            )
            print("medium", first, corroborate, summary(metrics["all"]))
