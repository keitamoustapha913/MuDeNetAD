"""Audit projected scale warnings against the existing surface cascade."""

from context_mass_check import inventory
from moving_modes_report import load, summary


def revise(base, changes, limit, replace=False):
    rows = base.copy()
    for k, (value, counts) in changes.items():
        n, h, p = counts
        if n != base[k][0] or value <= limit or not 0 <= h <= min(n, p) or p == 0:
            raise ValueError(k)
        if replace or not base[k][2]:
            rows[k] = counts
    return rows


def audit():
    prior = load("context_errors_results.txt")
    _area, data = load("context_zoom_results.txt")
    cutoff, matched = load("context_zoom_match_results.txt")
    for seed in ("42", "7"):
        rows = prior[seed]
        before = inventory(int(seed))
        if before.keys() != rows.keys() or any(
            v[0] != rows[k][0] or (v[2] and v != rows[k]) for k, v in before.items()
        ):
            raise ValueError("Inventory mismatch")
        yield seed, "prior", summary(rows)
        yield seed, "template", summary(revise(rows, matched, cutoff, True))
        history, level, predicted = load("context_zoom_fit_" + seed + ".txt")
        yield seed, "best step", max(history, key=history.get)
        overlaps = load("context_zoom_verify_" + seed + ".txt")
        if overlaps.keys() != predicted.keys() & matched.keys():
            raise ValueError("Missing agreement checks")
        confirmed = {}
        for k, (m, h, n) in overlaps.items():
            if (
                m != matched[k][1][2]
                or n != predicted[k][1][2]
                or not 0 <= h <= min(m, n)
            ):
                raise ValueError("Incorrect comparison counts")
            if h:
                confirmed[k] = predicted[k]
        for tag, options in [
            ("selected", predicted),
            ("confirmed", confirmed),
        ]:
            for replace in (False, True):
                yield (
                    seed,
                    tag + ("_first" if replace else "_fill"),
                    summary(revise(rows, options, level, replace)),
                )
        for zoom in (0, 1):
            limit, changes = data[seed + "_" + str(zoom)]
            yield seed, "fill" + str(zoom), summary(revise(rows, changes, limit))
            yield seed, "first" + str(zoom), summary(revise(rows, changes, limit, True))


if __name__ == "__main__":
    for record in audit():
        print(*record)
