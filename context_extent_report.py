"""Recount all visible-pair proposals against the fixed mixture review."""

from context_extent import Extent
from context_mixture_report import baseline, load, revise, summary


def results(extra=None):
    cutoff, centers, _, valid, rows = load("context_census_review.txt")
    rule = Extent.calibrate(cutoff, centers, valid)
    total, additions = load("context_mixture_live.txt")
    if len(rows) != total or not additions.keys() <= rows.keys():
        raise ValueError("Incomplete coverage")
    choices = {"forward": {}, "calibrated": {}}
    for key, (values, masks) in rows.items():
        direction = rule.route(values)
        if direction:
            choices["forward"][key] = [1, masks["matched_forward"]]
            choices["calibrated"][key] = [1, masks[direction]]
    if extra is not None:
        choices.update(extra(rows, choices["forward"]))
    for pair in ("13", "31"):
        for seed in (42, 7):
            for classifier in (42, 7):
                b = baseline(pair, seed, classifier)
                if {k: d[0] for k, d in b.items()} != {
                    k: masks["space"][0] for k, (_, masks) in rows.items()
                }:
                    raise ValueError("Different annotations")
                prior = revise(b, {k: [1, d] for k, (_, _, d) in additions.items()}, 0)
                for name, changes in choices.items():
                    new = revise(prior, changes, 0)
                    changed = [k for k in prior if prior[k] != new[k]]
                    yield (
                        pair,
                        seed,
                        classifier,
                        name,
                        summary(prior),
                        summary(new),
                        len(changed),
                    )


if __name__ == "__main__":
    for row in results():
        print(*row)
