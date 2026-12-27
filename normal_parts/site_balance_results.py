"""Recount independently validated material balance alarms."""

from .extent_mass_results import read
from .site_balance import choose
from .site_density_results import adaptive
from .site_density_results import current as prior
from .site_fine_results import summarize


def current(seed):
    old, areas = prior(seed)
    return adaptive(old, read("site_density"), seed, read("site_hide")), areas


def apply(
    old,
    data,
    starts=("42", "7"),
    index=0,
    minimum=2.0,
    threshold=1.0,
    replace=True,
    motion=False,
):
    if old.keys() != data.keys():
        raise ValueError("Different products")
    out = {}
    for name, r in data.items():
        updated = old[name].copy()
        if (
            set(r["keys"]) != updated.keys()
            or r["images"].keys() != updated.keys()
            or len(r["keys"]) != len(updated)
        ):
            raise ValueError("Different photos")
        if r["records"]:
            active = choose(r["records"], starts, index, minimum, threshold, motion)
            for k, j in zip(r["keys"], active, strict=True):
                t, _, p = updated[k]
                if j >= 0 and (replace or not p):
                    h, a = r["images"][k][str(j)]
                    if not motion or p <= 1.2 * a:
                        updated[k] = [t, h, a]
        out[name] = updated
    return out


def single_group(old, data, groups, starts=("42", "7"), threshold=1.5, replace=True):
    if old.keys() != groups.keys():
        raise ValueError("Different collections")
    result = apply(old, data, starts, threshold=threshold, replace=replace, motion=True)
    for name, r in groups.items():
        if len(r["counts"]) > 1:
            result[name] = old[name].copy()
    return result


if __name__ == "__main__":
    data = read("site_balance")
    for s in ("42", "7"):
        old, _ = current(s)
        print(s, "prior", summarize(old))
        for starts in (("raw",), ("42", "7")):
            print(
                s,
                starts,
                "motion",
                summarize(apply(old, data, starts, threshold=1.5, motion=True)),
            )
            print(
                s,
                starts,
                "single",
                summarize(single_group(old, data, read("site_hide"), starts)),
            )
            for index in (0, 1):
                for minimum in (1.0, 1.5, 2.0, 3.0, 5.0):
                    for threshold in (1.0, 1.25, 1.5, 2.0):
                        rows = apply(old, data, starts, index, minimum, threshold)
                        print(s, starts, index, minimum, threshold, summarize(rows))
