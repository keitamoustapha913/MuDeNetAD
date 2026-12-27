"""Recount independently trained region membership warnings."""

import numpy as np

from .extent_mass_results import read
from .site_density import broad
from .site_fine_results import summarize
from .site_focus_results import apply as focus
from .site_focus_results import current as prior


def current(seed):
    rows, areas = prior(seed)
    return focus(
        rows, read("site_focus_sliding"), read("site_hide"), False, True, (3, 5)
    ), areas


def apply(old, data, seed, threshold, ratio, mode="all"):
    if old.keys() != data.keys():
        raise ValueError("Different collections")
    result = {}
    for name, r in data.items():
        updated = old[name].copy()
        if r:
            if (
                set(r["keys"]) != updated.keys()
                or r["images"].keys() != updated.keys()
                or len(r["keys"]) != len(updated)
            ):
                raise ValueError("Different photos")
            values = np.minimum(
                np.asarray(r["scores"]["42"]), np.asarray(r["scores"]["7"])
            )
            for k, v in zip(r["keys"], values, strict=True):
                t, _, p = updated[k]
                h, a = r["images"][k][seed + "_" + str(ratio)]
                if v.max() > threshold and (
                    mode == "all"
                    or mode == "shrink"
                    and p > a
                    or mode == "blank"
                    and not p
                ):
                    updated[k] = [t, h, a]
        result[name] = updated
    return result


def absolute(old, data, seed, method="full"):
    if old.keys() != data.keys():
        raise ValueError("Different collections")
    out = {}
    for name, r in data.items():
        updated = old[name].copy()
        if r:
            if (
                len(r["keys"]) != len(updated)
                or set(r["keys"]) != updated.keys()
                or r["images"].keys() != updated.keys()
            ):
                raise ValueError("Different photos")
            both = (np.asarray(r["active"]["42"]) & np.asarray(r["active"]["7"])).any(1)
            for k, flag in zip(r["keys"], both, strict=True):
                h, p = r["images"][k][seed + "_" + method]
                if flag and p:
                    updated[k] = [updated[k][0], h, p]
        out[name] = updated
    return out


def adaptive(old, data, seed, groups):
    if old.keys() != groups.keys():
        raise ValueError("Different groups")
    full = absolute(old, data, seed, "full")
    local = absolute(old, data, seed, "local")
    for name, r in data.items():
        if len(groups[name]["counts"]) > 1:
            local[name] = old[name].copy()
        elif r:
            big = broad(r["scores"]["42"], r["scores"]["7"], r["active"][seed])
            for k, flag in zip(r["keys"], big, strict=True):
                if flag:
                    local[name][k] = full[name][k]
    return local


if __name__ == "__main__":
    data = read("site_density")
    for s in ("42", "7"):
        old, _ = current(s)
        print(s, "prior", summarize(old))
        print(s, "adaptive", summarize(adaptive(old, data, s, read("site_hide"))))
        for method in ("full", "local"):
            print(s, method, summarize(absolute(old, data, s, method)))
        for mode in ("all", "shrink", "blank"):
            for t in (1.0, 1.25, 1.5, 2.0, 3.0, 4.0):
                for ratio in (0.5, 0.75, 1.0):
                    rows = apply(old, data, s, t, ratio, mode)
                    print(s, mode, t, ratio, summarize(rows))
