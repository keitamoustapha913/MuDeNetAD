"""Replay learned composition checks after the confirmed variant detector."""

import numpy as np

from .extent_mass_results import read
from .site_fine_results import details, summarize
from .site_hide_results import consensus
from .site_hide_results import current as original
from .site_mix import choose


def current(seed):
    old, area = original(seed)
    return consensus(old, read("site_hide")), area


def apply(old, data, seed, index, margin=1.0, both=False, replace=False):
    if old.keys() != data.keys():
        raise ValueError("Different collections")
    result = {}
    for name, r in data.items():
        keys = r["keys"]
        n = r["n"]
        if (
            len(set(keys)) != len(keys)
            or set(keys) != old[name].keys()
            or r["images"].keys() != old[name].keys()
        ):
            raise ValueError("Different photos")
        flags = np.ones(len(keys), bool)
        for method in ("42", "7") if both else (seed,):
            values = np.asarray(r["scores"][method])
            if (
                n < 2
                or values.shape != (n + len(keys), 4)
                or not np.isfinite(values).all()
            ):
                raise ValueError("Invalid scores")
            flags &= values[n:, index] > margin
        updated = old[name].copy()
        for key, flag in zip(keys, flags, strict=True):
            t, _, p = old[name][key]
            if flag and (not p or replace):
                updated[key] = [t, *r["images"][key][seed + "_" + str(index)]]
        result[name] = updated
    return result


def combined(old, data, margin=1.5):
    candidates = {s: apply(old, data, str(s), 0, margin, True) for s in (42, 7)}
    result = {}
    for name, r in data.items():
        choices = choose(
            *(np.asarray(r["scores"][str(s)])[r["n"] :, 0] for s in (42, 7)), margin
        )
        result[name] = {
            k: candidates[s][name][k] if s else old[name][k]
            for k, s in zip(r["keys"], choices, strict=True)
        }
    return result


def spatial(old, data, discovery, margin=1.5):
    from .site_route import candidate

    if old.keys() != discovery.keys():
        raise ValueError("Different collections")
    result = combined(old, data, margin)
    for name, (info, *_) in discovery.items():
        if (
            candidate(
                info["separation"], info.get("validation", 0), info.get("stable", 0)
            )
            != "spatial"
        ):
            result[name] = old[name].copy()
    return result


if __name__ == "__main__":
    data = read("site_mix")
    for seed in ("42", "7"):
        old, _ = current(seed)
        print(seed, "prior", *summarize(old))
        for index in range(4):
            for both in (False, True):
                for margin in (1, 1.25, 1.5):
                    rows = apply(old, data, seed, index, margin, both)
                    print(seed, index, both, margin, *summarize(rows))
                    if both and margin == 1.25:
                        details(rows)

        for margin in (1, 1.25, 1.5):
            out = combined(old, data, margin)
            print(seed, "combined", margin, *summarize(out))
            if margin == 1.5:
                details(out)

        selected = spatial(old, data, read("site_set"))
        print(seed, "spatial", *summarize(selected))
        details(selected)
