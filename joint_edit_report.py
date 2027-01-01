"""Recount changes on the direct joint baseline including unchanged surface additions."""

import base64
import json
import zlib
from pathlib import Path

from normal_parts.live_evaluate import report
from outline_edit_report import compare, show
from spill_object_report import starting

METHODS = tuple(m + s for m in ("local", "vote", "match") for s in ("_42", "_7", ""))


def recount(old, deltas):
    n, h, p = old
    if not p or not n or not deltas.keys() <= set(METHODS):
        raise ValueError("Unexpected routing")
    result = {}
    for method, values in deltas.items():
        a, j, b, k = values
        if not all(type(v) is int for v in values) or not (
            0 <= j <= min(a, n - h)
            and 0 <= k <= min(b, h)
            and b - k <= p - h
            and p + a > b
            and a + b
        ):
            raise ValueError("Invalid edit")
        parent = (
            method.replace("vote", "local")
            if method.startswith("vote")
            else method.replace("match", "vote")
        )
        parents = [parent] if parent != method else []
        if "_" not in method:
            parents.extend((method + "_42", method + "_7"))
        for source in parents:
            x, y, z, t = deltas.get(source, [0] * 4)
            if j > y or a - j > x - y or k > t or b - k > z - t:
                raise ValueError("Vote exceeds source")
        result[method] = [n, h + j - k, p + a - b]
        result[method + "_grow"] = [n, h + j, p + a]
        result[method + "_trim"] = [n, h - k, p - b] if p > b else old
    for suffix in ("_42", "_7", ""):
        _, ht, pt = result.get("vote" + suffix + "_trim", old)
        _, hg, pg = result.get("match" + suffix + "_grow", old)
        merged = [n, ht + hg - h, pt + pg - p]
        if merged != old:
            result["asymmetric" + suffix] = merged
    return result


def load(base):
    data = {}
    for i in range(5):
        raw = Path(f"joint_edit_{i}.txt").read_text().strip()
        name, size, rows = json.loads(
            zlib.decompress(base64.b64decode(raw, validate=True))
        )
        if (
            name in data
            or size != len(base[name])
            or not rows.keys() <= base[name].keys()
        ):
            raise ValueError("Unexpected collection")
        data[name] = {k: recount(base[name][k], v) for k, v in rows.items()}
    if data.keys() != base.keys():
        raise ValueError("Missing collection")
    return data


def counts(stats):
    return [
        [sum(s[kind][i] for s in stats.values()) for i in range(3)]
        for kind in next(iter(stats.values()))
    ]


if __name__ == "__main__":
    base = starting()
    data = load(base)
    print("original", show(report(base)["all"]))
    for suffix in ("", "_trim", "_grow"):
        for method in METHODS:
            mode = method + suffix
            result, stats = compare(base, data, mode)
            print(mode, show(result["all"]), result["passed"], counts(stats))

    for mode in ("asymmetric_42", "asymmetric_7", "asymmetric"):
        result, stats = compare(base, data, mode)
        print(mode, show(result["all"]), result["passed"], counts(stats))
        for name, group in result["products"].items():
            print(name, show(group))
