"""Audit span alarms, per-part masks and grayscale link predictions."""

import base64
import gzip
import json
from pathlib import Path

from .shared_live_report import load, metrics, report
from .shared_transfer_report import read as transfer
from .shared_transfer_report import selected as previous


def archive(name, seed):
    data = gzip.decompress(
        base64.b64decode(Path(f"shared_{name}_{seed}.txt").read_bytes())
    )
    p, s, rows = json.loads(data)
    if s != seed:
        raise ValueError("Wrong seed")
    return p, rows


def read(seed):
    base = previous(*transfer(seed))
    original, routes = load(seed)
    p, faces = archive("face", seed)
    q, links = archive("bridge", seed)
    if p != q or routes[p] != "span" or faces.keys() != base[p].keys():
        raise ValueError("Wrong collection")
    if links.keys() != {
        k for k, (event, _, _) in faces.items() if event in ("absent", "conflict")
    }:
        raise ValueError("Missing events")
    for k, (e, prior, opts) in faces.items():
        if prior != original[p][k]:
            raise ValueError("Different prior")
        if k in links and links[k][:2] != [e, prior]:
            raise ValueError("Different bridge prior")
        for v in [*opts.values(), *links.get(k, [None, None, {}])[2].values()]:
            h, a = v[-2:]
            if not 0 <= h <= min(prior[0], a):
                raise ValueError("Invalid overlap")
    return base, p, faces, links


def replay(base, p, faces, links, method="adaptive", bridge="aug5"):
    from .shared_bridge import visible_link
    from .shared_face import select_face

    out = {name: r.copy() for name, r in base.items()}
    for k, (event, (n, _, _), opts) in faces.items():
        choice = select_face({key: a for key, (_, a) in opts.items()}, event, method)
        if choice:
            out[p][k] = [n, *opts[choice]]
        if k in links and bridge in links[k][2]:
            width, color, h, a = links[k][2][bridge]
            if visible_link(width, color):
                out[p][k] = [n, h, a]
    return out


if __name__ == "__main__":
    for s in (42, 7):
        d = read(s)
        for method in (
            "neural_full",
            "nearest_full",
            "nearest_local",
            "product_local",
            "adaptive",
        ):
            r = report(replay(*d, method, None))
            print(s, method, metrics(r["products"][d[1]]))
        for link in ("plain5", "aug2", "aug5", "aug8"):
            r = report(replay(*d, bridge=link))
            print(s, link, r["passed"], metrics(r["products"][d[1]]), metrics(r["all"]))
