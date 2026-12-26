"""Reconcile the new paired path inspector with all five verified product results."""

import json
from pathlib import Path

from .connection_results import run
from .fragment_progress import summarize_products, verified_rows
from .patch_balance_results import read
from .repair_audit import change


def updated_rows(root):
    rows = verified_rows(root)
    old = read(root / "normal_parts_junction_live.json.xz")
    new = run(root, root / "normal_parts_connection_live.json.xz", return_rows=True)
    if new.keys() != rows.keys():
        raise ValueError("Unpaired connector fits")
    product = "splicing_connectors"
    for s, images in new.items():
        if rows[s][product] != old[s][product]["images"]:
            raise ValueError("Connector baseline changed")
        rows[s][product] = images
    return rows


def progress(root):
    rows = updated_rows(root)
    report = summarize_products(rows)
    old = read(root / "normal_parts_junction_live.json.xz")
    report["changes"] = {
        s: change(old[s]["splicing_connectors"]["images"], p["splicing_connectors"])
        for s, p in rows.items()
    }
    return report


if __name__ == "__main__":
    print(json.dumps(progress(Path(".")), allow_nan=False))
