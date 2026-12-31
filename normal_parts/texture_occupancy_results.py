"""Recount missing material in a learned textured region."""

import argparse
import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from .material_regions_results import summarize_rows
from .mobile_ridge_results import extend
from .multi_vacancy_results import annotations
from .row_partner_results import partner_rows

METHODS = ("median", "wide", "connected", "boundary", "guarded")


def compare(base, record, seed):
    if record is None:
        return {k: (t, [m[-1]] * (len(METHODS) + 1)) for k, (t, m) in base.items()}
    if set(record) != {"42", "7"}:
        raise ValueError("Missing occupancy seed")
    run = record[str(seed)]
    if not 0 <= run["agreement"] <= 1 or not 0 < run["region"]:
        raise ValueError("Invalid normal area")
    if run["agreement"] < 0.75:
        if "images" in run:
            raise ValueError("Ineligible material classifier")
        return {k: (t, [m[-1]] * (len(METHODS) + 1)) for k, (t, m) in base.items()}
    if not 0 <= run["limit"] <= 1 or any(r[0] > 1 for r in run["images"].values()):
        raise ValueError("Invalid missing fraction")
    if run["images"].keys() != run["connected"].keys():
        raise ValueError("Incomplete connected area controls")
    rows = extend(base, run)
    for key, (t, m) in rows.items():
        candidates = run["connected"].get(key, [m[0], m[0]])
        if len(candidates) != 2 or any(
            type(h) != int or type(a) != int or not 0 <= h <= min(t, a)
            for h, a in candidates
        ):
            raise ValueError("Invalid connected area counts")
        m.extend([m[0], m[0]] if m[0][1] else candidates)
        proposal = run["images"].get(key)
        m.append(m[-1] if proposal and proposal[0] > 1.5 * run["limit"] else m[0])
    return rows


_partners = ContextVar("partner_records", default=None)


@contextmanager
def using_partners(records):
    """Replay the downstream chain with alternate row predictions in this context."""
    token = _partners.set(records)
    try:
        yield
    finally:
        _partners.reset(token)


def occupancy_rows(truth, seed, records):
    prior = _partners.get()
    if prior is None:
        prior = json.loads(Path("normal_parts_row_partner_results.json").read_text())
    if records.keys() != truth.keys():
        raise ValueError("Product set changed")
    for p, base in partner_rows(truth, seed, prior):
        yield p, compare(base, records[p], seed)


def report(truth, seed, records):
    return summarize_rows(occupancy_rows(truth, seed, records), METHODS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    truth = annotations(args.roots)
    archive = json.loads(
        Path("normal_parts_texture_occupancy_results.json").read_text()
    )
    for seed in (42, 7):
        for product, groups in report(truth, seed, archive).items():
            for group, methods in groups.items():
                print(seed, product, group, json.dumps(methods))
