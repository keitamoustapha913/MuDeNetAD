"""Replay count warnings on the same broad outline as the shortage experiment."""

from pathlib import Path

from moving_evidence_audit import baseline, load, measurement, trials


def audit(rows, exchange, evidence):
    keys = {"42_0", "42_1", "7_0", "7_1"}
    eligible = {p: (n, row) for p, n, row in exchange if row is not None}
    if (
        len(rows) != len(eligible)
        or {r[0] for r in rows} != eligible.keys()
        or eligible.keys() != evidence.keys()
    ):
        raise ValueError("Different product coverage")
    for p, n, row in rows:
        prior_n, prior = eligible[p]
        shortage, table, area = evidence[p]
        if (
            n != prior_n
            or row[:4] != prior[:4]
            or row[3] != len(table)
            or set(row[4]) != keys
            or set(prior[4]) != keys
        ):
            raise ValueError("Different search or model coverage")
        for key, result in row[4].items():
            seed = key.split("_")[0]
            confirmed = set(shortage["rank"][1]) & set(shortage[seed + "_1"][1])
            previous = prior[4][key][2]
            raw, trusted = result[-2:]
            if not set(trusted) <= set(raw):
                raise ValueError("Inconsistent confidence filter")
            for alerts in (previous, raw, trusted):
                if len(alerts) != len(set(alerts)) or not set(alerts) <= table.keys():
                    raise ValueError("Invalid photo")
            for name, flags in (
                ("exchange", set(previous)),
                ("balance", set(raw)),
                ("trusted", set(trusted)),
                ("union", confirmed | set(trusted)),
            ):
                yield p, key, name, measurement(table, area, flags)


if __name__ == "__main__":
    ref = baseline(Path("paired_fresh_42.txt").read_text().splitlines())
    evidence = {
        p: (methods, table, area)
        for p, methods, table, area in trials(
            load("moving_evidence_results.txt"),
            load("moving_footprint_results.txt"),
            ref,
        )
    }
    for p, key, name, scores in audit(
        load("moving_balance_results.txt"),
        load("moving_exchange_results.txt"),
        evidence,
    ):
        logical, physical, combined = scores
        print(
            p,
            key,
            name,
            logical[2],
            physical[2],
            combined[3],
            *(round(x, 3) for x in (logical[0], logical[1], combined[0])),
        )
