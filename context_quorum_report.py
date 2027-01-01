"""Recount spatial votes against both initial inventory fits."""

from context_split_report import data, load, prior, revise, summary


def audit(rows, controls):
    for q in (2, 3, 4):
        core, grow = (rows.get(f"{kind}{q}", {}) for kind in ("core", "grow"))
        if core.keys() != grow.keys():
            raise ValueError("Missing growth")
        for key, (n, h, p) in core.items():
            total, hits, size = grow[key]
            if not (
                n == total
                and 0 <= h <= hits <= n
                and 0 <= p - h <= size - hits
                and p > 0
            ):
                raise ValueError("Inconsistent pixel growth")
            if key.startswith("audit/") and (
                n or not 0 <= int(key.split("/")[1]) < controls
            ):
                raise ValueError("Invalid healthy photo")
        if q > 2:
            for kind in ("core", "grow"):
                wider = rows.get(f"{kind}{q - 1}", {})
                for key, (n, h, p) in rows.get(f"{kind}{q}", {}).items():
                    total, hits, size = wider[key]
                    if n != total or h > hits or p - h > size - hits:
                        raise ValueError("Inconsistent quorum")


def results():
    saved = load("context_quorum.txt")
    if set(saved) != {"13", "31"}:
        raise ValueError("Missing pairing")
    records = {(p, f): r for f, p, _, r in data()}
    active = {
        p
        for p, f in records
        if all(records[p, i] and all(records[p, i][3].values()) for i in (0, 2))
    }
    if active != {"screw_bag"}:
        raise ValueError("Recheck eligible collections")
    controls = sum(records["screw_bag", 0][1][4:])
    bases = {seed: prior(seed) for seed in (42, 7)}
    for pairing, rows in saved.items():
        audit(rows, controls)
        for name, counts in rows.items():
            changes = {
                k: [1, d] for k, d in counts.items() if not k.startswith("audit/")
            }
            yield (
                pairing,
                name,
                len(counts) - len(changes),
                *(summary(revise(base, changes, 0)) for base in bases.values()),
            )


def growth_effects():
    """Compare grown masks to cores and omit the biggest gain as a sensitivity check."""
    for pairing, rows in load("context_quorum.txt").items():
        for seed in (42, 7):
            base = prior(seed)
            core, grown = (
                revise(
                    base,
                    {
                        k: [1, d]
                        for k, d in rows[name].items()
                        if not k.startswith("audit/")
                    },
                    0,
                )
                for name in ("core3", "grow3")
            )
            delta = {}
            for key, (n, h, p) in core.items():
                if (
                    not key.startswith("structural_anomalies/")
                    or grown[key] == core[key]
                ):
                    continue
                _, a, b = grown[key]
                delta[key] = 200 * (a / (n + b) - h / (n + p))
            biggest = max(delta, key=delta.get)
            yield (
                pairing,
                seed,
                biggest,
                round(delta[biggest], 2),
                sum(v > 0 for v in delta.values()),
                sum(v < 0 for v in delta.values()),
                summary(core)[5],
                summary({**grown, biggest: core[biggest]})[5],
            )


if __name__ == "__main__":
    for row in results():
        print(*row)
    for row in growth_effects():
        print(*row)
