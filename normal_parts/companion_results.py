"""Replay only after checking coverage of every accepted reference location."""

from pathlib import Path

from .local_hollow_results import ARCHIVE, baseline, describe, fill_silent, pooled, read


def verify(rows, records):
    for name, old in rows.items():
        if (
            name != "breakfast_box"
            and fill_silent(old, records[name], "full_disk") != old
        ):
            raise ValueError(f"Missing companion evaluation for {name}")


def compare(rows, records, trial):
    old = rows["breakfast_box"]
    for offset, record in trial.items():
        original = records["extent" if offset == "0" else "repeat"]
        if record["limits"]["cutoffs"] != original["limits"]:
            raise ValueError("Reference detector did not reproduce")
        for seed in ("42", "7"):
            single = fill_silent(old, record, "single" + seed)
            if single != fill_silent(old, original, seed):
                raise ValueError("Reference masks differ")
            for mode in ("single", "solo", "paired"):
                new = fill_silent(old, record, mode + seed)
                print(
                    offset,
                    mode,
                    seed,
                    describe(new),
                    describe(pooled(rows | {"breakfast_box": new})),
                    {k: v for k, v in new.items() if v != single[k]},
                )


if __name__ == "__main__":
    records = read(ARCHIVE)
    trial = read(Path("normal_parts_companion.json.xz"))
    for seed in [1042, 42]:
        rows = baseline(seed)
        verify(rows, records)
        compare(rows, records, trial)
