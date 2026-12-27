"""Learn whether a measured pair resembles a synthetic inventory change."""

import numpy as np
import torch
from torch import nn


def encode(records, reference):
    scores = np.float32([r[0] for r in records])
    spans = np.float32([r[1][:2] for r in records])
    order = spans.argsort(1)
    ordered = np.take_along_axis(spans, order, axis=1)
    signal = np.take_along_axis(scores[:, :2], order, axis=1)
    return np.column_stack(
        ((ordered - reference) / np.ptp(reference), signal, scores[:, 2])
    )


def simulate(records, seed):
    """Substitute one measured length or perturb it relative to the learned gap."""
    rng = np.random.default_rng(seed)
    values = np.asarray(records, dtype="f")
    spans = values[:, 1, :2]
    reference = np.median(np.sort(spans, axis=1), axis=0)
    gap = np.ptp(reference)
    if gap <= 0:
        raise ValueError("No distinguishable lengths")
    clean = values[(abs(np.sort(spans, axis=1) - reference) < gap * 0.25).all(1)]
    if not len(clean):
        raise ValueError("No reliable pairs")
    fake = clean[rng.integers(len(clean), size=2048)].copy()
    i = np.arange(len(fake))
    j = rng.integers(2, size=len(fake))
    shift = rng.choice([-1, 1], len(fake)) * rng.uniform(0.4, 1.3, len(fake)) * gap
    fake[i, 1, j] = np.where(i % 2 == 0, fake[i, 1, 1 - j], fake[i, 1, j] + shift)
    return reference, fake


def reliability(validation, observations, seed):
    reference, fake = simulate(validation, seed)
    clean = encode(validation, reference)
    center = clean.mean(0)
    spread = clean.std(0).clip(0.1)

    def transform(records):
        return torch.from_numpy(
            ((encode(records, reference) - center) / spread).astype("f")
        )

    x, y = transform(validation), transform(fake)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        network = nn.Sequential(
            nn.Linear(x.shape[1], 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.006)
        for _ in range(400):
            pos = y[torch.randint(len(y), (64,))]
            neg = x[torch.randint(len(x), (64,))]
            logits = network(
                torch.cat((pos, neg)) + 0.06 * torch.randn((128, x.shape[1]))
            )
            loss = (
                nn.functional.softplus(-logits[:64]).mean()
                + nn.functional.softplus(logits[64:]).mean()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            return network(transform(observations)).flatten().numpy(), network(
                x
            ).flatten().numpy()


def combine(run, seed):
    """Prefer a dense outline for likely changes and retain prior alarms elsewhere."""
    keys = sorted(run["details"])
    scores, val = reliability(
        run["validation"], [run["details"][k] for k in keys], seed
    )
    result = {}
    for name, cutoff in [
        ("max", val.max()),
        ("p95", np.quantile(val, 0.95)),
        ("equal", 0),
    ]:
        rows = {}
        for key, score in zip(keys, scores, strict=True):
            base = run["methods"]["extra"][key]
            candidate = run["methods"]["dense"][key]
            if candidate[2] and score > cutoff:
                base = candidate
            rows[key] = base
        result[name] = rows
    return result


if __name__ == "__main__":
    import json
    import lzma

    from .extent_vote import report
    from .logical_scan_results import summarize

    with lzma.open("normal_parts_extent_dense.xz") as f:
        data = json.load(f)
    for name, s, k, prior in report():
        if k != 3:
            continue
        run = data[name][s]
        for method, rows in {
            "prior": prior,
            **run["methods"],
            **combine(run, int(s)),
        }.items():
            m = summarize(rows)
            print(
                s,
                method,
                *[
                    round(m["logical_anomalies"][z], 2)
                    for z in ("dice", "mean", "misses")
                ],
                m["clean"],
                round(m["combined"]["dice"], 2),
            )
