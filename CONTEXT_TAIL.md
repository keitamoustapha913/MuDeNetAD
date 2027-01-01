# Detecting damage on the thin end of a component

The [fragment experiment](CONTEXT_COMPLETION.md) handles breaks that substantially reduce the colored area. Other physical defects leave this area intact. The aligned median of healthy components showed a narrow, less colorful extension beyond the colored body. We trained a network to estimate how much of that extension is missing.

## Training and calibration

The component reference determines which columns contain the extension. The detector samples a nine-row by seventeen-column intensity patch on this collection. A random cut selects the last columns. One third of each training batch stays intact. The remaining examples either shift the selected columns vertically or replace them with values sampled from the outer rows. The target identifies the affected columns. We compare a dense network with a convolutional network that shares weights along the extension.

We sum missing-column probabilities and require the sum to exceed the highest healthy validation value. A second check weights each probability by the fraction of expected material below the learned brightness cutoff. Finally we reject the proposal if the expected extension falls partly outside the cell. The border added during alignment can look like missing material. We introduced these checks after inspecting benchmark false alarms, so the results are retrospective.

## What changed on 310 pushpin photographs?

Each pair shows seeds 42 and 7. Only empty predictions after the inventory and fragment checks can change.

| Method | Structural Dice | Mean Dice per damaged photo | Damaged photos with overlap | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous | 51.49 / 51.10% | 24.02 / 24.01% | 28 / 29 | 0 / 0 |
| Shift selected columns | 51.05 / 51.16% | 24.31 / 24.36% | 29 / 30 | 6 / 0 |
| Replace selected columns | 52.52 / 51.72% | 31.44 / 26.98% | 39 / 34 | 7 / 3 |
| Also check brightness | 52.96 / 52.19% | 31.44 / 28.13% | 39 / 36 | 3 / 1 |
| Also require full visibility | 52.60 / 51.72% | 28.82 / 26.33% | 35 / 33 | 0 / 0 |
| Shared convolution with both checks | 51.71 / 51.33% | 24.82 / 24.80% | 29 / 30 | 0 / 0 |

We selected the dense replacement model with both checks to preserve the healthy decisions. This sacrificed overlap on four and three damaged photographs compared with brightness alone. Pooled logical Dice held at 93.39% and combined Dice reached 92.81 / 92.80%. Despite these high pooled values, 46 and 48 of the 81 damaged photos still received no correct overlap. The grid search, axis orientation and checking order remain engineered. The [hybrid detector](FIVE_PRODUCT_PROGRESS.md) is unchanged.

## Reproduce

Use the [local environment](LIVE_INVENTORY.md). The audit replays counts for earlier predictions. The verifier independently fits the [combined inspector](context_cell_damage.py), obtains masks directly from photographs, then compares per-photo annotation area, predicted area and overlap against the staged counts. These checks do not prove exact pixel identity.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m context_tail_check .artifacts/five/pushpins | cmp - context_tail_results.txt
python -B -m context_tail_audit
python -B -m context_cell_damage_verify .artifacts/five/pushpins
python -B -m unittest tests.test_context_tail tests.test_context_completion tests.test_context_cells tests.test_context_pairs
```

The two fresh fits reproduced all three counts for every test photograph at both seeds, covering 620 comparisons.
