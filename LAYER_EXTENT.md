# How much material is missing?

The [earlier bottle model](MODE_TRACKS.md) often outlined the entire liquid when only a strip was missing. A label could also hide the true liquid level. We tested whether normal examples alone could teach a classifier to separate the two sides of the boundary.

## What the model learns

The starting point is the region whose appearance varies across normal product variants. The detector follows its longer axis and finds the end with more room between the region and the product outline. This identifies a likely unfilled area without a supplied height or direction.

A small neural network learns from the colors inside that area and inside the varying region. The previous tracker finds moving patches, which are excluded from the measurement. Each visible cross section votes for material or empty space. The detector chooses the single split that best agrees with these votes. It highlights the visible strip between the expected and observed boundaries. Missing or displaced patch warnings take priority.

The split assumes one dominant transition and an elongated region. The sampling scheme, exclusion rule and tolerance multiplier are hand-designed. Only juice bottles qualified through the [existing five-product search](MODE_ISLANDS.md). The other four products keep the [previous predictions](BRIDGE.md).

## Calibration and controls

The first version estimated the median boundary and maximum deviation from 54 normal validation photos. At seed 7 it added six alarms on good bottles. The revised fit uses all 335 training and 54 validation examples for this range and flags deviations exceeding 1.5 times the observed maximum. The classifier still trains only on the training set.

The surface control replaces broad appearance warnings with the visible material region after excluding tracked patches. This can hide defects inside the patches themselves. We compare it separately from the boundary correction.

## Results

| Measurement | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Bottle logical Dice | 72.20% → 82.33% | 71.70% → 81.40% |
| Bottle mean logical Dice per photo | 59.41% → 73.92% | 60.45% → 73.50% |
| Bottle complete logical misses | 29 → 17 | 26 → 18 |
| Bottle complete physical misses | 62 → 60 | 67 → 65 |
| Good bottle alarms | 0 → 0 | 1 → 1 |
| Five-product logical Dice | 82.70% → 84.41% | 82.59% → 84.23% |
| Five-product structural Dice | 43.57% → 43.78% | 40.20% → 40.32% |
| Five-product combined Dice | 77.75% → 79.20% | 77.27% → 78.65% |

Both fits measured a maximum normal deviation of 17 pixels. The wider tolerance removed the six additional good-photo alarms but increased complete logical misses from 11 at each seed in the first version to 17 and 18.

Combining the surface control and boundary correction reached 87.02% and 86.05% bottle logical Dice. It also left 20 and 21 complete logical misses and 69 and 71 complete physical misses. We retained the boundary correction alone to preserve coverage of individual defects. Two separate fits produced byte-identical compressed reports for each seed.

## Reproduction

Run `python -m normal_parts.layer_extent_results` to replay the archived pixel counts. To refit the eligible collection, create an empty output directory, then run the following with the dataset root containing train, validation and test.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.layer_extent_check ~/Downloads/juice_bottle OUTPUT_DIR
python -m normal_parts.layer_extent_results OUTPUT_DIR
```

This experiment uses the development benchmark. Test errors informed the design and calibration choice. The replay measures the effect of replacing saved predictions, with no new blind test.
