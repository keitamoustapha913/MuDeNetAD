# When should a warning cover only part of a region?

The [earlier region checks](SITE_REGION_PRESENCE.md) missed 17 logical breakfast boxes in both runs. Some substitutions preserved a full compartment. In other cases the inspector correctly identified a compartment but highlighted all of it for a small patch of misplaced food. We tested the two problems separately.

## Is something missing from the mixture?

For each automatically discovered material region we sample 2,048 interior locations. A network learns six groups of patches from good examples. We compare a training objective that balances groups across the collection with one that also encourages comparable shares inside each image. A shortage means that a group's share dropped below half its smallest healthy share. Groups with a healthy minimum at or below 0.0001 are ignored for shortages. A surplus exceeds the largest healthy share.

These checks apply only if the previous detector produced an empty mask. Shortage and balanced use the first and second networks respectively. Surplus requires the second network to find both a shortage and an excess in the same region. Consensus requires both networks to find a shortage. Refined adds the [existing shrink check](normal_parts/site_shrink.py) to prior warnings while keeping consensus for blank predictions.

## How much of the region changed?

We reuse the neural classifier trained to predict a patch's region of origin. For each location we compare its current probabilities with their healthy training averages. We exclude the background and the region's own class. A locally averaged rise above 0.5 for other materials identifies possible intrusions. We take the largest connected patch and require it to exceed the largest example in healthy training and validation. We only reconsider warnings that exactly cover a single learned region.

- **Transfer** takes the smaller outline whenever eligible.
- **Retained** also requires mean probability above 0.5 for the original material in the remainder.
- **Compact** further requires a patch smaller than half the region and ordinary variation outside it. We measure the share of remaining locations where the smoothed increase exceeds 0.3 and compare it with the healthy maximum for the region.
- **Gain** learns to predict the change in Dice from choosing the smaller outline. It accepts a positive prediction.
- **Cautious** requires the predicted gain to exceed the 95th percentile of overestimation on simulated validation examples, floored at zero.

The last two options replace the retention and compactness rules. We simulated 1,600 changes to the classifier outputs from healthy training photos and 400 on validation photos per seed. We sampled material from another discovered region to simulate local replacement, complete replacement, an otherwise empty compartment and widespread mixing. We skip cases without both a proposed patch and a remainder. A small network uses eight measurements of area, material confidence and local changes to estimate how much the smaller outline would help. The validation margins were 12.72 and 13.52 Dice points. They describe the simulations and carry no guarantee on real defects.

## Reproduction

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --transfer
python -m unittest tests.test_site_region_mixture tests.test_site_region_transfer
```

The command includes all earlier controls. Use `--mixture` alone to stop before the outline comparison. Each pair below gives seeds 42 and 7. Pooled scores count false alarms on healthy photographs. Complete misses have no overlap with the annotation.

## Across all five products

| Option | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean logical Dice per photo (%) | Logical misses of 561 | Healthy alarms of 575 |
|---|---:|---:|---:|---:|---:|---:|
| classic | 79.77 / 80.05 | 41.67 / 41.91 | 74.52 / 74.56 | 68.36 / 68.46 | 53 / 50 | 34 / 35 |
| shortage | 80.04 / 80.17 | 39.17 / 39.13 | 74.50 / 74.41 | 69.89 / 69.88 | 42 / 40 | 38 / 40 |
| balanced | 79.94 / 80.61 | 40.33 / 41.58 | 74.65 / 75.12 | 69.52 / 69.87 | 45 / 40 | 37 / 36 |
| surplus | 80.26 / 80.50 | 41.67 / 41.91 | 74.97 / 75.00 | 69.23 / 69.43 | 47 / 43 | 34 / 35 |
| consensus | 80.05 / 80.53 | 40.93 / 41.58 | 74.83 / 75.04 | 69.52 / 69.73 | 45 / 41 | 36 / 36 |
| refined | 80.35 / 80.85 | 40.93 / 41.58 | 75.07 / 75.30 | 69.81 / 70.04 | 45 / 41 | 36 / 36 |
| transfer | 80.61 / 81.47 | 37.57 / 37.92 | 74.96 / 75.54 | 69.92 / 70.45 | 45 / 41 | 36 / 36 |
| retained | 81.10 / 81.58 | 39.69 / 38.54 | 75.58 / 75.69 | 70.40 / 70.58 | 45 / 41 | 36 / 36 |
| compact | 81.10 / 81.58 | 41.24 / 41.93 | 75.76 / 76.05 | 70.40 / 70.58 | 45 / 41 | 36 / 36 |
| gain | 81.09 / 81.58 | 39.92 / 39.64 | 75.62 / 75.81 | 70.40 / 70.58 | 45 / 41 | 36 / 36 |
| cautious | 81.03 / 81.58 | 41.24 / 41.62 | 75.71 / 76.02 | 70.36 / 70.58 | 45 / 41 | 36 / 36 |
| compact_surplus | 81.31 / 81.55 | 41.99 / 42.27 | 75.91 / 76.01 | 70.11 / 70.28 | 47 / 43 | 34 / 35 |
| cautious_surplus | 81.25 / 81.55 | 41.99 / 41.96 | 75.87 / 75.98 | 70.07 / 70.28 | 47 / 43 | 34 / 35 |

The last two options substitute surplus for consensus when the original prediction is empty. They keep the same shrink check for existing warnings. The surplus requirement avoids the additional healthy alarms in these runs, at the cost of two more logical misses per run. Both combinations still miss 248 of 432 damaged photos. We prefer cautious_surplus for further neural comparisons because it learns the outline decision and improves all three pooled scores over classic in both runs without extra healthy alarms. The engineered compact_surplus comparison performs slightly better overall.

## Breakfast boxes alone

| Option | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean logical Dice per photo (%) | Logical misses of 83 | Healthy alarms of 102 |
|---|---:|---:|---:|---:|---:|---:|
| classic | 71.52 / 72.19 | 49.99 / 51.76 | 65.60 / 66.52 | 58.63 / 58.96 | 17 / 17 | 6 / 5 |
| shortage | 73.39 / 73.42 | 44.74 / 45.58 | 66.26 / 66.63 | 69.00 / 68.56 | 6 / 7 | 10 / 10 |
| balanced | 72.83 / 75.14 | 47.10 / 50.98 | 66.56 / 68.91 | 66.50 / 68.49 | 9 / 7 | 9 / 6 |
| surplus | 73.95 / 74.54 | 49.99 / 51.76 | 67.47 / 68.38 | 64.53 / 65.53 | 11 / 10 | 6 / 5 |
| consensus | 73.26 / 74.78 | 48.38 / 50.98 | 67.12 / 68.62 | 66.50 / 67.53 | 9 / 8 | 8 / 6 |
| refined | 74.49 / 76.09 | 48.38 / 50.98 | 67.95 / 69.52 | 68.46 / 69.60 | 9 / 8 | 8 / 6 |
| transfer | 75.18 / 78.63 | 42.73 / 44.81 | 66.91 / 69.97 | 69.18 / 72.42 | 9 / 8 | 8 / 6 |
| retained | 77.53 / 79.15 | 46.38 / 45.95 | 69.49 / 70.63 | 72.43 / 73.28 | 9 / 8 | 8 / 6 |
| compact | 77.53 / 79.15 | 49.08 / 52.09 | 70.21 / 72.06 | 72.43 / 73.28 | 9 / 8 | 8 / 6 |
| gain | 77.52 / 79.15 | 46.82 / 47.99 | 69.64 / 71.12 | 72.42 / 73.28 | 9 / 8 | 8 / 6 |
| cautious | 77.27 / 79.15 | 49.08 / 51.55 | 70.05 / 71.94 | 72.15 / 73.28 | 9 / 8 | 8 / 6 |
| compact_surplus | 78.41 / 78.98 | 50.74 / 52.91 | 70.65 / 71.85 | 70.46 / 71.28 | 11 / 10 | 6 / 5 |
| cautious_surplus | 78.14 / 78.98 | 50.74 / 52.37 | 70.49 / 71.73 | 70.19 / 71.28 | 11 / 10 | 6 / 5 |

On box 046 the smaller outline improved logical Dice by 59.29 and 59.07 percentage points over refined. Cautious improved eight and nine logical outlines. In the first run it left a useful correction on 076 unused. In the second it narrowed structural defects 083 and 085 too aggressively, losing 13.45 and 15.25 points. These are widespread mixtures that can look like localized replacements. Mean structural Dice per damaged box for cautious_surplus was only 20.07% and 20.71%.

## Scope and evidence

The five-product mixture run reproduced all 888 previously printed control rows. We kept compressed predictions in memory for 1,568 photos per seed. Only breakfast boxes activated the repeated material regions. We replayed the extra outline comparisons on that collection and carried the unchanged counts for the other four products into the five-product audit. The original hybrid scores are separate.

No product names, hand-drawn compartment coordinates or real defect annotations enter these new classifiers. The simulation design, region proposal thresholds and comparisons reflect retrospective investigation of benchmark errors. The two runs share test photos. Bottles, boxes and bags still fall short of the individual logical target in this standalone detector. An independent test remains necessary.
