# Do appearance groups improve industrial localization?

The [movement control](MOVING_GROUPS_CONTROL.md) separated two distinct colors at changing positions. We tested the same grouping algorithm on 1,568 photographs. Each product gets a fresh fit from its own healthy training images. The detector receives neither a product identifier nor coordinates for any component.

## What the network sees

Each cell spans about 12 pixels per side. We use average color, color variation and brightness detail. A small neural encoder assigns eight membership probabilities. The moving version recomputes them from each photograph. A fixed control uses the mean training membership at each location.

Each group contributes its share of the image and weighted moments of appearance and position. The second network hides a whole group's summary, then predicts it from the other seven. We also evaluate a control predicting the training average. A group raises an alarm when its error exceeds the maximum for that group on healthy validation images. Each cell takes the alarm of its strongest group. We resize the binary grid to the annotation resolution before counting pixels.

The term inventory here means coverage and feature statistics. Multiple similar components can share the same group. Coverage alone cannot determine how many separate objects are present.

## Standalone results

Pooled Dice values are percentages, with seed 42 followed by seed 7. Healthy alarms contribute false pixels to both types of Dice.

| Product | Moving logical | Moving structural | Moving combined | Moving healthy alarms | Fixed logical | Moving logical using training mean |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 23.59 / 23.00 | 15.39 / 13.39 | 22.79 / 21.65 | 17 / 9 | 20.81 / 24.78 | 32.42 / 29.59 |
| Breakfast box | 33.89 / 34.43 | 19.69 / 21.21 | 32.29 / 32.84 | 0 / 0 | 36.94 / 35.36 | 38.64 / 33.14 |
| Screw bag | 0.15 / 0.11 | 3.58 / 1.60 | 0.28 / 0.39 | 1 / 6 | 14.57 / 3.50 | 3.58 / 2.57 |
| Pushpins | 14.51 / 21.56 | 0.22 / 0.23 | 9.00 / 11.83 | 91 / 45 | 19.20 / 15.24 | 14.16 / 18.74 |
| Splicing connectors | 18.69 / 17.85 | 10.46 / 9.86 | 16.81 / 15.64 | 0 / 4 | 67.52 / 65.16 | 6.22 / 4.86 |

The strongest conditional result came from fixed connector groups. Even there the logical target was missed. On screw bags moving groups performed especially poorly. A color group may extend over several objects and include background reflections. The main inspector is unchanged.

## Testing shared information

Soft assignment lets the hidden group and visible groups use some of the same pixels. The coverage fractions also sum to one, so the other fractions determine the missing one. In a separate control we give each cell exclusively to its strongest group and remove the explicit coverage fraction from the summaries. This changes two factors together. Spatial moments can still provide information about the missing region.

| Product | Exclusive moving logical Dice | Exclusive fixed logical Dice |
|---|---:|---:|
| Juice bottle | 23.04 / 21.47 | 21.16 / 18.13 |
| Breakfast box | 33.67 / 32.23 | 40.51 / 37.23 |
| Screw bag | 1.16 / 4.41 | 8.21 / 9.41 |
| Pushpins | 25.23 / 27.09 | 25.59 / 19.01 |
| Splicing connectors | 14.90 / 15.90 | 53.95 / 52.29 |

No standalone variant passed any of the pooled targets. In particular, changing membership alone did little to resolve object quantities in bags. We need to test whether independently selectable pieces can express better outlines before training another inventory predictor.

## Reproduction

Pass the five roots described in [inventory setup](LIVE_INVENTORY.md). The [soft](moving_groups_results.txt) and [exclusive](moving_disjoint_results.txt) records include all nonempty prediction triples. The audit reconstructs the scores including healthy false positives and checks coverage against the seed 42 reference.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m moving_groups_check "$@" > /tmp/soft-groups.txt
python -B -m moving_groups_check --disjoint "$@" > /tmp/exclusive-groups.txt
python -B -m moving_groups_audit five_fresh_42.txt /tmp/soft-groups.txt /tmp/exclusive-groups.txt
python -B -m unittest tests.test_moving_groups tests.test_masked_pool tests.test_masked_exchange
```
