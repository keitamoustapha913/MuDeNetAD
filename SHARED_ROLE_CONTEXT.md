# Can learned appearance groups move?

The [tile experiment](SHARED_CONTEXT_TILES.md) compared regions at fixed coordinates. That can penalize a healthy object for moving. This experiment asks whether knowing how much of a visual pattern is present helps predict where an anomaly lies.

## What the network learns

The [appearance encoder](normal_parts/shared_atlas.py) learns 16 groups from recurring colors and textures in 96 healthy training photos per product. The same network runs on all five collections. Each cell on a 32 by 32 grid gets a probability for each group. A group can represent part of an object, background or several similar objects. Its total probability measures coverage, not an object count.

For each group we estimate its expected map by blending healthy reference photos. Four methods select the references.

- **Mean** averages every reference equally.
- **Amount** learns which other groups predict the target group's total coverage.
- **Uniform** compares the other groups in a four by four grid of regions with equal weights.
- **Learned** uses that regional grid and learns how much each other group should influence selection.

The [relationship network](normal_parts/shared_context_tiles.py) uses the normal variation and correlations of the group measurements. It is trained to predict held-out measurements from healthy examples. Each group has zero direct weight in selecting its own references. Probabilities within a cell sum to one, so other groups can still contain indirect information. This is a test of statistical relationships, not proof of semantic reasoning.

## Two ways of drawing a defect

**Map** compares observed and predicted probabilities at each cell. **Size** compares overall coverage for each group. It highlights observed locations for excess coverage and predicted locations for shortages. Both use squared differences between square roots. The second method ignores a pure relocation that preserves total coverage when the reference is fixed.

Each method scales cell errors by the mean healthy validation error plus 0.025. Each calibration photo is excluded from its own mean. The alarm requires more total excess above the 99th percentile than any healthy validation photo. All thresholds and the choice of grid are experimental design decisions.

## Results across 1,568 test photos

The table holds the learned regional reference selection fixed. Each pair shows seeds 42 and 7. A hit means at least one annotated pixel was highlighted.

| Scoring | Logical hits / 561 | Damage hits / 432 | Healthy alarms / 575 |
|---|---:|---:|---:|
| Map | 85 / 103 | 40 / 38 | 31 / 36 |
| Size | 106 / 122 | 65 / 89 | 3 / 12 |

| Product | Logical Dice, map | Logical Dice, size | Logical hits, size |
|---|---:|---:|---:|
| Juice bottle | 25.841 / 31.531% | 40.755 / 40.524% | 46 / 49 of 142 |
| Breakfast box | 48.189 / 46.507% | 42.700 / 41.972% | 49 / 56 of 83 |
| Screw bag | 0.000 / 0.000% | 0.040 / 3.415% | 2 / 5 of 137 |
| Pushpins | 1.380 / 2.021% | 48.355 / 50.359% | 9 / 12 of 91 |
| Splicing connectors | 6.448 / 4.954% | 0.000 / 0.000% | 0 / 0 of 108 |

Coverage improved the aggregate hit counts and reduced false alarms in both runs. The pushpin gain in pooled Dice came with fewer logical hits than map scoring (15 / 21). The learned weighting also provided only a small advantage over uniform weighting for pushpin size scoring (47.571 / 48.715%). No single rule won across all products. Connector failures illustrate why the system still needs spatial information.

The most direct next test for screw bags is to separate repeated instances of the same appearance and measure whether their counts stay stable on healthy validation images. Coverage can remain similar when one small part replaces another.

This is a standalone retrospective comparison. All five collections supplied training photos, and benchmark failures informed development. The main inspector and its results are unchanged.

## Reproduction

The [report](shared_role_context_scores.txt) lists seed, collection, reference method, scoring method, mean healthy validation error, logical Dice and hits, structural Dice and hits, combined Dice and healthy alarms. Dice is in percent. The two error functions have different scales.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_role_context verify \
  ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
  .artifacts/five/pushpins .artifacts/five/splicing_connectors
```
