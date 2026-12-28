# Which positions are involved in an inventory error?

The [previous detector](SITE_FURROW.md) highlighted an entire compartment in breakfast boxes 054, 056 and 057. Each contained the usual number of fruits, but the less common type appeared twice. Either copy might be the unwanted one. The new comparison keeps both implicated positions and clears the position occupied by the other type.

## Learning from healthy sets

The [moving component search](SITE_INTERIOR.md) found three centers in 345 of 351 healthy training boxes and all 62 validation boxes in both starts. We use the most frequent count and require at least 95% agreement in each split. Only breakfast boxes supplied an eligible surface across the five collections.

Two networks answer different questions.

1. **What type is each item?** The [inventory objective](SITE_ASSORTMENT.md) encourages a confident binary split of interior color and texture with consistent counts across photographs. The most common split was two and one. It appeared in 61 of 62 complete validation boxes in each start. Randomly regrouping the same training components reduced agreement to 18 and 14 of 62. The detector requires a nonempty minority, unequal counts, at least 95% validation agreement and a better result than shuffled training.
2. **Which position does each item occupy?** A small network maps coordinates to as many possible positions as the learned count. Its training objective encourages each position to appear once per healthy photograph, and each center to receive one confident assignment. The network receives unordered centers with small random displacements. Evaluating it at each pixel yields a map of the positions. Neither network receives fruit names, ordered slots or supplied coordinates.

The two axes share a scale equal to the square root of the average coordinate variance. Standardizing them separately stretched a narrow compartment and led to unstable partitions. The second start then gave three distinct labels on only 326 of 345 complete training groups.

## Does grouping matter?

Each pair follows training starts 42 and 7. The last column compares position maps after matching the arbitrary output labels to maximize pixel agreement inside the learned envelope.

| Position training | Distinct on 345 training groups | Distinct on 62 validation groups | Agreement with shared scale |
|---|---:|---:|---:|
| Shared scale | 345 / 345 | 62 / 62 | 100% / 100% |
| Separate axis scales | 345 / 326 | 62 / 61 | 96.21% / 58.27% |
| Regroup centers across photos | 23 / 76 | 6 / 14 | 39.67% / 44.65% |
| Rotate coordinates 90 degrees and refit | 345 / 345 | 62 / 62 | 99.10% / 98.62% |

The rotation check transforms detected centers and query coordinates. It does not test discovery on rotated photographs. Distinct predictions measure count consistency, and several different partitions could satisfy that objective.

## When can an outline change?

The optional `--role-map` comparison follows `--furrow`. We take the convex hull of training centers and expand it by the learned component scale. A single connected warning must cover at least 90% of this region and at least 90% of that warning must lie inside it. The model requires a complete group with distinct positions and more minority items than expected, with both types still present. It only removes pixels from that warning. Unrelated alerts stay intact.

The position network extends one component scale beyond the region so the old warning does not leave a thin border. The nearest-center control uses the same component classifier, eligibility and connected warning. Only the assignment of pixels differs.

Four of 102 healthy test boxes had a spurious minority surplus in each run. They had no qualifying broad warning. Using this classifier as an independent alarm would be unsafe. The decision to localize all copies of the overrepresented type, the search geometry and the overlap criteria are engineered. Test errors informed development.

## Five-product replay

We refit both networks and screened the preceding counts. Only three photos per start passed the necessary area and inventory checks. We used the earlier region masks of 81,872 and 81,984 pixels, checking their areas and intersections against the recorded counts. Matching counts cannot prove pixel identity. Annotations were used to evaluate the replay. The live evaluator takes its prior directly from the preceding detector.

| Logical Dice per box | Previous | Nearest center | Learned position |
|---|---:|---:|---:|
| 054 | 70.11% / 70.11% | 88.14% / 87.96% | 89.13% / 89.26% |
| 056 | 77.20% / 77.20% | 90.98% / 90.98% | 91.58% / 91.84% |
| 057 | 75.77% / 75.77% | 89.43% / 89.43% | 89.47% / 89.50% |

| Measurement | Previous | Nearest center | Learned position |
|---|---:|---:|---:|
| Box pooled logical Dice | 87.23% / 87.18% | 87.87% / 87.81% | 87.89% / 87.84% |
| Mean logical Dice per box | 83.58% / 83.44% | 84.13% / 83.98% | 84.15% / 84.01% |
| All products pooled logical Dice | 91.06% / 91.04% | 91.20% / 91.19% | 91.21% / 91.19% |
| All products pooled combined Dice | 90.70% / 90.66% | 90.83% / 90.79% | 90.83% / 90.80% |

The learned map reduced false positive plus false negative pixels by 72,748 and 73,242. The nearest-center control accounted for 71,348 and 71,139 of those reductions. Structural and healthy counts were unchanged. All 15 pooled goals still pass. This is a retrospective result over three changes. A fresh complete run and blind evaluation remain open.

## Reproduction

```bash
python -m normal_parts.site_role_map_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --role-map
python -m unittest tests.test_site_role_map tests.test_site_furrow tests.test_site_interior tests.test_site_assortment tests.test_peak_set
```

Expected SHA-256 digests of the sorted JSON count dictionaries for `role_learned`, using the [exposure verification](SITE_EXPOSURE.md#fresh-five-product-verification) convention.

| Seed | Replay digest |
|---|---|
| 42 | `de10f362852467f1b96ec7b9b3c886d3bf99308a6b7ef4f8080dd43d4244f759` |
| 7 | `16ce01256188462759a7cbc5a0b68ce7ee1c2cd5dc2997156f1af82aec681625` |
