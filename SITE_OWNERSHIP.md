# Which component do two marks belong to?

The [earlier pair network](SITE_AFFINITY.md) learned from examples selected within 1.25 estimated radii of a common center. A pair just across that boundary could never enter the favored training group. This experiment replaces the cutoff with a continuous estimate from healthy training images.

## Learning the spread of marks

Each candidate mark has distances to the visible component centers found by the existing landmark detector. We estimate the spread by averaging squared distances to the nearest center across all training pair endpoints. For each endpoint we take the softmax of negative squared distances divided by this spread. Nearby centers get more weight. A mark between two centers can contribute to both.

The dot product of the two membership vectors estimates how much the endpoints share a component. Reordering centers or rescaling all coordinates leaves the weights unchanged. We still give greater sampling weight to separated marks with consistent color along the line between them. The sampling rule multiplies shared membership by squared separation and squared minimum color range.

This changes training only. At inspection the network still scores every candidate pair from its spacing, color and distances to the discovered centers. The preceding detector still supplies the candidates and an outline scale. Only breakfast boxes provided this component model in the five-product replay.

## What changed

We compared assigning each mark to its nearest center with allowing fractional membership. For each upstream run we held the landmark detector, split network and calibration photos fixed. We trained the pair scorer with seeds 42, 7, 13 and 99.

| Earlier stages | Nearest center only | Fractional membership |
|---|---|---|
| Seed 42 | 052 recovered in 1 of 4 fits and 056 in all four | Both 052 and 056 recovered in all four |
| Seed 7 | Both 053 and 056 recovered in all four | Both 053 and 056 recovered in all four |

The seed 42 response for 052 came within 1% of the threshold in one fractional fit. The exact outline of 056 varied. The coverage result is stronger than the evidence for precise boundaries.

Compared with the fixed training radius, the standard seed 42 fit reduced the prediction on box 056 from 1,540 to 1,375 pixels while retaining 408 correct pixels. Dice rose from 29.15% to 30.98%. The other two pair seeds 7 and 13 with the same upstream fields retained the larger outline. The standard seed 7 run had no change in per-photo counts.

We refit the pair scorer and recomputed its inputs on the 118 and 124 previously empty photos. Earlier predictions and fields for the seed comparison were cached. Mean structural Dice per damaged breakfast box was 52.01% and 49.66%. Both five-product replays passed all 15 pooled targets. Without the extra healthy calibration photos, seed 7 would have added one healthy warning.

The training comparison also tried thresholding the distribution of distances and changing the weighting of separation and color. The benchmark informed these choices. The improvement is small and needs an independent test.

## Reproduction

Run the earlier comparison using --affinity and this version using --ownership. Both start from the masks before the split decision. Compare affinity_reserved with ownership_reserved.

```sh
python -m unittest tests.test_site_affinity
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --ownership
```
