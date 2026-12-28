# Which pixels on a moving part describe its surroundings?

After the [displacement check](SITE_DISPLACEMENT.md), three broad logical bottle warnings remained. The previous region was fixed in the aligned bottle. It covered paper that moved into the region and missed liquid revealed by the movement. An empty bottle also needs a different outline from one whose fruit picture conflicts with the liquid.

## What the model learns from healthy photos

We reuse the discovered material groups, moving parts and aligned product silhouette. The new stage requires all groups to be represented in both healthy splits. It takes the following steps without product names or supplied label coordinates.

1. Align the moving part independently in each of 335 training and 54 validation photos. Assign each photo to the nearest learned material color using the surrounding core.
2. Subtract the average training patch and then each patch's median color residual. This reduces the influence of lighting across the paper. Estimate one average residual patch per group.
3. At a sampled training position, compare the observed color with all group references at that same position. Add color noise using the measured spread of the training offsets. A shared network with 24 hidden units scores the three absolute channel differences for each group. Cross-entropy rewards assigning the largest score to the observed material group.
4. On healthy validation photos, average the probability assigned to the correct group at each position, giving each group equal weight. Otsu thresholding separates strong and weak evidence. Discard regions at or below chance and regions touching the patch border.

An earlier classifier could predict the group from small differences across the paper. It selected 8,809 and 8,373 of 11,009 pixels. With color correction, local references and border filtering, the final masks selected 1,482 and 1,477 pixels. Several changes contributed. The selected pixels had mean correct-group probabilities of 82.57% and 82.59% on the same validation photos used for selection. These are descriptive measurements.

## How a warning changes

The previous neural identity check must find a conflict with a reliably located part. Only warnings at least as large as the learned material area qualify. We retain the section of the silhouette between the ends of the learned material along its long axis, then remove each visible tracked frame. An unreliable secondary match or no overlap with the warning preserves the original prediction.

If the core color is within the largest healthy distance to a group center, we add the informative part pixels at the observed position. An unfamiliar core leaves only the exposed surface marked. This rule excluded the fruit picture on the empty bottle. The outline construction, distance cutoff, gates and border filter are engineered. A printed design that extends to the edge or a second simultaneous defect could be missed.

## Comparison

We checked the incoming areas on all 330 test bottles. For the three qualifying photos we reconstructed the aligned support and verified the area and annotation intersection against the preceding counts. Matching counts do not guarantee identical pixel locations. The replay retained previous records on the other four collections.

| Logical bottle | Previous | Exposed surface | Also add high variation | Also add distance-based evidence | Also add neural evidence, 42 / 7 |
|---|---:|---:|---:|---:|---:|
| 028 | 70.78% | 93.65% | 93.65% | 93.65% | 93.65 / 93.65% |
| 120 | 72.19% | 91.15% | 91.78% | 92.08% | 92.09 / 92.10% |
| 140 | 72.41% | 91.27% | 91.96% | 92.20% | 92.21 / 92.22% |

The three additions are separate comparisons against the exposed surface. The variation control uses the existing moving-part variation mask. The distance control uses a diagonal Gaussian score with the same references and validation selection as the network. Most improvement came from tracking the exposed surface. The neural version reduced the total number of incorrect pixels by only 16 and 32 compared with distance scoring across the five products. Two changed fruit pictures provide little evidence for preferring the neural scorer.

| Metric, seeds 42 / 7 | Previous | With neural evidence |
|---|---:|---:|
| Bottle logical Dice | 84.11 / 84.24% | 85.03 / 85.16% |
| Bottle combined Dice | 84.45 / 84.52% | 85.25 / 85.32% |
| Five-product logical Dice | 91.53 / 91.52% | 91.67 / 91.65% |
| Five-product combined Dice | 91.12 / 91.09% | 91.25 / 91.21% |
| Mean combined Dice per defective photo | 80.28 / 80.00% | 80.34 / 80.07% |

All 15 pooled goals still pass. No healthy or structural predictions changed. The development process used benchmark errors. A fresh complete run and independent blind evaluation remain open.

## Reproduction

```bash
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --motif
python -m unittest tests.test_site_motif tests.test_site_displacement tests.test_site_blend tests.test_site_imprint
```

Expected sorted JSON count digests for `motif_neural` follow the [exposure convention](SITE_EXPOSURE.md#fresh-five-product-verification).

| Seed | SHA-256 |
|---|---|
| 42 | `aaffef55460288d7a8fb9e09143123d39562fadfbb4d3483a6d7277b913269da` |
| 7 | `cb89b41d85ce07aec47c63d47d901611ad2b0484cfbe609fea3f0e163195b0bf` |
