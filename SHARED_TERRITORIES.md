# Finding repeated compartments without drawing a grid

The [mask selector](SHARED_CHOICE.md) could only choose among existing outlines. Neither candidate covered most logical pushpin defects. Comparing one patch with a fixed position is difficult when an item can move freely inside its compartment. The [earlier hybrid approach](SHARED_CELLS.md) searched for straight, regularly spaced bright dividers. Here we investigate whether a network trained on four other products can supply the regions directly.

## What the system learns

1. Freeze the [spatial encoder](SHARED_ATLAS.md) trained on healthy examples from the four source products. Apply its patch classifier at a finer 96 by 96 resolution to the first 96 healthy photos of the target product.
2. Average each visual group's probabilities across photos. In a compartment where items move around, the same background is often visible. Find separate areas where one group recurs. We try four fractions of each smoothed map's peak and retain the largest total area of similarly sized compact regions. No grid dimensions, product names or item coordinates are supplied.
3. Assign pixels between those regions to the closest detected region. This includes items near the edges. Estimate the usual background color from the median image inside the original regions. Otsu thresholding separates the typical interior from dissimilar borders for drawing an empty area.
4. Learn which colors indicate occupancy. At 192 by 192 resolution count colors in 512 bins per region. Give colors in the median image zero weight. Fit nonnegative weights by regularized least squares so each healthy region sums to one. One is a unit of normal content. The exercise cannot distinguish one object from a reliably present pair.
5. Reject the layout unless the training and validation totals separately have standard deviation below 0.1 and every total lies strictly between 0.5 and 1.5. If accepted, mark the interior for a total below 0.25. For a partial shortage from 0.25 to below 0.5 or an excess above 1.5, mark the pixels carrying positive weight. This avoids marking an entire compartment when some of a damaged item is visible.

The algorithm has explicit assumptions about compactness, repeated size, stable contents and appearance. The neural weights stay frozen on the target. Its healthy photos supply the layout and the fitted color weights. No real defect masks enter fitting. Reviewing benchmark failures informed development, so the results remain retrospective.

## Controls

We test k-means on the same source patch measurements and a network trained after shuffling the correspondence of positions. They use the same region and occupancy procedures. We also evaluate the learned territories without the color network and compare with painting the whole region for any shortage. On products with no accepted layout, the report uses the [previous transfer inspector](SHARED_PIGMENT.md) scores from its saved reports. The live inspector fits that fallback from images. Where a layout qualifies it replaces the regional outline and retains the fine color network.

## Pushpin results

Each pair shows seeds 42 and 7. A hit means at least one defective pixel was marked. Dice includes healthy false positives.

| Method | Accepted regions | Logical Dice | Structural Dice | Combined Dice | Logical hits / 91 | Damage hits / 81 | Healthy alarms / 138 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous transfer model | — | 3.96 / 4.81% | 5.76 / 3.65% | 4.25 / 4.60% | 14 / 20 | 36 / 35 | 10 / 8 |
| Shuffled correspondence | 0 / 0 | 3.96 / 4.81% | 5.76 / 3.65% | 4.25 / 4.60% | 14 / 20 | 36 / 35 | 10 / 8 |
| K-means | 15 / 15 | 86.82 / 86.78% | 46.46 / 46.77% | 86.32 / 86.28% | 78 / 78 | 38 / 37 | 5 / 6 |
| Neural regions alone | 15 / 15 | 86.48 / 86.58% | 25.12 / 25.05% | 85.82 / 85.91% | 78 / 78 | 12 / 12 | 0 / 0 |
| Paint all shortages as empty | 15 / 15 | 86.48 / 86.58% | 24.30 / 24.56% | 84.91 / 85.02% | 78 / 78 | 38 / 37 | 5 / 6 |
| Neural regions and color | 15 / 15 | 86.48 / 86.58% | 46.43 / 46.62% | 85.99 / 86.08% | 78 / 78 | 38 / 37 | 5 / 6 |

The simpler clustering control slightly outperformed the neural encoder. The result supports finding repeated areas and learning consistent contents. It does not show that the learned representation is uniquely responsible. Distinguishing partially present material from empty space improved structural Dice by about 22 points without changing hit counts. Structural Dice remains well below 85%.

Only pushpins passed the acceptance checks. Across the five products, mean combined Dice rose from 26.56 / 21.35% to 42.90 / 37.65%. Mean logical Dice reached 44.64 / 38.37% and mean structural Dice reached 25.47 / 24.25%. Each product gets equal weight. Logical hits rose from 165 / 173 to 229 / 231 of 561, structural hits rose from 124 / 126 to 126 / 128 of 432, and healthy warnings fell from 28 / 28 to 23 / 26 of 575.

The 13 logical misses of the standalone region detector were photos 062–069 and 076–080. These involve boundaries between compartments. A missing divider can leave normal amounts of material on both sides. A useful next test is to learn whether a boundary should be visible between adjacent regions.

## Quarter-turn check

We rotated the healthy target images by 90 degrees, rediscovered the regions and recalibrated their occupancy. The source encoder stayed fixed. Both runs found 15 regions before and after the rotation. We rotated each of the 310 test photos, reversed the predicted masks and compared them with the original predictions. This comparison excludes the fine color detector.

The first run produced 90 nonempty predictions in each orientation with 93.93% mean intersection over union. The second produced 90 before and 91 after with 92.02% mean intersection over union. Each mean includes photos where either prediction was nonempty. This measures agreement with the original orientation, not accuracy against human annotations.

## Reproduction

Run from the repository root with the five product paths in the order shown. Use write in place of verify to regenerate the archives. Each row gives the seed, target product, method, accepted region count, logical Dice, logical hits, structural Dice, structural hits, combined Dice and healthy alarms. Zero regions means the earlier transfer results were carried forward.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m normal_parts.shared_territories_report verify "$seed" /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
python -B -m normal_parts.shared_territories_rotation /data/pushpins /data/juice_bottle /data/breakfast_box /data/screw_bag /data/splicing_connectors
python -B -m unittest tests.test_shared_territories
```
