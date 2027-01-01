# Finding a small defect inside a learned region

The [item count detector](SHARED_PORTIONS.md) could tell when an entire compartment was wrong. Its largest remaining structural errors included huge warnings on small defects. On one breakfast-box image the annotation covered 5,580 pixels and the first run marked 84,704. Another image had 363 damaged pixels and the detector marked 71,136 pixels without touching the actual defect. The counts here use the 640-pixel working resolution.

An average over a whole compartment can hide a small stain. An unusual average can also trigger a broad warning when every small patch still looks normal. We tested the two questions separately. Does a small patch look unlike anything seen in the corresponding healthy region? Is there enough local evidence to justify keeping a broad warning?

## Learning a reference for each material

We reuse the neural regions and eligibility check from the [material study](SHARED_BLENDS.md). We estimate local appearance from the first 96 healthy training images. The new comparison is statistical and adds no neural weights.

1. For each region, include nearby cells less than five grid units from the edge. Assign each cell to its closest region. These extra cells provide context around the boundary.
2. On a 160 by 128 grid, measure average color and three levels of texture. The texture measurements are log-transformed absolute differences from Gaussian blurs with standard deviations of 1, 3 and 7 pixels at the working resolution. Scale the three color channels by 1/32 and smooth all six measurements over three by three cells.
3. Draw 24,000 healthy examples with replacement per region. Store their six measurements in a nearest-neighbor tree. A new patch scores highly when even its closest match in that region is far away. The tree search uses an approximation tolerance of 0.3.
4. Smooth the distances over five by five cells. Divide each region's distances by its largest observed healthy validation distance. Require a value above 1.05 inside an original learned region to start a warning. Include connected cells above 0.5 even when they extend into the outer band.

The control allowing warnings to start in the outer band also flagged harmless boundary changes. The main model uses a fixed random sample seed of 42 for both neural training runs. We repeat the patch sampling with seed 7 separately.

## Choosing the outline

For a region with little internal variation, a large prediction can be reconsidered when the average patch distance stays within the healthy validation range. We define low variation as a training average of within-region feature standard deviations below 0.5. We clear the prior mask only under this rule when it covers over 30% of that region and its total area is less than 1.7 times the region's area. This can discard a real warning, including disconnected pixels elsewhere in the image.

A compact patch can replace a broad prediction if more than half of it overlaps the prediction, which must be more than three times its size. We also limit both areas relative to the discovered regions. A disk inscribed in the patch must cover more than half its area. This avoids shrinking a larger material change down to a thin interface. We skip this replacement if foreground coverage indicates an inventory vacancy.

Finally, when a discovered set still has the expected number of centers, we subtract disks with 1.1 times the learned median radius. Unexpected foreground that remains within the learned footprint can indicate an additional object or damaged surface. We keep connected pieces with an interior radius over 40% of the typical item radius, rounded to the nearest grid unit. Opening and dilation scale with the learned radius. This residual can replace a warning covering most of the item footprint. We retain the local patch warnings.

All thresholds and combination rules are engineered. Inspection of benchmark errors influenced these decisions. The method is a normal-only adaptation experiment on a development benchmark.

## Breakfast-box outcomes

Pairs show neural seeds 42 and 7. Both use the same test photos.

| Method | Logical Dice | Structural Dice | Combined Dice | Damaged photos with overlap out of 90 | Healthy alarms out of 102 |
|---|---:|---:|---:|---:|---:|
| Previous | 85.329 / 83.991% | 80.786 / 80.572% | 84.251 / 83.220% | 31 / 28 | 1 / 3 |
| Allow outer band to trigger | 85.764 / 84.437% | 82.323 / 82.094% | 84.945 / 83.921% | 49 / 43 | 3 / 5 |
| Start inside a learned region | 85.610 / 84.271% | 82.398 / 82.118% | 84.839 / 83.794% | 49 / 43 | 1 / 3 |
| Refine broad predictions | 86.070 / 84.692% | 85.375 / 86.744% | 85.918 / 85.217% | 49 / 43 | 1 / 3 |
| Add residual foreground | 86.070 / 84.692% | 87.544 / 86.945% | 86.432 / 85.269% | 49 / 44 | 1 / 3 |
| Resample references | 86.025 / 84.760% | 87.427 / 86.903% | 86.370 / 85.311% | 49 / 44 | 1 / 3 |

Both runs passed all three pooled breakfast-box targets, including after resampling. A paired replay found 18 / 16 newly overlapping damaged photos, no lost overlaps on defective photos and the same individual healthy alarms. Logical overlap moved from 75 / 74 to 75 / 76 of 83. Mean structural Dice per damaged photo rose from 24.366 / 22.408% to 41.945 / 38.180%. The detector still missed 41 / 46 damaged boxes completely. Large defects continue to dominate pooled Dice.

Only breakfast boxes qualified for this update. The two screw-bag and two pushpin logical and combined targets were already met. This brings the shared experimental inspector to seven of fifteen targets in both runs. Juice bottles and connectors still miss all three targets, while screw bags and pushpins still miss the structural target.

## Reproduction

Use the project environment and the same ordered collection roots.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_interiors_report verify "$seed" \
    "$JUICE_BOTTLE" "$BREAKFAST_BOX" "$SCREW_BAG" "$PUSHPINS" "$SPLICING_CONNECTORS"
done
```

The [seed 42](shared_interiors_final_42.txt) and [seed 7](shared_interiors_final_7.txt) reports list the training seed, collection, method, region count, logical Dice and overlap count, structural Dice and overlap count, combined Dice, healthy alarms and the mean logical and structural Dice per defective photo. Each run refits the eligibility and item discovery steps across five products. For collections with no eligible regions the report carries forward the previous pooled measurements without computing per-photo means. For eligible collections it checks the previous pooled values and counts after refitting. All variants predict before the test mask is read. Verification compares the printed results at three decimal places.
