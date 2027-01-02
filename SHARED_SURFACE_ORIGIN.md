# Learning where material belongs

The [surface network](SHARED_SURFACE_EXTENT.md) trimmed two logical warnings when it tried to outline small patches of damage. On breakfast box 046, cereal and nuts had spilled around the fruit. The material itself looked familiar. Its position made it unusual.

Counting alone also failed. On box 068, four tightly packed fruits produced just two detected centers. The healthy inventory contained three. Fewer visible centers could mean missing items or several items touching. To distinguish these possibilities we measured how much of the compartment looked like familiar items.

## How it works

The same procedure checks every product. It requires an automatically discovered region with a stable item inventory and at least one separate material region. Only breakfast boxes qualified.

1. From the first 96 healthy training photos, use the existing inventory footprint and saturation segmentation to assign approximate labels for item pixels and spaces between items. Use pixels from disjoint learned material regions as a third class.
2. Train a small neural network on color and texture at several scales. Each training photo supplies 1,024 samples per class. The classifier receives no product names, compartment coordinates or anomaly masks.
3. Within the inventory footprint, group connected pixels with a probability above 0.5 of coming from another region. Sum their probabilities per group. Also sum the probabilities of familiar item pixels across the footprint. Set separate limits using the largest group and largest item total observed on healthy training and validation photos.
4. Add unusually strong groups to local predictions. If an earlier warning covers more than half the compartment, replace it with the more precise groups. Skip this check when warnings outside the footprint cover more than a tenth of the footprint's area.
5. On a previously blank photo, mark the whole inventory footprint when familiar items occupy more space than in any healthy example **and** fewer centers are visible than expected. This detects a conflict between two measurements. It cannot say exactly how many items are present.

The classifier learns appearance from automatically generated labels. Region selection, grouping, thresholds for replacing warnings and the rule combining area and centers remain hand-designed.

## What changed on 275 breakfast boxes

Every pair shows seeds 42 and 7. Mean logical Dice gives each of the 83 logical photos equal weight. Pooled scores also penalize false alarms on healthy photos.

| Decision | Logical Dice | Mean logical Dice | Logical hits | Structural Dice | Healthy alarms of 102 |
|---|---:|---:|---:|---:|---:|
| Previous | 86.107 / 84.730% | 76.229 / 75.039% | 76 / 78 | 87.883 / 87.268% | 1 / 3 |
| Add foreign material | 86.249 / 84.831% | 78.122 / 76.024% | 79 / 78 | 87.883 / 87.268% | 1 / 3 |
| Also narrow broad warnings | 86.857 / 85.362% | 78.594 / 76.520% | 79 / 78 | 87.883 / 87.268% | 1 / 3 |
| Also flag excessive area alone | 86.189 / 84.764% | 79.704 / 77.681% | 79 / 79 | 78.482 / 80.081% | 3 / 5 |
| **Require excessive area and fewer centers** | **87.805 / 86.336%** | **79.704 / 77.681%** | **79 / 79** | **87.883 / 87.268%** | **1 / 3** |

Combined Dice rose from 86.541 / 85.375% to 87.837 / 86.602%. The final check changed five and four logical photos. It preserved every healthy and physical prediction. Area alone incorrectly marked two healthy boxes in each run, and it put large masks on small physical defects.

- Box 046 went from 3,095 / 1,659 correct pixels to 4,818 / 4,895 out of 7,438.
- Box 045 shows a tradeoff. The first run reduced the warning from 84,704 to 4,824 pixels. It retained 4,796 of 10,735 correct pixels. Precision improved but coverage fell.
- Box 068 accounted for the entire increase from the local rule to the final rule, 0.948 / 0.974 percentage points of pooled logical Dice. Both runs highlighted 84,364 of 86,422 annotated pixels. The first run already had a small overlap from the material check alone, for the wrong reason.
- Both runs still missed logical photos 006, 012, 013 and 048. The same 29 / 38 damaged boxes remain completely missed.

The large contribution of one photo limits the evidence for the occupancy rule. Benchmark failures guided development. Both runs evaluated the same photos. Independent testing remains necessary.

## Reproduction

Run from the repository root with the five local datasets.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_surface_origin_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
```

The command regenerates the prior inspector for eligible products. During development we reused previous masks reconstructed from stored crop responses and verified the scores against the previous report. A separate replay retrained the classifier on saved regions and recounted pixels with a separate implementation of the decision rules. Other products retain archived scores after checking eligibility on healthy photos.

The [seed 42](shared_surface_origin_42.txt) and [seed 7](shared_surface_origin_7.txt) reports list logical Dice, logical hits, structural Dice, physical hits, combined Dice and healthy alarms. Recomputed rows append mean structural Dice, the number of misplaced physical warnings, and mean logical Dice.
