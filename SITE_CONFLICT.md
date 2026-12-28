# Separating shaft warnings from torn packaging

On bag 014 the [previous detector](SITE_RECENTER.md) marked 2,464 pixels on a screw and a neighboring part. None overlapped the tear between the screws. On bag 040 it correctly highlighted part of the damage but also marked both ends of a different, intact screw.

## What changed

1. Check for an earlier circular warning accompanied by another region. Leave ambiguous cases, such as a pair of circular warnings, alone. Estimate the two usual shaft lengths from every eighth healthy training photo. Look for agreement on those lengths at three or more distinct brightness thresholds. If only one of the two warnings mostly overlaps such a shaft, keep the other warning.
2. In those conflicts, ask the [exterior network](normal_parts/site_exterior.py) whether background is visible deep inside the enclosure. Multiply its probability by the distance from the edge. Require a stronger peak than on any healthy validation photo. Take the connected positive region at the peak. Applying this check indiscriminately also found unrelated dark patches, including on logical bag 094.
3. Allow a margin around the visible opening because folded and stretched plastic can extend beyond exposed background. Also apply this when the previous mask already matches the detected opening exactly within the selected size range. Use the learned component scale with a larger margin for small openings.

The existing network learns exterior appearance from healthy photos. The checks for competing masks, length agreement, depth weighting and margin formula are engineered. Test errors informed these decisions. A normal length does not guarantee that the shaft itself is undamaged.

## Results on 341 bags

Pairs give seeds 42 and 7. Pooled scores include healthy false positives.

| Decision | Structural Dice (%) | Mean per damaged photo (%) | Complete misses of 82 |
|---|---:|---:|---:|
| Previous | 77.44 / 76.05 | 69.54 / 69.42 | 8 / 8 |
| Remove competing shaft warning | 78.54 / 76.80 | 70.00 / 69.71 | 8 / 8 |
| Check for exposed background | 78.91 / 77.14 | 70.01 / 69.72 | 7 / 7 |
| Include the surrounding margin | 79.70 / 77.92 | 71.86 / 71.50 | 7 / 7 |

Seven damaged photos improved in each run. All logical and healthy predictions were unchanged. On 040 the detector kept all 1,257 correct pixels while removing 1,515 and 1,620 incorrect pixels. On 014 the exposed core was only **one pixel and seven pixels**. Expanding it covered 706 and 744 of 1,165 annotated pixels. The apparent recovery depends heavily on approximate growth. It does not show that the network learned the entire tear outline.

Halving the growth margin gave 79.53% and 77.75% pooled structural Dice. Increasing it by half gave 79.47% and 77.68%. Across the five tested multipliers from 0.5 to 1.5, each run stayed above its previous score.

Refitting the exterior network and length estimates reproduced the weights, calibration limits and all three output masks on every bag for each seed. The replay uses cached earlier predictions and archived counts for the other four products. A fresh five-product run and independent blind evaluation are still needed for this stage. See the [five-product summary](FIVE_PRODUCT_PROGRESS.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --conflicts
python -m unittest tests.test_site_conflict
```
