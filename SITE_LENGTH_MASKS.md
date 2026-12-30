# Can the network learn two lengths from clear examples?

The [compact inventory](SITE_CONTRAST_INVENTORY.md) missed 89 of 137 logical screw bags in each run. Twelve of the seed 42 misses had masks larger than 50,000 pixels, while 77 were smaller. Large missing-part annotations have considerable influence on pooled Dice. The compact detector also has no explicit representation for long parts. We tested whether learning those parts can improve both pooled Dice and average overlap per defective photo.

## Finding training examples

The [length search](normal_parts/site_length_masks.py) scans bright regions at six brightness percentiles on healthy training photos. It removes thin fragments with a five-pixel opening and measures oriented bounding rectangles. Candidates must be at least 25 pixels long and more than 2.5 times as long as wide. The search looks for two distinct lengths that each appear once, within two pixels, on the same photo. It samples every sixth photo for this check and requires agreement on over half the sample.

| Product | Agreement | Result |
|---|---:|---|
| Juice bottles | 3.57% | Abstain |
| Breakfast boxes | 25.42% | Abstain |
| Screw bags | 68.33% | 56 and 82 pixels |
| Pushpins | 0% | Abstain |
| Splicing connectors | 1.67% | Abstain |

The search found 223 of 360 healthy bags with a clear pair. The two rectangles on each selected photo become automatic training labels. A convolutional network learns three pixel classes for background and the two lengths. It trains on flipped whole photographs for 450 updates. It receives no defective photos or real defect annotations. The pair assumption and region search are engineered. This experiment extends the compact inventory only when its count and type validation checks also pass.

## Deciding where to warn

For each of 60 healthy validation bags we add up the pixel probabilities of each length. These totals establish the normal ranges of overall coverage and the short component's share. A value outside either range triggers a review. The review only fills empty predictions.

A local warning marks pixels with more than 50% probability of either length combined. A low total can also mean a missing object. We tested marking the entire area where compact parts normally occur. To reduce overly broad warnings, we tried requiring a single connected region to account for at least 90% of the predicted part pixels before using that larger outline. Two touching components can still pass this check. A control replaces network predictions with bright rectangles assigned to the nearest learned length, keeping the coverage and connectivity checks.

## Test results on 341 bags

Pairs give seeds 42 and 7. Pooled scores include healthy false positives. Mean logical Dice gives each logical photo equal weight.

| Method | Logical Dice | Mean logical Dice | Overlaps out of 137 | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|
| Compact inventory | 68.319 / 69.048% | 28.186 / 28.186% | 48 / 48 | 2 / 1 |
| Local warning | 68.008 / 68.296% | 35.898 / 34.655% | 84 / 80 | 5 / 5 |
| Broad warning for low totals | 74.068 / 72.413% | 42.760 / 40.127% | 87 / 83 | 5 / 5 |
| Also require connectivity | 78.235 / 73.368% | 42.596 / 38.870% | 84 / 80 | 5 / 5 |
| Bright rectangles with connectivity | 68.319 / 69.048% | 28.186 / 28.186% | 48 / 48 | 2 / 1 |

Connectivity improves pooled Dice but loses three overlaps in each run compared with the broad warning. Compared with compact inventory alone it recovers 36 / 32 logical cases while adding 3 / 4 healthy alarms. Combined Dice rises from 58.961 / 62.331% to 67.332 / 66.044%. Structural Dice remains only 2.368 / 3.908%. This standalone inventory experiment falls short of all three targets. It leaves 53 / 57 logical cases without any overlap. The comparison used test feedback and cannot establish generalization.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) with the vision environment active.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_length_masks "${roots[@]}"
python -m unittest tests.test_site_length_masks tests.test_site_contrast_inventory tests.test_peak_set tests.test_site_mobile_material
```

Columns follow the methods in the table. The four arrays show pooled Dice, mean Dice, overlaps and healthy alarms. Discovery ran across all five collections. Only screw bags qualified for localization.
