# Can the network learn when familiar parts appear too often?

The [patch matcher](SITE_PATCH_MATCH.md) can explain any number of copies of an object with the same reference patch. We tested whether global counts help a shared classifier recognize inconsistent combinations. These counts describe the area covered by recurring appearances. Several patches can belong to the same physical part.

## What the classifier receives

The [inventory experiment](normal_parts/site_patch_inventory.py) learns two vocabularies of 16 and 64 patch types using the six standardized appearance measurements. Each uses 12 rounds of nearest-center assignment and averaging on up to 32,768 randomly sampled healthy patches. We fix the vocabulary sampling seed at 42. Every photograph becomes a 32 by 32 grid of type IDs for each vocabulary.

For each type we estimate how often it occurs at each location, its average count per photo, and how its count varies alongside other types. A positive count deviation is evidence for an extra type where that type currently appears. A missing type cannot directly identify its location. We spread the evidence for its absence according to where it usually appeared in the healthy reference photos.

We train four versions in sequence, adding evidence at each stage. All versions have 26 input channels. Disabled channels contain zeros so the initial weights and training batches match within each seed.

1. Both kinds of patch match from the preceding study.
2. Local and global frequency of the observed type, transformed with a negative logarithm.
3. Count deviations divided by their training standard deviation with a floor of one, including projected deficits.
4. Conditional deviations given the other counts. We invert the training count covariance plus an identity matrix, multiply the centered counts by this inverse, and scale each result by the square root of the corresponding inverse diagonal entry as a divisor. Both count stages use the inverse hyperbolic sine to compress extreme values.

The zeroed baseline uses a different input width from the original 14-channel matcher and therefore has different initial weights. The healthy reference splits, synthetic edits, cross-product training, validation thresholds and outline growth follow the previous experiment. The target product contributes healthy reference and calibration images. Its examples are excluded from classifier fitting.

## Results across five held-out products

Pairs show seeds 42 and 7. Pooled Dice includes healthy false positives. Mean Dice weights each defective photograph equally.

| Cumulative evidence | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice (%) | Overlaps out of 993 | Healthy alarms out of 575 |
|---|---:|---:|---:|---:|---:|---:|
| Matching | 32.43 / 31.06 | 15.30 / 17.90 | 30.14 / 29.41 | 12.67 / 11.72 | 217 / 203 | 22 / 12 |
| Frequencies | 36.04 / 35.75 | 10.63 / 13.04 | 31.89 / 32.25 | 14.83 / 13.98 | 283 / 260 | 39 / 27 |
| Counts | 36.24 / 36.46 | 11.03 / 12.83 | 32.08 / 32.40 | 15.65 / 15.00 | 296 / 274 | 39 / 25 |
| Conditional counts | 38.43 / 39.41 | 14.77 / 13.56 | 34.74 / 35.20 | 16.50 / 16.02 | 309 / 291 | 26 / 24 |

| Product | Matching combined Dice (%) | Frequencies | Counts | Conditional counts |
|---|---:|---:|---:|---:|
| Juice bottle | 56.58 / 54.99 | 54.78 / 53.73 | 57.94 / 56.85 | 55.45 / 57.14 |
| Breakfast box | 43.76 / 43.20 | 48.87 / 49.45 | 48.59 / 49.54 | 47.44 / 48.72 |
| Screw bag | 0.47 / 0.23 | 0.39 / 1.00 | 0.43 / 0.81 | 1.50 / 1.34 |
| Splicing connectors | 33.16 / 28.24 | 37.62 / 36.30 | 34.55 / 33.97 | 36.82 / 39.12 |
| Pushpins | 0.69 / 1.01 | 12.00 / 12.80 | 12.81 / 14.44 | 28.18 / 25.84 |

Including relationships between counts improved pooled logical Dice over counts alone in both runs. Compared with matching alone, the full network gained 61 / 60 logical overlaps and 31 / 28 structural overlaps. It flagged four and twelve additional healthy photos. The top tenth of the grid captured less of the structural defect area on average, dropping from 59.09 / 58.26% to 54.69 / 51.92%. The extra input therefore has a measurable cost. These results remain separate from the hybrid detector.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_patch_inventory "${roots[@]}"
python -m unittest tests.test_site_patch_inventory tests.test_site_patch_match tests.test_site_transfer_residual tests.test_site_spectral_context
```

## Verification and alarm trade-offs

We refit every classifier from cached input features across all 40 combinations of evidence, product and seed. Per-image counts and budgeted recalls matched exactly. Mean combined Dice improved over the equal-width matching control by 3.83 / 4.30 points. Paired 95% percentile intervals were [2.78, 4.92] and [3.18, 5.40] using 4,000 resamples of the 993 defective photos with replacement and seed 42. The conditional stage alone gained 0.85 / 1.02 points over ordinary counts with intervals [0.34, 1.42] and [0.32, 1.72]. These intervals describe variation among familiar photos. They do not measure transfer to another factory.

On pushpins the full classifier overlapped 42 / 37 of 91 logical defects compared with two per run for matching. However, 22 healthy pushpin trays triggered alarms in each run, accounting for most false alarms across all five products. Only one of 137 logical screw bags had any overlap per run. A larger area of one texture can reflect either a larger part or more parts. A direct test of counting individual objects is still needed.

Run the additional comparison with `python -m normal_parts.site_patch_inventory "${roots[@]}" --regions`. It refits the full classifier. For each eight-connected region with positive logits we sum those logits, optionally dividing by the square root of the region area. Each score must exceed its own healthy validation maximum. We also combine the ordinary peak and unnormalized sum predictions.

| Rule | Combined Dice (%) | Mean combined Dice (%) | Defects overlapped | Healthy alarms |
|---|---:|---:|---:|---:|
| Peak | 34.74 / 35.20 | 16.50 / 16.02 | 309 / 291 | 26 / 24 |
| Sum | 34.80 / 36.00 | 15.64 / 15.18 | 292 / 279 | 35 / 36 |
| Normalized sum | 34.65 / 36.00 | 16.10 / 15.46 | 299 / 284 | 45 / 36 |
| Either | 34.98 / 36.16 | 17.02 / 16.84 | 324 / 314 | 41 / 41 |
| Both | 34.57 / 35.02 | 15.13 / 14.35 | 277 / 256 | 19 / 19 |

The new fits reproduced the peak counts. Replaying all ten score arrays through the region evaluator reproduced the per-image counts for all five rules. Requiring agreement reduced healthy alarms while losing 32 / 35 correct overlaps. We kept the peak rule for the main comparison.

## Does separating connected regions fix the counting problem?

Run `python -m normal_parts.site_patch_inventory "${roots[@]}" --islands`. The control counts cells of each type. The alternative counts eight-connected regions of each type, so enlarging one uninterrupted region leaves its count unchanged. Two diagonally touching cells belong to one region. A third comparison averages the two classifier logits before calibration and outline growth. We checked equality of the local and global appearance frequency inputs for every source and target. Only the count channels changed.

| Evidence | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice (%) | Healthy alarms |
|---|---:|---:|---:|---:|---:|
| Area | 38.43 / 39.41 | 14.77 / 13.56 | 34.74 / 35.20 | 16.50 / 16.02 | 26 / 24 |
| Separate regions | 35.65 / 35.52 | 14.52 / 14.95 | 32.21 / 32.36 | 14.32 / 14.07 | 20 / 32 |
| Average logits | 38.01 / 38.14 | 13.96 / 13.54 | 34.05 / 34.28 | 16.25 / 15.67 | 37 / 33 |

| Product | Area combined Dice (%) | Separate regions (%) | Average logits (%) |
|---|---:|---:|---:|
| Juice bottle | 55.45 / 57.14 | 53.85 / 52.21 | 56.53 / 56.75 |
| Breakfast box | 47.44 / 48.72 | 49.11 / 50.04 | 48.88 / 49.19 |
| Screw bag | 1.50 / 1.34 | 1.53 / 1.21 | 1.17 / 1.16 |
| Splicing connectors | 36.82 / 39.12 | 37.88 / 38.69 | 37.83 / 38.75 |
| Pushpins | 28.18 / 25.84 | 10.41 / 9.79 | 20.49 / 19.45 |

Counting regions improved combined Dice on breakfast boxes in both runs. Pushpin logical overlaps fell from 42 / 37 to 17 / 27. Both methods overlapped just one logical screw bag per run. A single physical object can contain multiple appearance types, and neighboring objects can share one type. Counting connected patches therefore does not establish that the classifier has learned an object inventory. We retained the area control.

Refitting all 20 classifiers with cached input features exactly reproduced the per-image pixel counts and ranking recalls for both count units and the average of their logits.
