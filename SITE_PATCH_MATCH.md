# Does recognizing a familiar patch anywhere improve localization?

A washer can move across a bag while a label normally stays close to one position. The [fixed-grid classifier](SITE_TRANSFER_RESIDUAL.md) struggled with both screw bags and pushpins. We tested whether matching by appearance would let a single classifier handle different amounts of motion.

## What changes in the comparison

Each 32 by 32 grid cell describes the mean and standard deviation of its three color channels. The [matcher](normal_parts/site_patch_match.py) divides each measurement by its standard deviation over all reference locations and images, with a floor of one. It looks up one approximate nearest healthy patch with a Euclidean tree search and a relative tolerance of 0.1.

* **Free matching** searches anywhere in the reference photos. A familiar patch can move without creating an appearance error.
* **Spatial matching** adds the row and column divided by the grid dimensions and multiplied by four. A distant match must explain more of the appearance difference to win.

Each search returns absolute differences by channel. The last 64 healthy reference images supply the root mean square error for each channel at each position. We divide by this scale with a floor of 0.01 and take log(1 + x). Query patches never enter the reference bank. More than one patch can select the same neighbor, so matching alone cannot enforce quantities.

We train four classifiers with identical synthetic edits and schedules. The fixed baseline gets the original 12 local and contextual measurements. Other classifiers receive six free matching errors, all 14 matching errors, or all 26 measurements together. Every fold trains on four products. The fifth supplies healthy reference and validation photos only before testing. No product names or supplied coordinates enter the models.

For each network, a score above the healthy validation maximum starts a warning. The outline grows through connected positive scores. The two direct distance controls threshold the norm of the transformed errors without growth because those errors are nonnegative. We also compare ranking before thresholding by inspecting the highest-scoring tenth of each grid.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_patch_match "${roots[@]}"
python -m unittest tests.test_site_patch_match tests.test_site_transfer_residual tests.test_site_spectral_context
```

## Results on 1,568 photographs

Pairs give seeds 42 and 7. Pooled Dice includes healthy false positives. Mean Dice gives equal weight to all 993 defective photos, including misses.

| Evidence | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Mean combined Dice (%) | Defects overlapped | Healthy alarms out of 575 |
|---|---:|---:|---:|---:|---:|---:|
| Free distance | 0.38 | 4.19 | 0.77 | 2.71 | 130 | 17 |
| Spatial distance | 0.52 | 3.68 | 0.85 | 2.26 | 108 | 15 |
| Fixed network | 25.60 / 26.05 | 17.99 / 16.74 | 24.94 / 25.25 | 9.91 / 9.55 | 152 / 147 | 12 / 11 |
| Free network | 1.75 / 2.18 | 17.03 / 17.24 | 3.75 / 4.03 | 4.86 / 4.77 | 136 / 130 | 31 / 22 |
| Both matches | 32.52 / 32.70 | 17.26 / 17.71 | 30.66 / 30.84 | 12.47 / 12.89 | 207 / 221 | 18 / 13 |
| All evidence | 30.24 / 27.59 | 20.98 / 18.50 | 29.48 / 26.69 | 11.40 / 9.99 | 205 / 176 | 17 / 14 |

| Product | Fixed network combined Dice (%) | Both matches combined Dice (%) |
|---|---:|---:|
| Juice bottle | 54.03 / 55.01 | 55.16 / 56.94 |
| Breakfast box | 34.05 / 32.47 | 46.69 / 45.73 |
| Screw bag | 0.11 / 0.42 | 0.79 / 0.57 |
| Splicing connectors | 14.09 / 15.49 | 31.82 / 28.99 |
| Pushpins | 0.28 / 0.36 | 0.62 / 4.90 |

The two matches together improved mean combined Dice by 2.56 / 3.34 percentage points over the fixed network. Paired 95% percentile intervals were [1.39, 3.71] and [2.13, 4.51] from 4,000 bootstrap samples of the 993 defective photos with replacement using seed 42. These intervals describe variation among these photos. Both runs share the same benchmark. The gains cost six and two additional healthy alarms. Structural pooled Dice fell slightly in the first run.

The highest-scoring tenth of each grid covered 23.62 / 23.02% of the annotated logical screw-bag pixels on average, up from 11.04 / 14.16%. Direct free distances covered 30.06% even without the classifier. The network leaves useful evidence unused, and the poor thresholded Dice shows how far ranking is from a reliable alarm. A useful next test is to measure how often each kind of patch appears across a photo. Independently finding a familiar neighbor for every patch cannot distinguish one familiar object from many copies.

We repeated all 40 classifier fits using cached features. The evaluator reproduced every per-image pixel count and budgeted recall. Fixed-network counts also matched the prior experiment. We have kept this retrospective comparison separate from the hybrid detector.
