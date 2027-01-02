# Can the amount of each visual pattern help locate a defect?

Imagine tipping a bag of screws. The metal moves around the photo, but the amount of metal stays about the same. We tested whether this idea helps when [checking each location](SHARED_PATCH_TRANSFER.md) misses a change. This standalone comparison uses one procedure across all five products. It leaves the [main inspector](FIVE_PRODUCT_PROGRESS.md#shared-inspector-results) unchanged.

## What changes between the two checks?

Both checks use the same 32 visual patterns learned by clustering color and texture from healthy photos. Each small patch divides one vote among similar patterns. A vote measures visible area. It cannot tell us how many screws are present.

* **Local** measures how far each patch's votes differ from the usual votes at that location.
* **Inventory** adds up votes across the photo and checks which totals changed together. It highlights locations that contribute to an unusual change. Moving patches without changing the totals leaves this check silent. That helps with harmless movement but also hides misplaced components.

The first 96 healthy training photos per product supply 256 patch samples each for a common vocabulary. The next 96 per product supply its expected votes at each location and covariance of whole-photo vote fractions. Images are resized to 160 pixels on the longer side. We use every second row and column of the local color means and standard deviations. The vocabulary uses k-means with two separate initializations. This is a statistical comparison.

For each patch, subtract the usual votes at that location. Average these differences to get a whole-photo change vector. Multiply it by the inverse covariance, regularized by adding 5% of the average variance plus a small numerical floor to each diagonal entry. Each patch's signed contribution is the dot product of its difference with this weighted change. Before smoothing, the mean contribution equals the squared Mahalanobis distance of the whole photo.

Both checks average scores over a 5 by 5 neighborhood. Each uses its own highest healthy validation score per product as the alarm threshold. We keep connected regions above half that threshold if a peak exceeds the full threshold. Test masks only enter scoring.

## Results

Pairs show seeds 42 and 7 on the same 1,568 photos. A hit means at least one correct pixel after thresholding. Mean Dice gives every defective photo equal weight. The [full scores](shared_patch_inventory_results.txt) include peak locations, per-product pooled Dice and healthy alarms.

| Product | Logical photos | Local hits | Inventory hits |
|---|---:|---:|---:|
| Juice bottle | 142 | 35 / 31 | 70 / 74 |
| Breakfast box | 83 | 31 / 31 | 32 / 35 |
| Screw bag | 137 | 4 / 1 | 0 / 1 |
| Pushpins | 91 | 14 / 15 | 43 / 47 |
| Splicing connectors | 108 | 14 / 11 | 17 / 20 |
| **Total** | **561** | **98 / 89** | **162 / 177** |

| Measure | Local | Inventory |
|---|---:|---:|
| Mean logical Dice | 10.76 / 9.59% | 16.57 / 17.42% |
| Physical hits out of 432 | 25 / 17 | 42 / 45 |
| Mean structural Dice | 1.40 / 1.04% | 5.07 / 5.05% |
| Healthy alarms out of 575 | 14 / 15 | 14 / 18 |

Bottles and pushpins account for most of the logical improvement. Pushpins also account for 13 / 14 inventory false alarms. Connector logical hits increased while pooled logical Dice dropped from 47.757 / 30.553% to 6.758 / 6.889%. A warning can touch the right spot and still miss most of the outline.

On screw bags, the strongest inventory response landed inside the logical defect in only 25 / 22 photos before thresholding. Even the single hit in the second run scored effectively zero overlap at the reported precision. The next comparison should measure the number of distinct parts of each kind. An area measurement alone cannot reliably separate two small pieces from one larger piece. This experiment used familiar development data and does not establish performance on unseen products.

## Reproduction

Run from the repository root with the vision environment. Repeating the report checks all 60 rows.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=65536
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
.artifacts/vision/bin/python -B -m normal_parts.shared_patch_inventory "${roots[@]}" |
    diff -u shared_patch_inventory_results.txt -
.artifacts/vision/bin/python -B -m unittest tests.test_shared_patch_inventory tests.test_shared_patch_transfer
```
