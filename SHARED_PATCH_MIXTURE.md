# Can one network learn what looks out of place across five products?

A foreign object changes nearby pixels together. Replacing just the color of a point during training can teach a shortcut. The network can notice that the center changed while the average color around it stayed the same. In a real photo even a small fragment affects that average.

We compared two ways to construct practice examples. Both models learn to distinguish real observations from generated ones using the first 96 healthy training photos per product. The same code runs separately on each product. It receives no product name, part coordinates, component type or defect annotations.

* **Shuffle** takes part of one observation and the remaining features from another. The cut can fall after the center color, position, first neighborhood or second neighborhood.
* **Mixture** keeps the position and simulates a patch of varying size covering a healthy surface. It changes the center color and estimates what fraction of each surrounding window would be covered. It updates the mean and variation together, including the contrast between the two materials. For instance, mixing two uniform colors can make a textured patch even if each material alone has zero variation.

The mixture is an approximation in feature space. The donor color is perturbed and the donor averages are shifted toward the altered center. The comparison tests the whole training recipe. It cannot isolate the effect of any single change.

## Paired evaluation

The network sees color, normalized location and the average and standard deviation of each color channel in three windows. Images are reduced to a 160-pixel long edge for this step. Both methods use the same starting weights, healthy sample order, 1,200 batches and network size within each seed. Separate seeds change the initialization and samples. No weights are shared across products.

The **peak** is the single point with the strongest warning after resizing the score map back to the evaluation grid. A peak counts if it lands inside an annotated defect, even if the warning is weak. This separates finding the right place from choosing an alarm threshold.

For actual outlines we use the maximum score over healthy validation images for each model as the cutoff. The report counts a **hit** only when at least one pixel above that cutoff overlaps damage. It includes every false positive pixel on healthy photos in pooled Dice. Mean Dice gives each damaged photo equal weight and includes misses as zero.

## Results

Each pair shows seeds 42 and 7 on the same 432 physically damaged and 575 healthy photos.

| Product | Peaks, shuffle | Peaks, mixture | Hits, shuffle | Hits, mixture | Healthy alarms, shuffle | Healthy alarms, mixture |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 22 / 23 | 35 / 43 | 8 / 17 | 19 / 23 | 3 / 1 | 0 / 1 |
| Breakfast box | 7 / 23 | 22 / 34 | 1 / 5 | 4 / 7 | 0 / 1 | 0 / 0 |
| Screw bag | 6 / 5 | 33 / 31 | 0 / 0 | 21 / 17 | 1 / 1 | 1 / 1 |
| Pushpins | 1 / 0 | 0 / 25 | 0 / 0 | 2 / 28 | 15 / 1 | 25 / 6 |
| Splicing connectors | 20 / 9 | 42 / 29 | 4 / 8 | 19 / 12 | 1 / 1 | 0 / 1 |

Across products, peaks inside damage rose from 56 / 60 to 132 / 162. Hits rose from 13 / 30 to 65 / 87. False alarms also rose from 20 / 5 to 26 / 9. Pushpins were especially unstable. Mixture pooled Dice there was 0.061% in one run and 31.959% in the other. The much smaller differences between seeds for screw bags (14.350 / 12.152%) still leave most damage uncovered.

This is a stand-alone comparison between training methods. It makes no change to the full inspector. The inspector already finds part of 412 / 409 physical defects. Adding every warning would be risky given the healthy alarms. The experiment suggests checking whether an independent measure of local color can corroborate warnings on photos the inspector leaves blank.

The test images guided development. Both runs use the same test split, and neither demonstrates generalization to an unseen product.

## Reproduction

[Run 42](shared_patch_mixture_42.txt) and [run 7](shared_patch_mixture_7.txt) give seed, product, training recipe, damaged photos, healthy photos, peak hits, thresholded hits, healthy alarms, pooled structural Dice and mean structural Dice in percent.

```bash
set -eo pipefail
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_patch_mixture_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_patch_mixture_${seed}.txt" -
done
```
