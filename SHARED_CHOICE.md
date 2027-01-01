# Learning which proposed outline to trust

The [color network](SHARED_PIGMENT.md) found small patches that the regional inspector missed. Keeping both predictions preserved every hit but sometimes painted a large unrelated region. On pushpins, structural Dice was above 33% for color alone and below 6% after combining the masks.

We asked a separate network to predict how well each candidate would overlap a known simulated edit. The three candidates are the regional outline, the fine color outline and their union.

## Training exercise

Each experiment leaves one product out of neural training. We reuse the frozen regional and color networks trained on the other four products. Each source supplies 96 healthy images. For this exercise, the first 48 supply references and the next 16 calibrate warning limits. We take every other photo among the final 32 and create three examples from it.

1. Keep the healthy photo unchanged.
2. Blend a translucent colored spot into the photo.
3. Replace a rectangle with a displaced patch from another photo of the same product.

That gives 192 examples from four products, including 64 clean examples. We know the edit boundaries because we created them. These images come from the training sets of the earlier networks. They are not independent validation data.

For each example we measure the distance to the nearest healthy examples relative to the alarm threshold, regional confidence, unusual color strength, the sizes of the two proposed masks and their overlap, and color evidence within those regions. A small neural network predicts three scores. On edited photos the targets are the measured Dice scores for each candidate. On healthy photos all three targets are zero. The network receives no product names, component coordinates or real defect annotations.

We freeze the weights before inspecting the fifth product. As in earlier studies, healthy images of that product provide reference appearances and warning limits. The regional candidate can be considered only when the image alarm fires. The color candidate requires an unusual color and a positive connected prediction.

## Decision rules

- **Union** keeps both masks and reproduces the previous transfer inspector.
- **Fine first** uses the color mask when available and otherwise keeps the regional mask.
- **Choose** uses the highest scoring eligible nonempty mask. This preserves the number of healthy photos with warnings by construction.
- **Filter** also allows the network to withhold a warning if the highest eligible score is at most 0.1. We chose this threshold as an exploratory control.

The same algorithm runs on all five omitted products. All variants use the same proposals. We reviewed benchmark failures during development, so an independent blind evaluation is still needed.

## Results across five held-out products

Each pair gives seeds 42 and 7. We average pooled Dice over the five products with equal weight. Counts are totals over the same 1,568 photos. A hit requires at least one defective pixel in the predicted mask. The union rows reproduced all earlier combined-mask results at report precision.

| Rule | Logical Dice | Structural Dice | Combined Dice | Logical hits / 561 | Structural hits / 432 | Healthy alarms / 575 |
|---|---:|---:|---:|---:|---:|---:|
| Union | 28.13 / 22.02% | 17.34 / 15.66% | 26.56 / 21.35% | 165 / 173 | 124 / 126 | 28 / 28 |
| Fine first | 26.10 / 20.58% | 17.81 / 16.29% | 24.74 / 20.24% | 160 / 169 | 124 / 126 | 28 / 28 |
| Choose | 28.13 / 21.31% | 17.93 / 16.16% | 26.58 / 20.89% | 165 / 171 | 124 / 126 | 28 / 28 |
| Filter | 27.38 / 19.85% | 17.61 / 17.29% | 25.82 / 19.69% | 140 / 126 | 93 / 110 | 15 / 15 |

| Product | Union structural Dice | Choose structural Dice | Union combined Dice | Choose combined Dice |
|---|---:|---:|---:|---:|
| Juice bottle | 52.32 / 50.09% | 52.07 / 51.01% | 49.55 / 52.65% | 49.52 / 51.41% |
| Breakfast box | 6.23 / 5.47% | 6.23 / 5.32% | 45.43 / 11.85% | 45.43 / 10.76% |
| Screw bag | 9.67 / 10.33% | 11.09 / 10.28% | 2.15 / 1.93% | 2.11 / 1.92% |
| Pushpins | 5.76 / 3.65% | 7.26 / 5.12% | 4.25 / 4.60% | 4.37 / 4.39% |
| Splicing connectors | 12.71 / 8.76% | 12.99 / 9.05% | 31.40 / 35.75% | 31.47 / 35.97% |

The learned choice improved average structural Dice by 0.59 / 0.50 percentage points while keeping all structural hits. Combined Dice changed by +0.02 / −0.46 points. Filtering prevented 13 healthy alarms per run but lost 25 / 47 logical and 31 / 16 structural hits. We retain the union as the transfer baseline. The new selector is a separate experiment.

Every available candidate is a subset of the union. No choice among them can recover the 396 / 388 logical or 308 / 306 structural misses of the union. This makes generation of better component and damage candidates a higher priority than further tuning this selector.

## Pushpins

The regional inspector often triggered away from the actual damage. We therefore looked closely at whether the selector could preserve logical warnings while narrowing the damage outlines. Pairs show seeds 42 and 7.

| Rule | Logical Dice | Structural Dice | Combined Dice | Structural hits / 81 | Healthy alarms / 138 |
|---|---:|---:|---:|---:|---:|
| Union | 3.96 / 4.81% | 5.76 / 3.65% | 4.25 / 4.60% | 36 / 35 | 10 / 8 |
| Fine first | 1.20 / 2.18% | 7.51 / 5.63% | 1.78 / 2.59% | 36 / 35 | 10 / 8 |
| Choose | 3.96 / 4.24% | 7.26 / 5.12% | 4.37 / 4.39% | 36 / 35 | 10 / 8 |
| Filter | 2.41 / 0.88% | 7.65 / 11.96% | 2.81 / 1.55% | 24 / 28 | 4 / 1 |

The selector improved structural Dice in both runs at the same hit count. Always taking the fine outline improved structural Dice slightly more but lost over half the logical Dice in each run. Filtering produced the highest structural Dice and lost 12 / 7 structural hits. The drop is especially important because removing predictions with poor overlap can improve pooled Dice while failing to detect more individual defects.

## Predict a new image

Pass four lists or arrays of healthy source images, a separate target reference collection and a target validation collection. Use BGR images in the working resolution returned by `normal_parts.data.read`. The factory uses the first 96 photos in each training collection. It accepts a single target image for prediction after fitting.

```python
from normal_parts.shared_choice import Selector

inspector = Selector.from_images(sources, target_references, target_validation, seed=42)
selected_mask = inspector.predict(image)
comparisons = dict(inspector.options(image))
```

The report caches source features across the five fits and uses the same underlying training and prediction routines. The inspector is experimental and independent of the hybrid detector.

## Reproduction

Run from the repository root with the five product paths in the order shown. Use write in place of verify to regenerate the reports. Each row gives the seed, omitted product, decision rule, pooled logical Dice, logical hits, pooled structural Dice, structural hits, pooled combined Dice and healthy alarms. Verification compares scores to three decimal places and counts exactly.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m normal_parts.shared_choice_report verify "$seed" /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
python -B -m unittest tests.test_shared_choice
```
