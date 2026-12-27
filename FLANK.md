# Can one network find scratches across five products?

Breakfast boxes and connectors account for most of the physical defects missed by the [standalone detector](FIVE_PRODUCT_PROGRESS.md#what-does-the-newer-inspector-miss). The local blemish model could only train on smooth regions inside detected compartments. Here we remove that requirement. A single convolutional network sees examples from all five collections. It receives no product names, component masks or coordinates.

## What the network sees

For each collection, sample 64 good training photos without replacement and draw 24 random 64 × 64 crops per photo. The resulting 7,680 crops mix all five products. Each batch contains four clean examples and twelve artificial changes. The model sees colour and differences from local averages at two scales. We recompute these differences after changing the image so that training and inspection use the same inputs.

Compare two training tasks with identical crop samples per seed. The first draws long strokes of varying contrast. The second draws shorter marks with a radius of 3 to 13 pixels along one axis and 1 to 3 along the other. The second task also changes opacity and colour sampling, so this comparison cannot isolate length alone. Both models learn for 900 batches per seed.

## How to read the experiment

At inspection time we group adjacent pixels with positive network scores and keep the region with the largest sum. For each collection the strongest such response on normal validation images sets the cutoff. The learned weights are shared across products. Calibration still uses a separate set of good images for each product.

We only fill empty predictions. This preserves existing outlines but cannot correct a warning in the wrong place. Three rules compare the sum alone, the sum with a mean score above log(5), and the sum with an image peak above its normal validation maximum. The peak can come from another region. The scores are not probabilities.

The coverage diagnostic asks what would happen if we accepted the highest scoring region on every empty prediction. It uses test masks only for measurement. If the proposed region misses the damage, changing the cutoff can never fix that image. A proposal that touches a single marked pixel counts as overlap, so we also report Dice.

## Why change the training task?

On connector 001 the first model at seed 42 covered all 45 marked pixels with a 3,136-pixel proposal. The region included much of the healthy wire. On breakfast boxes its best region failed to touch the damage on all 39 physically damaged photos with empty predictions. This failure occurs before thresholding.

Of the 78 and 77 physical misses at the two baseline seeds, 77 and 76 were empty. One photo in each run already had a prediction in the wrong place. Even accepting all long-stroke proposals would recover only 7 and 9 empty physical misses, raising mean structural Dice by at most 0.34 and 0.45 percentage points. The validation cutoff on the region sum recovered none and added 3 and 36 good-photo alarms.

## How to remove recurring responses

For each short-mark network and product, sample every ⌊N/48⌋th normal training photo starting with the first, where N is the number of training photos. At each position take the strongest score in a 7 × 7 neighbourhood of the output grid and compute its 95th percentile across those photos. Subtract the positive part of this reference map before grouping pixels. Recalibrate on good validation images. This step assumes that recurring distractors appear in approximately the same place.

The two networks must propose overlapping regions and both must exceed their own maximum normal validation sums. The final mask includes pixels from either region. Both baseline runs use the same pair of surface models, so the two corrections are correlated.

The pair trained with seeds 42 and 7 recovered breakfast box 043 on both baselines. It covered 378 of 456 damaged pixels in a 424-pixel prediction for 85.91% Dice. The first network cleared its normal limit by less than 1%. Both runs retained all 15 pooled targets. No good photo acquired a new warning.

| Decision on overlapping proposals | Physical misses, baseline 42 / 7 | Good photos flagged, baseline 42 / 7 |
|---|---:|---:|
| Existing detector | 78 / 77 | 2 / 1 |
| Either network above its limit | 73 / 71 | 5 / 4 |
| Geometric mean of relative scores above one | 76 / 75 | 3 / 2 |
| Both above their limits | 77 / 76 | 2 / 1 |

The strict rule raised mean structural Dice across 432 physically damaged photos from 64.41% to 64.61% and from 64.06% to 64.26%. All of this gain came from one image. The benchmark informed these experiments.

## Did the improvement repeat?

Before spatial adjustment, the short-mark network offered a better potential outline on some photos. Its maximum possible mean structural Dice gains were 0.61 and 0.71 percentage points, with overlap on 11 of 77 and 8 of 76 empty physical misses. The sum cutoff by itself recovered none and added 15 and 12 false alarms.

We repeated the spatially adjusted experiment with fresh surface models trained from seeds 13 and 31. The two original baseline runs stayed fixed. All four combinations of baseline and model pair passed the 15 pooled targets on the same benchmark.

| Surface pair | Baseline | Physical misses | Mean structural Dice | Good photos flagged |
|---|---:|---:|---:|---:|
| 42 and 7 | 42 | 77 | 64.61% | 2 |
| 42 and 7 | 7 | 76 | 64.26% | 1 |
| 13 and 31 | 42 | 77 | 64.61% | 4 |
| 13 and 31 | 7 | 75 | 64.45% | 3 |

The fresh pair recovered box 043 with 437 correct pixels out of 536 predicted and 456 marked, or 88.10% Dice. It also recovered box 033 on baseline 7. Baseline 42 already had a prediction there. Two healthy bottles triggered new warnings in both replays. Inspecting the masks showed a reflection at the side of bottle 056 and the leaf on the fruit label of bottle 074. A location-based reference can miss ordinary detail that moves with a component.

We kept the existing detector unchanged. The recovery of box 043 repeated, but the absence of extra false alarms did not. A useful next test would compare each proposed mark with normal patches from the same kind of component, allowing for movement between photos.

## Reproduction

Run from the repository root in the vision environment. Keep the input order fixed because sampling uses one random stream across collections. To replay only, omit the output folder from the two results commands and skip training. The compressed records contain per-photo areas, intersections and scores. They do not contain photographs or trained weights.

```bash
roots=(.artifacts/five/splicing_connectors .artifacts/cross/breakfast_box .artifacts/five/pushpins .artifacts/cross/screw_bag "$HOME/Downloads/juice_bottle")
python -m normal_parts.flank_check /tmp/long-strokes "${roots[@]}"
python -m normal_parts.flank_results /tmp/long-strokes
python -m normal_parts.flank_check --nick /tmp/short-marks "${roots[@]}"
python -m normal_parts.flank_results --nick /tmp/short-marks
python -m normal_parts.flank_pair_check /tmp/paired-marks "${roots[@]}"
python -m normal_parts.flank_pair_results /tmp/paired-marks
python -m normal_parts.flank_pair_check --fresh /tmp/fresh-marks "${roots[@]}"
python -m normal_parts.flank_pair_results --fresh /tmp/fresh-marks
python -m unittest tests.test_flank tests.test_five_product_audit
```
