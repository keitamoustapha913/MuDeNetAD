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
