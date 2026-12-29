# Learning to find thin foreign objects

The [surface classifier](SITE_SCUFF.md) looks near recurring component centers. A thin object lying across loose material can be far from every center. On breakfast box 033 the first run even highlighted a different part of the box. Several other missed objects had colors close to the surrounding food.

## Training without defect labels

The optional `--stroke` check learns from healthy photos on the region inventory route. We sample 2,400 small crops around pixels in automatically discovered material regions. We superimpose narrow strokes with random orientation, width, opacity, color and shading. A convolutional network predicts the inserted pixels. Dilated filters let it see nearby pixels along the stroke.

We measure the largest smoothed response inside each region on healthy training and validation photos. A test response must exceed this maximum. We keep positive connected pixels touching an above-limit response in the same interior. We preserve any earlier warning and try this check before the component surface classifier.

The model receives no product names or supplied compartment coordinates. The synthetic shapes, normalization, region erosion, decision rule and order of checks are engineered. We picked this experiment after looking at missed test defects. This is a retrospective benchmark.

## What the new check finds in isolation

| Structural photo | Seed 42 Dice | Seed 7 Dice |
|---|---:|---:|
| 020 | 88.72% | 92.68% |
| 023 | 43.54% | 53.40% |
| 033 | 71.80% | 77.12% |
| 043 | 65.18% | 0% |

These examples describe the new check by itself. A hit can duplicate an existing prediction. The full pipeline comparison must account for the earlier warnings and any displaced surface predictions.

Across all 90 damaged photos the isolated check overlapped five defects at seed 42 and four at seed 7. It flagged none of the 102 healthy test photos in either run. With limits from validation alone, seed 7 overlapped nine defects and raised two healthy alarms. Seed 42 was unchanged. Using the full healthy range sacrifices some sensitivity.

A fresh fit on the same discovered regions reproduced every network weight and all 275 standalone masks at both seeds. The earlier five-product evaluation also reproduced the screw-bag row at seed 42. The latter run predates this option.

For the integrated comparison, add `--stroke` to the [shared inventory command](SITE_INVENTORY_TOTALS.md#reproduction). The option only runs when discovery selects the material region inventory.
