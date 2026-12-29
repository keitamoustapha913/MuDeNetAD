# Detecting damage that extends beyond a moving component crop

The [coverage audit](SITE_CHROMA_RANK.md#which-missing-defects-can-these-scores-reach) found only 367 of the 1,259 damaged pixels on breakfast box 056 inside the earlier square crops. A cut running toward the boundary continued outside the view. Gaps between neighboring pieces and ordinary stems often gave stronger dark lines than the cut.

## Learning on a wider view

The [radial check](normal_parts/site_radial_cut.py) uses the existing normal-image model to locate centers and estimate a typical radius. It samples a band from 40/64 to 111/64 of that radius in one-degree steps. This puts an outward cut approximately vertical in the unwrapped image. A convolutional network learns to segment dark tapered strips generated on healthy examples, with 30% unchanged in expectation. It receives colors and local brightness and texture differences. The sampling geometry and simulated shapes are engineered. No product name or component coordinates enter the model.

We average the network probabilities over 13 radial cells and inspect the first 20 rows of each 36 by 180 map. A control uses this score directly. Eight alternatives subtract the larger of the responses at equal angular distances on the two sides. Each score has its own alarm threshold equal to its highest value on unedited training and validation strips. To select a score, we count how often its peak exceeds the threshold and falls inside a simulated mark on validation strips. Ties favor the control and then smaller offsets. Both fits selected four angular cells, equivalent to eight degrees on each side.

Only previously empty masks receive the check. We follow the connected region above 0.5 at the strongest point and map it back to the original photo. The angular wrap keeps cuts crossing zero degrees connected.

## Controlled comparison

The validation set contained 186 component strips. We generated 141 nonempty edits with seed 83. For a separate challenge we used 306 strips from 102 healthy test photos, with 226 nonempty edits at seed 593. The numbers count correctly placed peaks on edited strips. Multiple strips can come from one photo.

| Training seed | Validation control | Validation selected | Test control | Test selected |
|---|---:|---:|---:|---:|
| 42 | 42 | 55 | 62 | 82 |
| 7 | 42 | 46 | 68 | 68 |

The synthetic gain varied across seeds. Both challenges use the same family of simulated damage as training.

## Real-photo replay

We started from the [relief results](SITE_RELIEF.md). Only boxes supplied eligible moving surfaces. The selected score changed just photo 056 at each seed. The control missed it at seed 42 and produced the same outline at seed 7.

| Seed | Predicted pixels | Overlap | Dice | Completely missed damaged boxes | Mean structural Dice on boxes |
|---|---:|---:|---:|---:|---:|
| 42 | 324 | 324 | 40.93% | 10 → 9 | 65.20% → 65.65% |
| 7 | 264 | 264 | 34.67% | 11 → 10 | 63.79% → 64.17% |

The detector outlined part of one cut. It missed the second angled cut and most of the annotated area. The experiment used benchmark failures to choose the representation and explore comparison widths. This is a retrospective improvement on one photo.

Across five products the selected replay missed 16 of 432 damaged photos in both runs. Healthy alarms stayed at 8 and 9 of 575 and logical misses at 0 of 561. Mean structural Dice reached 74.01% and 73.67%. Mean combined Dice reached 80.05% and 79.75%. All 15 pooled targets passed at both seeds, including every single-photo omission. These numbers exclude the separate bottle neighborhood confirmation.

## Reproduction

Use the environment and roots from the [inventory evaluation](SITE_INVENTORY_TOTALS.md#reproduction).

```bash
python -m normal_parts.site_radial_cut_check "${roots[@]}"
python -m normal_parts.site_radial_cut_probe .artifacts/cross/breakfast_box
python -m normal_parts.site_inventory_audit --radial-cut "${roots[@]}"
```

The check refits each model and replays empty predictions. The probe prints hit counts in order from the control through eight offsets. The audit uses [saved counts](site_radial_cut_counts.csv) and original annotation areas. Add `--chroma-field learned --relief --radial-cut` to the inventory command for fresh integrated training. The results here come from paired replay.
