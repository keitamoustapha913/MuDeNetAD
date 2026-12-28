# Learning missing sections of a rim

After the [grid evidence check](SITE_GRID_EVIDENCE.md), each run entirely missed 32 of 82 damaged bags. Several photos showed a broken component whose remaining edges still voted for a plausible center. A position and count check could accept that part.

## Simulate gaps on healthy components

Use the recurring centers and scale learned from healthy inventory images. Sample brightness around each center in 128 directions. Measure how much it changes across five overlapping radial bands. This avoids treating every dark reflection as missing material.

On every fourth healthy training photo, take the highest-ranked components up to the learned count. During training, attenuate the contrast within randomly selected arcs and ask a small circular convolutional network to identify the altered directions. The convolution wraps around so that a gap can cross the first sampled direction. Estimate the rim boundaries from the median brightness profile of the healthy examples.

Use the maximum mean network score on healthy validation components as the alarm threshold. Require at least three predicted directions to have less contrast than the weakest validation observation. If a normal complement of strong centers cannot be found, examine one additional candidate. Preserve prior size replacements and large inventory warnings.

## What changed on screw bags

Pairs give seeds 42 and 7. Pooled scores include healthy alarms.

| Variant | Structural Dice (%) | Mean per damaged photo (%) | Complete physical misses | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous | 49.39 / 49.26 | 34.06 / 35.51 | 32 / 32 | 13 / 14 |
| Network alone | 50.48 / 50.15 | 38.89 / 39.98 | 29 / 29 | 16 / 17 |
| Network with contrast confirmation | 51.73 / 51.45 | 42.22 / 43.51 | 25 / 25 | 13 / 14 |

The network alone also introduced one logical miss in each run. Contrast confirmation preserved every healthy and logical prediction. Pooled logical Dice stayed at 93.62% and 93.58%. Combined Dice rose to 92.85% and 92.82%.

Both runs changed the same 12 damaged photos. Eleven improved. Examples 018, 019, 023, 027, 028, 032 and 039 gained overlap. Example 047 is a colored mark that also reduced local contrast. Replacing the earlier prediction reduced its Dice from 80.7% to 64.6% and 60.2%.

We compared rim boundaries at 10%, 15%, 20%, 25%, 30% and 35% of the rise from the center brightness to the peak. The 25% setting gave the highest pooled and mean structural Dice in both runs. At 10% the predicted rim extended too far and pooled scores were 51.37% and 51.09%. These choices used benchmark feedback. The geometry and confirmation rules remain manually designed.

## Verification scope

Refitting from healthy photos and rescanning all 341 bags reproduced both replay options pixel for pixel in each run. Incoming predictions were cached. With archived results for the other four products, pooled structural Dice reached 79.32% and 78.85%. Mean structural Dice per damaged photo reached 41.98% and 42.07%. Complete physical misses fell to 160 and 163 of 432. A blind test is still needed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --rim-gap
python -m unittest tests.test_site_rim_gap
```

## Full five-product confirmation

A subsequent end-to-end run of the rim checkpoint at 040abbb refitted all five collections. The hashes of all 1,568 per-photo pixel-count records matched the replay independently for seeds 42 and 7. Pooled structural Dice was 79.32% and 78.85%. This confirms the counts through the rim check only. The comparison does not establish pixel-for-pixel identity of masks with equal counts.
