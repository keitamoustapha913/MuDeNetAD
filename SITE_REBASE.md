# Learning a reference layout with the detector that will use it

The [shared center network](SITE_BEACON.md) tracked tray positions more consistently as the camera moved. Yet it also raised alarms on healthy trays. On healthy photo 084, the first run measured about 1.55 times the expected foreground area at one position. The counting network interpreted that as an extra component. After moving the camera it also flagged 098.

Two things were inconsistent. We had updated the detector used to track the positions while keeping a reference built from earlier gradient peaks. We had also learned typical areas on a fixed grid and then measured them on a moving grid.

## What changed

The same selector examined all five healthy collections. Bags and trays provided the provisional center examples for the shared neural network. Only trays had stationary sites, so only that route needed a reference grid.

1. Refine the centers in every healthy training image with the shared network.
2. Match the sets of centers one to one and learn median positions. Keep the original site order for comparisons.
3. Refit the color model, counting model and alignment model with those positions.
4. Align the layout to each healthy training photo. At every site, divide the observed foreground area by the predicted area, including the scale change.
5. Average that ratio separately at each site. Apply these corrections before the neural network decides whether the site is empty, occupied or overfilled.

The alignment uses positions estimated from the photo. The correction factors are frozen before inspection. This matters when many components are missing. Dividing by the median across the current test photo can make a deficit look normal or produce a zero denominator.

We also tried predicting each expected area from the other sites with a small network in the first run. On healthy validation trays its mean absolute error in area ratios was 0.0670, compared with 0.0668 for the per-site mean. We retained the simpler calibration. The center map, alignment weights, color response and count decisions are learned. Candidate generation, assignment, normalization and the final warning check remain engineered.

## Counting stage alone

Each pair gives seeds 42 and 7. We evaluated 91 logical and 138 healthy tray photos and a second version with simulated camera movement. All configurations still missed 13 logical photos at this stage. Other reviews in the full pipeline recover them.

| Reference positions | Area correction | Native logical Dice | Native healthy alarms | Moved logical Dice | Moved healthy alarms |
|---|---|---:|---:|---:|---:|
| Previous | None | 92.34 / 92.35 | 1 / 0 | 92.73 / 92.45 | 2 / 0 |
| Previous | Global mean | 92.65 / 92.36 | 0 / 0 | 92.78 / 92.51 | 0 / 0 |
| Previous | Per site | 92.65 / 92.44 | 0 / 0 | 92.78 / 92.51 | 0 / 0 |
| Relearned | None | 92.56 / 93.26 | 0 / 0 | 92.81 / 93.20 | 1 / 0 |
| Relearned | Global mean | 92.87 / 93.26 | 0 / 0 | 92.83 / 93.20 | 1 / 0 |
| Relearned | Per site | 92.90 / 93.26 | 0 / 0 | 92.86 / 93.20 | 0 / 0 |

The previous-position control here is a fresh fit. Its scores differ from the earlier shared-center experiment by up to 0.32 percentage points. A [controlled replay](SITE_STABLE.md) reproduced the discrepancy by changing only the provisional training centers. The original cause of all the center changes remains unknown. A second fit of the current experiment on the two selected collections, with individual images processed separately, matched every archived count in all six configurations.

## Effect on the five-product detector

The final review only updates a nonempty prediction if its area matches the earlier pose warning and the revised model still raises an alarm. Equal areas do not guarantee identical shapes. This safeguard preserves existing alarm decisions, so it cannot fix a complete miss or remove a false alarm.

| Pushpins | Previous | Updated |
|---|---:|---:|
| Pooled logical Dice | 92.69 / 92.72 | 93.18 / 93.54 |
| Mean logical Dice | 88.16 / 88.29 | 88.49 / 89.23 |
| Combined pooled Dice | 92.59 / 92.62 | 93.06 / 93.42 |

Only 78 logical tray predictions changed in each run. Of these, 45 and 54 improved. The largest declines were 3.78 and 3.16 percentage points. The full detector still flagged one healthy tray, and nine healthy photos across the five products. No structural counts changed.

## Reproduction

Set the roots array to the juice_bottle, breakfast_box, screw_bag, pushpins and splicing_connectors directories.

```bash
python -m normal_parts.site_rebase_check "${roots[@]}"
python -m normal_parts.site_rebase_results "${roots[@]}"
python -m unittest tests.test_site_rebase tests.test_site_beacon
```

The first command refits the new models and compares the counts for six configurations. The second uses archived upstream counts, checks source annotation areas and recalculates pooled scores, per-photo scores and sensitivity to removing one photo. These experiments used development feedback from the benchmark. A blind evaluation remains necessary.
