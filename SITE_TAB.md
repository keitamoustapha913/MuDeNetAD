# What changed at the ends of a connection?

The [wire surface review](SITE_FADE.md) left six complete physical misses in each run. Some damage occurred where the wire meets a support, beyond the section inspected along the wire. Comparing the same pixels across photographs was unreliable because the supports shift and rotate.

## Learning a reference from healthy ends

The existing bridge detector learns whether a product has two separated supports and estimates their direction, depth, spacing and recurring sizes. Only splicing connectors qualified across the five products. Both ends are oriented alike. We group them by learned height and align each with its group using rotation and translation on a map of color strength. There were 240 healthy training crops per group.

We measure color strength as the difference between the strongest and weakest color channels. Two rounds of alignment give a median template. We learn how much each pixel normally varies. A convolutional network sees the normal mean and variation, the observed color strength and the standardized drop in color. It learns from 3,000 healthy and artificially faded patches per start. Simulated changes are blurred ellipses with different sizes and strengths.

## Why restrict the search?

In healthy photos 032 and 063 the wire showed through transparent material. This caused large color changes at the same place where other normal examples looked more opaque. We take each pixel's minimum color strength across the aligned healthy training crops and split the colored pixels into two groups with Otsu's method. Only the more consistently colored group contributes to the alarm. This selection uses no annotated coordinates.

The maximum neighborhood response on healthy training and validation crops sets the alarm limit. We grow an outline from the peak through connected pixels where the color drop exceeds one regularized standard deviation, then expand by a sixteenth of the learned spacing, rounded to the nearest pixel. The mask can extend beyond the region used for the alarm. Calibration, neighborhood size, the simulation and growth rules remain engineered choices. Test errors informed development.

## Real photos

| Damaged connector | Marked pixels | Predicted pixels | Overlap | Dice |
|---|---:|---:|---:|---:|
| 014 | 473 | 439 | 347 | 76.10% |
| 021 | 169 | 251 | 160 | 76.19% |
| 032 | 603 | 1,085 | 327 | 38.74% |

All three had empty incoming predictions. The standalone proposals on 018 and 082 missed the marked regions entirely. The existing warnings on those photographs were preserved. The new review fills empty masks only. The first two chipped corners have fairly close outlines. On 032 the wire crosses a colored part of the support. The outline includes excess material and misses a separate marked region.

| Check | Mean Dice per damaged connector, seeds 42 / 7 | Complete misses | Extra healthy alarms |
|---|---:|---:|---:|
| Previous | 66.53 / 64.92% | 6 / 6 | 0 / 0 |
| Color drop anywhere | 68.78 / 67.17% | 3 / 3 | 2 / 2 |
| Color drop in stable regions | 68.78 / 67.17% | 3 / 3 | 0 / 0 |
| Neural alarm and neural outline | 68.65 / 67.01% | 3 / 3 | 0 / 0 |
| Neural alarm and connected color drop | 68.78 / 67.17% | 3 / 3 | 0 / 0 |

The statistical check in stable regions matched the selected neural alarm on the changed photos. The neural outline had slightly higher pooled structural Dice but lower mean Dice per damaged photo. We retained the connected outline to prioritize individual examples. These results support the value of alignment and stable regions. They do not establish that the neural classifier is necessary.

## Reproduction

The first command fits the new stage on the five collections and compares its counts against the archive. The second audits the source annotation areas and combines the new predictions with archived counts from the [previous stage](SITE_BASIN.md).

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.site_tab_check "${roots[@]}"
python -m normal_parts.site_tab_results "${roots[@]}"
python -m unittest tests.test_site_tab
```

For live inference call `Tab.learn(train, val, seed)` in [site_tab.py](normal_parts/site_tab.py). If discovery succeeds, apply `refine(image, prior)` after the spot review.
