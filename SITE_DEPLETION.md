# When an ingredient disappears from a full compartment

Breakfast box 006 still looks full. The slices are familiar and in the right place, but the normal mixture also contains nuts. The [texture origin network](SITE_ORIGIN.md) asks whether a patch looks like it belongs. An ingredient can disappear while all the remaining patches still belong.

## What changed

For each automatically discovered material region we collect local brightness, two color channels, brightness variation and fine detail. The means and standard deviations of those five measurements summarize the mixture. We estimate the usual range and correlations on healthy training photos. This lets the model distinguish an unusual combination of changes from several normal variations that commonly occur together.

To simulate an omission we sample 192 patches from one healthy region and sort them along a random combination of the five measurements. We remove the lowest third. This changes which appearances are represented without supplying ingredient identities. A linear classifier learns weights on squared deviations from the normal mixture using 8,192 such examples per region. We penalize large departures from equal weighting. Calibration scores each image exactly as at inference to avoid rounding discrepancies at the healthy maximum.

If earlier checks give no warning, this check can highlight the region with the largest excess over its healthy limit. It does not infer a name for the missing ingredient or a precise position for an absent object. The summary statistics, training perturbations and decision rule are engineered. Test failures informed development.

## Controls

A flexible classifier on synthetic omissions with noisy healthy training examples gave 22 and 44 healthy alarms out of 102 test boxes. Switching to a linear model on squared deviations reduced these counts to 13 and 7. Adding the equal-weight penalty reduced both to zero. A direct equal-weight distance also raised no healthy alarms. Neither final version flagged any of the 351 training or 62 validation boxes when scored individually.

| Breakfast box measure | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Pooled logical Dice | 87.034 → 87.472% | 84.121 → 85.475% |
| Mean logical Dice per logical photo | 82.457 → 83.586% | 77.869 → 81.235% |
| Complete logical misses out of 83 | 1 → 0 | 4 → 1 |
| Pooled combined Dice | 87.175 → 87.512% | 84.738 → 85.776% |

The learned and direct versions made identical changes in the paired replay. Both recovered 006. Seed 7 also recovered 008 and 012. No structural predictions changed. The seed 7 miss on 055 involves the composition of the whole fruit group. This experiment provides evidence for comparing distributions within a region. It does not establish a real-photo gain from learning the weights.

## Simulated omissions on validation photos

We tried ten fresh random directions per region on each of 62 healthy validation photos, retaining all available patches before thinning. Each row has 1,860 trials per seed across three regions. The originals also contributed to calibration, and the simulations share the training corruption mechanism. They measure sensitivity to that specific change.

| Patch fraction removed | Seed 42 learned / direct hits | Seed 7 learned / direct hits |
|---|---:|---:|
| 10% | 168 / 145 | 174 / 147 |
| 20% | 816 / 779 | 806 / 761 |
| 33.3% | 1,581 / 1,556 | 1,565 / 1,536 |

The learned weights improved aggregate sensitivity to simulated omissions, though most small omissions went undetected. The comparison can be repeated with `python -m normal_parts.site_depletion_check /path/to/breakfast_box`. For real photos use the [shared command](SITE_INVENTORY_TOTALS.md#reproduction), replace `--depletion learned` with `--depletion direct` for the control or omit the option for the previous model.

## Fresh verification

We refit the complete learned pipeline from the healthy images for each seed. The [per-photo results](site_depletion_counts.csv) matched the paired replay for all 550 rows, including predicted area, annotated area and intersection. Each run covered 102 healthy, 83 logical and 90 structurally defective boxes. These checks verify pixel counts on the development benchmark. They do not prove that equal counts have identical spatial masks or that results transfer to unseen products.
