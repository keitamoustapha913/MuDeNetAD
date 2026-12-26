# What can local appearance tell us across products?

## Dark material on dark packaging

The [trimmed detector](BOUNDED_GROWTH.md) missed the entire 1,552-pixel defect on screw bag 076. One run was silent. The other highlighted 5,007 pixels somewhere else. This suggested two separate tests. Can a new network recognize faint material? Is it safe to replace a conflicting warning?

We took isolated bright regions from normal training photos, changed their scale and orientation, lowered the brightness and transferred their fine texture to other good photos. We trained one network on color alone and another with two additional channels describing contrast. We compared the highest confidence and the summed squared confidence within each connected region against maxima from good training or validation photos.

The color model recovered no complete misses at either start. Large background areas sometimes received high scores. With the validation peak limit, the model highlighted 94,432 pixels on damaged bag 011 at start 42 without hitting the defect. Replacing previous warnings with those results dropped structural Dice to 32.95%.

With additional contrast channels and the validation peak, start 7 recovered 014 and 076 when allowed to replace an earlier warning, but lost 11 earlier detections and reached 61.24% structural Dice. Start 42 recovered neither. When restricted to silent photos the same check recovered 014 at start 7, flagged two more good bags and scored 75.61%, below 76.80%. We excluded both models.

## Learning the distribution of normal patches

We measured color, brightness variation, directional structure, gradient energy and fine surface detail in two neighborhoods around each sampled pixel. A neural network called a normalizing flow learned how these 14 measurements occur together in good products. It learns a reversible transformation of the measurements and assigns higher anomaly scores to unusual combinations. It receives no product names or coordinates. The feature definitions and pooling scales were chosen manually.

We trained the same procedure separately on the normal photos of each product at starts 42 and 7. We averaged the scores over windows one, three or seven samples wide. Each window uses the highest score observed on good validation photos as the alarm limit. We tested keeping just the peaks or expanding into neighboring areas using the median validation maximum or the midpoint between that median and the alarm limit.

On breakfast boxes at start 42, single-sample peaks triggered on 31 good photographs. One already had a warning, so this added 30 alarms. Averaging over three samples per side reduced this to two new alarms. On pushpins at start 7, three-sample pooling added 23 alarms. The same setting helped some connectors. The baseline comparisons use saved predictions and apply the new model only when the earlier inspector is silent.

## Does location help?

A single extreme score can dominate a neighborhood. We compressed extreme scores with the inverse hyperbolic sine, then estimated the usual value and variation at each sampled position from up to 96 evenly spaced good training photos. A pooled variance floor limits amplification in uniform areas. We recalibrated each scale on good validation photos. The original validation limits matched on all ten retrained models.

The table shows additional good photos flagged and previously missed defective photos recovered at starts 42 and 7. Both methods average over three samples per side and grow from a peak to the midpoint cutoff. A recovery means at least one pixel overlaps the marked defect.

| Product | Original new alarms | Original recoveries | Spatial new alarms | Spatial recoveries |
|---|---:|---:|---:|---:|
| Juice bottle | 0 / 0 | 0 / 0 | 1 / 2 | 0 / 0 |
| Breakfast box | 2 / 0 | 0 / 2 | 0 / 2 | 2 / 4 |
| Screw bag | 2 / 0 | 0 / 0 | 3 / 2 | 0 / 0 |
| Pushpins | 7 / 23 | 0 / 0 | 5 / 11 | 0 / 0 |
| Splicing connectors | 1 / 1 | 1 / 4 | 0 / 2 | 0 / 0 |

Only the breakfast-box comparison improved pooled structural Dice at both starts with the spatial rule. Both runs recovered 023 and 033. Start 7 also recovered 020 and 043 but flagged good boxes 074 and 099. This comparison does not support applying the rule unconditionally to all five products.

## Reproduction

Use an existing output directory per stage and product. For starts 42 and 7, run the first two commands on screw bags and the next two on all five products. Group each pair of reports by seed. The two shadow archives and the original screw-bag density archive contain those pairs directly. The density_other archive groups the remaining pairs by product. The spatial_density archive groups all five pairs by product.

```sh
python -m normal_parts.shadow_transfer SEED ROOT RGB
python -m normal_parts.shadow_transfer SEED ROOT CONTRAST --contrast
python -m normal_parts.patch_density SEED ROOT ORIGINAL
python -m normal_parts.spatial_density SEED ROOT SPATIAL
python -m normal_parts.transfer_results
python -m normal_parts.density_comparison
python -m unittest tests.test_patch_density
```

## Requiring both an unusual peak and a substantial region

In each score map we join neighboring samples above the median validation maximum and sum the excess within each region. A candidate must exceed the largest such sum on good validation photos and contain a peak above the validation limit. We retain pixels above the midpoint cutoff. This suppresses isolated peaks and avoids warning about every nearby pixel.

We selected the three-sample window for the material route after comparing the five products. The detector chooses its route from normal images. The decision to enable this stage on that route, its thresholds and the choice of features were informed by this benchmark. This is a retrospective experiment.

| Earlier inspector | Density start | Misses among 90 damaged boxes | New good boxes flagged | Structural Dice |
|---|---|---:|---:|---:|
| 42 | None | 38 | 0 | 86.747% |
| 42 | 42 | 36 | 0 | 86.773% |
| 42 | 7 | 34 | 0 | 86.791% |
| 42 | 13 | 36 | 1 | 86.759% |
| 42 | 31 | 35 | 0 | 86.776% |
| 7 | None | 38 | 0 | 86.746% |
| 7 | 7 | 34 | 0 | 86.820% |

The start 7 comparison with its paired inspector recovered 020, 023, 033 and 043. The same network paired with inspector 42 recovered 042 in place of 020 because the earlier warnings differ. In both main runs 023 and 033 contained small, narrow foreign objects. Good boxes 074 and 099 no longer triggered the new warning at start 7. Start 13 still produced one new alarm on inspector 42.

Run `python -m normal_parts.density_mass SEED ROOT OUTPUT` on breakfast boxes for 42, 7, 13 and 31. Group the reports by seed in `normal_parts_density_mass.json.xz` and run `python -m normal_parts.density_mass_results`. The latter also compares the alternatives on inspector 7 and checks that both main fits reproduce the earlier spatial limits.

## Can patch scores extend a partial bag warning?

We regenerated the trimmed masks and checked all 682 sets of pixel counts. We then retrained the original patch density networks and checked calibration and the counts for every proposed extension against the previous experiment. We added connected regions touching the previous warning. We also tried requiring overlap on at least half the earlier warning or requiring a larger proposed area. All twelve rules reduced structural Dice at both starts.

For example, growing into a connected region above the median validation maximum using a seven-sample window improved coverage on bag 060 at start 42 from 132 to 1,054 of 1,259 marked pixels. However, the same operation added too much surrounding area elsewhere. Pooled structural Dice dropped to 66.40% and 70.48%. We kept this check out of the inspector.

Run these commands for both starts and group the resulting reports by start in `normal_parts_density_extension.json.xz`. Then run `python -m normal_parts.density_extension_results`.

```sh
python -m normal_parts.warning_cache ROOT SEED CACHE/SEED.bin.xz --trim-edges
python -m normal_parts.density_extension ROOT CACHE SEED OUTPUT/SEED.json.xz
```

## Complete breakfast-box fits

We retrained the complete inspector at starts 42 and 7. Both runs selected the material route. All 550 evaluations reproduced the expected counts of marked, predicted and correctly highlighted pixels.

| Start | Structural Dice | Mean per damaged photo | Complete misses | Good boxes flagged |
|---|---:|---:|---:|---:|
| 42 | 86.75% → 86.77% | 41.95% → 43.32% | 38 → 36 | 2 of 102 |
| 7 | 86.75% → 86.82% | 42.04% → 45.01% | 38 → 34 | 4 of 102 |

No logical case changed. The 95% paired bootstrap intervals for structural Dice change were 0.000 to +0.084 and +0.008 to +0.214 percentage points. The small number of recoveries limits the strength of the conclusion. These are development results on the same photographs used to choose the method.

Run `python -m normal_parts.repeated_inspector_check SEED ROOT OUTPUT --density` twice, group the output by seed in `normal_parts_density_live.json.xz` and run `python -m normal_parts.density_progress`. The latter reuses verified fits on the other four products.
