# What went missing in the pushpin photos?

Four logical cases lost all overlap in both [signed quantity runs](SIGNED_QUANTITY.md). Looking at the photographs revealed that the annotated defects were missing compartment walls. Most of the visible pushpins were quite ordinary. Measuring only the amount of an appearance across a photo gave little information about which narrow boundary had disappeared.

## A shared disappearance check

We first estimate average brightness and local contrast at each location across the normal training photographs. This uses the original working resolution, with a 640-pixel long edge. We retain locations where the magnitude of the usual local contrast exceeds its standard deviation. This step assumes that stable details occupy similar positions across normal views.

A single small network trains on the five collections together. For each collection it samples normal pixels in the retained areas. It practices distinguishing their observed appearance from an artificial version where we replace the center brightness with the neighborhood average, set contrast to zero and add noise. The input describes changes relative to the usual brightness and contrast. Reversing the brightness polarity preserves these features. The network receives neither a product identity nor divider coordinates.

We score locations where contrast drops by more than one standard deviation. We sum positive scores in connected regions, then retain regions stronger than any on the collection's normal validation photos. A control uses a direct contrast loss threshold in place of neural scores. Normal samples and the artificial changes are the same across seeds. The network initialization and optimization batches differ.

## Reproduction

The first command regenerates the archive. The second verifies test coverage and target areas against the previous signed quantity runs before comparing whole-mask selections. The final command runs the focused tests.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=(.artifacts/cross/breakfast_box .artifacts/five/splicing_connectors .artifacts/five/pushpins .artifacts/cross/screw_bag ~/Downloads/juice_bottle)
python -m normal_parts.fixed_detail_check normal_parts_fixed_detail.xz "${roots[@]}"
python -m normal_parts.fixed_detail_results
python -m unittest tests.test_fixed_detail tests.test_signed_quantity tests.test_conserved tests.test_fine_quantities
```

## Why the first version was insufficient

Both runs of the neural check found the four missing dividers. The contrast-only control had no correct pushpin predictions. The neural check also raised ten new warnings on good pushpin photographs in each run. Allowing every neural warning to override the prior prediction reduced five-product pooled logical Dice from 34.00% to 32.09% and from 33.46% to 31.33%. Across logical and structural cases, ten previously overlapping predictions lost all overlap in each run.

## Looking for a nearby match

A change at a single pixel may occur when a stable edge moves slightly. We search a 9 by 9 window for the strongest contrast of the expected polarity. For each pixel we retain the weakest such match seen across all normal training photos. This gives a conservative reference for how much detail should still be nearby.

The experiment compares losing any of that reference with losing more than half of it. Both use the largest connected score on normal validation images as their warning limit. We test requiring a connected warning to overlap the neural prediction. We also compare keeping the overlap alone with expanding the confirmed mask by two pixels. The search radius, loss fraction and expansion are common to all products. They are engineered choices.

```bash
python -m normal_parts.fixed_detail_check normal_parts_detail_displacement.xz --nearby "${roots[@]}"
python -m normal_parts.detail_displacement_results
python -m unittest tests.test_detail_displacement tests.test_fixed_detail
```

## Results and choice of outline

The second fit reproduced every archived neural and contrast threshold and pixel count across all 1,568 photos for both seeds. The nearby check alone still added seven alarms on good photos at each seed. Requiring overlap with the neural warning eliminated every additional good-photo alarm. Expanding the confirmed region improved mean logical Dice on pushpins at both starts.

A small detail may be only part of a larger problem. On bottle 028 at seed 42 the earlier deficit prediction covered 46,641 of 46,745 target pixels. Replacing it with the detail warning covered only 268. We preserve the earlier mask when it already identifies a deficit. Otherwise a confirmed detail can replace a surplus mask or supply a missing prediction. This choice was informed by the benchmark. Some accurate masks can still shrink, as on bottle 058. We did not change the main hybrid inspector.

| Standalone comparison | Seed | Pooled logical Dice | Mean logical Dice | Logical misses | Good alarms | Pushpin mean logical Dice | Pushpin logical misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Signed quantities | 42 | 34.00% | 16.10% | 327 | 37 | 19.94% | 29 |
| Confirmed detail, replace | 42 | 33.92% | 17.12% | 316 | 37 | 27.13% | 19 |
| Confirmed detail, preserve deficits | 42 | 34.07% | 17.23% | 316 | 37 | 27.13% | 19 |
| Signed quantities | 7 | 33.46% | 16.25% | 331 | 44 | 19.60% | 30 |
| Confirmed detail, preserve deficits | 7 | 33.51% | 16.98% | 325 | 44 | 24.59% | 24 |

Both starts cover exactly the same number of pixels on the four recurring divider failures.

| Photo | Target pixels | Correct pixels | Predicted pixels |
|---|---:|---:|---:|
| 062 | 939 | 644 | 706 |
| 064 | 902 | 556 | 712 |
| 065 | 881 | 613 | 770 |
| 078 | 1,952 | 1,146 | 1,404 |

The selected replay is `absent_expanded preserve`. The corresponding inference wrapper is `normal_parts.detail_displacement.DetailInspector`, taking the shared vocabulary, fitted signed quantity model and fitted displacement check. The replay uses the archived quantity predictions and newly computed detail predictions. No previously overlapping case lost all overlap. The shared experiment still misses most logical cases across the five products. Neither seed improved structural Dice.
