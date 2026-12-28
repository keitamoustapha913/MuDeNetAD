# Does each part have a different healthy partner?

A bag can contain four individually familiar parts but still have the wrong mix. If three parts look like washers, a nearest-neighbor comparison can reuse the same healthy washer three times. Requiring a different partner for each observation exposes this conflict.

## What the network learns

We repeat the [gradient search](PEAK_SET.md) for a stable count across twelve sizes. It finds four mobile centers on bags and fifteen recurring centers on trays. The other three collections have no clear separation. We retain the original count detector so the experiment isolates how we compare appearances.

At each center we take a grayscale crop, scaled by the discovered radius, and resize it to 24 by 24 pixels. A small convolutional network maps each crop to eight numbers. During training we ask for three properties.

- A rotated, shifted and slightly rescaled view of the same crop should give similar numbers.
- The sum of the numbers across a healthy set should vary little between photos.
- The individual crops should still vary, which discourages a constant answer.

These objectives provide no type names, templates or number of component types. In a control we mix crops from different healthy photographs before calculating the sum. One network is fitted per qualifying product from healthy training crops.

## How matching works

We compare the observed set against 64 healthy sets. For each reference the Hungarian algorithm assigns a different healthy partner to every observed crop, minimizing the sum of distances. The alarm score is the mean cost per pair averaged over references. The limit is the largest score on healthy validation images. Controls allow reuse of the nearest partner or measure only the extra cost of requiring unique partners.

If the detected count differs, we keep the earlier count mask. For a conflict at the expected count, we mark the region that could contain a missing part, estimated from healthy centers. This can cover most of a bag. It does not locate which specific part should be replaced. The count search, crop scale, matching rule and broad outline are still engineered.

## Isolated screw-bag experiment

All rows use the same centers and count masks. We evaluated 137 logical defects and 122 healthy photos. The last column counts healthy photos with a nonempty prediction.

| Method | Pooled logical Dice | Mean per defective photo | Complete misses | Healthy alarms |
|---|---:|---:|---:|---:|
| Count only | 33.17% | 12.39% | 110 | 2 |
| One-to-one, raw pixels | 31.38% | 12.54% | 106 | 3 |
| One-to-one, radial profiles | 34.67% | 13.00% | 108 | 2 |
| Extra assignment cost, radial profiles | 62.38% | 23.74% | 91 | 2 |
| Learned crops, allow reuse | 31.95% / 35.10% | 12.42% / 12.99% | 109 / 109 | 4 / 2 |
| One-to-one, shuffled training | 50.31% / 51.20% | 18.38% / 18.98% | 100 / 99 | 2 / 3 |
| One-to-one, intact training | 65.78% / 67.58% | 26.17% / 26.77% | 86 / 85 | 3 / 2 |

Pairs are seeds 42 and 7. The earlier [two-group classifier](PEAK_SET.md) with the same count rule reached 66.10% pooled Dice and missed 89. The new method recovered three and four more cases without fixing the number of types. Its pooled score was lower in one run and higher in the other. The four detected centers represent only part of the full inventory.

## When to enable unordered matching

We require a reliable count on at least 95% of validation images. We then randomly regroup the validation crops, preserving the total number per image. More than half the artificial sets must exceed the healthy matching limit and the rate must beat the shuffled-training control. This threshold is a development choice. Some regroupings can still have the right mix.

On bags the rates were 66.7% and 68.3% versus 16.7% and 26.7% with shuffled training. On trays the rates were 59.4% and 53.6% versus zero for both controls. The latter is a warning. A network can distinguish fixed compartments even when counts are correct. Unordered matching alone flagged 10 and 13 healthy trays. We therefore also test the existing [position check](SITE_ROUTE.md), which skips unordered matching when at least 95% of the centers align with recurring sites.

## Reproduction

Set the roots array to the juice_bottle, breakfast_box, screw_bag, pushpins and splicing_connectors directories.

```bash
python -m normal_parts.site_correspond_check "${roots[@]}"
python -m normal_parts.site_correspond_gate_check "${roots[@]}"
python -m normal_parts.site_correspond_gate_check "${roots[@]}" --allow-stationary
python -m unittest tests.test_site_correspond
```

The first command reports nearest, one-to-one and extra assignment costs. The other two refit the [shared grid segmenter](SITE_SEGMENT.md) on the other four products in turn. Only the local inventory model and references use healthy images of the product being inspected. The grid also uses local healthy calibration. The guarded variant requires high matching cost while individual nearest matches remain within the healthy limit.

## Integrated evaluation on all 1,568 photos

The position check found 99.61% of healthy tray centers close to recurring sites and skipped unordered matching there. Only bags qualified for the mobile branch. The integrated version retains the grid prediction when there is no inventory alarm, so its counts differ from the isolated experiment.

| Approach | Pooled logical Dice | Pooled structural Dice | Pooled combined Dice | Healthy alarms out of 575 |
|---|---:|---:|---:|---:|
| Grid only | 33.80 / 33.02 | 35.46 / 33.14 | 34.24 / 33.25 | 29 / 28 |
| Grid and mobile counts | 41.16 / 40.61 | 27.85 / 25.84 | 39.69 / 38.91 | 31 / 30 |
| Grid and mobile matching | 51.82 / 52.13 | 25.70 / 24.29 | 48.67 / 48.66 | 32 / 30 |
| Also match stationary sets | 51.09 / 49.23 | 14.93 / 12.42 | 45.64 / 44.02 | 39 / 42 |

Mobile matching reduced complete logical misses from 374 and 373 to 323 and 324 out of 561. Mean logical Dice per photo rose from 20.01% and 19.76% to 26.40% and 26.26%. Both integrated runs reproduced the same bag results with or without the position check. The first seed's tray regrouping rate differed slightly between isolated and integrated runs (41 versus 40 of 69). Both crossed the same threshold.

Allowing stationary matching touched more defects, with 312 and 310 complete logical misses, but the broad masks reduced pooled Dice and increased healthy alarms. Even with the position check, structural Dice on bags was only 1.56% and 1.93%. Requiring individually familiar parts for a matching alarm changed five-product structural Dice to 26.17% and 24.29%. The count branch can still interpret a damaged part as missing. A useful next experiment is to distinguish partial parts from missing ones before highlighting the full region.

These are retrospective development comparisons. The thresholds and decision to test the position check were informed by benchmark behavior. This is a separate experimental branch of the detector and leaves the stronger hybrid results unchanged.
