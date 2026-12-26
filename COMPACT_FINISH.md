# Which of several plausible parts looks different?

On damaged bag 072, the earlier inspector highlighted three parts. The component counts admitted multiple possible corrections. The earlier [inventory experiment](COMPOSITION.md) narrowed the warning when one part looked unfamiliar. That also removed correct pixels on logical image 048. The new experiment focuses on surface appearance.

## Learning a reference from good parts

We used the existing repeated-patch search to learn a visual template, its spatial scale and how often it recurs. We collected examples from good training photos around the predicted centers. Among the brighter half of the pixels within the learned radius we measured two color differences, color spread, mean brightness, brightness variation and fine detail. We normalized the measurements using their training variation. Each candidate's distance to the nearest normal example must exceed the maximum observed on good validation parts to qualify as unusual.

The check only narrows a warning with multiple substantial connected regions. It considers compact regions centered close to a template response. If exactly one eligible region looks unusual, it keeps that region. Otherwise the earlier warning stays intact. The patch template and reference distributions come from normal images. The feature definitions, proximity limits and decision rule are manual choices. This step uses nearest-neighbor comparison.

Using only the two color differences, adding color spread or using all six measurements changed the same single benchmark photo in each run. Against the [trimmed detector](BOUNDED_GROWTH.md), the first warning shrank from 3,921 to 1,293 pixels while preserving 959 correct pixels. The second shrank from 3,922 to 1,285 while preserving 962 correct pixels. The annotation covers 984 pixels. No logical prediction changed. A single case gives limited evidence and both paired intervals include zero.

## Controlled changes on good validation photos

We split 60 good validation photos into even and odd positions. Each half supplied the distance limit for the other. We placed equal-sized candidate disks at the learned part centers. Each trial changed one randomly chosen disk and asked the method to select just that disk. The following counts are correct selections for the three tint changes and total selections on the two controls.

| Trial | Two features | Three features | Six features |
|---|---:|---:|---:|
| Unchanged control | 7 | 1 | 1 |
| Add 25 to each channel | 6 | 1 | 1 |
| Blue +18, red −18 | 54 | 59 | 59 |
| Blue −18, red +18 | 54 | 59 | 59 |
| Blue −8, red +8 | 32 | 39 | 54 |

Every row uses 60 photos. The two-feature version selected the wrong disk once on the mild change. The full descriptor made no incorrect selections on the tint trials. It also chose a disk in one unchanged photo. These controls test sensitivity to artificial color changes on known candidate masks. Real defects and component discovery remain harder.

## Reproduction

Use the [trimmed mask cache](PATCH_DENSITY.md) for the first command. Both commands use the screw-bag root.

```sh
python -m normal_parts.compact_finish ROOT CACHE normal_parts_compact_finish.json.xz
python -m normal_parts.finish_control ROOT | xz -c > normal_parts_finish_control.json.xz
python -m normal_parts.finish_results
python -m unittest tests.test_compact_finish
```

## Preliminary combined comparison

Replaying the [rotation check](DIM_REPETITION.md) and the surface comparison on saved screw-bag predictions gives the following estimates. The surface check left both images changed by the rotation check alone.

| Training start | Earlier structural Dice | Estimated structural Dice | Complete misses before and after |
|---|---:|---:|---:|
| 42 | 73.27% | 74.40% | 17 → 16 |
| 7 | 76.80% | 79.04% | 12 → 11 |

These estimates still fall short of 85%. The [five-product table](FIVE_PRODUCT_PROGRESS.md) uses the earlier verified scores pending full retraining.

For each start, run `python -m normal_parts.repeated_inspector_check SEED ROOT OUTPUT --confirmed-dim`, then repeat with a separate output directory and `--compact-finish`. Group each pair of reports by seed in `normal_parts_dim_live.json.xz` and `normal_parts_finish_live.json.xz` respectively. The verification commands `python -m normal_parts.dim_progress` and `python -m normal_parts.finish_progress` require those full-run archives. They check the selected inspection method and pixel counts for each photograph before computing five-product scores.
