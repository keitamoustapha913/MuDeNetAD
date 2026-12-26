# Does a second network find the rest of a damaged part?

Some large damaged parts received only a small warning. On screw bag 068 the [trimmed detector](BOUNDED_GROWTH.md) found 1,562 of 4,985 marked pixels at both training starts. The challenge is to extend the warning over the rest of an unfamiliar object without also highlighting healthy neighbors.

We took automatically extracted foreground regions from good training images, rotated and stretched them, and changed their color and brightness. We blended each region into a crop from a different random draw of normal photographs. A small convolutional network practiced outlining the inserted material. A third of the crops stayed intact. We trained on the area where appearances vary between photos, then averaged predictions over four orientations. The network received no benchmark masks.

## Testing the warnings

We summed positive scores in each connected region of at least 16 pixels. We required this sum to exceed the largest sum on 60 normal validation images. Each comparison starts from the same verified masks, before the [dim material](DIM_REPETITION.md) and [finish](COMPACT_FINISH.md) checks. We evaluated 341 images per start.

| How we extend the earlier warning | Structural Dice at 42 | Structural Dice at 7 |
|---|---:|---:|
| Leave unchanged | 73.27% | 76.80% |
| Add all qualifying regions | 59.75% | 76.73% |
| Require at least one shared pixel | 70.49% | 76.73% |
| Require half the smaller area in common | 71.20% | 76.73% |
| Require a shared pixel and mean score above the normal maximum | 72.39% | 76.73% |

None recovered a complete miss. Adding all regions flagged five additional good bags at start 42. On bag 068, requiring contact improved coverage to 3,474 pixels at start 42. But the new region on bag 063 also extended far beyond the damage, increasing the warning to 14,357 pixels for 6,073 annotated pixels. At start 7 the validation maximum was over four times larger and only two images qualified. We excluded these approaches from the shared inspector.

## Reproduction

Use the [trimmed mask cache](PATCH_DENSITY.md) as CACHE, the screw-bag directory as ROOT and a new directory as OUT. Group the two compressed JSON reports by seed in `normal_parts_altered_parts.json.xz`.

```sh
for seed in 42 7; do
    python -m normal_parts.altered_parts "$seed" ROOT CACHE OUT
done
python -m normal_parts.altered_parts_results
python -m unittest tests.test_altered_parts
```

## Requiring agreement about the whole region

A single shared pixel allowed the new network to join unrelated objects to a warning. We tested a different rule. Divide the shared area by the area covered by either outline. If this ratio reaches one third, add the connected neural region. The network scores each pixel after averaging the same four orientations. We compared three pixel cutoffs, including two estimated from normal validation photos inside the learned moving region.

| New network start | Earlier inspector | Unchanged | Score above zero | Above 99th percentile | Above 99.5th percentile |
|---|---|---:|---:|---:|---:|
| 42 | 42 | 73.27% | 73.21% | 73.55% | 73.31% |
| 7 | 7 | 76.80% | 72.64% | 76.87% | 76.81% |
| 13 | 42 | 73.27% | 73.28% | 73.56% | 73.33% |
| 31 | 7 | 76.80% | 74.65% | 77.18% | 76.95% |

The 99th percentile improved structural Dice in all four comparisons. It left logical scores and clean alarm counts unchanged. The two extra starts retrained only the new network. All comparisons use the same test photos and the earlier trimmed masks. We also screened minimum overlap ratios of one half and two thirds. The percentile and overlap ratio were selected during development. These modest gains concern boundaries and leave many defects completely undetected.

Run the following with the same cache and separate output directories. Group reports 42 and 7 in `normal_parts_outline_consent.json.xz` and 13 and 31 in `normal_parts_outline_extra.json.xz`.

```sh
python -m normal_parts.outline_consent 42 ROOT CACHE MAIN
python -m normal_parts.outline_consent 7 ROOT CACHE MAIN
python -m normal_parts.outline_consent 13 ROOT CACHE EXTRA 42
python -m normal_parts.outline_consent 31 ROOT CACHE EXTRA 7
python -m normal_parts.outline_consent_results
python -m unittest tests.test_outline_consent
```

The experimental flag `--outline-consent` in `normal_parts.repeated_inspector_check` applies this check after rotation confirmation and surface comparison. This order requires separate full runs because the new input masks may differ.

## Full runs after rotation and finish checks

Adding the 99th-percentile outline check raised structural Dice from 74.40% to 74.68% and from 79.04% to 79.10%. Mean Dice per damaged bag reached 63.28% and 68.38%. The changes affected 20 and nine damaged photographs respectively. Neither run changed any logical counts, good-image alarms or complete misses. No newly changed count involved a mask already revised by the rotation or finish check.

The paired 95% bootstrap intervals for the pooled gains were +0.01 to +0.69 and +0.01 to +0.15 percentage points. They resample good and damaged photos separately. They do not measure uncertainty from choosing settings on this benchmark.

Run `python -m normal_parts.repeated_inspector_check SEED ROOT OUTPUT --outline-consent` at 42 and 7. Group the reports by seed in `normal_parts_consent_live.json.xz`. Run `python -m normal_parts.consent_progress` to check the selected inspection method and image counts against the isolated experiment and report interactions separately.
