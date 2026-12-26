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
