# Can the other end of a part help draw the warning?

The [material detector](SUBSTANCE.md) spread into healthy shiny surfaces. On damaged bag 068 the earlier detector recognized just one end of an extra object. Rotating that warning by half a turn and matching local edge strengths found 1,521 previously missed pixels in both runs. But the same search produced stronger matches on healthy components. Run `python -m normal_parts.half_turn ROOT ANCHOR_CACHE` for this diagnostic on the earlier attachment masks.

## Find symmetry outside the learned inventory

We exclude projected normal parts and search the remaining moving region. For every possible center of rotation, sum the products of edge strengths at opposite pixels. Convolving the field with itself computes these sums. Padding prevents matching edges on opposite sides of the image through wraparound. We keep the strongest center and group nearby pairs, then draw the convex hull of the strongest group. The score must exceed the maximum on 60 normal validation images.

We compared two exclusion margins, two edge thresholds from training images and two grouping widths. Expanding every overlapping warning with a nine-pixel exclusion kernel, 90th percentile edge threshold and 31-pixel grouping kernel changed logical predictions and reduced structural Dice to 77.87% and 79.45%. Even a valid match can connect distant healthy areas.

We reused the normal [foreground regions](PROMPT_OUTLINE.md) to estimate a typical part size. Their median area was 1,310 pixels across 1,926 regions. We limit both the incoming warning and the proposed region separately to twice this area. They must intersect. This rule allows a pair of small regions and keeps larger inventory alarms intact. The size multiplier, choice of symmetry and other settings are engineered and informed by benchmark errors. The search uses the learned inventory and requires no product coordinates.

## Replay against the regional detector

| Screw-bag metric | Start 42 | Start 7 |
|---|---:|---:|
| Previous structural Dice | 77.95% | 80.53% |
| With bounded symmetry | 78.96% | 81.12% |
| Mean per damaged image | 67.94% | 71.38% |
| Logical Dice | 96.60% | 96.32% |
| Combined Dice | 96.26% | 96.04% |
| Complete structural misses | 13/82 | 9/82 |

Six damaged photographs changed per run. Both gained 910 correct pixels on 068 and 689 on 060. Photo 056 gained 125 correct pixels but also over 500 excess pixels. Photo 072 had a worse outline at start 7. The paired bootstrap interval for the pooled change at start 7 includes zero. Good and logical predictions retained their earlier counts. This check can only extend existing masks.

## Reproduction

Run `python -m normal_parts.substance_check SEED ROOT ANCHOR_CACHE OUTPUT --turn` for seeds 42 and 7. The check refits the patch network and validates each reconstructed prior mask's counts. Group the two compressed reports by seed as in `normal_parts_turn_support.json.xz`. Use `python -m normal_parts.substance_results --turn` for the unbounded controls. Use `python -m normal_parts.turn_progress` for the bounded comparison.

For integrated evaluation run `python -m normal_parts.warning_cache ROOT SEED CACHE/SEED.bin.xz --turn-support` per seed, then `python -m normal_parts.turn_progress --verify ROOT CACHE`.

## Integrated verification

Both complete screw-bag fits reproduced the training-derived area limit and the three counts on all 682 evaluations after unpacking the newly predicted masks. We checked marked area, predicted area and overlap. This verifies the reported Dice scores. The checks do not establish pixel-for-pixel identity or generalization to fresh products.
