# What if a broken component still produces a confident landmark?

On screw bag 037 the [withheld-object network](WITHHELD_OBJECT.md) highlighted almost entirely healthy material. The marked defect is at one end. The inspector already knew how to locate a missing attachment from the remaining body. But it only checked when the landmark confidence fell below the smallest score on good validation photos. On this photo the landmark scores were 0.84 and 0.77, above the limits of −0.03 and 0.25. The check never ran.

## A second opportunity to inspect the attachment

We used the existing network trained to find elongated parts. We removed material explained by all detected landmarks, then measured the largest remaining body. On good validation photos the largest such areas were 749 and 730 at half resolution. On bag 037 the network measured 1,028 and 977. The [learned end comparison](TIP_MEMORY.md) then proposed the location of the missing attachment.

This signal can also come from a genuine extra object. We tested replacing the previous mask, requiring a silent detector, requiring disjoint masks and additionally preserving any previous warning at least as large as the proposed end. Only the last rule recovered the missing attachment in both main fits while preserving all logical warnings. The decision criteria are engineered and benchmark-informed. The network, thresholds and reference appearances were fitted on good photos.

| Rule on saved predictions | Structural Dice at 42 | Structural Dice at 7 |
|---|---:|---:|
| Earlier length review | 75.97% | 80.34% |
| Replace all qualifying warnings | 73.49% | 80.53% |
| Silent only | 75.97% | 80.53% |
| Require disjoint masks | 73.69% | 80.53% |
| Also preserve larger warnings | 76.53% | 80.53% |

The disjoint rule alone erased every correct pixel on logical bag 056 in both fits. Protecting larger warnings kept the original prediction. The final rule only changed damaged bag 037. On that photo the detector highlighted 911 and 779 of the 1,376 marked pixels, respectively. A third network start at 13 recovered 1,000. A fourth at 31 selected the wrong location, with zero overlap. All four starts evaluated the same photos. One recovered case provides limited evidence.

## Reproduction

We first measured the independent candidates at 42 and 7. We then refit both and added starts 13 and 31. The second pass computes spatial intersections against the [protected mask cache](GAP_PRACTICE.md) for both earlier inspectors. The replay rejects a proposal if the intervening length review changed the cached input counts. The first pair of archives must match the second pass on every candidate.

```sh
for seed in 42 7; do
    python -m normal_parts.visible_anchor "$seed" ROOT FIRST
done
for seed in 42 7 13 31; do
    python -m normal_parts.visible_anchor "$seed" ROOT SECOND CACHE
done
python -m normal_parts.anchor_progress
python -m unittest tests.test_anchor_review
```

Group FIRST and SECOND by seed in `normal_parts_visible_anchor.json.xz` and `normal_parts_visible_overlap.json.xz`. Use `python -m normal_parts.warning_cache ROOT SEED FINAL/SEED.bin.xz --anchor-review` for fresh integrated fits, then `python -m normal_parts.anchor_progress --verify ROOT FINAL` to recount every prediction.

## Integrated verification

After refitting both inspectors we unpacked 682 masks and recounted predicted area, annotated area and intersection for every photograph. All counts matched the replay. Structural Dice reached 76.53% and 80.53%, with 14 and nine complete misses. Logical Dice remained 96.60% and 96.32%. The paired bootstrap intervals for the structural gain include zero because only one photograph changed. The [regional patch experiment](PATCH_MASS.md) separately investigates the larger difference between the two runs.
