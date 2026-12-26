# When does a nearby pattern belong to the same defect?

The [line detector](VARIABLE_LINES.md) highlighted only 2,468 and 2,466 of 4,985 marked pixels on damaged bag 068. The object has two ends. We tested whether rotating the highlighted end by half a turn and matching it to the photograph would recover the other end.

For compact warnings we compute horizontal and vertical brightness gradients and their magnitude. Dividing by local edge strength reduces the influence of lighting. The rotated warning must touch the original and share at most 15% of its pixels. The search excludes inventory warnings. Two checks address different mistakes.

* A normal part often matches another normal part nearby. For 24 evenly spaced training photographs we find the best match to the original or rotated pattern anywhere in each image. The new match must beat the median of those maxima.
* A ring can match itself very closely. We allow a second search without the overlap limit. The adjacent match must reach at least 90% of this unrestricted score. On damaged bag 079 the adjacent score reached only 67.5% in both runs. On 068 the ratios were 91.3% and 98.8%.

The procedure uses normal reference images and engineered matching rules. It does not learn a new neural representation. We compared translation, half turns, signed gradients and the additional magnitude channel while examining the development benchmark. The choice of transformation, overlap and similarity criteria reflects this feedback.

## Comparison on saved predictions

| Decision | Structural Dice at 42 | Structural Dice at 7 |
|---|---:|---:|
| Incoming | 82.70% | 83.12% |
| Accept all touching rotated matches | 79.57% | 80.75% |
| Compare with unrestricted self match only | 82.19% | 81.54% |
| Compare with normal examples only | 82.74% | 83.06% |
| Require both checks | 83.39% | 83.69% |

Only 068 changed. The new areas included 1,994 correct pixels out of 2,375 added at start 42, and 2,017 out of 2,790 at start 7. Mean structural Dice per damaged photo reached 73.96% and 76.95%. Paired bootstrap intervals for the pooled gains include zero. Neither correction recovered a complete miss. Two additional disjoint sets of 24 training references yielded the same counts, although one of the selected matches beat the median by only 0.0018. These are repeated measurements on a single known example.

## Reproduction

Use the packed incoming masks from the line detector. The archived normal_parts_paired_detail.json.xz stores match scores, 72 normal maxima interleaved by reference group and union counts. Use an unused output path for the raw check.

```sh
python -m normal_parts.paired_detail_check ROOT LINE_CACHE OUT.xz
python -m normal_parts.detail_progress
python -m unittest tests.test_paired_detail
for seed in 42 7; do
    python -m normal_parts.warning_cache ROOT "$seed" "FINAL/$seed.bin.xz" --paired-detail
done
python -m normal_parts.detail_progress --verify ROOT FINAL
```

## Full retraining

Both integrated fits reproduced all three pixel counts on 341 images each. Logical Dice stayed at 96.60% and 96.32%. Combined Dice reached 96.34% and 96.09%. Neither fit cleared the structural target. See the [five-product comparison](FIVE_PRODUCT_PROGRESS.md) for all scores.

The [training-start comparison](START_VOTES.md) tests how much results depend on initialization and whether combining runs reduces that sensitivity.
