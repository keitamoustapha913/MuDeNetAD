# Checking broad warnings against local evidence

The [exterior study](SHARED_EXTERIOR.md) left bottle structural Dice below 85% in both runs. Two errors accounted for much of the remaining disagreement. A broad warning could suppress a more precise comparison of printed details. The color network could also include a faint fringe far beyond a strong stain.

## Two checks

We reuse the healthy appearance groups, aligned print templates and neural color detector. The surrounding appearance, local classifier and nearest template must agree on the group. The template error must also be within its learned limit.

* When surrounding appearance is within its normal range, we revisit warnings larger than half the area of the largest learned print region. We rerun both print alignments with an empty starting mask. If they agree on new damage and the resulting outline covers less than one eighth of the original warning, we use that outline. This can discard a genuine simultaneous defect.
* When surrounding appearance exceeds its normal range, we consider warnings covering at most half the learned material area. The color detector must exceed its healthy count limit and support at least 85% of the warning at probability above 0.5. We estimate the typical direction of the brightness and color change using the median of the five-cell local features. Projecting each change onto this direction measures how strongly it resembles the typical change. We use the 90th percentile as the peak. When the median strength is below 60% of a positive peak, we keep pixels reaching 40% of that peak. We intersect with the original warning and reject empty replacements.

The second check can cut away real damage. In a retrospective inspection of damaged bottle 053 at seed 42 the warning shrank from 19,376 to 9,888 pixels. Correctly highlighted pixels fell from 8,052 to 7,762. That removed 9,198 false positives at a cost of 290 correctly highlighted pixels. On damaged bottle 029 the first check replaced 17,800 incorrectly marked pixels with a 396-pixel outline covering 301 of the 302 annotated pixels.

## Scope of the evidence

These checks use existing networks and healthy statistics. There is no new neural training objective here. We chose the rules after reviewing benchmark errors, including the overly aggressive trimming of broad, uneven color changes. Results on these photos are retrospective. Repeating the runs tests reproducibility. A blind evaluation is still needed to test transfer. The other four products lacked the required learned placements and retained their archived predictions and scores.

## Bottle results

Each pair shows seeds 42 and 7. Both runs preserved the previous logical hit counts of 120 / 118 out of 142 and six false alarms out of 94 healthy photos.

| Setting | Logical Dice | Structural Dice | Combined Dice | Damage hits out of 94 | Mean damage Dice per photo |
|---|---:|---:|---:|---:|---:|
| Previous inspector | 86.131 / 85.407% | 83.033 / 84.340% | 85.742 / 85.349% | 88 / 88 | 73.122 / 73.630% |
| Print review only | 86.131 / 85.407% | 84.503 / 84.340% | 85.942 / 85.349% | 89 / 88 | 74.040 / 73.630% |
| Color review only | 86.141 / 85.411% | 84.787 / 85.819% | 85.989 / 85.544% | 88 / 88 | 73.942 / 74.313% |
| Both checks | 86.141 / 85.411% | 86.327 / 85.819% | 86.191 / 85.544% | 89 / 88 | 74.860 / 74.313% |

Both runs exceeded the pooled structural target. The print correction helped only the first run. The color check improved both runs by refining existing outlines. Most of the remaining misses still need a new source of evidence.

## Reproduction

The report refits the previous bottle inspector and checks its pooled metrics and counts. All four other collections decline the check and reuse archived results. Run from the repository root in the project Python environment.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_contrast_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_contrast_42.txt) · [Seed 7 report](shared_contrast_7.txt)
