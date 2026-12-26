# What if an estimated length runs into another part?

On good bag 025 two adjacent screws point in opposite directions. A predicted length extended into a neighbor. The warning covered 2,183 and 1,734 healthy pixels in the two runs. On bag 029 the detector also reported an unusually long part. It missed the damaged ring elsewhere in the image. Both examples raise a question about how the inspector chooses between warnings.

## Testing a second measurement

We aligned both candidates using the learned common length. We compared brightness and texture in the interval that best separates the two normal lengths. We learned two reference profiles from confident training pairs, scaling each measurement by its training spread. When each profile selected a different length we tested clearing the warning. We also tried clearing a warning if either length exceeded the longer normal mode by more than the learned tolerance. Both interventions require at least half the area covered by either the current warning or the paired length prediction to be shared.

The first check increased logical misses from three to 17 in both runs. A neighboring part can supply texture in the very place where a missing piece ought to be. Clearing all apparent overshoots also lost two logical detections at start 7. We rejected both rules.

## Comparing existing neural predictions

The revised check preserves the warning unless there is another prediction. If the measured length exceeds the longer normal mode by more than the tolerance, we check the [fragment network](FRAGMENT_SEARCH.md) for material missing elsewhere. The network must exceed its training peak. If both lengths are close to the short mode and an independent orientation estimate produces a smaller nonempty warning, we use that estimate. These decisions reuse the learned modes and existing networks. The decision rules are manual and were investigated using benchmark errors.

The table uses [saved masks](BOUNDED_GROWTH.md) from before the rotation, surface and outline changes. We measured actual overlap on the cached masks.

| Method | Structural Dice at 42 | Structural Dice at 7 | Logical misses at 42 / 7 |
|---|---:|---:|---:|
| Original | 73.27% | 76.80% | 3 / 3 |
| Clear on texture disagreement with the alarm | 74.27% | 77.59% | 17 / 17 |
| Clear on overshoot | 74.26% | 77.45% | 3 / 5 |
| Recheck fragments on overshoot | 73.94% | 77.43% | 3 / 3 |
| Narrow an ambiguous short pair | 73.51% | 77.01% | 3 / 3 |
| Both rechecks | 74.18% | 77.64% | 3 / 3 |

The two rechecks together affected only three photographs per start. On bag 029 the network identified 196 of 216 marked pixels in both runs. On bag 045 the narrower warning excluded a second part. On good bag 025 the warning shrank to 322 pixels but remained a false alarm. The paired bootstrap intervals for structural improvement include zero. Replaying only the fragment network at starts 13 and 99 recovered 196 and 201 pixels of bag 029 respectively, leaving the same three changed photos in all four comparisons. These are additional network starts on the same images.

## Reproduction

Use the [trimmed detector cache](PATCH_DENSITY.md) and a fresh output directory. Group the two reports by seed in `normal_parts_axis_witness.json.xz`. The [fragment reports](FRAGMENT_SEARCH.md) supply the independent proposals.

```sh
for seed in 42 7; do
    python -m normal_parts.axis_witness "$seed" ROOT CACHE OUT
done
python -m normal_parts.axis_witness_results
python -m unittest tests.test_axis_review
```

The experimental flag `--axis-review` for `normal_parts.repeated_inspector_check` applies these decisions after protected outline growth. Rechecking actual mask intersections is necessary because several earlier steps change the input.

## Does distance to a discovered part explain the false alarm?

We refit the fragment network at four starts. Each normal calibration limit and the area of every training-peak warning matched the archived results. We measured the shortest distance from a highlighted pixel to a detected compact-part center. On good bag 025 that distance rounded to 12–13 pixels. On damaged bag 029 it rounded to 10 pixels. Both fall inside the learned scale of 16.67 pixels. Another damaged example, 028, had a distance of 26–29 pixels. We excluded this filter.

Run `python -m normal_parts.fragment_location SEED ROOT OUTPUT` at 42, 7, 13 and 99. The [distance archive](normal_parts_fragment_location.json.xz) groups the reports by seed.

## Two full runs after protected growth

The full inspector selected the mobile route and matched the expected pixel counts on all 682 evaluations. The same three photographs changed at both starts. On bag 045 the tighter outline removed 900 and 799 predicted pixels, including 14 and 11 correct pixels respectively. The smaller warning on good bag 025 slightly increased all three pooled scores. The number of good bags flagged stayed at five and six. No logical defect changed.

| Start | Earlier structural Dice | With review | Mean per damaged bag | Complete misses |
|---|---:|---:|---:|---:|
| 42 | 75.04% | 75.97% | 64.77% | 15 of 82 |
| 7 | 79.48% | 80.34% | 69.84% | 10 of 82 |

Paired 95% bootstrap intervals for the gains were 0.00 to 2.26 and 0.00 to 2.02 percentage points. The corrections depend on few examples. A blind evaluation remains necessary.

Run `python -m normal_parts.repeated_inspector_check SEED ROOT OUTPUT --axis-review` twice, using 42 and 7. Group the reports by seed in `normal_parts_axis_review_live.json.xz`. Run `python -m normal_parts.axis_review_progress` to check the full runs against the earlier comparison.
