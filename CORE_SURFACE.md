# Distinguishing a local mark from an inventory change

A wrong count can justify highlighting several objects. A small dent on one of those objects needs a much smaller warning. On breakfast box 054 the previous detector marked 39,284 pixels in one fit for a 772-pixel dent. Another fit missed it entirely. We traced the broad warning to the count network. That same network also flagged 38,718 pixels on healthy box 026.

## Two views of each component

We train [two count networks](CORE_INVENTORY.md) on normal examples at neural landmarks. The second sees half the usual radius. The first detector already requires all expected items to be visible before issuing a surplus warning. We reconsider only a partial surplus matching the entire current prediction, with a confidence margin between half and all of the original learned limit. We retain the warning when the second network also sees an inventory violation with at least half its own normal margin.

Otherwise we search near the landmarks for a dark center surrounded by brighter material. We compare eight directions and allow one weak direction. The search radius and the size of the mark scale with the learned component size. Only a peak above the median of the strongest responses in normal validation photographs can retain pixels, and only inside the original warning. This rule cannot recover an empty prediction. Applied indiscriminately, even high contrast thresholds pick up normal stems.

## A separate test for misplaced warnings

On damaged box 029 a material shortage alarm covered an entire compartment and missed a dark stain elsewhere. For each pixel we learn the lowest average brightness over a 51-pixel square seen in training. A dark patch must exceed the most extreme drop on normal validation images. We grow the patch to half that threshold. We replace a warning only when it exactly matches the learned material shortage mask and is entirely disjoint from the dark patch.

Both checks run only on the automatically selected material path. Human choices include the confidence fractions, the patch sizes, the contrast statistic and the replacement rules. We chose the experiments after inspecting benchmark errors.

## Which changes mattered?

Fresh integrated fits matched the earlier counts before correction and the replayed decisions after correction across all 550 evaluations. The independent local check also reproduced all proposal counts. Seed 42 stayed at 85.89% structural Dice with 41 complete misses. The table shows seed 7.

| Intervention | Structural Dice | Mean per damaged image | Complete misses | Good boxes flagged |
|---|---:|---:|---:|---:|
| Previous | 82.16% | 35.76% | 45 | 5 |
| Clear uncertain warnings rejected by the second count network | 84.42% | 35.72% | 46 | 4 |
| Retain local marks in those warnings | 84.45% | 36.72% | 45 | 4 |
| Dark patch correction alone | 83.48% | 36.69% | 44 | 5 |
| Both corrections | 85.83% | 37.65% | 44 | 4 |

The dent warning shrank to 797 pixels, including 707 of 772 damaged pixels. The stain warning recovered 3,913 of 4,310 damaged pixels. The warning on good box 026 disappeared. The second network confirmed the warning on logical case 057. No prediction on a logical anomaly changed. Removing a false alarm on a good box increased pooled logical Dice because the evaluation also counts those false positives.

The margin is sensitive to the mix of photographs. Dropping one photograph at a time gave minimum structural scores of 85.02% and 84.98%. In 5,000 resamples of good and damaged photographs within their groups, only 62.72% and 62.16% cleared 85%.

## Reproduction

Use the breakfast-box dataset directory for ROOT. Create separate directories for independent and integrated fits. The integrated audit calls the earlier detector separately to record the original predictions.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT/stage" "$OUT/live"
for seed in 42 7; do
    python -m normal_parts.core_surface_check "$ROOT" "$seed" "$OUT/stage/$seed.json.xz"
    python -m normal_parts.core_inspector_check "$ROOT" "$seed" "$OUT/live/$seed.json.xz"
done
python -m unittest tests.test_core_surface
python -m normal_parts.core_surface_results
```

The last command checks the committed evidence. The stage archive groups the first command's results by seed string. The live archive groups the second command's results by seed string and dataset directory name. The audit compares the original counts with the [previous experiment](OVERHANG.md), checks local proposals against separate fits and replays the decisions using the saved eligibility flags and independent count classifications. It checks per-image counts of annotated, correctly marked and predicted pixels. It does not verify exact pixel coordinates from the archives.

## Third initialization

We repeated the full comparison with seed 13 to test sensitivity to training. Structural Dice was 84.46% both before and after the checks. The second count network confirmed the one eligible warning. This fit missed 44 of 90 damaged boxes and flagged seven good boxes. One false warning alone covered 15,472 pixels on good box 071. A third fit on these photographs tests training variability within the same development benchmark.

Run the integrated command above with seed 13 to regenerate the extra record. Use `python -m normal_parts.core_seed_results` to compare all three fits and resample the good and damaged photographs separately.
