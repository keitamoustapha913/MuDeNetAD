# Follow the outer edge while protecting the center

Two [incoming inspectors](EDGE_BAND.md) disagreed on a large object in damaged bag 075. One highlighted 5,674 of 9,439 marked pixels. The other covered 9,375 but added 2,697 false pixels. We need a way to grow a partial warning and trim a broad one.

## Where the error comes from

We first generated closed contours using local brightness thresholds and edges. For diagnosis only, we let the annotations choose the contour with the fewest wrong pixels per photo, including keeping the original. Even that choice reached only 80.45% and 83.12% structural Dice. This minimizes pixel errors per photograph and does not maximize pooled Dice. The contour family often lacked a useful complete boundary.

For the next experiment we trace a path around an opening. We measure how brightness changes along 128 directions and penalize jumps between neighboring directions. Two passes around the center let us use a continuous middle revolution. We trace both a rising and a falling edge. The proposed material lies between them.

We find recurring opening sizes on normal training images. A small neural classifier learns to distinguish those centers from randomly displaced centers using radial measurements. On 102 automatically located validation openings, the two fits accepted 88 and 89 original centers and 8 and 10 displaced centers. These are pseudo-labels.

The inspector preserves inventory warnings. For other compact warnings, the traced band must overlap the existing warning by at least 0.60 IoU and the center score must exceed 0.5. We retain previously warned pixels inside the outer boundary and add the band. We do not automatically clear the center. In the [dark insert control](ENCLOSED_SPACE.md) each fit changed only three of 96 simulated warnings and erased zero of 72,115 inserted pixels. This check provides limited coverage.

## Comparison using the same two incoming runs

| Method | Structural Dice at 42 | Structural Dice at 7 |
|---|---:|---:|
| Incoming | 80.20% | 82.31% |
| Replace with band | 81.33% | 82.67% |
| Add band only | 81.33% | 82.34% |
| Preserve center and trim outside | 81.42% | 82.90% |
| Same correction without neural score | 81.42% | 82.90% |
| Same correction at 0.70 IoU | 80.25% | 82.51% |

We tested three radial penalties, five overlap limits and five correction policies. These comparisons informed the choice of settings. The selected penalty uses a scale of 40 radial samples. At this overlap limit the neural check has no measurable incremental effect. All four classifier starts gave identical corrected counts for each set of incoming warnings. The rules for finding openings and following edges remain engineered.

Only three and four photos changed. On 075 the corrected counts reached 8,215 correct of 8,339 predicted pixels and 9,190 correct of 10,217 predicted pixels. On 069 some true pixels were lost as well as false positives. Mean structural Dice per damaged photo reached 73.19% and 76.63%. The 95% paired bootstrap intervals for pooled improvements were −0.01 to +3.63 and −0.002 to +1.39 percentage points. Both include zero. No complete misses were recovered. This is retrospective evidence on a small number of cases.

## Reproduction

Use the earlier boundary inspector's packed masks as EDGE_CACHE and the screw bag directory as ROOT. Use a new path in place of OUT.xz to regenerate the archived normal_parts_radial_check.json.xz. The results module lists band replacement, addition and outer trimming with margins of zero, two and four pixels, in that order. Each entry contains pooled and per-image structural Dice.

```sh
python -m normal_parts.outline_pool ROOT EDGE_CACHE
python -m normal_parts.radial_check ROOT EDGE_CACHE OUT.xz
python -m normal_parts.radial_results
python -m normal_parts.radial_control ROOT EDGE_CACHE
python -m unittest tests.test_radial_profile
for seed in 42 7; do
    python -m normal_parts.warning_cache ROOT "$seed" "FINAL/$seed.bin.xz" --radial-profile
done
python -m normal_parts.radial_progress --verify ROOT FINAL
```

Refitting the correction on the saved incoming masks matched all 682 expected pixel-count triples.

## Full retraining

Both integrated fits reproduced the expected actual, overlapping and predicted pixel counts on all 341 images each. Structural Dice was 81.42% and 82.90%. The subsequent [line correction](VARIABLE_LINES.md) was evaluated separately.
