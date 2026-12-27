# When the whole label turns

On bottle 089 the [aligned print check](SITE_PRINT.md) found 1,873 of the 17,262 marked pixels in the first run. The drawing and its border had turned together. The annotation covers both the new label and the space it would normally occupy.

## A second opinion about orientation

The [detail tracker](SITE_ANCHOR.md) finds an internal drawing and its surroundings independently. We test for rotation only when the best upright drawing matches worse than every healthy validation example and the distance between the two position estimates exceeds every validation distance. This prevents a plausible rotated match elsewhere from replacing a correct warning when the original drawing is intact.

The [rotation search](SPIN.md) reuses the normal templates learned from neural landmarks. It compares turned versions of the expected detail with upright versions of all normal varieties. The improvement must exceed the validation range and the turned match must reach the normal quality floor. The mask covers both orientations at the estimated center. We leave half turns to the print check because a drawing can turn over inside an unchanged rectangular label.

The normal distributions come from images. The two comparison rules, angle spacing and choice to exclude half turns are engineered. There is no area cutoff in this comparison.

## Bottle benchmark

Scores are pooled Dice percentages for seeds 42 and 7.

| Method | Logical | Structural | Combined |
|---|---:|---:|---:|
| Aligned print | 85.26 / 85.32 | 70.50 / 69.65 | 83.39 / 83.25 |
| One upright reference | 82.02 / 83.75 | 74.82 / 73.38 | 81.17 / 82.41 |
| All upright varieties | 84.47 / 85.32 | 74.82 / 73.38 | 83.28 / 83.77 |
| Also require weak and displaced detail | **85.26 / 85.32** | **74.82 / 73.38** | **83.96 / 83.77** |

The selected rule changed six and seven damaged photos. On 089 it covered 13,988 and 13,936 marked pixels. On 088 at seed 7 it lost 1,050 correct pixels while removing 2,347 predicted pixels. Mean structural Dice increased from 64.84% and 60.31% to 67.15% and 62.46%. Complete misses remained at 9 and 14 of 94.

No healthy or logical predictions changed. The other four collections did not qualify for the detail tracker. The experimental pipeline still clears 13 of 15 pooled thresholds. Benchmark inspection informed development and the gains depend on few examples.

## Reproduction

Run `python -m normal_parts.site_turn_results` and `python -m unittest tests.test_site_turn tests.test_site_print`. For live inference, use `normal_parts.site_turn.inspect` with the predictions entering the print stage. It runs both checks with one shared fit.

The comparison uses the existing site anchor and spin archives. To repeat the orientation fit run `python -m normal_parts.spin_check BOTTLE_ROOT 42 OUT_DIR --alternatives` in an environment with an existing output directory and repeat with 7. Compare each output with the corresponding alternative record in `normal_parts_spin_results.json.xz`.

Both fresh orientation fits exactly reproduced the validation limits and all 330 candidate records per seed, including intersections and predicted areas.
