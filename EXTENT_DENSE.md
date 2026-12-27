# Let the network find parts beyond the first two

Of the 49 and 55 logical bag defects missed by [three length checks](EXTENT_PROFILE.md), 26 and 29 had no overlap even with any of the three unfiltered predictions. Reviewing the photos showed short parts and extra parts. A rule for accepting existing warnings could only address part of the problem.

## Where the training signal came from

The same scan across all five categories produced two recurring lengths only on screw bags. On 166 of the 360 normal bags, at least three outlines agreed at both ends of each length and the starts were separated. Those automatically selected examples supplied training targets.

We reused AreaNet to predict likely part locations over the whole image. We then aligned each detection using a template averaged from normal images. A second network learned how far the part extends. The system can now measure a part even when no individual brightness threshold produces a complete outline.

We inspected five peaks. A third peak stronger than every third peak on 60 normal validation photos triggered a count check. If three parts are present we outline each candidate of the overrepresented length with the median normal shape. For a pair we mark the interval where its measured length differs from the expected one. The earlier round-part warnings take priority.

The reliability network learned from 60 normal validation records and 2,048 simulated substitutions and changes in length. It decides when to use a new length outline over the prior vote with the added count check. Its maximum normal training score supplies the cutoff, so these 60 photos are calibration data. The test photos were used for retrospective evaluation and research decisions.

## All 341 bag photos

Each cell gives seeds 42 and 7. Scores are percentages. A complete miss has zero overlap.

| Check | Logical pooled Dice | Mean logical Dice | Misses of 137 | False alarms of 122 | Combined pooled Dice |
|---|---:|---:|---:|---:|---:|
| Previous unanimous vote | 67.21 / 66.47 | 42.67 / 39.94 | 49 / 55 | 2 / 2 | 61.55 / 60.88 |
| New locations and lengths | 67.60 / 66.93 | 54.09 / 54.98 | 15 / 9 | 10 / 12 | 61.85 / 61.30 |
| Also check third peak | 67.93 / 67.25 | 57.12 / 57.85 | 9 / 7 | 10 / 12 | 62.17 / 61.61 |
| Count check alone over previous vote | 67.54 / 66.84 | 45.67 / 43.43 | 43 / 48 | 2 / 2 | 61.85 / 61.23 |
| Learned reliability with maximum cutoff | 67.94 / 67.25 | 57.41 / 57.56 | 10 / 8 | 7 / 11 | 62.19 / 61.59 |

Rerunning training and evaluation reproduced both seeds' complete dense records, including validation measurements, test measurements and per-image counts. The reliability check reduced false alarms at the cost of one additional logical miss per run. It did not consistently improve Dice. The dense detector still assumes a normal pair and uses engineered scale ratios and comparison rules. It is separate from the main five-product detector.

## Reproduce

From the repository root with the five dataset directories, run

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m normal_parts.extent_dense_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.extent_reliability
python -m unittest tests.test_extent_dense
```

The first command regenerates normal_parts_extent_dense.xz using the earlier round and length archives. The second fits and evaluates the reliability network from that archive.
