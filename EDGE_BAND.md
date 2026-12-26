# Can a learned check improve an existing outline?

The [earlier analysis](PASTE_PROMPT.md) found 49,478 and 47,827 incorrect pixels on damaged bags where the warning already touched the defect. Complete misses accounted for 6,763 and 1,932 incorrect pixels. Replacing entire outlines with a network trained on pasted objects reduced structural Dice. We therefore tested letting the network decide only disputed pixels near an edge.

For each small warning we measure the cost of reaching its interior and exterior. Crossing a strong edge costs more. A two-pixel band lets the boundary follow nearby changes in appearance. A wider band can move a warning onto a different object.

We created 1,600 synthetic examples from normal photographs for each fit. A small neural network learns whether a disputed pixel belongs to the pasted region using brightness, gradients, local color comparisons and the two candidate masks. We change a pixel only when the network assigns the alternative a score above 0.95. This score is not a calibrated probability. We leave inventory warnings intact because a relationship can involve regions without visible edges.

## Comparison on the same incoming masks

| Method | Structural Dice at 42 | Structural Dice at 7 |
|---|---:|---:|
| [Earlier inspector](STRIP_PRACTICE.md) | 79.91% | 82.00% |
| Follow edges within seven pixels | 76.95% | 79.66% |
| Follow edges within two pixels | 80.08% | 82.10% |
| Learned check without inventory protection | 80.31% | 82.41% |
| Protected local color and texture rule | 80.28% | 82.40% |
| Protected network trained at 42 | 80.20% | 82.30% |
| Protected network trained at 7 | 80.18% | 82.31% |
| Protected network trained at 13 | 80.15% | 82.28% |
| Protected network trained at 31 | 80.14% | 82.27% |

The hand-designed appearance rule at a normalized contrast threshold of 0.333 scored slightly higher than the protected network. We carried the learned version forward to test learning the pixel decision from normal data. Without protection, logical Dice fell to 96.58% and 96.30%. Width and score choices were informed by this benchmark.

With matching starts, paired resampling of good and damaged photographs separately gave 95% intervals of +0.12 to +0.49 and +0.12 to +0.52 percentage points for the structural Dice change over 5,000 draws. These intervals describe variation on this development set. They do not account for method selection. No complete miss was recovered or introduced. The two starting detectors still differed considerably on the same large defects.

## Reproduction

Use the packed predictions from the [surface experiment](STRIP_PRACTICE.md) as STRIP_CACHE. Supply the screw bag directory as ROOT. Use empty output directories.

```sh
python -m normal_parts.edge_band_check ROOT STRIP_CACHE OUT/raw.json.xz
python -m normal_parts.edge_vote_check ROOT STRIP_CACHE OUT/votes.json.xz
for seed in 42 7 13 31; do
    python -m normal_parts.edge_teacher_check "$seed" ROOT STRIP_CACHE OUT
done
```

The archive normal_parts_edge_trials.json.xz groups these six JSON objects by filename before the first dot. The raw report stores proposal and intersection counts. Other reports store union and intersection counts for changed proposals. Subtracting the incoming counts from their sum reconstructs the corrected pixel counts.

```sh
python -m normal_parts.edge_band_results
python -m normal_parts.edge_progress
for seed in 42 7; do
    python -m normal_parts.warning_cache ROOT "$seed" "FINAL/$seed.bin.xz" --edge-teacher
done
python -m normal_parts.edge_progress --verify ROOT FINAL
python -m unittest tests.test_edge_band
```

## Can combining training starts fix large errors?

We also reloaded both incoming sets of 341 predictions and measured their pixel intersections. This comparison uses the earlier surface network outputs before boundary refinement. A combined warning accepts pixels from either run. Requiring overlap first discards a warning when the two masks share no pixels.

| Decision | Structural Dice | Mean per damaged bag | Complete misses | Good bags flagged |
|---|---:|---:|---:|---:|
| Shared pixels only | 81.27% | 72.79% | 8 | 3 |
| Either run | 80.72% | 75.45% | 4 | 8 |
| Either run after requiring overlap | 82.08% | 72.48% | 8 | 3 |
| Perfect decisions on all disputed pixels using annotations | 86.56% | 79.33% | 4 | 3 |

The last row is a diagnostic ceiling. It credits every correct pixel found by either run and keeps only false positives common to both. It requires the answer key and cannot serve as a detector. Even this ceiling leaves four complete misses. The simple combination raised the pooled result slightly over the stronger incoming run but doubled its misses. We did not adopt it. The next experiment examines shared errors inside object outlines.

Run `python -m normal_parts.paired_boundaries ROOT STRIP_CACHE` to repeat this comparison.

## Verification after complete retraining

We retrained the integrated inspector at starts 42 and 7. We read all 341 saved masks per start and compared actual, predicted and overlapping pixel counts with the reconstructed records. All 682 triples matched. This verifies counts, without claiming byte-for-byte identical masks.

| Start | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged photo | Complete structural misses |
|---|---:|---:|---:|---:|---:|
| 42 | 96.60% | 80.20% | 96.29% | 72.93% | 8/82 |
| 7 | 96.32% | 82.31% | 96.06% | 76.48% | 4/82 |

The [five-product comparison](FIVE_PRODUCT_PROGRESS.md) retains the other four verified paths. Both runs clear 14 of 15 targets. The [opening experiment](ENCLOSED_SPACE.md) is excluded.
