# Finding a foreign part when only its surface looks familiar

The earlier inspector could recognize a threaded surface yet produce an empty warning. On one dark foreign object the texture network recognized 1,033 pixels in the first run and 508 in the second. The inventory model already accounted for the expected parts elsewhere. A rule based on the largest unexplained area alone would also flag normal bags whose objects were slightly misaligned.

## Two ways to check the leftover texture

We compare the neural texture mask with the projected inventory. We remove the expected parts and their immediate surroundings, then inspect the largest remaining group inside the learned moving region. We ignore groups smaller than half the square of the learned landmark radius.

* **Dim material.** When no warning exists, check whether the group is darker on average than every substantial group in normal validation. Require the neural texture to cover at least the usual fraction of the expected elongated parts. This prevents a poorly aligned inventory from explaining away the real parts and turning them into warnings.
* **Extra landmark.** Check whether the detector's next candidate lies within one learned radius of a smaller than typical group. Its score must exceed the 95th percentile of spare scores on normal validation images. This lets two weak signals reinforce one another.

For a dim group, we follow connected unusual features from the [synthetic insertion network](MOBILE_COPY.md) at the 97th percentile of normal training distances and extend the edge by three pixels. For an extra landmark we use the 99th percentile. If an existing warning covers less than three times the group's area, we simply expand the texture group by three pixels. The two networks learn from normal images. The choice of checks, percentiles and expansion sizes remains hand designed.

## Evaluation on 341 bags

| Method | Structural Dice, seed 42 | Seed 7 |
|---|---:|---:|
| Previous result | 77.61% | 75.06% |
| Dim material alone | 79.51% | 76.61% |
| Extra landmark alone | 78.44% | 77.93% |
| Both checks, original texture only | 78.94% | 78.05% |
| Both checks, expanded texture only | 79.34% | 78.44% |
| Both checks, broad feature region | 79.80% | 79.10% |
| Both checks, narrow feature region | 79.12% | 78.81% |
| Both checks, conditional outlines | **80.29%** | **79.46%** |

The dim check recovered two previously empty warnings per run. The extra landmark recovered one more in seed 42. On that same photograph in seed 7, it reduced an oversized warning from 11,716 to 2,400 pixels and increased correct overlap from 1,015 to 1,615 pixels. It also improved one smaller warning in seed 42. The detector still sometimes extends beyond the true boundary. In one example it highlighted 1,996 pixels for a 1,197-pixel defect.

Mean Dice per damaged bag increased from 58.06% to 61.64% and from 57.98% to 60.61%. Complete physical misses fell from 20 to 17 and 18 out of 82. The replay changed no logical predictions and no good-image alarms. The other four products use their earlier archived counts. Benchmark failures guided the mechanism, so these results measure retrospective progress.

## Reproduce

Run from the repository root in the vision environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
    python -m normal_parts.mobile_fragment_check .artifacts/cross/screw_bag /tmp/fragments "$seed"
done
python -m normal_parts.mobile_fragment_results /tmp/fragments
python -m unittest tests.test_mobile_fragment
```

Omit the directory argument to replay the committed counts. Training uses 360 good photographs and calibration uses 60 separate good photographs. The evaluation records test overlap only after generating the candidate masks.

Fresh fits at both seeds reproduced all 60 validation records and all 341 test records per run, including the candidate overlap counts. This comparison does not establish pixel-by-pixel identity. Scores in the table are rounded directly from counts.

A separate probe searched for unusually bright patches on the neural texture mask. Across three averaging widths and four brightness thresholds, exceeding the largest normal validation area failed to recover the missed bright surface defects and several settings flagged good bags. The detector excludes this probe. Comparing appearance within an aligned component remains a more promising next experiment.
