# Learning how a surface varies along a part

After the [color review](SHARED_TINT.md) both runs missed the entire damaged region on screw bags 022 and 031. Both have a change in brightness and color along a threaded surface. Brightness alone can be misleading because healthy metal reflects light. Comparing aligned strips also lets us examine the texture along and across each part.

The [new review](normal_parts/shared_finish.py) uses the [length model](moving_modes.py) trained on healthy bags. It samples elongated regions near the learned lengths of 115 and 166 pixels. Measurements in a central strip include brightness in the red channel, two color differences, variation across the strip and average intensity changes in both directions. The strip and smoothing widths depend on the scale of repeated components.

We compare each local observation with its five nearest healthy neighbors. A neural classifier also learns to distinguish healthy measurements from randomly perturbed copies. Each method uses the maximum smoothed score on healthy validation images as a threshold. The detector first checks the neighbor distances. A neural warning alone needs additional evidence on the same part, with distance above 70% of its validation maximum. The scores need not peak at the same position. Existing warnings are preserved.

## Results on 341 bags per run

Pairs show seeds 42 and 7. A hit requires at least one correctly marked pixel.

| Method | Structural Dice | Mean Dice per damaged photo | Hits of 82 | Healthy alarms of 122 |
|---|---:|---:|---:|---:|
| Previous | 80.22 / 78.30% | 64.91 / 62.12% | 69 / 67 | 3 / 5 |
| Neural only | 80.10 / 78.45% | 64.91 / 63.83% | 69 / 70 | 4 / 6 |
| Neighbors only | 80.68 / 78.78% | 66.83 / 64.04% | 71 / 69 | 3 / 5 |
| Selected | 80.68 / 79.08% | 66.83 / 65.36% | 71 / 71 | 3 / 5 |

Neighbors recovered 750 of 805 annotated pixels on 022 and 816 of 929 on 031 in both runs. Neural evidence added 509 of 642 on 020 and 378 of 1,545 on 035 in the second run. The latter is a partial recovery. The supporting distance check rejected healthy bag 011 in both runs but also rejected a partial detection on 034 in the second run.

These decisions used benchmark feedback. The support threshold, strip geometry and stopping rule for outlining a peak are manually chosen. With seed 42 the selected results match the simpler neighbor method. The evidence for a neural advantage is limited.

## Reproduction

Set BAG to the extracted screw bag directory. Fresh fits reproduced the proposals on all 341 bags per seed. The report uses archived results for the other four products.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_finish_check "$BAG" "$seed" --verify
  python -B -m normal_parts.shared_finish_live "$BAG" "$seed"
done
python -B -m normal_parts.shared_finish_report
python -B -m unittest tests.test_shared_finish
```
