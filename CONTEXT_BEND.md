# When the thin end bends

The [missing tip detector](CONTEXT_TAIL.md) looks for an absence. A bent component can still have a visible tip. We tested whether rotating the outer portion of a healthy component teaches a network to recognize that change. The normal component outline determines the extent of the crop. We randomly select a pivot in its first half and resample only the portion beyond it. The network distinguishes the original patches from these artificial examples.

Two networks see the same training examples. One sees brightness. The other sees bright ridges above the local average. Each score must exceed its own highest healthy validation score. The joint review requires both warnings on the same aligned component. Its outline includes the expected extension and bright material in the search window. This can include nearby dividers. We apply a review only to previously empty predictions.

## Results on 310 pushpin photographs

Each pair uses seeds 42 and 7. The single-view rows include the expected extension for a comparable outline. The audit also reports observed material alone.

| Review | Pooled structural Dice | Mean structural Dice per damaged photo | Damaged photos with overlap out of 81 | Healthy alarms out of 138 |
|---|---:|---:|---:|---:|
| Previous | 52.60 / 51.72% | 28.82 / 26.33% | 35 / 33 | 0 / 0 |
| Brightness | 52.42 / 51.43% | 31.29 / 30.29% | 39 / 40 | 3 / 1 |
| Bright ridges | 49.53 / 49.10% | 31.19 / 30.76% | 40 / 41 | 8 / 9 |
| Both agree | 52.62 / 52.14% | 30.53 / 30.29% | 38 / 40 | 0 / 0 |

The joint review held logical Dice at 93.39%. Combined Dice slipped from 92.81 / 92.80% to 92.79 / 92.78%. The joint rule was chosen after seeing the different false alarms on this development set. Its zero healthy alarms need independent confirmation. The gain in per-photo coverage warrants testing a tighter outline, but more than half of damaged photos still received no overlap. Neither the standalone default nor the [five-product hybrid](FIVE_PRODUCT_PROGRESS.md) changed.

## Reproduction

Run from the repository root with the vision environment active. The audit combines saved per-photo counts with the previous stages and checks both calibration limits against independently trained single views.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m context_bend_check .artifacts/five/pushpins raw | cmp - context_bend_results.txt
python -B -m context_bend_check .artifacts/five/pushpins ridge | cmp - context_ridge_results.txt
python -B -m context_bend_check .artifacts/five/pushpins joint | cmp - context_bend_joint_results.txt
python -B -m context_bend_audit
python -B -m unittest tests.test_context_bend tests.test_context_tail tests.test_context_completion tests.test_context_pairs tests.test_context_cells
```
