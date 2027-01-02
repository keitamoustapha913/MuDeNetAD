# Learning what a torn edge looks like from intact products

This separate screw bag study follows the [broken ring experiment](SHARED_DENSE_ARC_VOTE.md). The main five-product inspector stays unchanged.

In bags 000, 003 and 004 the inspector marked the dark opening and missed much of the torn plastic. Together those three photos left 2,506 actual defect pixels unmarked in the first run. A healthy bag already has exposed plastic along its perimeter. Can we use that edge to recognize a new one inside the product?

## Learning and review

We estimated the background from the corners of 96 healthy training photos and calibrated the usual product outline using 60 healthy validation photos. For each training image we sampled 512 foreground pixels within four pixels of the background and 512 more than 15 pixels inside. A small neural classifier learned to distinguish them from brightness, color differences, fine detail and local contrast at three scales. It receives no product name or coordinates.

The review starts with an existing warning. At least a quarter of its pixels must resemble the background. We join nearby high scores with a 5 × 5 closing operation and retain only connected regions touching the warning. Closing can bridge low scores. The interior check requires candidate pixels to lie more than three times the calibrated background penetration limit inside the healthy outline, here 12 pixels. The mixed check also skips warnings with more than 60% background, where intact outer seams often drew the warning away from the damage. These rules and cutoffs are hand-designed.

## Results and limitations

[Full replay](shared_dense_fray.txt) on 341 test bags per run. Each pair shows seeds 42 and 7. The number of damaged photos with any correct pixel stayed at 79 of 82. The method cannot recover a blank warning.

| Review | Pooled structural Dice | Mean structural Dice per photo |
|---|---:|---:|
| Previous | 84.569 / 84.401% | 76.837 / 76.720% |
| Connected edges at 0.90 | 84.601 / 83.673% | 77.385 / 77.072% |
| Interior at 0.90 | 85.276 / 84.904% | 77.801 / 77.646% |
| Mixed at 0.75 | 85.127 / 84.987% | 77.617 / 77.543% |
| Mixed at 0.90, archived | 85.067 / 85.003% | 77.549 / 77.545% |
| Mixed at 0.98 | 84.849 / 84.942% | 77.243 / 77.478% |

All five changed outlines improved in both archived runs. Reloading the masks confirmed 123,852 / 124,974 correct pixels among 143,108 / 145,969 predicted pixels and 148,078 actual defective pixels. All healthy and logical predictions stayed identical, including zero alarms on 122 healthy bags. Pooled logical Dice remained 95.637 / 95.535% and combined Dice reached 95.422 / 95.319%.

**The 85% crossing is fragile.** On the second archive, losing five correct pixels with the predicted area held fixed would put the result below 85%. We varied the classifier initialization and batch order ten times on each frozen input, holding the sampled training pixels fixed. All ten improved both baselines. Only two of ten exceeded 85% on the second input, versus ten of ten on the first. The [stability report](shared_dense_fray_stability.txt) lists prior seed, classifier seed, overlap, sum of predicted and actual areas, and pooled structural Dice in percent. This checks only the last stage. Test failures and scores guided the review design and selection. Independent evaluation is still needed.

## Reproduce

Run in the research environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
root=.artifacts/cross/screw_bag
python -m normal_parts.shared_dense_fray "$root" --save-to "$out" \
  42 shared_dense_arc_vote_42.txt.xz 7 shared_dense_arc_vote_7.txt.xz > "$out/replay.txt"
python -m normal_parts.shared_dense_fray_stability "$root" \
  42 shared_dense_arc_vote_42.txt.xz 7 shared_dense_arc_vote_7.txt.xz > "$out/stability.txt"
diff shared_dense_fray.txt "$out/replay.txt"
diff shared_dense_fray_stability.txt "$out/stability.txt"
python -m unittest tests.test_shared_dense_fray
```
