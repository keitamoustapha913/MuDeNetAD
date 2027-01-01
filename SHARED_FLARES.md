# Learning which end of a component has broken off

The [metal extension check](SHARED_ENDS.md) still missed pins with an intact metal tip and a broken plastic end. The colored body could retain enough material to pass the [fragment check](SHARED_FRAGMENTS.md). Measuring only the narrowest end was unreliable because some healthy ends also looked narrow.

## Learn a width profile

We reuse the estimated color threshold, typical component area and number of repeated regions. We examine components with 80% to 132% of the typical area. We turn each colored shape so its longest axis runs horizontally and center it on its remaining material. Summing the silhouette down each column gives a sequence of widths.

Healthy examples tell us where an end usually widens. Starting from the left, we find the widest part of the median profile in the first half. The end region stops after the last column in that half reaching more than 70% of the peak. We decline collections where this leaves too little room to measure the middle.

## Simulate a missing end

We shorten one end and narrow the remaining portion of that half toward the measured middle width. Removing material moves the center of the surviving shape, so we recenter both the simulated observation and its reconstruction target. A small network learns two tasks together.

1. Decide whether the end presented on the left has broken.
2. Predict the expected width of the affected end at each position.

In the first trial we showed the model healthy profiles and profiles broken on the left. At inspection time we tried both directions. It could recognize a broken object while assigning the stronger warning to its intact end. We added a reversed copy of each simulation as a negative example for the question about the left end. The reversed example still contains a break on the right. Only the forward simulated example receives the reconstruction loss.

## Inspection

We compare both directions for every candidate. A warning must exceed the highest score on good validation photos and zero. We draw the estimated widths above three pixels symmetrically around the aligned axis, undo the rotation and add the result to the earlier warning. We preserve earlier masks larger than 20 pixels without review.

The median control uses the same paired classifier but draws an unshifted healthy end. The unpaired control trains without the reversed damaged profiles. All models use only healthy photographs for fitting and calibration. The synthetic edits, eligibility checks and outline rules were engineered after reviewing benchmark errors. Results are retrospective.

## Pushpin results

Pairs show seeds 42 and 7. Each comparison starts with the same earlier predictions.

| Method | Logical Dice | Structural Dice | Combined Dice | Damage hits out of 81 | Mean damage Dice per photo | Healthy alarms out of 138 |
|---|---:|---:|---:|---:|---:|---:|
| Previous inspector | 86.731 / 86.826% | 74.941 / 77.760% | 86.566 / 86.699% | 65 / 66 | 60.908 / 63.465% | 5 / 6 |
| Unpaired training | 86.731 / 86.826% | 74.093 / 76.845% | 86.553 / 86.684% | 65 / 66 | 60.908 / 63.465% | 5 / 6 |
| Paired training with median outline | 86.731 / 86.826% | 75.006 / 77.786% | 86.565 / 86.697% | 70 / 71 | 62.804 / 65.360% | 5 / 6 |
| Paired training with predicted outline | 86.731 / 86.826% | 76.283 / 79.000% | 86.583 / 86.715% | 70 / 71 | 65.165 / 67.631% | 5 / 6 |

Both runs recovered five additional damage photos. In structural photo 012, the predicted outline covered 167 / 172 of the 205 annotated pixels. The two runs still missed every defective pixel on 11 / 10 photos. Logical Dice, all 91 logical hits and the number of healthy alarms stayed unchanged. Structural Dice remains below 85%.

## Quarter turn check

In a separate check on all 310 pushpin photos per seed we rotated each photo and its previous warning together, ran only the width review, and reversed the rotation. Both comparisons had zero differing pixels. This tests orientation handling in the new step with fixed weights. The previous detector was not retrained on rotated photos. To repeat the check inside the report loop after computing the masks, use the following lines.

```python
turned = detector.options(np.rot90(image), np.rot90(prior))["complete"]
np.testing.assert_array_equal(np.rot90(turned, -1), masks["complete"])
```

## Reproduction

The report refits the layout on each collection. Only pushpins qualified. For pushpins the report refits the earlier silhouette, addition and extension checks and verifies the previous pooled scores and counts before evaluating the new masks. The other four products reuse archived results. Run in the project Python environment from the repository root.


```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_flares_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_flares_42.txt) · [Seed 7 report](shared_flares_7.txt)
