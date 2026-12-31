# Does rotating normal examples help identify occupied space?

The [verified travel review](TRAVEL_FORECAST.md#fresh-verification-on-all-screw-bags) improved 47 broad missing-inventory warnings and worsened one in each run. Image 113 lost 12,119 previously correct pixels at seed 42 and 9,416 at seed 7. A boundary could exclude valid locations, or the network could mistake an empty portion of the bag for an occupied region.

The [comparison](occupancy_rotation_check.py) first predicts the entire reachable area with no foreground exclusion. It then removes pixels identified as occupied by each network. The original model and its [rotation variant](occupancy_rotation.py) receive the same training crops in the same order. The latter rotates each image crop and its contour label together by a random multiple of 90 degrees, using an independent random stream. The entire photograph stays in its original orientation for inspection.

For each network we compare the existing 0.5 cutoff with one selected on healthy validation photographs. We reuse the training brightness, component size, count and length estimates. Among validation views with a complete detected inventory, the cutoff maximizing pooled agreement with the automatically generated contours is selected from 0.05 through 0.95 in increments of 0.05. These contours are approximate training labels. High agreement with them need not improve the predicted area of a missing part.

The [audit](occupancy_rotation_audit.py) checks the selected keys and original triples against fresh inspection. It rejects counts incompatible with removing pixels from the proposed boundary. This experiment evaluates the screw-bag route on the development benchmark. The test annotations are read only after the options have been generated.

## Reproduction

Use the [five product directories](LIVE_INVENTORY.md) with the screw-bag collection at index 2.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m occupancy_rotation_check "${roots[2]}" "$seed"
done | cmp - occupancy_rotation_results.txt
python3 -B -m occupancy_rotation_audit < occupancy_rotation_results.txt
python -B -m unittest tests.test_occupancy_rotation tests.test_vacant_area tests.test_vacant_controls
```

## The source of the regression

The [measurements](occupancy_rotation_results.txt) isolate the failure on 113. The incoming warning scored 93.265% Dice. The reachable area alone raised that to 94.170% at both seeds. The occupancy model then discarded 16,723 pixels at seed 42, including 9,985 correctly marked pixels. At seed 7 it discarded 12,690, including 7,282 correct pixels. This explains the regression. Removing the occupancy model everywhere would reduce Dice on 45 of the 48 reviewed bags in each run.

| Foreground exclusion | All bags logical Dice 42 / 7 | Image 113 Dice 42 / 7 |
|---|---:|---:|
| None | 94.20 / 94.23 | 94.17 / 94.17 |
| Original | 95.82 / 95.75 | 92.68 / 93.26 |
| Original with fitted threshold | 95.78 / 95.65 | 93.24 / 93.64 |
| Rotated | 95.92 / 95.63 | 93.40 / 92.67 |
| Rotated with fitted threshold | 95.82 / 95.56 | 93.68 / 93.54 |

Both networks learned from 114 training views. Threshold fitting used 20 validation views. For the original fits, increasing the threshold to 0.80 and 0.70 improved agreement with the normal contours from 79.03% to 83.62% and from 71.72% to 73.24%. Both fitted thresholds reduced pooled logical Dice. The calibration objective rewards agreement with the training rule, which differs from finding the correct vacant area.

Rotation at the default cutoff improved 30 outlines and worsened 18 relative to the live review at seed 42. It improved only 16 and worsened 32 at seed 7. We retained the original review. These results provide no reproducible reason to change the boundary or choose an exception for a particular test photograph.
