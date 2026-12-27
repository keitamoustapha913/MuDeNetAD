# Finding narrow foreign objects in busy textures

Breakfast boxes accounted for 35 of the 60 complete physical misses in the previous five-product comparison. Some missed photos showed thin objects lying across cereal. The shared detector had no warning at all on 042 and 043. A model trained on synthetic straight and curved objects found those pixels, but large responses on normal images kept the warnings below its cutoff.

## What changed

We draw random paths on normal training crops and vary their width, curvature, brightness, highlight, shadow and blur. A convolutional network predicts the inserted pixels. We train two networks per collection, each with the same procedure. No product label, region coordinates or human defect masks enter training.

Each network learns a map of recurring responses from good training images. At each location we take the 95th percentile of the strongest nearby response across the training set. We subtract the positive part of that map before finding the connected region with the largest sum of positive scores. The strongest such region on good validation images sets the cutoff.

The new step only runs on otherwise empty predictions. Both proposed regions must overlap and at least one must clear its validation cutoff. Each region must also have mean score above log(5). This heuristic accounts for the positive weight of five in the training loss. The adjusted scores are not calibrated probabilities. We combine the two regions when they pass.

## Why require evidence per pixel?

A large area with weak evidence can achieve a high total score. Each row below uses the same fresh screw-bag comparison, the same base predictions and the same two new training starts, 42 and 7.

| Decision on overlapping proposals | Complete physical misses out of 432 | Good photos with warnings out of 575 |
|---|---:|---:|
| Previous inspector | 60 | 12 |
| One network above cutoff, include both regions | 57 | 20 |
| Also check evidence per pixel in both regions | 59 | 12 |

The middle rule recovered two connector defects and one breakfast-box defect. It added false alarms on seven pushpin trays and one screw bag. The last rule kept the breakfast-box recovery and dropped both connector recoveries. Removing the learned spatial adjustment while retaining the evidence check added seven false alarms on pushpins. These comparisons informed the choice of rule.

## Breakfast-box results

| New network starts | Pooled structural Dice | Mean structural Dice per damaged photo | Complete misses | Good photos with warnings |
|---|---:|---:|---:|---:|
| Previous inspector | 87.030% | 45.458% | 35/90 | 2 |
| 42 and 7 | 87.057% | 46.483% | 34/90 | 2 |
| 13 and 31 | 87.071% | 47.432% | 33/90 | 2 |

On 042 the first pair covered 703 of 773 marked pixels with 751 predicted. The repeat covered 700 with 742 predicted. The repeat also recovered 379 of 456 pixels on 043. The first pair missed 043. Both runs left all prior warnings intact. Only the breakfast-box stage was repeated at 13 and 31.

The first pair changed one photo in the full five-product replay. The 95% paired bootstrap interval for the breakfast-box pooled improvement was 0 to 0.113 percentage points. The interval for mean improvement was 0 to 3.075 points. This small retrospective gain does not establish generalization. Test failures influenced the synthetic task and the acceptance rules. The underlying inspector still includes manually designed routes.

## Reproduction

The archived counts cover all five products. Each test image stores the two regional scores and the truth, overlap and predicted pixel counts for each proposal and their intersection. The evaluator combines them with previous counts only when the earlier prediction was empty. Existing base models were not retrained. The integrated entry point is `normal_parts.filament.FilamentInspector`.

```sh
python -m normal_parts.filament_results
python -m normal_parts.filament_controls
python -m unittest tests.test_filament
```

To refit, use the five original dataset directories and a temporary output directory. Set ROOT to a directory containing the five named dataset folders, or substitute each local path. Set OUT to the temporary directory.

```sh
for product in breakfast_box juice_bottle pushpins screw_bag splicing_connectors; do
    python -m normal_parts.filament_check "$ROOT/$product" "$OUT/$product.spatial.xz" 42 7 --spatial
done
python -m normal_parts.filament_results "$OUT"/*.spatial.xz
for product in pushpins splicing_connectors; do
    python -m normal_parts.filament_check "$ROOT/$product" "$OUT/$product.control.xz" 42 7
done
python -m normal_parts.filament_check "$ROOT/breakfast_box" "$OUT/breakfast_box.control.xz" 13 31 --spatial
python -m normal_parts.filament_controls "$OUT"/*.control.xz
```
