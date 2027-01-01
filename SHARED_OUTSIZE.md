# Learning which pixels belong to an oversized object

The [inventory experiment](SHARED_SECONDSPAN.md) improved logical localization in bags but still missed the outlines of several large foreign objects. Color alone is a weak clue when both normal and unexpected items are metallic. We tested whether a network could learn from normal compact parts how to outline a much larger object.

## Finding and outlining candidates

We search inside the learned enclosure for closed boundaries at four edge thresholds. For each boundary we multiply its shorter bounding dimension by the square root of its circularity. This reduces the influence of irregular groups of touching items. The alarm limit is the largest score in the healthy training and validation images plus one sampling cell.

A second question remains once a boundary is found. Which pixels inside it belong to the object? A hole in a metal part may show the perfectly normal background.

We use the earlier compact detector to find healthy examples. Each detected center supplies a candidate boundary. We keep it when the previously learned silhouette covers more than 35% of the enclosed area. The aligned silhouettes supply provisional pixel labels. Only the 96 normal training photos contribute to the new network weights.

A small classifier sees four values for each pixel inside a candidate.

* Its brightness relative to the rest of the candidate.
* Its absolute brightness.
* Its distance from the edge divided by the largest such distance in the candidate.
* Whether the pixel survives after removing smaller enclosed contours.

The normalized distance lets the network use the same measurement on objects of different sizes. The edge search and alarm criterion are engineered. The network learns the final pixel selection. We compare it with filling the entire contour and with cutting out all smaller enclosed contours below three quarters of its area.

## Why combining predictions matters

The new check triggered on three of the 341 test bags. Those three photos alone account for 25,511 annotated pixels. We separately inspected the new outlines on those photos before combining them with prior predictions. At seed 42 the classifier marked 22,700 pixels and 22,672 overlapped a defect. Pooled Dice on this selected subset was 94.05%. Filling the contours reached 86.35% and removing all smaller contours reached 92.37%. These conditional scores exclude every other photo.

The earlier detector already overlapped all three defects. Taking the union of its predictions with the new outlines retains any false positives it made around them. We therefore compared three ways of handling earlier predictions.

* Union keeps all previous predicted pixels and adds the neural outline.
* The component controls keep the new outline and the inventory predictions. We separately remove the coarse regional detector, the fine color detector or both.
* The three replacement controls use the new solid, hollow or neural outline when it is present and retain the prior result otherwise.

This is a retrospective comparison on a development benchmark. In particular, replacing an entire prediction could discard another defect in the same image.

## Results on 341 screw bag photos

Each pair gives seeds 42 and 7. Both runs used 292 training examples drawn from 96 photos. The size score cutoff was 64.894. The other four products did not qualify, so the report carries their previous scores forward after checking eligibility.

| Method | Structural Dice | Structural hits / 82 | Mean structural Dice per damaged photo | Combined Dice |
|---|---:|---:|---:|---:|
| Previous | 9.674 / 10.328% | 24 / 23 | 10.066 / 11.320% | 86.345 / 86.698% |
| Union | 10.504 / 13.060% | 24 / 23 | 10.190 / 11.751% | 86.376 / 86.776% |
| Remove grid | 35.757 / 35.245% | 17 / 17 | 14.744 / 14.366% | 91.382 / 90.456% |
| Remove color | 9.736 / 11.393% | 13 / 10 | 1.594 / 1.621% | 86.348 / 86.728% |
| Remove both | 26.551 / 26.843% | 3 / 3 | 3.460 / 3.482% | 91.311 / 90.390% |
| Replace with solid | 12.709 / 15.979% | 24 / 23 | 12.554 / 13.947% | 87.354 / 87.532% |
| Replace with hollow | 12.295 / 15.473% | 24 / 23 | 12.777 / 14.169% | 87.373 / 87.552% |
| Replace with network | 12.454 / 15.774% | 24 / 23 | 12.860 / 14.274% | 87.379 / 87.560% |

The live inspector retains the neural outlines, inventory masks and fine color predictions on eligible sets. Removing the coarse grid gave the highest pooled and mean structural Dice. This decision accounts for most of the overall gain. Adding the new neural outlines alone produced a much smaller improvement.

There is a cost. Structural overlap fell by seven and six photos respectively, leaving 65 of 82 damaged photos completely missed. Logical overlap also fell by one per run to 87 and 88 of 137. Pooled logical Dice improved to 92.079 / 91.153%, and mean logical Dice improved to 54.639 / 55.042%. Both runs continued to flag one of 122 healthy photos.

The next problem is recovering those lost hits with tighter predictions. Large, weakly outlined objects and small surface defects can still escape this check. The method depends on visible closed boundaries, a learned enclosure and sufficiently reliable compact part examples.

## Reproduction

Run from the repository root. Replace verify with write to generate the reports.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m normal_parts.shared_outsize_report verify "$seed" /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
python -B -m unittest tests.test_shared_outsize
```

The samples row records the number of provisional training examples and cutoff. Performance rows give seed, product, method, compact inventory size, logical Dice and hits, structural Dice and hits, combined Dice and healthy alarms. Recomputed rows append mean logical and structural Dice per defective photo. The no_grid row corresponds to the live decision. Prior scores and counts must match the second-part archive.
