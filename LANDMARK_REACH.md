# Can the inspector see the defect from its learned landmarks?

The [material decoder](MOVING_MATERIAL.md) helped on selected compact objects. To test its scope, we fitted the same refined landmark detector independently on each product's normal training images at seed 7. We used the predicted centers on each new photo and half the median training nearest-neighbor distance as the crop radius. Each normal photo supplied its top matches and one lower-ranked candidate repeated to balance the sample. The lower-ranked candidate can include real material.

The **window** is the union of the square crops. The **footprint** is the smaller union after projecting the contrast mask learned from normal crops. A decoder confined to either region can at best recover all annotated pixels inside it with zero false positives. With H reachable defect pixels and N annotated pixels across the split, that gives an upper bound of 2H/(N+H). The calculation uses annotations only for evaluation. Nothing in this study restricts the main inspector.

| Product | Centers | Radius (px) | Logical window ceiling | Logical footprint ceiling | Structural window ceiling | Structural footprint ceiling |
|---|---:|---:|---:|---:|---:|---:|
| Juice bottle | 2 | 87 | 85.27% | 60.91% | 72.06% | 58.13% |
| Breakfast box | 3 | 70 | 28.20% | 8.31% | 14.63% | 3.45% |
| Screw bag | 2 | 42 | 12.19% | 0.37% | 25.81% | 2.98% |
| Pushpins | 15 | 44 | 54.13% | 12.81% | 88.14% | 25.07% |
| Splicing connectors | 2 | 190 | 90.72% | 23.70% | 99.80% | 69.22% |

None of the ten footprint ceilings clear the relevant targets. On breakfast boxes the unrestricted windows touch only 24 of 83 logical and 48 of 90 structural defects. On screw bags the two screw-head windows exclude much of the inventory. On connectors the full windows cover nearly every damaged pixel, yet the learned footprint misses 26 of 85 physical defects completely.

We trained the independent damage classifier with synthetic context erasure at seeds 42 and 7, leaving the landmark detector fixed. A crop can emit a prediction only above the maximum normal validation score. The best actual logical Dice was 2.25% on bottles and the best structural Dice was 0.96% on breakfast boxes. Better crop selection alone cannot close the gap. A shared detector needs to inspect areas between landmarks, including places where an expected part is absent.

The [complete measurements](landmark_reach_results.txt) cover 1,568 photographs. Test counts and annotated areas were checked against the [fresh baseline](five_fresh_42.txt). To repeat, pass the five dataset directories as arguments to `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m landmark_reach`. Run `python -B -m unittest tests.test_landmark_reach` to check the bounds and mask projection.
