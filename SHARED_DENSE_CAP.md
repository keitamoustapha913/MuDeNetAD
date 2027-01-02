# Which end of the handle broke?

The [fine texture study](SHARED_DENSE_FLECK.md) left five and seven damaged trays with no correct pixels. On trays 005 and 011 the damaged end looked narrower than the other end. This reversed the estimated direction of the pin. The previous warning covered empty space beyond the intact end. On tray 024 a small break barely changed the overall silhouette and triggered no warning. Healthy handles behind dividers also sometimes appeared narrow.

A separate error on tray 029 cost 1,002 pixels in the second run. The earlier inspector retained a large warning elsewhere on the tray and missed a small stain with an unusual color.

## Learning from healthy examples

Only pushpins passed the recurring-position check across all five collections. We centered a wide crop on each automatically found component. We measured its colored width along the length of the crop. The two peaks in the median profile estimated where the ends normally sit. The middle of the handle was typically 12 pixels wide in the aligned view.

We simulated damage at those peaks using the measured width to set the size of the cuts. A classifier practiced three tasks on 1,440 healthy components from 96 training images. It distinguished intact examples, a narrowed end and a chipped end that caused the view to be reversed. The crop included the surrounding tray so the network could see partially hidden healthy handles.

We compared the classifier scores with healthy training and validation scores. For the reversed case we also required a margin of at least four over the intact score. We replaced an existing warning only if this reversed case explained it and at least three quarters of its pixels lay beyond the opposite end. Otherwise we restricted the new check to empty predictions. A width check required the narrow end to be unusually thin compared with the middle of the same handle. It removed a false alarm on healthy tray 062 in the second run.

The stain check used a separate color rule. We compared each color with the healthy palette. A compact mark could replace an earlier warning if its strongest local color difference exceeded six times the healthy validation maximum. We included pixels above twice that maximum and rejected masks larger than a typical component.

## Results

The [replay](shared_dense_cap.txt) uses the same 310 photos for seeds 42 and 7. A hit means at least one correct pixel. Pooled scores include false alarms on healthy trays.

| Check | Physical hits out of 81 | Healthy alarms out of 138 | Mean structural Dice per damaged photo | Pooled structural Dice |
|---|---:|---:|---:|---:|
| Previous predictions | 76 / 74 | 0 / 0 | 71.598 / 70.167% | 79.056 / 77.810% |
| End classifier and warning review | 79 / 77 | 0 / 1 | 74.210 / 72.740% | 80.014 / 78.554% |
| Add relative width check | 79 / 77 | 0 / 0 | 74.210 / 72.740% | 80.014 / 78.740% |
| Stain check alone | 76 / 75 | 0 / 0 | 73.390 / 72.047% | 79.880 / 79.292% |
| End and stain checks together | **79 / 78** | **0 / 0** | **76.002 / 74.620%** | **80.849 / 80.233%** |

The saved masks changed 19 damaged trays in each run. Both runs recovered 005, 011 and 024. The second also recovered 029. Tray 030 declined slightly in both runs and tray 040 declined slightly in the second. All logical and healthy predictions stayed identical. Pooled logical Dice remained 92.322 / 91.800%. Pooled combined Dice reached 92.138 / 91.613%. Giving each defective photo equal weight, combined Dice rose from 79.235 / 78.005% to 81.309 / 80.102%.

An independent recount of the saved masks confirmed 25,776 / 25,640 correct pixels among 30,896 / 31,047 predicted and 32,867 annotated damage pixels. Both runs still missed bent tips 067 and 068. The second also missed 016. Both remain below the 85% structural target.

## Where the remaining pixel errors come from

Counting both unwanted and missed pixels gives 4,113 / 4,180 errors on breaks, 391 / 391 on stains, 4,258 / 4,339 on foreign objects and 3,449 / 3,724 on bent tips. The bent tips are just 16 photos and include two complete misses in both runs. Replacing only those 16 predictions with perfect annotations would give 85.961 / 85.726% pooled structural Dice. This is a hypothetical upper bound for that group, not a measured model result. To exceed 85% reliably, improving foreign object outlines and other breaks is also worthwhile.

## Limits

The color thresholds, crop scale, damage types, margin rules and stain replacement criteria were hand-designed. Test failures guided the work. The trained classifier sees only healthy and simulated examples, but the benchmark is retrospective. The result applies to this standalone experiment and leaves the main five-product inspector unchanged.

## Replay from the repository root

Use the project vision environment and the previous fine texture archives. The output directory must exist.

```bash
out=$(mktemp -d)
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_dense_cap_report "$out" "${roots[@]}" > "$out/replay.txt"
diff -u shared_dense_cap.txt "$out/replay.txt"
for seed in 42 7; do
    f=shared_dense_cap_pushpins_${seed}.txt.xz
    cmp "$f" "$out/$f"
done
.artifacts/vision/bin/python -B -m unittest tests.test_shared_dense_cap
```
