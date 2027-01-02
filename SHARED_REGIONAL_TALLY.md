# Can an independent composition check recover silent logical defects?

The [pixel error audit](SHARED_FINE_MARGIN.md) found that the earlier experimental photo alarm skipped more than 93% of logical defect pixels on pushpins and more than 85% on screw bags. Here we give every photo an independent composition check, including the photos the earlier model passed.

## Matching healthy compositions

The [new check](normal_parts/shared_regional_tally.py) uses the [learned patch groups](SHARED_PATCH_TALLY.md) and compares them with the same network before training. Each cell has soft assignments to 16 groups. The model learns separately on each product from healthy training photos with identical settings. No product name or component coordinates enter the model.

We reserve the last 128 sorted healthy training photos. The first 64 provide examples to match. The next 64 establish the scale of typical errors. The model learns from all preceding training photos. For each query it compares the proportions of the groups with the mean of the eight closest healthy examples by Euclidean distance.

* **Global** compares the entire photo.
* **Independent** lets each region choose its own healthy examples. It can explain a combination using regions from different products of the same category.
* **Shared** requires all regions to use the same eight examples, chosen from the whole photo. This tests whether preserving relationships between regions helps.

The two regional methods compare grids of 1, 2, 4 and 8 regions per side. Each region's error is the sum of squared differences scaled by healthy group variation. We divide by the average healthy error at that region. At each scale we take the largest response and divide by the median healthy maximum. The highest scoring scale wins. The [usual healthy validation limit](SHARED_TALLY_GATE.md) decides whether to display a mask.

## Three ways to explain an alarm

* **Region** highlights every region above half the winning scale's largest response. If the whole photo wins, this marks the entire photo. It is a coverage control and can produce misleadingly high touch counts.
* **Cells** keeps cells inside the proposed region where the standardized difference from their usual local composition exceeds a tenth of the maximum squared distance inside the region.
* **Material** measures each group's surplus or deficit across the proposed area. It scales that change by the square root of the sum of site variances. For a deficit it weights each site's usual amount of that group. For a surplus it weights the amount observed. It keeps locations above half the maximum weighted sum. This can still produce broad masks.

The experiment evaluates every candidate directly. Fallback rows preserve every nonempty [earlier stronger mask](SHARED_PATCH_HEADS.md) and use the new check only when the earlier one was empty. These comparisons use the same 24 by 24 grid to isolate the alarm decision. They do not replace the high-resolution decoder or the shared inspector.

## Results across 1,568 photos

Pairs give seeds 42 and 7. A touch means at least one predicted pixel overlaps a defect. The earlier alarm stayed silent on 350 / 352 of the 561 logical cases. Additional healthy alarms are measured among previously silent healthy photos.

| Check with material outline | Standalone logical touches | Additional logical touches | Additional healthy alarms | Logical touches at common allowance |
|---|---:|---:|---:|---:|
| Untrained groups, independent | 209 / 187 | 79 / 57 | 75 / 59 | 182 / 168 |
| Learned groups, global | 263 / 219 | 112 / 93 | 73 / 82 | 255 / 201 |
| Learned groups, independent | 232 / 205 | 91 / 87 | 33 / 64 | 223 / 188 |
| Learned groups, shared | 263 / 221 | 111 / 94 | 74 / 81 | 249 / 197 |

Trained groups improved logical ranking over untrained groups for the independent method. Shared references did not consistently outperform the whole-photo comparison. The common allowance uses [test ranking diagnostics](SHARED_TALLY_GATE.md#separating-ranking-quality-from-threshold-choice) only. It never sets an operational limit.

### Where did the independent material check help?

| Product | Earlier silent logical photos | Additional logical touches | Additional healthy alarms | Earlier logical Dice | Fallback logical Dice |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 44 / 36 | 4 / 2 | 8 / 5 | 51.20 / 58.48% | 39.75 / 49.18% |
| Breakfast box | 45 / 45 | 8 / 3 | 0 / 0 | 48.10 / 49.86% | 43.04 / 49.57% |
| Screw bag | 122 / 124 | 7 / 3 | 1 / 2 | 0.38 / 0.47% | 4.74 / 7.03% |
| Pushpins | 71 / 70 | 58 / 61 | 17 / 48 | 1.19 / 1.10% | 21.62 / 18.84% |
| Splicing connectors | 68 / 77 | 14 / 18 | 7 / 9 | 35.38 / 28.38% | 28.32 / 28.88% |

Across categories the independent material check covered 2,477,173 / 2,840,249 previously missed logical pixels out of 12,255,445 / 12,691,784 on silent photos. The cells alternative reached only 688,883 / 658,128 of those pixels, yet yielded better fallback logical Dice on pushpins at 27.90 / 24.58%. More complete coverage can come at a large precision cost.

The largest unresolved issue for this check is screw bags. It raised alarms on just 8 / 6 previously silent logical bags. A missing object can occupy a very small fraction of an image and its position varies. A useful next test would compare counts of individual learned instances with these proportions of appearance groups. The benchmark remains retrospective.

## Reproduction

The [evaluation](normal_parts/shared_regional_tally_report.py) verifies the earlier scores and overlap counts against the archive. The [saved report](shared_regional_tally_results.txt) uses the [audit columns](SHARED_WITNESS_AUDIT.md#reproduction). Recovery rows list earlier silent logical photos, newly flagged logical photos among them, newly touched logical photos, actual logical pixels in the silent group, correctly highlighted pixels in that group and extra healthy alarms. Rank rows give logical and structural touches at the common allowance.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_regional_tally_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_regional_tally_results.txt -
```
