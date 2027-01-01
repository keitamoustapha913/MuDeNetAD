# What can a missing end or an unfamiliar opening tell us?

In the earlier screw-bag run, 40,501 / 40,055 defective pixels belonged to photos with no overlap at all. The errors included extra parts, faint objects and damaged ends. We evaluated three ideas on the same 341 photographs at seeds 42 and 7.

## Compare three approaches

1. **Simulate foreign objects.** We matched recurring parts to their typical dimensions, then copied transformed objects into healthy scenes. A network learned to find the additions with a channel marking the expected inventory. Restricting this control to empty predictions and areas away from known objects recovered no additional damaged photos. Allowing it to overwrite detections anywhere made the results worse. We excluded this network from live inference.
2. **Measure openings and learn outer edges.** We reused the [opening detector](normal_parts/mobile_aperture.py) to estimate the ordinary range of hole sizes. From each healthy example we sampled brightness along rays pointing outward. A network learned which local brightness transition corresponds to the outer edge. For an unfamiliar opening it can therefore trace a noncircular boundary. The control used a single radius.
3. **Learn which end carries an attachment.** The [end classifier](normal_parts/mobile_ends.py) learns from aligned examples with a strong brightness difference between their ends. When an object is shorter than expected and both ends look incomplete, two opposing observations must agree on its position. We highlight the more likely attachment location only when the previous mask is empty or more than twice that size.

The [optional review](normal_parts/shared_mobile_edges.py) first checks for a recurring mobile population in healthy training images. Only screw bags qualified among the five products. The check receives no product names. The opening and line searches still use engineered geometry and thresholds. These are retrospective experiments, with training and calibration restricted to healthy images. The default inspector stays unchanged.

## Screw bag measurements

| Method | Structural Dice | Mean per damaged photo | Hits out of 82 | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|
| Previous | 57.64 / 56.69% | 44.23 / 43.53% | 52 / 51 | 4 / 6 |
| Simulated additions in free space | 57.13 / 56.69% | 44.23 / 43.53% | 52 / 51 | 6 / 6 |
| Simulated additions anywhere | 52.80 / 50.94% | 42.52 / 41.87% | 49 / 48 | 5 / 7 |
| End classifier alone | 59.18 / 57.21% | 46.41 / 44.96% | 54 / 53 | 4 / 6 |
| Opening with fixed outer radius per object | 66.00 / 65.03% | 50.30 / 49.51% | 57 / 56 | 4 / 6 |
| Opening with neural contour | 66.68 / 65.65% | 50.70 / 49.88% | 57 / 56 | 4 / 6 |
| **Neural contour and end classifier** | **68.26 / 66.10%** | **52.87 / 51.31%** | **59 / 58** | **4 / 6** |

Most of the gain comes from recognizing unusually sized openings. The neural contour adds about 0.6–0.7 percentage points over a circular outline. On photo 063 the first run recovered 5,748 of 6,073 annotated pixels, compared with 3,732 previously. On 030 the end classifier found 719 of 1,459 pixels, up from zero. All logical and healthy photos retained their earlier counts. Logical Dice remains 84.18 / 84.23%. Combined Dice reaches 83.89 / 83.92%.

The remaining completely missed damage accounts for 28,972 / 29,317 pixels. Photos 067 and 068 alone account for 9,942 of them. A thin object in 062 is only partially covered. The 85% structural target remains open.

## Reproduce

Run in the vision environment. The control stage is separate from the selected review. Fresh live fits matched all 341 records at each seed. The live comparison refits the changed route and checks annotated area, prediction area and intersection on each test photo. The other four products reuse earlier counts.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=.artifacts/cross/screw_bag
for seed in 42 7; do
  for stage in insert edges; do
    python -B -m "normal_parts.shared_mobile_${stage}_check" "$root" "$seed" | gzip -9n | base64 > "shared_mobile_${stage}_${seed}.txt"
  done
  python -B -m normal_parts.shared_mobile_edges_live "$root" "$seed"
done
python -B -m normal_parts.shared_mobile_insert_report
python -B -m unittest tests.test_shared_mobile_edges
```
