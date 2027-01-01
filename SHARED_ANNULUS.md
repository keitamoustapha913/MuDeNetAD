# Finding paired openings at a smaller scale

The largest remaining damage miss in both screw bag runs was 068. The earlier opening detector required a closed contour and a consistent brightness transition around the hole. It returned no centers inside the 4,985 annotated pixels. Each small opening in the extra metal piece has an interrupted bright rim.

The [paired opening check](normal_parts/shared_annulus.py) learns the typical radius, brightness threshold and usable area of the enclosure from healthy bags. It searches for smaller rings with a bright edge relative to both the center and the exterior. Across 48 directions we measure how much the strongest point near the rim exceeds the brighter of its inner and outer neighborhoods. We clip that difference to the interval from 0 to 80 and average across directions. This lets a partial rim contribute.

We compare pairs of similar radii separated by two to six typical radii. The weaker member determines the score. The best pair must exceed 101% of the maximum healthy validation response, and both centers must fall below the learned brightness threshold. An existing prediction always takes priority. We draw two disks with radii equal to 65% of the distance between centers.

## What changed

Pairs show seeds 42 and 7. The checks use identical deterministic measurements on both runs. Earlier predictions differ.

| Screw bag check | Structural Dice | Healthy alarms out of 122 |
|---|---:|---:|
| Previous | 73.99 / 71.54% | 4 / 6 |
| Average ring filter | 71.28 / 68.87% | 7 / 9 |
| Clipped directional contrast | 71.95 / 69.64% | 5 / 7 |
| Also require dark centers | 75.88 / 73.51% | 4 / 6 |
| Also require 1% margin | **75.88 / 73.51%** | **4 / 6** |

The dark-center check excluded shiny screw heads on healthy bag 088. The extra margin excluded a weak response on logical photo 076 in run 42. That response covered 1,633 of 138,199 annotated pixels and added 5,121 extra pixels. Only 068 changed under the selected policy. It recovered 4,538 pixels and added 412 extra pixels. Mean Dice on damaged bags rose from 59.31 / 56.80% to 60.42 / 57.92%.

This gain depends on one photograph. The detector still completely misses 16 / 18 of 82 damaged bags. The geometry, score margin and outline size were selected after inspecting benchmark results. This is a statistical and geometric check. It does not show that a neural network learned the relationship between openings.

## Reproduction

Set BAG to the extracted screw bag directory. Fresh fits reproduced the new proposals and counts on all 341 photos at each seed. The report applies these candidates to earlier archived counts. We did not refit the complete five-product pipeline for this change.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_annulus_check "$BAG" "$seed" --verify
done
python -B -m normal_parts.shared_annulus_report
python -B -m unittest tests.test_shared_annulus
```
