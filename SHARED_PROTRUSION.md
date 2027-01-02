# Finding material that sticks out

On breakfast box 008, a piece of peel extends onto the tray. The earlier inspector highlighted 837 of 4,011 damaged pixels in one run and missed the peel entirely in the other. A detector that looks mainly inside fruit can miss the material that has moved beyond its edge.

## Learning from good photos

The existing inventory detector finds a region containing a stable number of separate items. Only the breakfast boxes had exactly one qualifying region. We used its automatically estimated bounds and shrank the region to a quarter of its width and height. Two measurements describe the color at each location, saturation and the difference between the strongest and weakest color channels.

We copied a small patch from inside a colored item into the space beside an edge. Because we made the change, we know which pixels to mark. A convolutional network trained for 350 updates on 96 healthy images and four simulated edits per image. It compares patterns at increasing distances and averages four flipped views at inspection time.

A shadow can also make an item look larger. We check the outline separately by finding the thick interior of the colored region, then expanding it back out by the same distance. We measure how far strongly colored material extends beyond this smoother shape. The distance is half the largest interior radius in the current region.

Each check has to exceed its highest response on the 96 original photos and 62 healthy validation photos. The network uses the average score in a three by three neighborhood. A connected area of positive network scores must contain both a strong network warning and evidence from the shape check. We add the accepted area to the previous prediction. The shape calculation and agreement rule remain hand-designed.

## Real breakfast boxes

Each pair shows seeds 42 and 7. Mean Dice gives every damaged image equal weight, including misses.

| Method | Damaged boxes hit out of 90 | Healthy alarms out of 102 | Mean structural Dice | Pooled structural Dice |
|---|---:|---:|---:|---:|
| Previous | 79 / 74 | 1 / 3 | 65.840 / 61.754% | 88.761 / 88.301% |
| Shape alone | 80 / 76 | 3 / 5 | 66.652 / 62.723% | 88.846 / 88.413% |
| Network alone | 79 / 75 | 1 / 3 | 63.616 / 62.186% | 88.130 / 88.342% |
| Both agree | 79 / 75 | 1 / 3 | 66.325 / 62.186% | 88.848 / 88.342% |

Shape alone had the highest average Dice and one more hit per run. It also added two healthy alarms per run. We retained agreement to avoid these extra alarms. On box 008, Dice rose from 22.49 / 0.00% to 66.06 / 38.86%. The first run also changed box 007, where Dice rose from 76.24% to 76.33%. All other masks stayed identical. Both runs still missed the smaller protrusion on box 045.

## What did agreement cost?

We set aside the other 255 healthy training photos for this check. Each received two separate edits. Hard edits used the training procedure. Soft edits used a nearby source and blended the edges. We scored the reduced grid directly and included misses as zero.

| Method | Unedited alarms | Hard hits | Hard mean Dice | Soft hits | Soft mean Dice |
|---|---:|---:|---:|---:|---:|
| Shape | 5 / 5 | 207 / 207 | 55.381 / 55.381% | 189 / 189 | 57.853 / 57.853% |
| Network | 7 / 0 | 210 / 207 | 68.517 / 65.854% | 164 / 98 | 55.181 / 32.675% |
| Both agree | 0 / 0 | 189 / 189 | 62.323 / 60.270% | 151 / 93 | 52.007 / 31.116% |

Agreement reduced false alarms at the expense of sensitivity. The gap between runs on blended edges is a major remaining weakness. Real benchmark failures guided development, so these results require confirmation on independent data.

## Reproduction

We checked eligibility on all five collections. We reused the saved prior masks for breakfast boxes, refit the new stage and retained archived results for the other four products. A separate replay from prototype network responses matched all 550 final masks, the comparison scores and the simulation rows.

The [seed 42](shared_protrusion_42.txt) and [seed 7](shared_protrusion_7.txt) reports use the [standard columns](SHARED_INNER_LANDMARK.md#reproduction). Joint denotes agreement. The [simulation rows](shared_protrusion_challenge.txt) give seed, edit, method, healthy images, healthy alarms, nonempty edits, hits and mean Dice.

To regenerate prior predictions for eligible products too, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_protrusion_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$seed.log" \
    | diff -u "shared_protrusion_${seed}.txt" -
done
grep -hE '^[0-9]+ (hard|soft) ' "$tmp/"{42,7}.log \
  | diff -u shared_protrusion_challenge.txt -
```
