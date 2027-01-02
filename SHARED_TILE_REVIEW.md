# Why did box 056 have a second warning?

In the second [edge depth run](SHARED_EDGE_DEPTH.md), 199 of 4,104 highlighted pixels were correct. The edge network actually highlighted only 264 pixels. A much earlier model contributed the other 3,840. They exactly matched twelve cells of the composition model's 32 by 32 grid.

The composition model compares the photo with healthy examples. An unusual overall arrangement can raise an alarm even when the network has little evidence for any specific location. On box 056, the distance from healthy examples exceeded its limit by about 3%. The total evidence across the grid reached only 64% of its healthy limit.

## One review across products

We reused the [composition network](normal_parts/shared_tally.py) already inside the inspector. It learns visual roles from the other four products and calibrates on healthy views of the target product. Pushpins use a separate learned layout with 15 positions and have no coarse composition model to review.

The [new review](normal_parts/shared_tile_review.py) extends the [earlier connector check](SHARED_QUORUM.md) to isolated grid predictions, including those beside a separate warning. For each cell with a score above 0.1, we add the amount above 0.1. We keep the original warning if this sum exceeds the largest sum on healthy validation images.

If the evidence is weak, we remove the coarse mask only when every one of its pixels is still marked and no other marked pixel touches it, even diagonally. Partial, touching and full-image predictions are protected. Other disconnected warnings stay intact. This is a hand-designed decision using learned evidence. Exact overlap is only a proxy for where a warning came from. A separate detector might support the very same pixels.

## What changed on real photos?

Both runs removed a false alarm on healthy bottle 026. The first run changed nothing else. The second also cleared healthy boxes 014 and 041 and removed unrelated predictions on damaged boxes 033, 056 and 065.

| Measure | Before | After |
|---|---:|---:|
| Healthy products flagged out of 575, seeds 42 / 7 | 8 / 10 | 7 / 7 |
| Logical photos with any correct pixel out of 561 | 561 / 561 | 561 / 561 |
| Damaged photos with any correct pixel out of 432 | 410 / 405 | 410 / 405 |
| Correctly highlighted pixels on box 056, seed 7 | 199 | 199 |
| Incorrectly highlighted pixels on box 056, seed 7 | 3,905 | 65 |
| Dice on box 056, seed 7 | 7.42% | 26.13% |
| Mean structural Dice per breakfast box, seed 7 | 63.219% | 63.426% |

No correct pixel was removed. Box 056 still has 1,060 missed pixels. Boxes 033 and 065 remain complete misses in the second run. Clearing a warning at the end cannot rerun inspection steps that skipped the photo when it first triggered an alarm.

Removing every isolated grid warning would have lost 11 logical bottle detections in each run. Requiring a peak above the healthy maximum lost two in the first run. A linear classifier trained on five sets of artificial role swaps lost four in that run. It used the maximum, sums above five score levels and the strongest local averages in four window sizes. We retained the cumulative check because logical detection is the first priority.

## How much sensitivity did we lose?

We reserved 1,022 healthy training photos across the four eligible collections, beyond the 96 used per product here. In each photo we replaced a rectangle of learned visual roles with shifted roles from another photo of the same product. The edited rectangle measured between 2 and 16 cells on each side. The following counts describe the coarse model alone, before other detectors refine the mask or protect touching predictions.

| Review | Healthy alarms, seeds 42 / 7 | Edited rectangles with any overlap, seeds 42 / 7 |
|---|---:|---:|
| Original | 29 / 28 | 318 / 331 |
| Linear classifier | 11 / 7 | 275 / 293 |
| Peak | 4 / 2 | 252 / 264 |
| Cumulative | 8 / 6 | 264 / 269 |

The cumulative check lost 54 and 62 synthetic hits. On connectors alone the counts fell from 74 / 55 to 40 / 8. The connector inspector already applies additional checks, and its real predictions stayed identical. These artificial swaps may exchange visually similar material. The losses still warn that a real change with weak evidence could be suppressed. Benchmark failures guided the choice of method, so independent evaluation remains necessary.

## Verification

We refit the transferred composition networks from healthy source photos, checked layout eligibility for all five products and reused pre-review masks for the four eligible products. Pushpins retained their archived scores. The [seed 42](shared_tile_review_42.txt) and [seed 7](shared_tile_review_7.txt) reports use the [standard columns](SHARED_INNER_LANDMARK.md#reproduction). Disabled removes every eligible isolated warning. Joint requires both the original distance alarm and cumulative evidence. The [simulation report](shared_tile_review_challenge.txt) lists seed, product, review, healthy photos, healthy alarms, edited photos with alarms and edited photos with overlap.

A separate replay used connected components to test isolation and reconstructed the grid by integer coordinates. It matched all 2,516 reviewed masks, all comparison scores and the simulation counts across the two runs. To regenerate prior predictions as well, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_tile_review_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$seed.log" \
    | diff -u "shared_tile_review_${seed}.txt" -
done
grep -hE '^[0-9]+ [a-z_]+ ' "$tmp/"{42,7}.log \
  | diff -u shared_tile_review_challenge.txt -
```
