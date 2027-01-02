# Learning how far a piece sticks out

A small flap of peel can still look like part of an ordinary fruit when we smooth its outline. The [previous check](SHARED_PROTRUSION.md) measured the shape at one depth and required the network to agree. On box 045 the shape check produced no warning. On 056 it found part of the damage, but the network rejected it.

## What changed

We replaced that stage. The inspector still discovers a region containing a stable inventory from healthy photos. Only breakfast boxes qualified. The new network looks at five versions of the outline, each made by shrinking the colored region and expanding it again. A small bump may disappear after a little smoothing, while a larger one stays visible longer. The network learns which differences matter from simulated damage.

- On each of 96 healthy training photos, we simulate two sharp additions and two with softened edges. We sample pixels from the addition, the other colored items and the rest of the scene. The network uses color, distance from the edge and differences from the five outlines.
- A linear classifier reviews each connected warning. It learns from warnings on 96 training and 62 validation photos and from four new edits per photo. Positive examples have more than half of their predicted pixels in the edited area. We use the highest score on unchanged examples as the cutoff.
- The classifier alone highlighted much of an undamaged item in box 046. We measure the difference between the strongest and weakest color channels. Otsu's method divides the foreground of the training photos into two groups. We keep warnings whose mean channel difference falls in the stronger group.

The five depth fractions, simulated edits and choice to keep the stronger color group are still hand-designed. The network and reviewer learn from healthy images and their edits. Inspection of benchmark failures influenced the design. These experiments do not establish blind generalization.

## Real photos

Each pair shows seeds 42 and 7. A hit means at least one pixel overlaps the defect. Mean Dice includes zeros.

| Breakfast box measure | Previous check | New check |
|---|---:|---:|
| Damaged photos hit out of 90 | 79 / 75 | 81 / 77 |
| Healthy alarms out of 102 | 1 / 3 | 1 / 3 |
| Mean structural Dice | 66.325 / 62.186% | 67.391 / 63.219% |
| Pooled structural Dice | 88.848 / 88.342% | 88.853 / 88.433% |
| Box 045 Dice | 0 / 0% | 60.18 / 40.54% |
| Box 056 Dice | 0 / 0% | 36.17 / 7.42% |
| Box 008 Dice | 66.06 / 38.86% | 65.72 / 83.83% |

Box 056 illustrates the difference between detection and a useful outline. In the second run, 199 of 4,104 highlighted pixels were correct. The earlier stages already highlighted 3,840 unrelated pixels. The first run also lost a small improvement on box 007, dropping from 76.33% to 76.24%. Every other prediction was unchanged.

## Controls and limitations

We reserved 255 other healthy training photos for this stage's challenge. We evaluated each original, one sharp edit and one softened edit at the reduced working resolution. The new network has seen both edit styles in training. The previous network trained on sharp edits alone.

| Method | Healthy alarms | Sharp hits | Soft hits | Mean structural Dice on real boxes |
|---|---:|---:|---:|---:|
| Previous check | 0 / 0 | 189 / 189 | 151 / 93 | 66.325 / 62.186% |
| Strongest network pixel | 2 / 3 | 224 / 232 | 196 / 198 | 65.833 / 62.072% |
| Learned reviewer | 5 / 5 | 226 / 230 | 204 / 205 | 66.619 / 62.579% |
| Reviewer and color check | 0 / 1 | 180 / 183 | 140 / 143 | 67.391 / 63.219% |

The color check sacrificed simulated detections to reduce false alarms. The simpler peak method missed box 045 in both runs. None of the three variants changed the count of healthy test alarms.

## Reproduction

The [seed 42](shared_edge_depth_42.txt) and [seed 7](shared_edge_depth_7.txt) reports use the [standard columns](SHARED_INNER_LANDMARK.md#reproduction). Prior is the shared inspector before either protrusion method. Peak, linear and joint are the three new comparisons. The [simulation report](shared_edge_depth_challenge.txt) lists seed, edit style, method, clean photos, alarms, edits, hits and mean Dice.

We checked eligibility on all five products and retained the archived metrics of the other four. We reused the pre-stage masks, refit from healthy photos and matched a separate replay from prototype predictions on all 550 box masks and both simulation reports.

To regenerate prior predictions for eligible products too, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_edge_depth_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$seed.log" \
    | diff -u "shared_edge_depth_${seed}.txt" -
done
grep -hE '^[0-9]+ (hard|soft) ' "$tmp/"{42,7}.log \
  | diff -u shared_edge_depth_challenge.txt -
```
