# Detecting a missing boundary between two occupied regions

A tray can contain the right number of pins even when two compartments have merged. The [previous transfer detector](SHARED_TERRITORIES.md) measured the contents of each region. It missed every defective pixel on 13 of the 91 logical pushpin photos. Reviewing these failures revealed missing dividers.

## What changed

The frozen encoder and healthy target references still discover the regions. The new check uses the median of 96 healthy target photos to find pixels that differ from the usual interior color. It associates each candidate pixel with its two nearest region centers, keeps evidence near their shared boundary and trims junctions. No product name, row count, column count or divider coordinates enter prediction.

For each pair, the detector aligns each healthy photo to the median and measures how much of the expected boundary is visible. It raises an alarm when coverage falls below three quarters of the lowest coverage in training and healthy validation. It paints the expected boundary because the missing material itself cannot supply an outline.

The neighborhood, contrast, alignment and coverage rules are engineered. The reference locations and minimum coverage come from healthy photos. This experiment extends the transfer detector with a statistical relationship check. It does not show that the neural network learned the relationship on its own.

## Results

We refit discovery on each of five targets with the other four as neural training sources. Only pushpins qualified. Each seed found 22 boundaries among 15 regions. The table compares the same 310 photos with the check disabled and enabled.

| Seed | Boundary check | Logical hits | Logical Dice | Structural Dice | Combined Dice | Healthy alarms |
|---|---|---:|---:|---:|---:|---:|
| 42 | Off | 78/91 | 86.483% | 46.432% | 85.988% | 5/138 |
| 42 | On | 91/91 | 86.731% | 46.432% | 86.235% | 5/138 |
| 7 | Off | 78/91 | 86.580% | 46.620% | 86.084% | 6/138 |
| 7 | On | 91/91 | 86.826% | 46.620% | 86.329% | 6/138 |

A hit requires only one overlapping pixel. On the 13 previous logical misses, pooled Dice reached 77.950% and 77.861%. These thin boundaries contribute few pixels to the pooled score. In a separate quarter-turn check we rotated the target training, validation and test images, refit the layout and boundary statistics and kept the encoder frozen. Both seeds again found 22 boundaries and the boundary check alone flagged the same 13 photos.

This is retrospective evidence. The test failures informed the design. Repeated layouts with visible separators are a limited case, and the check did nothing for the other four products. Structural hits stayed at 38 and 37 of 81.

## Reproduction

Run from the repository root with the five product directories in this order.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m normal_parts.shared_seams_report verify "$seed" /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
python -B -m unittest tests.test_shared_seams
```

Use write to regenerate the reports. Rows contain seed, target, method, boundary count, logical Dice and hits, structural Dice and hits, combined Dice and healthy alarms. Unchanged rows reuse archived territory scores after refitting eligibility. The prior row must reproduce the archived baseline. The misses row is a post-hoc subset of logical cases with zero prior overlap. It contains no structural or healthy examples, so those zero fields are placeholders.
