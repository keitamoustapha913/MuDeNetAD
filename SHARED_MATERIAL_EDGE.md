# Learning how full a bottle should be

After [tracking the labels](SHARED_NESTED_MOTION.md), every remaining logical bottle miss involved the liquid level. Even a perfectly matched label and juice color can hide an underfilled bottle. The missing measurement was where the liquid begins.

## What the inspector learned

The inspector first checks whether healthy photos show distinct appearance groups that can also be recognized locally. Only juice bottles qualified among the five products. A small network learns colors from the first 96 healthy training photos. Pixels that change strongly between groups inherit their group's identity. Consistent pixels teach the network what the groups have in common. No one marks the neck or supplies a scan direction.

The inspector scans from four sides for six consecutive rows with enough evidence of material. It compares two ways of measuring each edge, using either the aligned product or the original camera position along the scan. It selects the edge with the smallest variation on the training photos and 54 healthy validation photos.

Alignment alone selected a side edge and recovered no misses. In the camera view, both runs selected the top of the liquid at a median of row 39 on a 160 by 80 grid. If the level falls outside the healthy range by more than one grid cell, the inspector marks the strip between the expected and observed levels. It adds that strip only when the earlier warning is empty or covers at most one output pixel row across the learned width. This preserves substantial existing warnings.

## What changed

Each pair shows seeds 42 and 7 on the same 330 bottle photos.

| Measure | Before | With fill check |
|---|---:|---:|
| Logical photos with any correct pixel, out of 142 | 131 / 129 | 142 / 142 |
| Mean logical Dice per photo | 78.302 / 77.054% | 84.708 / 84.766% |
| Pooled logical Dice | 86.522 / 85.793% | 86.864 / 86.202% |
| Pooled structural Dice | 86.327 / 85.819% | 86.327 / 85.819% |
| Pooled combined Dice | 86.523 / 85.877% | 86.822 / 86.235% |
| Healthy alarms, out of 94 | 6 / 6 | 6 / 6 |

Requiring an empty earlier prediction left one miss in the second run. A small warning was already present in the wrong place. Dropping the one-cell tolerance in the empty-only check raised healthy alarms from six to eight in that run.

## When the camera moves

Shifting each healthy validation photo vertically by 24 pixels in either direction triggered 54 false fill warnings out of 54 per direction in both runs. The inspector now matches a template of stable image edges and skips the fill check when scene motion exceeds the healthy range. This reduced the isolated check's warnings to zero in both directions. The original validation photos produced zero warnings throughout.

Skipping the check can hide a real fill error. This test reuses calibration photos and covers only two artificial shifts. It does not establish reliability on a moving production line. The thresholds, scan procedure and combination rules remain hand designed. Test failures guided the work, so the results are retrospective.

## Reproduction

Run from the repository root in the existing vision environment.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_material_edge_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
```

This command refits the earlier inspector for eligible products. The archived [seed 42](shared_material_edge_42.txt) and [seed 7](shared_material_edge_7.txt) runs reused saved earlier bottle masks, checked their pooled scores and counts against the prior report, and trained the new check twice. The other four products retained their archived scores after the eligibility check.

The translation row gives unguarded/guarded alarm counts for −24, 0 and +24 pixels, then the sample size. Other rows give logical Dice, logical hits, structural Dice, physical hits, combined Dice and healthy alarms. Recomputed rows append mean structural Dice, misplaced physical warnings and mean logical Dice. The joint row is the deployed decision in this experiment.
