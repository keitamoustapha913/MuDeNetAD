# Comparing learned inspection stages on the same photographs

Several long evaluations ended during the screw-bag fit or inspection. The [paired runner](paired_live.py) fits a base scene once per product and evaluates five masks on the same photo.

| Column | Contents |
|---|---|
| 0 | Base scene |
| 1 | Learned material displacement review |
| 2 | Learned material absence review |
| 3 | Both material reviews |
| 4 | Learned divider presence, both material reviews and attachment depth |

The grid can change the input to the material reviews. When the fitted grid changes, column 4 calls the complete learned inspector separately. Otherwise the two paths share the material result and the last column applies the same conditional attachment replacement as the inspector. Predictions are computed before reading the annotation. Each distinct prediction is encoded and decoded as a binary PNG in memory for counting. The changed list records exact differences from column 0 even when pixel totals match.

## Running and resuming

Use the five directories in the order in [the inventory setup](LIVE_INVENTORY.md). With no index argument the command measures all unfinished products. The optional indices are zero-based positions in the ordered list. Passing an empty list reads completed products without fitting. A partial result reports which collections remain. Run the last command after all product processes exit to obtain the aggregate report.

```bash
python -B -m paired_live .artifacts/five/live-both-7 7 "${roots[@]}" --indices 2 4
python -B -m paired_live .artifacts/five/live-both-7 7 "${roots[@]}" --indices 3 0 1
python -B -m paired_live .artifacts/five/live-both-7 7 "${roots[@]}" --indices
```

The runner verifies the input and code signature and checksums completed records. It saves training landmarks in NumPy format with pickling disabled, retaining unavailable confidence scores as negative infinity. Invalid coordinates, NaNs and positive infinity are rejected. Only training landmarks from other products enter transfer. The target gets a fresh fitted detector, and a cached target array must match the new array before reuse. No model weights or test maps are cached. This experiment uses its own checkpoints and leaves earlier runs intact.

## First completed comparison

At seed 7, all 310 baseline pushpin triples matched the prior replay. The three material-only columns preserved every baseline mask. The combined inspector changed 13 logical masks, improving 11 and reducing Dice on 063 and 067. Logical pooled Dice rose from 94.23% to 94.36%, and the mean across 91 logical photographs rose from 87.41% to 89.65%. Structural pooled Dice stayed at 85.36%. All 138 healthy trays stayed clear. The [changed-mask records](paired_live_pushpins_7.txt) show each key followed by baseline and combined triples in annotated, overlapping and predicted pixel order. Other products remain under evaluation.
