# Learning how far a part extends

A washer touching the tip of a short screw can make the screw look longer. Another common error arises when a bag contains three screws. The [pair check](SHARED_PAIRING.md) expects exactly two reliable tracks and can skip the entire bag. After that check, 9 and 15 logical bag photos still had no correctly highlighted pixels. Five of the first run's misses were unusually short screws.

## What we changed

The [new check](normal_parts/shared_occupancy_strip.py) takes four flipped views of the earlier head detector's input and averages the predictions in the original coordinates. It searches around each candidate using a template learned from normal parts. It aligns the head and the beginning of the shaft, leaving the far end free to vary.

For clear healthy examples, a large brightness drop near a familiar length gives a provisional tip. We use these examples to teach a small convolutional network which positions along a strip are occupied by the part. It sees seven bands of brightness across the width. During inspection the inspector chooses a single endpoint that best fits an occupied beginning followed by an empty remainder. A brief dark patch or a nearby bright object need not determine that endpoint.

The first 96 healthy training photos supply the examples. These and 60 validation photos set limits on unusually early endings and apparent duplicate matches. A short part must show a clear brightness drop at the learned endpoint. The companion's length helps determine how far to extend the warning. When the brightness check finds a full set plus a duplicate, the network must also see both alleged copies extending at least to the vicinity of the normal short length. Both copies are outlined because either could be the extra part. The network can also identify an excess independently. Earlier nonempty predictions are preserved.

## What the tests showed

Pairs give seeds 42 and 7 on the same 341 bag photos. A hit requires at least one correctly highlighted pixel.

| Check | Logical hits out of 137 | Mean logical Dice per photo | Pooled logical Dice | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|
| Previous | 128 / 122 | 73.385 / 70.724% | 92.460 / 91.540% | 1 / 1 |
| Brightness alone | 130 / 126 | 74.691 / 73.059% | 92.524 / 91.628% | 2 / 2 |
| Short parts only | 131 / 126 | 74.997 / 72.955% | 92.471 / 91.552% | 1 / 1 |
| Excess parts only | 130 / 124 | 74.691 / 72.006% | 92.562 / 91.640% | 1 / 1 |
| Neural endpoints alone | 132 / 127 | 75.650 / 73.606% | 92.513 / 91.595% | 1 / 1 |
| Joint decision | **133 / 128** | **76.303 / 74.238%** | **92.573 / 91.652%** | **1 / 1** |

Both runs recovered the two extra-screw photos 050 and 052. On 052 the first run marked 8,283 pixels, including 8,141 of the 9,933 annotated pixels. The short-part check recovered 095, 098 and 110 in the first run and 094, 099, 103 and 110 in the second. On 103 the highlight was too long, covering 2,112 pixels for an 860-pixel defect, with 746 correct pixels.

The brightness-only control reduced structural Dice to 83.414 / 84.552% because it added healthy alarms. The joint decision preserved structural Dice at 85.139 / 85.218% and raised combined Dice from 92.319 / 91.416% to 92.429 / 91.526%.

The mean logical score remains below 80% in both runs. Candidate discovery, alignment, thresholds, the assumption of two usual lengths and the outline rules still involve manual design. Examination of benchmark failures informed development. Two runs on these photos cannot establish performance on unseen products.

## Reproduction

Run in the existing vision environment from the repository root.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_occupancy_strip_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors}
done
```

The [report](normal_parts/shared_occupancy_strip_report.py) checks for recurring moving parts in each healthy collection. Only screw bags qualify. The command refits the preceding inspector for that collection. During development we refit the earlier pairing inspector for each seed and reused its saved masks and part model, checking the baseline scores and counts against the [previous study](SHARED_MATERIAL_EDGE.md). We separately replayed the decisions on stored aligned strips. Repeating the report through all stages after the cached pairing predictions reproduced both files byte for byte. The other four products carry forward their earlier results.

The [seed 42](shared_occupancy_strip_42.txt) and [seed 7](shared_occupancy_strip_7.txt) reports list logical Dice, logical hits, structural Dice, physical hits, combined Dice and healthy alarms. Recomputed rows append mean structural Dice, misplaced physical warnings and mean logical Dice.
