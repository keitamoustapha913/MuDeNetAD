# When should the inspector enlarge a split?

The [split detector](SHARED_SURFACE_SHAPES.md) expanded its outline whenever two marks on one item passed the texture check. Sometimes both marks already had clear boundaries. Including weaker neighboring pixels then painted over healthy material.

The [updated inspector](normal_parts/shared_split_pairs.py) keeps the original alarm thresholds. It expands a pair only when it adds pixels that the strong single-mark check missed. This improved the average outline on simulated double cuts in both runs and both sets of edits. **All 550 real breakfast-box predictions were unchanged.** No new product qualified for this check.

## What we tried to learn

We trained a small network to decide whether both marks on an item have evidence of damage. The network sees four numbers, the lower and higher texture values and the lower and higher split scores. Ordering each measurement makes the prediction independent of the order in which the detector finds the marks. The labels describe support for damage on both marks. The marks can come from two separate defects.

1. Make one or two curved cuts on each of 288 items from 96 healthy training photos. Use the existing split network to find candidate marks. A pair is positive if more than half of each mark overlaps the known edits.
2. Train a network with 12 hidden units for 150 updates. Seeds 42 and 7 produced 286 and 271 training pairs, of which 123 and 159 were positive.
3. Require a score higher than every pair seen on unedited healthy training and validation items. We found 80 and 56 healthy pairs. If calibration is unavailable or training contains just one class, the experiment keeps the previous inspector.
4. Compare the learned decision with a simple sum of both texture values, calibrated the same way. Also test requiring both decisions to agree. All versions retain the strong single-mark check.

For a separate transfer experiment, the pair network trained on random crops from the other four products. Each contributed one 80 by 80 patch from each of its first 96 healthy training images. We used one and two artificial cuts per patch. The underlying split network and calibration still used healthy breakfast boxes. This tests transfer of the pairing decision alone. Only 47 of 1,111 and 48 of 735 training pairs were positive, so the change in class balance complicates the comparison.

## What improved?

Each cell gives mean Dice in percent for seeds 42 and 7. We used two sets of random edits on the same 186 validation items. The second set used fresh random draws after the initial comparison. Unedited validation photos contributed to calibration.

| Exercise | Previous expansion | Selective expansion | Learned pairing | Texture sum | Both checks |
|---|---:|---:|---:|---:|---:|
| One cut, first set | 67.582 / 72.977 | 67.582 / 73.104 | 67.890 / 73.408 | 66.909 / 71.413 | 67.890 / 72.967 |
| Two cuts, first set | 73.075 / 72.695 | 75.879 / 74.452 | 76.049 / 74.966 | 75.500 / 75.225 | 75.845 / 74.244 |
| One cut, fresh set | 68.963 / 68.921 | 68.963 / 69.016 | 68.895 / 69.016 | 67.998 / 67.652 | 68.895 / 69.016 |
| Two cuts, fresh set | 73.014 / 73.668 | 75.065 / 75.760 | 75.156 / 76.007 | 74.412 / 75.164 | 74.538 / 75.247 |

The learned pairing check beat selective expansion on all four double-cut comparisons, but it also flagged 918 pixels on healthy box 065 in the second run. Requiring agreement with the texture sum prevented this alarm and lost some of the simulated benefit. The transfer model preserved box 052 in the first run. In the second it missed the pair, leaving only the strong single mark and reducing mean structural Dice from 68.020% to 67.554%.

We chose **selective expansion** because it improved simulated outlines without adding a learned decision that produced an extra false alarm. Its rule remains hand-designed. Seven and nine of 90 damaged boxes still had no correctly highlighted pixels. The study used benchmark feedback and offers no blind performance estimate.

## Reproduction

The [first report](shared_split_pairs_42.txt) and [second report](shared_split_pairs_7.txt) compare local and transfer training. Real rows give training source, seed, product, check, pooled logical Dice, logical hits, pooled structural Dice, physical hits, pooled combined Dice, healthy alarms and mean structural Dice. The prior row precedes the split detector. The original row is the previous inspector. Exercise rows give training source, seed, random seed offset, number of edits, check, items, hits and mean Dice.

We used saved upstream masks and split weights, repeated pair training and checked the selected inspector separately against every saved output mask. The other four products kept their earlier results. To regenerate upstream predictions as well, run from the project root.

```bash
set -eo pipefail
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_split_pairs_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_split_pairs_${seed}.txt" -
done
```
