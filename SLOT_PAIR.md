# Which object is extra?

In the [previous inspection](MATERIAL_PROFILE.md), two unfamiliar yellow objects touched a normal pushpin and went undetected at seed 42. On other trays the detector outlined both objects even when only the unfamiliar object was marked. A second problem was finding dark objects against the dark tray. We tested two complementary corrections on the same 310 pushpin test photographs.

## Separating two objects

The existing [slot model](SLOT_SURFACE.md) found 15 recurring positions in 372 normal training photographs. It estimated a typical coloured area of 635 pixels. Only pushpins passed that stage across the five products. The new comparison runs when every slot has at least three quarters of its usual area and at least one has over one and a half times its usual area.

For each crowded position, rotate the normal shape template in five-degree steps, find the best match, remove it and try to fit another. The second match is compared to a floor learned from 69 normal validation photos. We measure one slot per photo in turn and subtract three standard deviations from the smallest similarity. This gave 0.8823 in both runs.

- When both objects look familiar, mark the pair and follow the visible thin extensions. Either object could be the extra one.
- When the second match is weak, mark the remaining foreground. On damaged tray 046, the earlier warning covered 1,352 pixels including 677 correct pixels. The remaining foreground covered 824 pixels including 768 correct pixels.
- If the coloured bodies together cover more than 115% of the projected pair, use the bodies to avoid truncating larger groups.

## Recognizing unfamiliar material

We trained a three-class convolutional network on background, normal coloured material and artificial insertions. We estimated the background from the median of every fifth good training photo and extracted 285 isolated object examples from a subsample. We used those examples for recolouring and generated additional textured shapes. Training crops came from across the images, including tray dividers.

Early versions trained on isolated crops often classified the dividers as foreign objects. Even with whole-scene crops, using neural confidence alone within the estimated dark interior raised six and four alarms on good trays. We therefore require a change of more than 14 intensity levels in at least one channel relative to the median background. This condition and the mask expansion rules are hand-selected.

At each of three confidence levels we measure the largest connected region and its one-pixel expansion. If any expanded area exceeds the corresponding validation maximum, use the expanded low-threshold region, provided it covers more than 60% of the previous prediction's area and no slot has a major colour deficit. Otherwise use the pair check or preserve the earlier prediction.

## Results

Pairs show seeds 42 and 7. The middle rows each evaluate a separate alternative to the previous detector.

| Method | Logical Dice | Structural Dice | Complete physical misses |
|---|---:|---:|---:|
| Previous | 89.96% / 90.00% | 62.85% / 63.36% | 9 / 7 |
| Mark all crowded bodies | 90.80% / 90.75% | 64.87% / 63.97% | 7 / 7 |
| Shape matching with straight extensions | 91.10% / 91.04% | 72.80% / 71.67% | 7 / 7 |
| Shape matching with predicted directions | 91.12% / 91.05% | 72.80% / 71.67% | 7 / 7 |
| Shape matching with visible extensions | 91.25% / 91.20% | 72.80% / 71.67% | 7 / 7 |
| Neural insertion check with background comparison | 89.96% / 90.00% | 72.09% / 72.36% | 6 / 4 |
| Both corrections | **91.25% / 91.20%** | **80.08% / 79.20%** | **4 / 4** |

The visible extension control gave the strongest logical Dice, so the final pair check uses it. The insertion network found 1,316 and 1,302 of the 1,380 marked pixels on damaged tray 050, previously missed in both runs. Mean Dice per damaged photo rose to 73.66% and 71.67%. Neither run raised any good-tray alarms.

The corrections changed 31 logical masks in each run and 19 and 21 structural masks. Tray 051 was the only regression in either run. Correct overlap fell from 767 pixels to 758 and 757. Both runs still missed all marked pixels on structural photos 005, 011, 024 and 067.

Both runs still fell short of the 85% structural target. The detector depends on learned recurring positions and an elongated normal shape, with engineered comparisons and thresholds. Benchmark errors informed development. Two runs on the same images establish repeatability here, without establishing generalization to unseen products.

## Verification

Run the following from the repository root in the vision environment. The first command replays the saved counts. The remaining commands refit the two models for the eligible collection and rebuild the archive.

```bash
python -m normal_parts.slot_pair_results
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
pairs=$(mktemp -d)
inserts=$(mktemp -d)
for seed in 42 7; do
    python -m normal_parts.slot_pair_check .artifacts/five/pushpins "$pairs" "$seed"
    python -m normal_parts.slot_insert_check .artifacts/five/pushpins "$inserts" "$seed"
done
python -m normal_parts.slot_pair_results "$pairs" "$inserts"
```

Independent fits reproduced the pair and insertion count reports for each seed. The archive stores counts and calibration data. Earlier stages are replayed from their own archives. The output lists pooled logical, structural and combined Dice, mean structural Dice, physical misses, good alarms, mean logical Dice and logical misses.
