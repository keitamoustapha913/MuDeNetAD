# When a piece bends, where does the damage end?

The [missing material detector](SHARED_PART_LOSS.md) found the gap in a bent washer on bag 016. Most of the damaged metal was still visible nearby. Teaching the detector only to recognize missing material left it with little reason to highlight the metal that moved.

We simulated two kinds of damage on healthy parts. In one we removed a piece. In the other we moved bright material inward and marked both its old and new locations. Imagine tracing a finger outward from the center of the washer, then repeating that movement in neighboring directions. A bent edge changes how far the finger travels before it meets the metal.

One network compares 128 directions at 32 distances and predicts the outline. Another decides whether the original warning resembles a bend. It sees brightness profiles rotated to center the warning. Only a predicted bend can extend the outline, and only through regions that touch the original warning. Earlier detections remain intact.

## What changed on real photos?

Only screw bags qualified for the compact part check. Each pair shows seeds 42 and 7.

| Measure | Previous | With bend check |
|---|---:|---:|
| Correct pixels on bag 016 out of 531 | 91 / 85 | 315 / 344 |
| Dice on bag 016 | 29.03 / 27.46% | 73.34 / 78.00% |
| Mean Dice across 82 damaged bags | 74.749 / 74.136% | 75.289 / 74.752% |
| Pooled structural Dice | 85.257 / 85.328% | 85.345 / 85.430% |

The other 340 predictions stayed identical in each run. Both still missed six damaged bags and flagged one healthy bag. We examined benchmark failures during development. One improved real outline is weak evidence for generalization.

## Why check for a bend first?

We generated two edits of each kind per crop on 384 parts from 96 healthy training photos. Training used examples where the first outline overlapped the edit. On simulated bends with overlap from healthy validation photos, both runs selected a cutoff of 1 from seven integer values between −3 and 3.

We then simulated one bend and one gap per crop on 264 additional healthy training photos held out from this stage. We excluded one empty gap target in seed 42. Misses count as zero in the means below.

| Method | Simulated bend Dice | Simulated gap Dice | Real mean structural Dice |
|---|---:|---:|---:|
| Original warning | 35.546 / 33.799% | 66.577 / 67.971% | 74.749 / 74.136% |
| Always extend at zero | 58.729 / 60.464% | 60.489 / 60.729% | 75.427 / 74.909% |
| Always extend at calibrated cutoff | 60.647 / 62.814% | 63.870 / 64.660% | 75.335 / 74.834% |
| Extend only likely bends | 60.362 / 62.365% | 66.417 / 67.816% | 75.289 / 74.752% |

Always extending at zero scored best on the real bags. We retained the learned decision because it limited the loss on simulated gaps to 0.16 percentage points or less while preserving most of the gain on simulated bends. The inward motion, sampling pattern and requirement for an existing warning are hand-designed assumptions.

## Reproduction

We reused saved masks from before the missing material check, refit both stages from healthy photos and checked eligibility on all five collections. The four other products kept their archived scores. A separate replay using prototype responses matched all 682 bag predictions and both simulation reports.

The [seed 42](shared_part_bend_42.txt) and [seed 7](shared_part_bend_7.txt) reports use the [standard columns](SHARED_INNER_LANDMARK.md#reproduction). Prior precedes the missing material check. Original includes it. Fixed, always and joint correspond to the final three table rows. The [simulation report](shared_part_bend_challenge.txt) lists seed, edit, method, selected calibration level, nonempty edits, hits and mean Dice. Fixed always uses zero.

To regenerate prior predictions for eligible products too, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_part_bend_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$seed.log" \
    | diff -u "shared_part_bend_${seed}.txt" -
done
grep -hE '^[0-9]+ (bend|gap) ' "$tmp/"{42,7}.log \
  | diff -u shared_part_bend_challenge.txt -
```
