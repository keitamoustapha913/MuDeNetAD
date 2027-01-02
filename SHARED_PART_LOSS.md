# Is a piece broken off or just hidden?

The [previous inspector](SHARED_OVERLAY_DETAIL.md) missed nine of the 82 damaged screw bags. Some contained the correct number of parts, with a small section missing or displaced. A screw lying over a healthy part could hide just as much material. On the first trial the strongest warning on a healthy validation crop exceeded the warnings on all nine misses. Making the crop wider still recovered none by itself.

## How the check learns

The [moving component detector](SHARED_ROAMING.md) finds a repeated pattern and learns the normal number of copies. Across the five collections only screw bags qualified for the new check. The detector found four compact parts per healthy bag. It received no component coordinates, product name or expected count.

1. Take a square crop one and a half times the learned template width around each center. Here that gives 78 by 78 pixels. The extra space lets the inspector see a screw crossing the part.
2. Combine 384 crops from 96 healthy bags into a median brightness map. The map shows where bright material usually appears. Train a convolutional network on 650 batches of 12 crops. Leave four clean and darken an irregularly placed elliptical area on each of the other eight. Teach the network to mark pixels where that edit removes bright material. Penalize the four strongest responses on each clean crop.
3. At the strongest local warning, turn a small window so the direction away from the part points right. Measure brightness and texture across that window. Three neural classifiers learn from 768 new simulated edits and 624 clean crops from the training and validation bags. The clean examples include parts partly hidden by other objects.
4. Each classifier scores the window and its reflection. Average those two readings, then take the middle of the three classifier scores. Require a score above the maximum on the clean examples. Highlight the connected region of positive network output containing the strongest local warning. Preserve any earlier nonempty prediction unchanged.

## What changed on real bags?

Each pair shows seeds 42 and 7. A hit means at least one predicted pixel overlapped the actual damage. The first control uses the strongest local response alone. The second takes the average of the three reviewers.

| Decision | Damage hits out of 82 | Mean structural Dice per photo | Pooled structural Dice | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|
| Previous | 73 / 73 | 72.395 / 71.891% | 85.139 / 85.218% | 1 / 1 |
| Local response | 73 / 73 | 72.395 / 71.891% | 85.139 / 85.218% | 1 / 1 |
| Average review | 76 / 76 | 74.749 / 74.136% | 85.184 / 85.328% | 2 / 1 |
| Median review | 76 / 76 | 74.749 / 74.136% | 85.257 / 85.328% | 1 / 1 |

Only these three predictions changed with the median review. Both runs had previously returned blank masks on all three.

| Photo | Actual pixels | Predicted pixels | Correct pixels | Dice |
|---|---:|---:|---:|---:|
| 016 | 531 | 96 / 88 | 91 / 85 | 29.03 / 27.46% |
| 033 | 204 | 164 / 144 | 148 / 134 | 80.43 / 77.01% |
| 038 | 102 | 92 / 84 | 81 / 74 | 83.51 / 79.57% |

**The network only caught part of the damage on 016.** Much of the material appears bent out of place. Training on darkened gaps helps locate the opening but gives little guidance on how to outline displaced metal. Six damaged bags remain entirely missed in both runs. The 137 logical predictions and all 122 healthy predictions stayed identical to their previous masks in each run.

## Did the review help on other examples?

We set aside the other 264 healthy training photos for this stage. We inspected 1,056 clean parts and made one simulated edit per part. One and two edits respectively removed no qualifying bright pixels and were excluded. Misses count as zero in the mean.

| Decision | Clean crop alarms | Simulated hits out of 1,055 / 1,054 | Mean Dice |
|---|---:|---:|---:|
| Local response | 0 / 0 | 250 / 66 | 19.672 / 5.138% |
| Average review | 0 / 0 | 915 / 850 | 68.772 / 65.736% |
| Median review | 0 / 0 | 900 / 867 | 67.731 / 66.947% |

The review helped in both runs. The average and median each performed better in one simulation. We selected the median after reviewing real benchmark results, including the extra false alarm under averaging. We also used test failures to select the problem, crop size and outline rule. The experiment is retrospective. The synthetic erasures, alignment and decision rules are still engineered. Performance on unfamiliar products and a blind test remain open.

## Verification and reproduction

We reused saved pre-stage predictions, refit the new networks from source photos and checked eligibility on all five collections. The four ineligible products retained their archived scores. We verified all 682 bag masks against a separate replay from saved prototype responses and compared both simulation reports.

The [seed 42](shared_part_loss_42.txt) and [seed 7](shared_part_loss_7.txt) reports use the [standard columns](SHARED_INNER_LANDMARK.md#reproduction). Joint denotes median review. In the [simulation report](shared_part_loss_challenge.txt), erased rows list seed, task, method, edits, hits and mean Dice on twice-edited validation crops. Their clean counterparts participated in reviewer training. Held rows insert the number of clean crops and clean alarms before the edit count.

To regenerate prior predictions for eligible products too, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_part_loss_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$seed.log" \
    | diff -u "shared_part_loss_${seed}.txt" -
done
grep -hE '^[0-9]+ (erased|held) ' "$tmp/"{42,7}.log \
  | diff -u shared_part_loss_challenge.txt -
```
