# Finding a chip along the side of a screw

The previous inspector missed six of 82 physically damaged screw bags. On bag 021 it located the screw correctly. Most of the thread still looked normal, but a section was missing along one side. Averaging the appearance across the shaft made this local change hard to see.

The new check recovered bag 021 in both runs. It changed no other test prediction. The gain comes from a single photo.

## What the networks learned

The inspector uses [existing part locations and length estimates](SHARED_REPEAT_POSE.md) to rotate each candidate into a common view. This gives the two sides of the part consistent positions even when a screw points in a different direction in every bag.

* The first network learns from healthy views, simulated chips and distorted texture. It receives brightness, local contrast and differences across the repeated pattern. It scores each side separately. The highest score across healthy training and validation views sets the warning limit.
* The second network learns pixel outlines from simulated chips with unequal slopes. At prediction time it keeps the connected area touching the first network's warning and rotates the result back into the photograph.
* The inspector runs this check only when the earlier prediction is empty. It requires repeating texture on the part. The final check also requires the predicted chip to reach the central third of the aligned view and a visible thread pattern continuing beyond the warning.

These checks use the earlier detector's normalized strip dimensions, two length hypotheses, texture cutoffs and alignment assumptions. The networks learn local damage and outlines. They still rely on hand-designed geometry and selection rules. Only screw bags qualified. Test failures and the additional healthy examples guided development.

## Results

The [first run](shared_thread_damage_42.txt) and [second run](shared_thread_damage_7.txt) used different training seeds and the same test photographs. Values below follow that order.

| Method | Physical hits out of 82 | Pooled structural Dice | Mean Dice per damaged photo | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|
| Previous | 76 / 76 | 85.345 / 85.430% | 75.289 / 74.752% | 1 / 1 |
| Without verifying thread texture | 77 / 76 | 85.025 / 85.430% | 76.350 / 74.752% | 2 / 1 |
| Fixed window around a verified warning | 77 / 77 | 85.408 / 85.504% | 75.983 / 75.477% | 1 / 1 |
| Learned outline with texture check | 77 / 77 | 85.526 / 85.628% | 76.350 / 75.868% | 1 / 1 |
| Also require central damage and continuing threads | 77 / 77 | **85.526 / 85.628%** | **76.350 / 75.868%** | 1 / 1 |

Without checking texture, run 42 highlighted the wrong area on damaged bags 022 and 034 and flagged healthy bag 100. In run 7, a high warning on a healthy validation image raised the unfiltered threshold enough to miss 021.

Bag 021 contained 585 annotated pixels. The two final outlines highlighted 712 / 591 pixels, including 564 / 538 correct pixels. Dice reached **86.97 / 91.50%**. All logical and healthy test predictions stayed unchanged from the previous inspector. The other four products carried forward their earlier scores.

## Checking additional healthy bags

The detector used the first 96 healthy training photos and 60 healthy validation photos. We ran the new check independently on the remaining 264 healthy training photos, including photos where an earlier detector might have issued a warning. A nearby washer or a fold beyond the screw tip sometimes triggered an alarm.

The [additional experiment](shared_thread_damage_challenge.txt) also put one simulated chip on each eligible aligned view. Multiple views can come from the same bag. Misses count as zero in the mean.

| Check | Healthy bags flagged | Simulated chips with any overlap | Mean simulated Dice |
|---|---:|---:|---:|
| Thread texture | 3 / 6 | 77 of 523 / 153 of 508 | 13.166 / 28.059% |
| Also require central damage and continuing threads | 0 / 0 | 30 of 523 / 47 of 508 | 5.234 / 8.679% |

The final rule is conservative. It loses many simulated hits, and it can reject shallow chips or damage at the tip. It also depends on the earlier detector finding and aligning the correct part. These results do not establish reliable detection of unseen damage.

## Reproduction

The evaluation refitted both networks using saved upstream part models and earlier predictions. Both sets of weights matched the separate prototype fits. A replay using saved aligned views, flood fill and a three-point coordinate transform reproduced the final 682 masks across the two runs. A second replay confirmed the additional healthy and simulated counts.

Report columns give seed, product, comparison, pooled logical Dice, logical hits, pooled physical Dice, physical hits, pooled combined Dice and healthy alarms. Recomputed rows also give mean physical Dice, physical warnings with no correct pixels and mean logical Dice. To regenerate upstream predictions as well, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_thread_damage_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$seed.log" \
    | diff -u "shared_thread_damage_${seed}.txt" -
done
grep -hE '^[0-9]+ (texture|joint) ' "$tmp/"{42,7}.log \
  | diff -u shared_thread_damage_challenge.txt -
```
