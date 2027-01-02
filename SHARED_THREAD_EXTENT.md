# How far does damage extend beyond a chip?

On screw bag 034, the previous inspector highlighted the dark gap but missed much of the rough, bent material beside it. The training examples mostly showed material cut away. Teaching a second network to trace the surrounding distortion improved the outline on both bags where the thread check raised a warning.

## What changed

We aligned healthy screws and simulated two kinds of damage. In 70% of draws we cut an uneven gap, displaced nearby texture, varied the lighting and softened the edge. The target included the distorted material. The other 30% used the earlier simple chips. We trained the outline network for 450 batches.

The [opposite-side check](SHARED_THREAD_CONTEXT.md) still decides when to raise a warning. We turn the warned side upward and keep only predicted regions that overlap the warning. If none overlap, we keep the old outline. This assumes one main damaged side. A crop with damage on both sides could confuse that choice.

We simulated one distorted region and one plain chip per eligible view from 60 healthy validation photos. For seeds 42 and 7 there were 110 and 106 views and 40 and 58 warnings. Among those warnings we compared leaving the outline unchanged with six score cutoffs from −2 through 3. Both runs chose scores above 1 by mean Dice. No real damage masks were used for fitting or calibration.

## What improved on real bags

Each pair shows seeds 42 and 7. Dice measures how closely the highlighted area matches the annotated damage.

| Measure | Previous | Calibrated |
|---|---:|---:|
| Bag 021 Dice | 86.97 / 91.50% | 88.38 / 93.25% |
| Bag 034 Dice | 38.04 / 52.18% | 68.49 / 72.16% |
| Mean structural Dice across 82 damaged bags | 76.813 / 76.504% | 77.202 / 76.769% |
| Pooled structural Dice | 85.589 / 85.739% | 85.724 / 85.850% |
| Pooled combined Dice | 92.928 / 92.651% | 92.930 / 92.653% |

On 034, the inspector recovered 627 and 683 of 1,018 damaged pixels, up from 275 and 430. On 021 the first run lost 39 correct pixels but removed 70 incorrect ones. Both runs still found part of 78 of 82 physical defects. All other masks stayed identical, including every logical defect and healthy bag.

A cutoff of zero gave 85.728 / 85.846% pooled structural Dice. Combining the old and calibrated outlines gave 85.706 / 85.835%. We kept the validation choice even though zero scored slightly higher in the first test run.

## Where the change falls short

We edited aligned views from the remaining 264 healthy training bags. The [simulation report](shared_thread_extent_challenge.txt) counts misses as zero. Each row gives the seed, edit, method, views, hits and mean Dice.

| Simulated damage | Hits after calibration, out of 523 / 508 | Previous mean Dice | Calibrated mean Dice |
|---|---:|---:|---:|
| Distorted material | 92 / 111 | 12.273 / 14.864% | 14.512 / 17.559% |
| Simple chip | 115 / 131 | 20.238 / 23.918% | 19.749 / 22.895% |
| Cut filled with reflected texture | 117 / 129 | 19.376 / 22.270% | 19.641 / 21.932% |

Most simulated defects still go undetected. An exploratory rule kept the old outline when little new area appeared. It reduced the simple-chip loss but weakened the gain on distorted material in the first run. We left it out.

The simulation starts with aligned parts, so it cannot measure failures to find a part. Only screw bags qualified. The alignment and warning rules still use engineered assumptions. We examined benchmark errors during development and only two real masks changed per run. A blind test is needed to assess generalization.

## Reproduction

We reused upstream models and masks, refitted the three thread networks and checked a separate replay against all 682 bag predictions. The other four products retain their earlier scores. The [first report](shared_thread_extent_42.txt) and [second report](shared_thread_extent_7.txt) show the input before thread checks (prior), earlier check (previous), zero cutoff (default), combined outlines (union) and calibrated prediction (joint).

Columns give seed, product, method, pooled logical Dice, logical hits, pooled structural Dice, structural hits, pooled combined Dice and healthy alarms. Recomputed rows append mean structural Dice, physical warnings with no overlap and mean logical Dice.

To regenerate upstream predictions as well, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_thread_extent_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$seed.log" \
    | diff -u "shared_thread_extent_${seed}.txt" -
done
grep -hE '^[0-9]+ (level|deformed|chip|reflected) ' "$tmp/"{42,7}.log \
  | diff -u shared_thread_extent_challenge.txt -
```
