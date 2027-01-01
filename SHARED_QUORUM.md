# Why did healthy connectors trigger large warnings?

The [previous study](SHARED_LATCH.md) flagged seven healthy connectors with seed 42 and none with seed 7. The seven warnings covered 74,600 pixels. Each matched the original coarse composition prediction exactly. Their distance from the closest normal examples exceeded the largest validation distance, even though their total neural evidence for a defect was within the healthy range.

The [review](normal_parts/shared_quorum.py) reuses the two limits already learned by the [composition model](normal_parts/shared_tally.py). For a paired layout with recurring rows, it checks whether the entire predicted outline still matches the coarse prediction. If so, it requires the sum of tile probabilities above the 0.1 floor, after subtracting that floor, to exceed the largest sum on healthy validation images. Empty, full-image and changed outlines pass through. Exact agreement is a proxy for where the warning came from. Different checks could in principle produce identical masks.

## Does the second signal help?

| Seed 42 | Structural Dice | Mean per damaged photo | Damage hits | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous | 67.256% | 40.938% | 44/85 | 7/119 |
| Stricter distance | 78.400% | 40.894% | 42/85 | 1/119 |
| Disabled | 81.547% | 40.894% | 42/85 | 0/119 |
| Both signals | 81.547% | 40.894% | 42/85 | 0/119 |

Seed 7 stayed at 81.596% structural Dice, 40.379% mean per damaged photo, 42 hits and zero healthy alarms in all four comparisons. Disabling these warnings entirely tied the two-signal check in both runs. The benchmark gives no evidence that the extra neural check outperforms disabling them. It retains the ability to warn when both signals exceed their healthy ranges.

For seed 42 the improvement came from removing oversized predictions. Eleven warnings disappeared, including one logical and one physical miss with zero correct pixels. The two remaining damaged photos lost partial hits. Photo 015 lost 21 correct pixels out of 4,800 predicted and photo 044 lost 241 out of 15,600. Mean Dice per damaged photo fell by 0.044 percentage points. Neither run recovered a missed photo. Both still miss 43 of 85, so improving local damage detection remains necessary.

The distance control adds the largest three-neighbor distance among healthy training images, excluding each image from its own neighbors. The disabled control removes all matching coarse warnings. Both use the same eligibility check. The benchmark was inspected during development, so a blind test is still needed.

## Reproduction

The [report](normal_parts/shared_quorum_report.py) checks eligibility on all five products. Only connectors qualify. It refits the previous inspector, checks its aggregate results against the previous archive and evaluates all 312 connector photos. The other four rows carry forward their archived scores.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_quorum_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_quorum_42.txt) · [Seed 7 report](shared_quorum_7.txt)
