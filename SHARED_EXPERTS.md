# Does normal appearance depend on the kind of item?

The [spatial check](SHARED_DEPTH.md) improved a few outlines but recovered no new photos. One healthy item can have strong natural texture where another has a smooth surface. A single warning limit may be too permissive for the smoother items.

The [new inspector](normal_parts/shared_experts.py) reuses the inventory classifier that grouped recurring pieces by appearance and consistency of counts. In the 96 healthy training boxes and 62 healthy validation boxes, the groups occurred in a two-to-one split. Switching the seed reversed the numerical labels. Each model groups its own crops, so the numbers need no human interpretation.

We trained one additional surface network per group using the [same artificial edits](SHARED_SCARS.md) on 192 and 96 healthy training crops. Each piece receives predictions from the common network and its own group network. We average these maps, apply the learned spatial weights and average over five by five cells. This checks whether several nearby locations support the warning. Only photos with an empty earlier prediction are eligible.

## What did each step contribute?

Each check has its own warning limit per group, measured on all 158 healthy training and validation photos. A peak must exceed that group's largest observed score by 5%. Connected regions above half the healthy maximum define the outline. The averaging window, margin and outline rules were chosen during retrospective development.

- **Shared** uses only the common network with separate group limits.
- **Expert** uses only the network trained on that group.
- **Point** combines both networks without neighborhood averaging.
- **Unbuffered** combines both and averages locally without the 5% margin.
- **Complete** combines both networks, neighborhood averaging and the margin.

Pairs show seeds 42 and 7. A hit means at least one correctly highlighted pixel.

| Method | Structural Dice | Mean Dice per damaged photo | Hits out of 90 | Healthy alarms out of 102 |
|---|---:|---:|---:|---:|
| Prior | 87.677 / 87.057% | 44.803 / 39.808% | 53 / 46 | 1 / 3 |
| Shared | 87.677 / 87.036% | 44.803 / 39.808% | 53 / 46 | 1 / 3 |
| Expert | 87.677 / 86.819% | 44.803 / 39.808% | 53 / 46 | 1 / 7 |
| Point | 87.718 / 87.044% | 46.241 / 40.837% | 55 / 48 | 1 / 5 |
| Unbuffered | 87.703 / 87.068% | 45.657 / 40.908% | 54 / 48 | 1 / 3 |
| Complete | 87.703 / 87.065% | 45.657 / 40.209% | 54 / 47 | 1 / 3 |

The full method recovered one structural miss per run on different photos. Seed 42 found exposed flesh in photo 058 and seed 7 found part of a split in 067. Seed 42 also overlapped misplaced material in logical photo 046. That overlap alone does not demonstrate reasoning about placement. The other seed missed it.

The individual networks did not recover any structural misses alone. Without averaging nearby cells, two extra healthy boxes triggered alarms in seed 7. Removing the margin improved mean Dice in that run, but also placed a warning away from the actual damage in structural photo 001. The margin suppressed that warning and one correct hit. No single setting won on every measure.

## Reproduction

The [report](normal_parts/shared_experts_report.py) checks for recurring sets in all five healthy collections, verifies the previous scores and repeats the comparison on all 275 breakfast boxes. Only that collection qualifies. Other scores are carried forward. The active rows report 288 training crops.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_experts_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_experts_42.txt) · [Seed 7 report](shared_experts_7.txt)
