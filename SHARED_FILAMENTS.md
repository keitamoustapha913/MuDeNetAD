# Finding thin damage outside the usual component crops

The [item surface model](SHARED_EXPERTS.md) learned from repeated pieces in breakfast boxes. Several missed photos showed thin objects lying on loose food or on the packaging. A model restricted to the discovered pieces cannot reliably cover those locations.

The [new model](normal_parts/shared_filaments.py) trained on 4,800 randomly located patches from 96 healthy photos. Each patch contained an artificial stroke with random angle, length, thickness, color, noise and blur. The network predicts which pixels belong to the stroke using color and local contrast. It scans the entire photo when the previous inspector gives an empty prediction.

## How to distinguish a thin object from normal texture

A healthy photo can produce an unusually strong response at one point. We compared three ways to decide when the network has found something unusual.

- **Peak** checks whether any single score exceeds the largest healthy score.
- **Strong** sums connected scores above four on the network's raw output scale. The sum must exceed every such sum in healthy training and validation photos.
- **Local** compares each score with the strongest nearby training response in a 17 by 17 neighborhood on the output grid, with a reference floor of −2. It sums connected differences above one. The largest sum on 62 healthy validation photos sets the limit.

The complete method accepts either kind of connected evidence and follows the connected positive network response to outline the object. No product names or hand-drawn inspection regions enter the network. The artificial stroke family, thresholds, neighborhood and eligibility check are designed choices. The existing surface model determines eligibility.

## Results on 90 damaged breakfast boxes

Each pair shows seeds 42 and 7. A hit means that at least one predicted pixel overlaps annotated damage.

| Method | Hits | Mean Dice per damaged photo | Pooled structural Dice |
|---|---:|---:|---:|
| Previous | 54 / 47 | 45.657 / 40.209% | 87.703 / 87.065% |
| Peak | 54 / 47 | 45.657 / 40.209% | 87.703 / 87.065% |
| Strong | 55 / 48 | 46.642 / 41.172% | 87.717 / 87.079% |
| Local | 57 / 47 | 47.905 / 40.209% | 87.736 / 87.065% |
| Complete | 57 / 48 | 47.905 / 41.172% | 87.736 / 87.079% |

Both runs found the same thin object in the cereal. Only seed 42 recovered two additional photos. The local comparison helped in that run alone. This is a small improvement and many surface defects still have no overlap. Logical scores and healthy alarms stayed unchanged at 76 logical hits in each run and one and three false alarms out of 102 healthy boxes.

## Reproduction

The [report](normal_parts/shared_filaments_report.py) checks eligibility using all five healthy collections. Only breakfast boxes qualified. It refits the earlier inspector, checks its pooled scores and counts against the [previous report](SHARED_BREAKS.md) and evaluates all 275 box photos. Other products retain archived scores. Test failures influenced the design, so these results are retrospective.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_filaments_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_filaments_42.txt) · [Seed 7 report](shared_filaments_7.txt)
