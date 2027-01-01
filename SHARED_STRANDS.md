# Which part of a duplicated connection is loose?

Two damaged connector photos contained a short piece of wire beside an intact wire of the same color. The [coverage model](SHARED_LINK.md) recognized that too much material was present. Its prediction also covered the intact wire. Tightening the color threshold would still select both pieces.

## Learning from normal connections

The [fragment classifier](normal_parts/shared_strands.py) uses the detected pair as a local coordinate system and the [learned connection color and radius](SHARED_CONDUIT.md) to find narrow regions. Each region becomes an interval along the line between the paired components. This description works in either direction.

Training uses the first 96 healthy photos. For each example we copy a cropped interval from the longest visible region and label only that synthetic interval as loose. A copy of the full interval is a negative example for this task. The earlier inventory detector remains responsible for complete duplicates.

A small neural network sees four measurements for each candidate.

- Distance to the nearer end of the pair
- Fraction of the connection spanned
- Fraction overlapped by another interval
- Length difference from the longest other interval

The warning cutoff is at least 50% probability and must exceed every healthy validation score. If a candidate qualifies, its color mask expands one pixel to include edges. The classifier selects a region. Color segmentation and the final border are engineered.

## Results

Each pair shows seeds 42 and 7. Both runs still overlap 42 of 85 damage photos and raise no warnings on the 119 healthy connectors.

| Method | Logical Dice | Structural Dice | Mean per damaged photo | Combined Dice |
|---|---:|---:|---:|---:|
| Previous | 87.319 / 87.312% | 81.547 / 81.596% | 40.894 / 40.379% | 87.003 / 86.999% |
| Shorter overlapping interval | 86.988 / 86.980% | 82.706 / 82.756% | 42.154 / 41.639% | 86.755 / 86.751% |
| Classifier without border | 87.319 / 87.312% | 82.603 / 82.654% | 41.914 / 41.399% | 87.065 / 87.061% |
| Classifier with border | 87.319 / 87.312% | 82.706 / 82.756% | 42.154 / 41.639% | 87.070 / 87.066% |

In seed 42, photo 045 went from 763 correct pixels out of 4,337 predicted to 698 out of 714. Photo 053 went from 1,859 out of 5,667 to 1,656 out of 1,725. Together these changes removed 7,297 incorrect pixels while losing 268 correct ones. The other 310 predictions stayed unchanged in a direct comparison. Neither photo was a complete miss before the change.

The overlap control selects a shorter region whenever another covers more than half of its span. It also replaced ten logical predictions involving complete links. A minimum length difference could separate the observed cases as well. These two examples do not establish that a neural classifier is necessary. Benchmark errors informed the design, and the same-color and shape checks limit transfer.

## Reproduction

The [report](normal_parts/shared_strands_report.py) checks all five collections for the paired layout and connection model. Only connectors qualify. Each run refits the earlier connector pipeline, verifies its scores and counts against the [previous study](SHARED_QUORUM.md) and evaluates 312 images. The other four products reuse archived scores.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_strands_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_strands_42.txt) · [Seed 7 report](shared_strands_7.txt)
