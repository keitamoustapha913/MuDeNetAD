# Finding a missing part when nothing is left to measure

The [previous detector](SHARED_MATE.md) can extend a shortened part from its visible end. When a whole part is gone, there is no end to extend. Several missed screw bags contained a single intact screw. We investigated whether the total amount of familiar texture could reveal the shortage.

## How the training examples are made

The same procedure runs on each healthy collection. Only the bags passed the checks for recurring freely oriented lengths and an accessible enclosure. Of 120 sampled normal bags, 96 had one recognized outline of each recurring length. We drew strips along those outlines using the estimated width of 23.66 pixels. These approximate labels teach a small neural network to estimate how much of the picture belongs to those parts. No defect labels enter training.

Each sample combines local brightness and brightness variation with edge strength, directional consistency and fine detail at four scales. Summing the predicted probabilities gives a quantity in grid units. We flag a deficit below the lowest of 60 healthy validation estimates, 124.065 or 118.713 depending on the training seed. When the preceding detector has no warning, the output covers the learned accessible area. That broad region expresses uncertainty about where a missing part could have been.

## What changed

| Screw bags | Seed 42 | Seed 7 |
|---|---:|---:|
| Logical photos with overlap before | 125 / 137 | 129 / 137 |
| Logical photos with overlap after | 129 / 137 | 132 / 137 |
| Pooled logical Dice before | 85.08% | 85.08% |
| Pooled logical Dice after | 88.689% | 87.830% |
| Mean logical Dice per photo before | 73.37% | 74.22% |
| Mean logical Dice per photo after | 75.858% | 76.084% |
| Structural Dice with existing warnings protected | 85.455% | 85.176% |
| Structural Dice when overriding existing warnings | 47.051% | 46.921% |

Both runs recovered logical photos 065, 075 and 088. Seed 42 also recovered 076, which already had overlap under seed 7. Healthy and physical damage predictions stayed unchanged with the safeguard. In a separate fit using only the two brightness features, neither seed recovered any previously empty prediction. This supports the value of texture in this experiment.

A damaged part can lose texture too. Overwriting a local damage warning with the entire accessible area is costly. The safeguard still leaves a risk of broad false alarms on previously unseen defects. The large annotated areas amplify pooled gains. Eligibility, approximate training strips and the decision to preserve existing warnings remain engineered. The benchmark informed this investigation and the results are retrospective.

## Reproduce

The report reads saved counts. Supplying the bag root as its argument regenerates those counts. The check refits this stage across five products and verifies all bag candidates. The optional live runner refits the entire detector.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.shared_amount_report
python -B -m normal_parts.shared_amount_control .artifacts/cross/screw_bag
for seed in 42 7
do
  python -B -m normal_parts.shared_amount_check "$seed" "${roots[@]}"
  python -B -m normal_parts.shared_amount_live .artifacts/cross/screw_bag "$seed"
done
python -B -m unittest tests.test_shared_amount
```
