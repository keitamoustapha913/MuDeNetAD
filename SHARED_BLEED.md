# Which pixels belong to a stain?

After the [thickness check](SHARED_BULK.md), the detector outlined most of two discolored pushpins. On damaged photos 034 and 039 the actual stain covered only part of the body. The inventory check and the [color network](SHARED_PIGMENT.md) had different answers. The inventory check saw too little of the usual material and marked a whole component. The color network identified a smaller patch within that outline.

## How we used the two answers

First we check for small disconnected warnings on neighboring objects. When a warning covers half to twice a typical body and its largest connected piece covers at least half a body, we keep that piece and the components intersecting its expanded neighborhood. The square expansion reaches eight pixels in each direction here, using the radius from the healthy thickness measurements. This step can discard a real second defect.

For a remaining warning between 5% and 150% of a typical body, the color network must cover more than 30% of the warning area in size and place over 95% of its pixels inside it. We expand the network outline by one pixel where the healthy palette also indicates an unusual color. The unrestricted control applies that change wherever these conditions hold.

The unrestricted version often removed part of a correctly identified extra object. A clue came from looking at the rest of the compartment. If at least half a typical body of colored material remains outside the warning, there may still be a healthy object beside the addition. We preserve the earlier outline in that case, except when the earlier mask already equals the network prediction and covers over 10% of a body. In that case the only possible change is the supported edge expansion.

The color model learned from simulated damage. The decision rules are hand selected using retrospective errors.

## Results

In both runs 15 damaged photos improved and one got worse. Total missed and excess pixels fell by 938 / 930. On photo 036 the added edge increased the error by four / five pixels. The two large stain corrections on 034 and 039 accounted for 554 / 557 fewer errors together. All logical and healthy predictions stayed identical. Ten of 81 damaged photos still had no overlap.

Each pair shows seeds 42 and 7. The unrestricted version improved the average outline per damaged photo but hurt pooled Dice. The guarded version improved both.

| Method | Structural Dice | Mean Dice per damaged photo | Combined Dice |
|---|---:|---:|---:|
| Previous | 80.848 / 81.095% | 68.119 / 68.373% | 86.647 / 86.745% |
| Remove detached warnings | 81.066 / 81.371% | 68.237 / 68.531% | 86.650 / 86.749% |
| Unrestricted color changes | 79.846 / 79.988% | 69.074 / 68.939% | 86.635 / 86.732% |
| Guarded color changes | 82.356 / 82.593% | 69.983 / 70.151% | 86.669 / 86.766% |

## Reproduction

The report refits the layout on each collection. Only pushpins qualified. For pushpins the report refits the earlier detector stages and verifies the previous pooled scores and counts before evaluating the new masks. The other four products reuse archived results. Run in the project Python environment from the repository root.


```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_bleed_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_bleed_42.txt) · [Seed 7 report](shared_bleed_7.txt)
