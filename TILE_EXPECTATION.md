# Can predicting a small patch reveal overlooked damage?

These experiments are separate from the [integrated inspector](PAIRED_LIVE.md). They use the same five development collections. None of the following proposals changed its masks.

## Predicting color

A small neural network predicts four possible color distributions for a hidden 3×3 tile. It uses eight nearby tiles and the normal mean and spread at the hidden position. It learns from good training images. The strongest validation response sets the alert threshold. Connected regions grow above the 99.5th percentile of validation responses.

The network reduced normal color prediction error relative to both controls on every product at both seeds. Predicting normal colors accurately still left many damaged pixels indistinguishable from normal variation.

| Score used alone | Structural images with overlap out of 432, seeds 42 / 7 | Pooled structural Dice (%) | Healthy alarms out of 575 |
|---|---:|---:|---:|
| Position alone | 28 / 28 | 4.31 / 4.31 | 15 / 15 |
| Nearby colors | 1 / 1 | 0.01 / 0.01 | 36 / 36 |
| Mixture surprise without scale normalization | 50 / 49 | 2.46 / 2.11 | 11 / 11 |
| Error from predicted mean | 7 / 9 | 0.27 / 0.20 | 11 / 2 |
| Error scaled by training variation | 14 / 16 | 1.39 / 1.34 | 7 / 6 |
| Negative log likelihood | 47 / 47 | 1.94 / 1.65 | 10 / 9 |

The repeated fits reproduced the mixture measurements exactly within each seed. Even choosing a separate threshold using each damaged photo's annotation gave the likelihood field only 22.16% and 22.72% mean Dice. This diagnostic uses answers unavailable during inspection.

## Checking reliability

The position control covered 412 of 438 damaged pixels on connector 044 with 783 predicted pixels. We checked 593 photos where either baseline predicted an empty mask. Adding leave-one-out training responses to the validation maximum reduced healthy alerts from 15 to two and lost the connector. Scaling by the largest nearby normal response removed all alerts, including the correct one.

## Checking individual objects

Only breakfast boxes supplied eligible groups of repeated objects. A patch classifier learned the identities inferred from normal examples. We compared each patch with the object's own inferred type or the type expected from the other objects and normal counts. Across 90 damaged boxes the strongest response landed on damage in 16 and 15 photos using the object's type, and 14 and 13 using its peers, at seeds 42 and 7 respectively. Neither method placed its peak on any of the seven missed defects. Both triggered seven and three healthy alerts respectively by seed.

## Reproduction

Use the five dataset directories as roots. Run from the repository root with the two baseline count files present. The checks write one JSON record per collection. Compare decoded records by product because root order can differ.

```bash
for seed in 42 7; do
  python -B -m tile_expectation_check "$seed" "${roots[@]}" | xz > "repeat_${seed}.txt.xz"
  python -B -m tile_expectation_check --ablation "$seed" "${roots[@]}" | xz > "ablation_${seed}.txt.xz"
  python -B -m tile_expectation_audit "repeat_${seed}.txt.xz" "ablation_${seed}.txt.xz"
done
python -B -m tile_reliability_check "${roots[@]}"
python -B -m item_identity_check "${roots[@]}"
```
